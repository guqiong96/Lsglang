"""FlashInfer autotune keeps loaded tactics across the target and draft phases.

Cross-rank agreement needs no gate here: over the TP group set by
``_autotune_process_group``, FlashInfer reduces the timings and checks every
cache hit, so a rank whose cache misses or disagrees makes every rank
re-profile that entry.
"""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=22, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.runner import flashinfer_autotune as autotune
from sglang.srt.runtime_context import get_parallel, get_resources
from sglang.test.test_utils import CustomTestCase

# The real lookup, before any test replaces it.
_ORIGINAL_TUNING_GROUP_ERROR_TYPES = autotune._tuning_group_error_types


@unittest.skipUnless(torch.cuda.is_available(), "FlashInfer requires CUDA")
class TestAutotuneCachePhases(CustomTestCase):
    """Loaded target tactics survive draft warmup, unless cache reuse is off."""

    def test_target_and_draft_cache_reuse(self):
        from flashinfer.autotuner import AutoTuner, _collect_metadata

        tuner = AutoTuner.get()
        tuner.clear_cache()
        self.addCleanup(tuner.clear_cache)
        runner = SimpleNamespace(
            device="cuda", forward_stream=torch.cuda.Stream(), is_draft_worker=False
        )
        # The process-wide store decision this target records.
        self.addCleanup(setattr, get_resources(), "flashinfer_autotune_root", None)
        with tempfile.TemporaryDirectory() as directory:
            target, draft = (
                Path(directory) / name for name in ("target.json", "draft.json")
            )
            for path, key, tactic in (
                (target, "target_prefill", 7),
                (draft, "draft_decode", 3),
            ):
                path.write_text(
                    json.dumps(
                        {"_metadata": _collect_metadata(), key: ["TestRunner", tactic]}
                    )
                )
            with (
                # The per-rank JSON cache, which multi-rank and MegaMoE keep.
                patch.object(
                    autotune,
                    "uses_flashinfer_managed_autotune_cache",
                    return_value=False,
                ),
                patch.object(
                    autotune,
                    "flashinfer_autotune_cache_path",
                    side_effect=[target, draft, draft],
                ),
                patch.object(
                    autotune, "get_flashinfer_autotune_skip_ops", return_value=set()
                ),
                patch.object(
                    autotune,
                    "get_exec",
                    return_value=SimpleNamespace(
                        moe=SimpleNamespace(moe_runner_backend="flashinfer_cutedsl")
                    ),
                ),
                autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True),
                get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
            ):
                with autotune.flashinfer_autotune_context(runner, run_lm_head=False):
                    self.assertEqual(
                        tuner._file_configs["target_prefill"], ("TestRunner", 7)
                    )
                # No profiling: this models a restart that loads tactics from disk.
                self.assertFalse(tuner.profiling_cache)
                with autotune.flashinfer_autotune_context(runner, run_lm_head=False):
                    pass
                saved = json.loads(draft.read_text())
                self.assertEqual(saved["target_prefill"], ["TestRunner", 7])
                self.assertEqual(saved["draft_decode"], ["TestRunner", 3])
                with (
                    autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False),
                    autotune.flashinfer_autotune_context(runner, run_lm_head=False),
                ):
                    self.assertNotIn("target_prefill", tuner._file_configs)
                    self.assertNotIn("draft_decode", tuner._file_configs)


class TestAutotunePlanDesync(CustomTestCase):
    """A plan disagreement between ranks must cost tactics, not the server.

    flashinfer 0.7.5.post1 digests each rank's candidate list and raises
    ``_TuningGroupError`` when the digests differ. Candidate lists can differ
    harmlessly: the cuBLASLt fp8 GEMM tactics are the serialized
    ``cublasLtMatmulAlgo_t`` (8 uint64 words), and on SM120 one word varies per
    process while describing the same algorithm (measured 2026-12-03: four
    fresh processes gave four values, and every candidate computed
    bit-identical output). qwen3.6 TP2 on 5060 Ti then died at boot on a
    comparison that is a coin flip.
    """

    class _GroupError(Exception):
        """Stand-in for flashinfer's private ``_TuningGroupError``."""

    def setUp(self):
        self.mr = SimpleNamespace()
        self.entered = []
        self.forwards = []

        @contextlib.contextmanager
        def recording_context(mr, *, run_lm_head):
            self.entered.append(run_lm_head)
            yield

        for patcher in (
            patch.object(
                autotune,
                "_tuning_group_error_types",
                return_value=(type(self)._GroupError,),
            ),
            patch.object(autotune, "flashinfer_autotune_context", recording_context),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _run(self, raises=None):
        """One autotune pass of the (single, shared) runner under test."""
        mr = self.mr

        def forward_fn():
            self.forwards.append(mr)
            if raises is not None:
                raise raises

        autotune.run_flashinfer_autotune_forward(mr, forward_fn, run_lm_head=False)
        return mr

    def test_plan_mismatch_continues_untuned_and_is_not_retried(self):
        mr = self._run(raises=self._GroupError("Autotune group plan mismatch"))
        self.assertEqual(len(self.entered), 1, "the pass must have been entered")
        self.assertTrue(
            autotune.autotune_plan_desync_found(mr),
            "the disagreement must be recorded on the runner",
        )
        # Later phases (draft warmup, the extra EXTEND pass) must not pay for
        # another dummy forward to rediscover the same disagreement.
        self._run()
        self.assertEqual(len(self.forwards), 1, "a desynced process stops tuning")

    def test_other_failures_still_propagate(self):
        # Control against the guard being a blanket except: an ordinary failure
        # in the dummy forward is a real bug and has to reach the scheduler.
        with self.assertRaises(RuntimeError):
            self._run(raises=RuntimeError("boom"))

    def test_the_guard_reaches_only_flashinfer_group_errors(self):
        # Control the other way: what the guard catches comes from the
        # flashinfer lookup, so with nothing registered the error must surface
        # again instead of being swallowed.
        with (
            patch.object(autotune, "_tuning_group_error_types", return_value=()),
            self.assertRaises(self._GroupError),
        ):
            self._run(raises=self._GroupError("mismatch"))

    def test_real_flashinfer_error_class_is_reachable(self):
        # The guard is only as good as this lookup: a flashinfer that renamed
        # the class would leave the server crashing again, silently.
        try:
            from flashinfer.autotuner import autotuner as fi_autotuner
        except ImportError:
            self.skipTest("flashinfer is not installed")
        # setUp replaced the lookup with a fake class; ask the real one.
        with patch.object(
            autotune, "_tuning_group_error_types", _ORIGINAL_TUNING_GROUP_ERROR_TYPES
        ):
            errors = autotune._tuning_group_error_types()
        self.assertEqual(
            len(errors),
            1,
            "flashinfer renamed or dropped the group-agreement error class",
        )
        self.assertIs(errors[0], getattr(fi_autotuner, "_TuningGroupError", None))
        self.assertTrue(issubclass(errors[0], Exception))

    def test_gate_skips_a_desynced_runner(self):
        # The gate's first test is the flag, before any config is read, so the
        # answer cannot depend on what the deployment asks for.
        mr = SimpleNamespace()
        setattr(mr, autotune._PLAN_DESYNC_ATTR, True)
        self.assertFalse(autotune.should_run_flashinfer_autotune(mr))
        self.assertFalse(autotune.autotune_plan_desync_found(SimpleNamespace()))


@unittest.skipUnless(torch.cuda.is_available(), "FlashInfer requires CUDA")
class TestAutotuneProfileReplays(CustomTestCase):
    """SGLANG_FLASHINFER_AUTOTUNE_PROFILE_REPLAYS is forwarded uniformly to autotune."""

    def test_replays_forwarded_to_autotune(self):
        import contextlib

        import flashinfer.autotuner as fi_autotuner

        seen = []

        @contextlib.contextmanager
        def fake_autotune(*args, **kwargs):
            if "cuda_graph_profile_replays" in kwargs:
                seen.append(kwargs["cuda_graph_profile_replays"])
            yield

        orig_capture_stream = torch.cuda.graph.default_capture_stream
        torch.cuda.graph.default_capture_stream = None
        self.addCleanup(
            setattr, torch.cuda.graph, "default_capture_stream", orig_capture_stream
        )

        runner = SimpleNamespace(
            device="cuda",
            forward_stream=torch.cuda.Stream(),
            is_draft_worker=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "tactics.json"
            with (
                patch.object(
                    autotune,
                    "uses_flashinfer_managed_autotune_cache",
                    return_value=False,
                ),
                patch.object(
                    autotune,
                    "flashinfer_autotune_cache_path",
                    return_value=cache_path,
                ),
                patch.object(
                    autotune, "get_flashinfer_autotune_skip_ops", return_value=set()
                ),
                patch.object(
                    autotune,
                    "get_exec",
                    return_value=SimpleNamespace(
                        moe=SimpleNamespace(moe_runner_backend="flashinfer_cutedsl")
                    ),
                ),
                patch.object(fi_autotuner, "autotune", side_effect=fake_autotune),
                autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False),
                get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
            ):
                with (
                    autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_PROFILE_REPLAYS.override(
                        20
                    ),
                    autotune.flashinfer_autotune_context(runner, run_lm_head=False),
                ):
                    self.assertEqual(
                        torch.cuda.graph.default_capture_stream,
                        runner.forward_stream,
                    )
                self.assertIsNone(torch.cuda.graph.default_capture_stream)
                with (
                    autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_PROFILE_REPLAYS.override(
                        None
                    ),
                    autotune.flashinfer_autotune_context(runner, run_lm_head=False),
                ):
                    self.assertEqual(
                        torch.cuda.graph.default_capture_stream,
                        runner.forward_stream,
                    )
                self.assertIsNone(torch.cuda.graph.default_capture_stream)
        self.assertEqual(seen, [20, None])


if __name__ == "__main__":
    unittest.main()
