# Gates for what a prefill publishes into the tree and how far its SWA window
# may retire, previously verified only on a running server.
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from transformers import LlamaConfig

from sglang.srt.environ import envs
from sglang.srt.mem_cache import common
from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
from sglang.srt.runtime_context import SpawnRanks, create_context, use_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PAGE = 128
WINDOW = 128
PRE_LEN = 8192


def _page_floor(x):
    return x // PAGE * PAGE


class _ContextCase(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        LlamaConfig(
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            intermediate_size=16,
            vocab_size=32,
            architectures=["LlamaForCausalLM"],
        ).save_pretrained(directory.name)
        cls.context = create_context(
            ServerArgs(
                model_path=directory.name,
                device="cpu",
                dtype="float32",
                skip_tokenizer_init=True,
                disable_cuda_graph=True,
            ),
            role="test",
            ranks=SpawnRanks(world_rank=0, gpu_id=None),
        )

    def setUp(self):
        scope = use_context(self.context)
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)


class TestChunkedRadixInsertDefault(_ContextCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(setattr, common, "_CHUNKED_RADIX_INSERT_DISABLED", None)

    def _resolve(self):
        common._CHUNKED_RADIX_INSERT_DISABLED = None
        return common.configure_chunked_radix_insert(object())

    def test_mid_chunk_publish_is_off_by_default(self):
        with envs.SGLANG_DISABLE_CHUNKED_RADIX_INSERT.override(None):
            self.assertTrue(self._resolve())

    def test_the_env_flips_the_decision_either_way(self):
        with envs.SGLANG_DISABLE_CHUNKED_RADIX_INSERT.override(False):
            self.assertFalse(self._resolve())
        with envs.SGLANG_DISABLE_CHUNKED_RADIX_INSERT.override(True):
            self.assertTrue(self._resolve())

    def test_the_first_resolution_is_the_memoized_one(self):
        with envs.SGLANG_DISABLE_CHUNKED_RADIX_INSERT.override(False):
            self.assertFalse(self._resolve())
        # A later flipped env must not re-decide mid-process: a chunk that
        # already published would keep publishing after a retract.
        with envs.SGLANG_DISABLE_CHUNKED_RADIX_INSERT.override(True):
            self.assertFalse(common.configure_chunked_radix_insert(object()))


class TestCheckpointGating(_ContextCase):
    # Issue #38319: mid-request publish lets a retract/abort dangle freed pages,
    # so it defers to the final insert; the next chunk must still resume anyway.

    def _req(self):
        return SimpleNamespace(
            rid="ckpt",
            extend_end=4096,
            prefix_len=1024,
            skip_radix_cache_insert=False,
            finished=lambda: False,
        )

    def test_a_deferred_publish_still_advances_the_resume_prefix(self):
        checkpoints = []
        req = self._req()
        with mock.patch.object(common, "_CHUNKED_RADIX_INSERT_DISABLED", True):
            common.checkpoint_kv_cache(
                req, SimpleNamespace(checkpoint=lambda *a, **k: checkpoints.append(k))
            )
        self.assertEqual(checkpoints, [])
        self.assertEqual(req.prefix_len, 4096)

    def test_an_opted_in_publish_checks_up_to_extend_end(self):
        seen = []
        req = self._req()
        with mock.patch.object(common, "_CHUNKED_RADIX_INSERT_DISABLED", False):
            common.checkpoint_kv_cache(
                req,
                SimpleNamespace(
                    checkpoint=lambda req_, **kw: seen.append((req_, kw["up_to"]))
                ),
            )
        self.assertEqual([up_to for _, up_to in seen], [4096])

    def test_a_request_barred_from_the_tree_still_resumes_past_the_chunk(self):
        checkpoints = []
        req = self._req()
        req.skip_radix_cache_insert = True
        with mock.patch.object(common, "_CHUNKED_RADIX_INSERT_DISABLED", False):
            common.checkpoint_kv_cache(
                req, SimpleNamespace(checkpoint=lambda *a, **k: checkpoints.append(k))
            )
        self.assertEqual(checkpoints, [])
        self.assertEqual(req.prefix_len, 4096)


class TestSwaBranchPointTruncation(_ContextCase):
    # Truncating the insert key at a branch at or behind the request's own
    # protected prefix would publish less than it holds, stranding the fixed point.

    def _component(self):
        component = object.__new__(SWAComponent)
        component.component_type = mock.ANY
        component.tree_core = SimpleNamespace(is_eagle=0)
        component.cache = SimpleNamespace(is_mamba_enabled=False)
        component.__dict__["_window_sub_pool"] = "w"
        return component

    def _prepare(self, *, branching, protected, token_ids_len):
        component = self._component()
        req = SimpleNamespace(
            swa_branching_seqlen=branching,
            kv=SimpleNamespace(
                get_evicted_seqlen=lambda sub_pool: 0,
                cache_protected_len=protected,
            ),
        )
        insert_params = SimpleNamespace(
            set_evicted_seqlen=lambda *args: None,
            swa_branching_seqlen=None,
        )
        got = component.prepare_for_caching_req(req, insert_params, token_ids_len, True)
        return got, insert_params.swa_branching_seqlen

    def test_a_branch_past_the_protected_prefix_forks_the_insert_there(self):
        got, branch = self._prepare(branching=3000, protected=1024, token_ids_len=4096)
        self.assertEqual(got, 3000)
        self.assertEqual(branch, 3000)

    def test_a_branch_at_or_behind_the_lock_truncates_nothing(self):
        for branching, protected in ((None, 0), (1024, 1024), (512, 1024)):
            got, branch = self._prepare(
                branching=branching, protected=protected, token_ids_len=4096
            )
            self.assertIsNone(got, (branching, protected))
            self.assertIsNone(branch, (branching, protected))

    def test_a_branch_past_the_key_truncates_nothing(self):
        got, branch = self._prepare(branching=5000, protected=0, token_ids_len=4096)
        self.assertIsNone(got)
        self.assertIsNone(branch)


class TestReplayBoundaryFloor(_ContextCase):
    # Matching drops the reprefill tail before page-aligning, so retiring only
    # to the checkpoint floor can pass the boundary a replay re-prefills from.

    def _free(self, *, tail, window=WINDOW):
        component = object.__new__(SWAComponent)
        component.sliding_window_size = window
        component.__dict__["_window_sub_pool"] = "w"
        advanced = []
        component.cache = SimpleNamespace(
            page_size=PAGE,
            # The floor the cache reports already follows its own window; only
            # the component's replay clamp is under test.
            swa_retain_floor=lambda req, window=None: _page_floor(
                PRE_LEN - (window or WINDOW)
            ),
            window_reprefill_tail_tokens=lambda req=None: tail,
            kv_storage=lambda: SimpleNamespace(
                advance=lambda *args, **kwargs: advanced.append(kwargs)
            ),
        )
        component._free_out_of_window_slots(SimpleNamespace(), PRE_LEN)
        self.assertEqual(len(advanced), 1 if window is not None else 0)
        return advanced[0] if advanced else None

    def test_without_a_reprefill_tail_the_checkpoint_floor_passes_through(self):
        kwargs = self._free(tail=0)
        self.assertEqual(kwargs["retain_floor"], _page_floor(PRE_LEN - WINDOW))
        self.assertEqual(kwargs["reprefill_tail_tokens"], 0)

    def test_the_window_stays_behind_the_page_a_replay_reprefills_from(self):
        expected = _page_floor(PRE_LEN - 128) - WINDOW
        kwargs = self._free(tail=128)
        self.assertEqual(kwargs["retain_floor"], expected)
        self.assertEqual(kwargs["reprefill_tail_tokens"], 128)
        self.assertLessEqual(
            kwargs["retain_floor"],
            _page_floor(PRE_LEN - 128) - WINDOW,
            "retiring past the replay boundary is the regression itself",
        )

    def test_a_windowless_component_frees_nothing(self):
        self.assertIsNone(self._free(tail=128, window=None))


if __name__ == "__main__":
    unittest.main()
