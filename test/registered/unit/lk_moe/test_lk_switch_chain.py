"""The LK_* switch chain: master -> tier -> knob, one parent per switch.

User-visible contract, in the order it is judged:

1. TRANSPARENCY: with LK_MOE_HYBRID_ENABLED off the server is stock sglang,
   so EVERY functional predicate must read closed and every knob must be
   INERT -- an unset-but-still-present LK_* may not raise, warn, or change a
   returned value out of a path nobody runs.
2. LAYERING: a switch is on only when its parent tier is on. Cache-side knobs
   (decode GPU half, det split, publish age, probes) hang on the CACHE half;
   prefill-side ones hang on the prefill tier; the pool machinery is
   cache || prefill. No switch may consult anything but its parent
   (no floating checks, no second judgement site).
3. STRUCTURE: each gated env name is PARSED exactly once, in lk_moe_env.py.
   The scan below is what keeps judgement from migrating back into callers.

    python3 -m pytest test/registered/unit/lk_moe/test_lk_switch_chain.py -v
"""

import os
import re
import unittest
import warnings
from pathlib import Path

from sglang.srt.utils import lk_moe_env
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

# Every env name that gates a FEATURE or a tier (dual knobs included).
# Perf/debug knobs are deliberately absent: doctrine keeps them out of the
# linkage (tuned defaults, never a switch).
GATED_ENV = (
    "LK_MOE_HYBRID_ENABLED",
    "LK_POOL_SLOTS",
    "LK_POOL_DRAFT_SLOTS",
    "LK_POOL_DECODE",
    "LK_POOL_DET_SPLIT",
    "LK_POOL_SPLIT_PROBE",
    "LK_POOL_PUBLISH_AGE",
    "LK_ROUTE_PROBE",
    "LK_POOL_MBOX_SPLIT",
    "LK_GPU_PREFILL_MIN_TOKENS",
    "LK_GPU_PREFILL_ENGINE",
    "LK_GPU_PREFILL_QUANT",
    "LK_GPU_PREFILL_SUB_M",
    "LK_GPU_PREFILL_WAVE_EXPERTS",
)

# Set every cache-side switch EXPLICITLY on, so hierarchy tests never confuse
# "off because the parent is off" with "off because the default is off".
CACHE_SIDE_ON = {
    "LK_POOL_DECODE": "1",
    "LK_POOL_DET_SPLIT": "1",
    "LK_POOL_SPLIT_PROBE": "1",
    "LK_POOL_PUBLISH_AGE": "1",
    "LK_ROUTE_PROBE": "1",
    "LK_POOL_MBOX_SPLIT": "1",
}


def _repo_root():
    p = Path(__file__).resolve()
    while p != p.parent:
        if (p / "python" / "sglang").is_dir():
            return p
        p = p.parent
    raise RuntimeError("no python/sglang above this test")


class _EnvCase(CustomTestCase):
    def setUp(self):
        self._saved = {k: os.environ.pop(k, None) for k in GATED_ENV}
        # The registry is process state; a dirty one leaks membership between
        # tests (the 2026-11-17 lesson from the draft-registry file).
        lk_moe_env._pool_main_layers.clear()
        lk_moe_env._pool_draft_layers.clear()
        lk_moe_env._pool_ids.clear()

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def set_env(self, master=None, slots=None, prefill_min=None, **extra):
        if master is not None:
            os.environ["LK_MOE_HYBRID_ENABLED"] = master
        if slots is not None:
            os.environ["LK_POOL_SLOTS"] = str(slots)
        if prefill_min is not None:
            os.environ["LK_GPU_PREFILL_MIN_TOKENS"] = str(prefill_min)
        for k, v in extra.items():
            os.environ[k] = str(v)

    def cache_side_predicates(self):
        return {
            "LK_POOL_DECODE": lk_moe_env.is_lk_pool_decode_enabled(),
            "LK_POOL_DET_SPLIT": lk_moe_env.is_lk_pool_det_split(),
            "LK_POOL_SPLIT_PROBE": lk_moe_env.is_lk_pool_split_probe(),
            "LK_POOL_PUBLISH_AGE": lk_moe_env.is_lk_pool_publish_age(),
            "LK_ROUTE_PROBE": lk_moe_env.lk_route_probe_enabled(),
            "LK_POOL_MBOX_SPLIT": lk_moe_env.is_pool_mbox_split(),
        }


class TestTransparencyMasterOff(_EnvCase):
    """Common sense first: master off must be indistinguishable from a build
    that has no LK_* at all -- even with every knob still exported."""

    def setUp(self):
        super().setUp()
        # the hostile case: a leftover environment, master pulled
        self.set_env(master="0", slots=64, prefill_min=1024,
                     LK_GPU_PREFILL_ENGINE="cutlass",
                     LK_GPU_PREFILL_SUB_M=16384,
                     LK_GPU_PREFILL_WAVE_EXPERTS=64,
                     **CACHE_SIDE_ON)

    def test_master_off_closes_every_predicate(self):
        self.assertFalse(lk_moe_env.is_lk_moe_feature_enabled())
        self.assertFalse(lk_moe_env.is_lk_pool_enabled())
        self.assertFalse(lk_moe_env.is_lk_pool_cache_enabled())
        self.assertFalse(lk_moe_env.is_lk_gpu_prefill_enabled())
        for name, on in self.cache_side_predicates().items():
            self.assertFalse(on, f"{name} stayed on with the master off")

    def test_master_off_leaves_no_engine_no_mode_no_super_chunk(self):
        self.assertEqual(lk_moe_env.get_gpu_prefill_engine(), "")
        # an unset precision must not raise when the tier can never run
        self.assertEqual(lk_moe_env.get_gpu_prefill_quant(), "")
        self.assertEqual(lk_moe_env.get_super_chunk_size(), 0)
        self.assertEqual(
            lk_moe_env.get_forward_token_width(8192), 8192,
            "with the tier off the forward width is just the chunk size")

    def test_master_off_inert_knobs_neither_warn_nor_rescale(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(lk_moe_env.get_prefill_wave_experts(), -1)
        self.assertEqual(
            [str(w.message) for w in caught], [],
            "a cutlass-only warning with the whole tier off is a knob "
            "speaking out of a path nobody runs")


class TestLayeredHierarchy(_EnvCase):
    """Each switch ANDs with exactly its parent tier."""

    def test_cache_side_switches_need_the_cache_half(self):
        # prefill tier on alone: machinery is on, but the cache half is off,
        # so every cache-side switch must read off even when exported on.
        self.set_env(master="1", slots=0, prefill_min=1024, **CACHE_SIDE_ON)
        self.assertTrue(lk_moe_env.is_lk_pool_enabled())
        self.assertFalse(lk_moe_env.is_lk_pool_cache_enabled())
        for name, on in self.cache_side_predicates().items():
            self.assertFalse(on, f"{name} bypassed the cache half")
        # now the cache half is on: the same exports must all read on
        os.environ["LK_POOL_SLOTS"] = "64"
        for name, on in self.cache_side_predicates().items():
            self.assertTrue(on, f"{name} did not follow its parent on")

    def test_prefill_side_knobs_need_the_prefill_tier(self):
        self.set_env(master="1", slots=64, prefill_min=0,
                     LK_GPU_PREFILL_SUB_M=16384,
                     LK_GPU_PREFILL_WAVE_EXPERTS=64)
        self.assertEqual(lk_moe_env.get_gpu_prefill_engine(), "")
        self.assertEqual(lk_moe_env.get_super_chunk_size(), 0)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            self.assertEqual(lk_moe_env.get_prefill_wave_experts(), -1)
        os.environ["LK_GPU_PREFILL_MIN_TOKENS"] = "1024"
        os.environ["LK_GPU_PREFILL_WAVE_EXPERTS"] = "-1"
        self.assertEqual(lk_moe_env.get_gpu_prefill_engine(), "cutlass")
        self.assertEqual(lk_moe_env.get_super_chunk_size(), 16384)

    def test_pool_machinery_is_cache_or_prefill(self):
        for slots, pmin, want in ((0, 0, False), (0, 1024, True),
                                  (12, 0, True), (12, 1024, True)):
            self.set_env(master="1", slots=slots, prefill_min=pmin)
            self.assertEqual(
                lk_moe_env.is_lk_pool_enabled(), want,
                f"machinery wrong at slots={slots} prefill_min={pmin}")

    def test_draft_cap_above_a_zero_cache_is_legal_and_inert(self):
        # cap can only narrow the pool's slots (C++: min(cap, C)), so a draft
        # cap over a 0-row cache opens nothing and admits nothing.
        self.set_env(master="1", slots=0, prefill_min=1024,
                     LK_POOL_DRAFT_SLOTS=8)
        self.assertEqual(lk_moe_env.get_draft_pool_slots(), 8,
                         "the knob is a pass-through quantity")
        self.assertFalse(lk_moe_env.is_lk_pool_cache_enabled(),
                         "a draft cap must never open the cache half")
        self.assertFalse(lk_moe_env.is_lk_pool_decode_enabled())
        lk_moe_env.regist_lk_pool_member("stages.0.mlp", "dspark")
        self.assertTrue(lk_moe_env.is_lk_pool_layer("stages.0.mlp"),
                        "membership rides the machinery, not the cache")
        self.assertFalse(lk_moe_env.is_lk_pool_decode_layer("stages.0.mlp"))

    def test_explicit_switch_loses_to_the_master_never_to_a_default(self):
        self.set_env(master="1", slots=0, prefill_min=1024, LK_POOL_DECODE="1")
        self.assertFalse(lk_moe_env.is_lk_pool_decode_enabled(),
                         "a switch below a closed tier is inert, not half-on: "
                         "explicit on cannot reach past the cache half")
        os.environ["LK_POOL_SLOTS"] = "64"
        self.assertTrue(lk_moe_env.is_lk_pool_decode_enabled())
        os.environ["LK_MOE_HYBRID_ENABLED"] = "0"
        self.assertFalse(lk_moe_env.is_lk_pool_decode_enabled(),
                         "no knob may beat the master")

    def test_tier_switch_value_is_also_the_tier_parameter(self):
        # dual knobs: the value switches AND tunes; 0 is the only off spell
        self.set_env(master="1", slots=0, prefill_min=0)
        self.assertFalse(lk_moe_env.is_lk_gpu_prefill_enabled())
        os.environ["LK_GPU_PREFILL_MIN_TOKENS"] = "1024"
        self.assertTrue(lk_moe_env.is_lk_gpu_prefill_enabled())
        self.assertEqual(lk_moe_env.get_gpu_prefill_min_tokens(), 1024)


class TestOneJudgementSite(_EnvCase):
    """The gated names are parsed in lk_moe_env.py and nowhere else."""

    _READ = re.compile(
        r"""(?:getenv|environ\.get|environ\[)\(?\s*["']({})["']""".format(
            "|".join(GATED_ENV)))

    def _allowed(self, path):
        return path.name == "lk_moe_env.py" or path.name == "env_vars.py"

    def test_no_direct_read_of_a_gated_name_outside_the_leaf(self):
        offenders = []
        for f in (_repo_root() / "python" / "sglang").rglob("*.py"):
            if self._allowed(f):
                continue
            text = f.read_text(errors="replace")
            for m in self._READ.finditer(text):
                line = text[:m.start()].count("\n") + 1
                offenders.append(f"{f.relative_to(_repo_root())}:{line}")
        self.assertEqual(
            offenders, [],
            "gated LK_* names must be read through lk_moe_env predicates; a "
            "second parse site is a second judgement of the same switch")


class TestLayerPredicates(_EnvCase):
    """Membership is the machinery's answer; caching is the cache half's.
    Neither may be second-guessed at the cfg site."""

    def test_membership_follows_the_machinery_not_the_cache_size(self):
        self.set_env(master="1", slots=0, prefill_min=1024)
        lk_moe_env.regist_lk_pool_member("model.layers.3.mlp", "main")
        self.assertTrue(lk_moe_env.is_lk_pool_layer("model.layers.3.mlp"),
                        "the pool world is open (prefill tier on), so the "
                        "layer owns a registry id even with a 0-row cache")
        self.assertFalse(lk_moe_env.is_lk_pool_cache_layer("model.layers.3.mlp"),
                         "no cached rows: this layer caches nothing")
        os.environ["LK_POOL_SLOTS"] = "64"
        self.assertTrue(lk_moe_env.is_lk_pool_cache_layer("model.layers.3.mlp"),
                        "the same membership must cache once rows exist")

    def test_decode_layer_predicate_chains_through_decode_enabled(self):
        self.set_env(master="1", slots=64, prefill_min=1024)
        lk_moe_env.regist_lk_pool_member("model.layers.7.mlp", "main")
        self.assertTrue(lk_moe_env.is_lk_pool_decode_layer("model.layers.7.mlp"))
        os.environ["LK_POOL_DECODE"] = "0"
        self.assertFalse(lk_moe_env.is_lk_pool_decode_layer("model.layers.7.mlp"))
        self.assertTrue(lk_moe_env.is_lk_pool_cache_layer("model.layers.7.mlp"),
                        "killing the decode half must not evict membership")


if __name__ == "__main__":
    unittest.main()
