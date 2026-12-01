"""The decoder tail graph must stay off under the hybrid expert path.

A captured layer makes the hybrid MoE take its capture branch, which runs the
decode kernel whatever the row count (`fused_moe_triton/layer.py`:
`is_current_stream_capturing` -> `_cpu_decode`), while its GPU prefill tier is
unavailable inside a capture by design and the CPU prefill path cannot be
captured at all. The capture always starts at ``max_rows``, so a prefill-sized
bucket is recorded on the wrong row contract -- a 2048-row bucket came back as a
12-row routed output and the shared add raised.

Every case below carries the control that makes it meaningful: the hybrid-on
case leaves every other term satisfied, so dropping the hybrid term (the old
behaviour) turns that case red instead of silently passing.
"""

import unittest

from sglang.srt.models.deepseek_v4_replay_tail import tail_graph_supported
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTailGraphGuard(unittest.TestCase):
    def test_hybrid_off_keeps_the_graph(self):
        self.assertTrue(
            tail_graph_supported(
                tail_writes_source_kv=True,
                max_rows=2048,
                graph_pool_borrow=False,
                lk_moe_hybrid=False,
            )
        )

    def test_hybrid_on_refuses_the_graph(self):
        # Every other term is satisfied: only the hybrid term can be what says no.
        kwargs = dict(
            tail_writes_source_kv=True,
            max_rows=2048,
            graph_pool_borrow=False,
        )
        self.assertTrue(kwargs["tail_writes_source_kv"])
        self.assertGreater(kwargs["max_rows"], 0)
        self.assertFalse(kwargs["graph_pool_borrow"])
        self.assertFalse(tail_graph_supported(**kwargs, lk_moe_hybrid=True))

    def test_each_other_term_still_refuses(self):
        base = dict(
            tail_writes_source_kv=True,
            max_rows=2048,
            graph_pool_borrow=False,
            lk_moe_hybrid=False,
        )
        self.assertFalse(tail_graph_supported(**{**base, "tail_writes_source_kv": False}))
        self.assertFalse(tail_graph_supported(**{**base, "max_rows": 0}))
        self.assertFalse(tail_graph_supported(**{**base, "graph_pool_borrow": True}))


if __name__ == "__main__":
    unittest.main()
