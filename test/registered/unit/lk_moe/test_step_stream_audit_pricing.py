"""The step-stream audit prices a boot only when a forward has promised something.

`Scheduler._audit_step_streams` hands the auditor three factories -- the room outside
the pools, the scheduled chunk width, and the pools it covers -- instead of their
values. The auditor already owns the rule for when pricing happens (a reported width,
or the attempts running out and saying so), so a boot whose forwards never promise a
whole-width stream must be able to run without any of the three being read.

    python3 -m pytest test/registered/unit/lk_moe/test_step_stream_audit_pricing.py -v
"""

import unittest

from sglang.srt.model_executor import step_streams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ROOM = 1 << 30
ROWS = 512
SITE = "TestStepStreamAuditPricing"


class TestStepStreamAuditPricing(CustomTestCase):
    def setUp(self):
        self.enterContext(published_topology(chunked_prefill_size=ROWS))
        step_streams.reset_step_streams()
        self.read = []

    def _args(self):
        def room():
            self.read.append("room")
            return ROOM

        def inner():
            self.read.append("inner")
            return ROWS

        def cover():
            self.read.append("cover")
            return ()

        return room, inner, cover

    def test_a_boot_that_never_promised_reads_none_of_the_three(self):
        # Without the factories the scheduler asks for the room on the first step,
        # so a boot that never promised a stream still reads the device and pools.
        for _ in range(step_streams._MAX_ATTEMPTS - 1):
            self.assertFalse(step_streams.audit_after_forward(*self._args()))
        self.assertEqual(self.read, [])

    def test_the_attempt_limit_reports_and_still_reads_none_of_the_three(self):
        for _ in range(step_streams._MAX_ATTEMPTS):
            step_streams.audit_after_forward(*self._args())
        self.assertEqual(self.read, [])

    def test_a_promised_width_prices_once_and_reads_all_three(self):
        step_streams.declare_step_stream_bytes(SITE, 1 << 20)
        step_streams.report_site_width(SITE, ROWS)
        self.assertTrue(step_streams.audit_after_forward(*self._args()))
        self.assertEqual(self.read, ["room", "inner", "cover"])

    def test_the_made_audit_never_reads_them_again(self):
        step_streams.declare_step_stream_bytes(SITE, 1 << 20)
        step_streams.report_site_width(SITE, ROWS)
        step_streams.audit_after_forward(*self._args())
        self.read.clear()
        self.assertTrue(step_streams.audit_after_forward(*self._args()))
        self.assertEqual(self.read, [])

    def test_values_still_work_where_no_factory_is_needed(self):
        # The census tests and any direct caller pass the numbers.
        step_streams.declare_step_stream_bytes(SITE, 1 << 20)
        step_streams.report_site_width(SITE, ROWS)
        self.assertTrue(step_streams.audit_after_forward(ROOM, ROWS))


if __name__ == "__main__":
    unittest.main()
