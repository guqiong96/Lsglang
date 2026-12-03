"""The refused-mlock warning must name the fix, for the state it was refused in.

Every service on this machine logs 8 of these per rank at boot (memlock limit
8 MiB, no CAP_IPC_LOCK), and the old text ended at "raise the memlock limit or
grant CAP_IPC_LOCK", which nobody can act on without knowing why raising the
soft limit is a no-op when soft == hard. So the remedy is computed from the
limit state, and these tests pin which state produces which advice.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

import ctypes
import errno
import resource
import unittest
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.pool_host import common
from sglang.test.test_utils import CustomTestCase

EIGHT_MIB = 8 * 2**20
INFINITY = resource.RLIM_INFINITY


class _FakeLibc:
    """libc whose mlock answer the test chooses."""

    def __init__(self, rc: int, errno_: int = 0):
        self.rc = rc
        self.errno_ = errno_

    def mlock(self, _ptr, _size):
        ctypes.set_errno(self.errno_)
        return self.rc

    def munlock(self, _ptr, _size):
        return 0


class TestMemlockFix(unittest.TestCase):
    def test_limit_at_the_hard_ceiling_names_the_login_file(self):
        # The state every non-root deployment lands in: soft == hard, no
        # capability, so raising soft to hard (what the code just did) is a
        # no-op and only a root edit of a login-time file helps.
        fix = common._memlock_fix(EIGHT_MIB, EIGHT_MIB, False)
        self.assertIn("/etc/security/limits.d/", fix)
        self.assertIn("sudo", fix)
        # The two things people waste a reboot on: restarting the service (the
        # running process keeps its limit) and restarting the user session.
        self.assertIn("new login shell", fix)
        self.assertIn("ulimit -l", fix)

    def test_other_states_do_not_blame_the_login_file(self):
        # Control against a single fixed string: each other state has its own
        # answer, so if they all mentioned the file the branch would be dead.
        cases = {
            "capability": common._memlock_fix(EIGHT_MIB, EIGHT_MIB, True),
            "unlimited": common._memlock_fix(INFINITY, INFINITY, False),
            "budget spent": common._memlock_fix(EIGHT_MIB, 2 * EIGHT_MIB, False),
        }
        for name, fix in cases.items():
            with self.subTest(name):
                self.assertNotIn("/etc/security/limits.d/", fix)
        self.assertIn("CAP_IPC_LOCK", cases["capability"])
        self.assertIn("already unlimited", cases["unlimited"])
        self.assertIn(str(2 * EIGHT_MIB), cases["budget spent"])


class TestRefusedLockWarning(CustomTestCase):
    LIMITS = (EIGHT_MIB, EIGHT_MIB)

    def setUp(self):
        common._MEMLOCK_FIX_ADVERTISED.clear()
        self.addCleanup(common._MEMLOCK_FIX_ADVERTISED.clear)
        for patcher in (
            patch.object(common, "_libc", return_value=_FakeLibc(-1, errno.ENOMEM)),
            patch.object(common.resource, "getrlimit", return_value=self.LIMITS),
            patch.object(common, "_cap_ipc_lock", return_value=False),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.buffer = torch.empty(64, dtype=torch.uint8)

    def test_refusal_logs_the_remedy_once_per_state(self):
        with self.assertLogs(level="WARNING") as first:
            common._mlock_host_buffer(self.buffer)
        self.assertIn("limits.d", "\n".join(first.output))
        self.assertIn("errno 12", "\n".join(first.output))

        with self.assertLogs(level="WARNING") as second:
            common._mlock_host_buffer(self.buffer)
        text = "\n".join(second.output)
        self.assertIn("first mlock warning", text)
        self.assertNotIn("limits.d", text, "the boot log must not repeat the fix")

    def test_an_accepted_lock_logs_no_warning(self):
        # Control against a test that would pass on any log line: with mlock
        # succeeding there is nothing to report at all.
        with patch.object(common, "_libc", return_value=_FakeLibc(0)):
            with self.assertNoLogs(level="WARNING"):
                common._mlock_host_buffer(self.buffer)


if __name__ == "__main__":
    unittest.main()
