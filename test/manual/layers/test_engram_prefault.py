"""The host-table pre-fault must make pages exist, and must not be silent.

Why this file exists: `engram.py` used to pre-fault a per-rank host table with
`np.frombuffer(mm, uint8)[:: PAGE] = 0`. On an idle box that costs 0.09 s/GiB and
looks free; on a host whose NUMA nodes have no free 2 MiB blocks every one of those
stores becomes a synchronous THP allocation that reclaims, fails to compact, and
falls back to a base page -- measured live at 88-2000 s/GiB, 100% system time, with
`thp_fault_alloc` ~0. A launch sat there for fifteen minutes behind one log line.
It is now one `madvise(MADV_POPULATE_WRITE)` per granule (0.11 s/GiB, unchanged
under pressure), with the old strided fill kept as the fallback.

The rules these tests hold the code to:

  1. the thing that was supposed to happen, happened -- every page resident, checked
     through the same kernel meter (`/proc/self/smaps`) the server reports;
  2. a meter that cannot fail is not a meter, so each population check has a control
     that must NOT populate, and the fallback paths are exercised by *breaking* the
     syscall, not by trusting it;
  3. a fallback may be slow, but it may not be quiet: the old-kernel path has to
     both populate and warn.

Sizes stay at a few GiB: the property is per-byte, and this must not be the reason a
test machine runs out of memory.
"""

import ctypes
import mmap

import pytest
import torch

from sglang.srt.layers import engram

GIB = 2**30
TEST_GIB = 4


def _mapping(gib: int = TEST_GIB):
    """A private anonymous mapping, huge-advised, exactly like _HostTable's."""
    nbytes = gib * GIB
    mm = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    mm.madvise(mmap.MADV_HUGEPAGE)
    return mm, torch.frombuffer(mm, dtype=torch.uint8), nbytes


def _backing(addr: int):
    """(resident GiB, huge GiB) of the VMA holding addr -- the kernel's own numbers."""
    mapped_kb, huge_kb = engram._huge_pages_backing(addr)
    return mapped_kb * 1024 / GIB, huge_kb * 1024 / GIB


def _thp_enabled_for_anon() -> bool:
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled") as f:
            return "[always]" in f.read() or "[madvise]" in f.read()
    except OSError:
        return False


def test_control_without_prefault_leaves_the_pages_absent():
    """The meter must be able to see an unfaulted table, or nothing below means anything."""
    mm, t, nbytes = _mapping()
    try:
        resident, _ = _backing(t.data_ptr())
        assert resident < nbytes * 0.01 / GIB, (
            f"a brand-new mapping already reports {resident:.2f} GiB resident: "
            "the test cannot detect population, so no PASS here would be evidence"
        )
    finally:
        mm.close()


def test_prefault_makes_every_page_resident_and_reports_time():
    mm, t, nbytes = _mapping()
    try:
        seconds = engram.prefault_host_table(mm, t.data_ptr(), nbytes, "pytest")
        resident, huge = _backing(t.data_ptr())
        assert resident >= nbytes * 0.97 / GIB, (
            f"pre-fault reported {seconds:.1f} s but only {resident:.2f}/"
            f"{nbytes / GIB:.0f} GiB is resident"
        )
        assert 0.0 < seconds < 60.0, f"{seconds:.1f} s for {nbytes / GIB:.0f} GiB"
        if _thp_enabled_for_anon():
            assert huge >= nbytes * 0.5 / GIB, (
                f"resident but on base pages ({huge:.2f} huge of {resident:.2f} GiB): "
                "this is the state that costs ~10x per lookup"
            )
    finally:
        mm.close()


class _NoPopulate:
    """A libc whose madvise refuses, like a pre-5.14 kernel."""

    def madvise(self, addr, size, advice):
        ctypes.set_errno(38)  # ENOSYS
        return -1


def _assert_fallback_populates(monkeypatch, caplog, addr_shift: int = 0):
    mm, t, nbytes = _mapping()
    try:
        if addr_shift:
            addr = t.data_ptr() + addr_shift
        else:
            monkeypatch.setattr(engram, "_libc", lambda: _NoPopulate())
            addr = t.data_ptr()
        seconds = engram.prefault_host_table(mm, addr, nbytes, "pytest-fallback")
        resident, _ = _backing(t.data_ptr())
        assert resident >= nbytes * 0.97 / GIB, (
            f"fallback path reported {seconds:.1f} s and left {resident:.2f}/"
            f"{nbytes / GIB:.0f} GiB resident -- it is a silent no-op"
        )
        assert any(r.levelno >= 30 for r in caplog.records), (
            "the fallback ran without warning: on an old kernel this is the "
            "15-minute stall again, with nothing to read"
        )
    finally:
        mm.close()


def test_missing_syscall_falls_back_populates_and_warns(monkeypatch, caplog):
    caplog.set_level(10)
    _assert_fallback_populates(monkeypatch, caplog)


def test_unaligned_address_falls_back_populates_and_warns(monkeypatch, caplog):
    caplog.set_level(10)
    _assert_fallback_populates(monkeypatch, caplog, addr_shift=mmap.PAGESIZE)


def test_granule_path_is_used_when_the_whole_range_is_refused(monkeypatch):
    """One big call failing must not mean giving up: granules have to be tried."""
    calls = []

    class _BigOnlyFails:
        def madvise(self, addr, size, advice):
            calls.append(size)
            if size > 2 * GIB:
                ctypes.set_errno(12)  # ENOMEM, the way a fragmented kernel says no
                return -1
            ctypes.set_errno(0)
            # A stub cannot fault pages the way the kernel does, so it stores over
            # the range instead: same residency effect the fault would have had,
            # which is all the assertion below needs.
            base = addr if isinstance(addr, int) else (addr.value or 0)
            ctypes.memset(ctypes.c_void_p(base), 0, size)
            return 0

    monkeypatch.setattr(engram, "_libc", lambda: _BigOnlyFails())
    mm, t, nbytes = _mapping(4)
    try:
        engram.prefault_host_table(mm, t.data_ptr(), nbytes, "pytest-granule")
        assert len(calls) >= 2, f"only {len(calls)} madvise call(s): no granule retry"
        resident, _ = _backing(t.data_ptr())
        assert resident >= nbytes * 0.97 / GIB, f"{resident:.2f} GiB resident of " \
            f"{nbytes / GIB:.0f} GiB"
    finally:
        mm.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
