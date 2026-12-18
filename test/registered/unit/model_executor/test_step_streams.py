"""The step's whole-width streams: priced from geometry, censused by bytes, asserted at boot.

Every check carries a must-fail control, because a census that can only find what it is told
measures nothing: the block that must NOT be filed is as informative as the one that must be.
"""

import ast
import os
import unittest
from unittest.mock import patch

import torch

from sglang.srt.model_executor import step_streams

WIDTH = 32768
MODULE = os.path.abspath(step_streams.__file__)
SRT = os.path.dirname(os.path.dirname(MODULE))
HAS_CUDA = torch.cuda.is_available()


def _cuda(shape):
    return torch.zeros(shape, dtype=torch.bfloat16, device="cuda")


class StepStreamsTest(unittest.TestCase):
    def setUp(self):
        step_streams.reset_step_streams()
        self.addCleanup(step_streams.reset_step_streams)
        patcher = patch.object(step_streams, "step_rows", return_value=WIDTH)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_declared_bytes_are_priced_at_the_forward_width(self):
        step_streams.declare_step_stream_bytes("aux_hidden_pack", 20480)
        terms = step_streams.step_stream_terms()
        self.assertEqual(terms, (("aux_hidden_pack", 20480 * WIDTH),))
        self.assertEqual(step_streams.step_stream_peak_bytes(), 20480 * WIDTH)

    def test_a_stream_that_costs_nothing_is_refused(self):
        with self.assertRaises(ValueError):
            step_streams.declare_step_stream_bytes("free_lunch", 0)

    def test_the_total_is_the_list_summed_and_nothing_else(self):
        step_streams.declare_step_stream_bytes("a", 1024)
        step_streams.declare_step_stream_bytes("b", 4096)
        self.assertEqual(
            step_streams.step_stream_peak_bytes(),
            sum(v for _, v in step_streams.step_stream_terms()),
        )
        self.assertEqual(step_streams.step_stream_peak_bytes(), (1024 + 4096) * WIDTH)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_held_cost_is_read_while_the_tensor_is_alive(self):
        stream = _cuda((4096, 512))
        step_streams.declare_step_streams(stream)
        self.assertEqual(
            step_streams.step_stream_terms()[0][1], 512 * 2 * WIDTH
        )
        del stream
        # The promise a budget is made from cannot be decided by the collector's timing.
        self.assertEqual(step_streams.step_stream_peak_bytes(), 512 * 2 * WIDTH)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_a_view_into_a_wider_buffer_priced_itself_nothing(self):
        wide = _cuda((8192, 512))
        step_streams.declare_step_streams(wide[:2])
        self.assertEqual(step_streams.step_stream_terms(), ())
        self.assertEqual(step_streams.step_stream_peak_bytes(), 0)
        del wide

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_a_new_step_replaces_the_last_step_streams(self):
        first, second = _cuda((4096, 512)), _cuda((2048, 128))
        step_streams.declare_step_streams(first)
        step_streams.declare_step_streams(second)
        terms = step_streams.step_stream_terms()
        self.assertEqual(len(terms), 1)
        self.assertIn("2048x128", terms[0][0])
        self.assertEqual(terms[0][1], 128 * 2 * WIDTH)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_census_files_a_block_wider_than_inner_and_names_its_holder(self):
        class Holder:
            pass

        holder = Holder()
        holder.wide_table = _cuda((8192, 256))
        groups, holders, _ = step_streams.census_over_inner(1024, None)
        key = ((8192, 256), "torch.bfloat16", "own")
        self.assertIn(key, groups)
        self.assertTrue(any("wide_table" in label for label in holders[key]))
        del holder

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_a_block_at_inner_rows_is_not_a_wide_block(self):
        holder = type("Holder", (), {})()
        holder.at_inner = _cuda((1024, 256))
        groups, _, _ = step_streams.census_over_inner(1024, None)
        self.assertNotIn(((1024, 256), "torch.bfloat16", "own"), groups)
        del holder

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_byte_verdict_is_made_only_against_a_promise(self):
        holder = type("Holder", (), {})()
        holder.big = _cuda((8192, 256))
        nbytes = holder.big.untyped_storage().nbytes()
        key = ((8192, 256), "torch.bfloat16", "own")
        self.assertEqual(step_streams.census_over_inner(1024, None)[2], {})
        _, _, bigs = step_streams.census_over_inner(1024, nbytes - 1)
        self.assertIn(key, bigs)
        _, _, fits = step_streams.census_over_inner(1024, nbytes + 1)
        self.assertNotIn(key, fits)
        del holder

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_a_band_of_a_declared_stream_is_shared_not_a_fresh_allocation(self):
        stream = _cuda((8192, 512))
        band = stream[1024:4096]
        step_streams.declare_step_streams(stream)
        groups, _, bigs = step_streams.census_over_inner(1024, 1, cover=(stream,))
        kinds = {key[2] for key in groups if key[0] == band.shape}
        self.assertEqual(kinds, {"shared"})
        self.assertNotIn((tuple(band.shape), "torch.bfloat16", "own"), bigs)
        del band, stream

    def test_a_site_reports_the_first_time_and_when_it_widens(self):
        with self.assertLogs(level="INFO") as seen:
            step_streams.report_site_width("handoff", WIDTH)
            step_streams.report_site_width("handoff", WIDTH // 2)
            step_streams.report_site_width("handoff", 4 * WIDTH)
        self.assertEqual(len(seen.output), 2)
        self.assertIn("-> tiled", seen.output[0])
        self.assertIn("WIDER THAN ONE FORWARD", seen.output[1])
        self.assertIn(f"rows={4 * WIDTH}", seen.output[1])

    def test_a_site_that_stays_at_the_width_says_it_is_tiled(self):
        with self.assertLogs(level="INFO") as seen:
            step_streams.report_site_width("handoff", WIDTH)
        self.assertIn("-> tiled", seen.output[0])

    @unittest.skipUnless(HAS_CUDA, "the census reads the capture flag")
    def test_the_census_scans_the_whole_step_not_a_band_or_a_warmup(self):
        with patch.object(step_streams, "published_step_rows", return_value=WIDTH):
            warmup = step_streams.census_full_width_step(1024, WIDTH // 4, "attn")
            self.assertFalse(warmup, "a narrow warmup step is not the whole step")
            step_streams.census_arm(WIDTH)
            with self.assertLogs(level="INFO") as seen:
                banded = step_streams.census_full_width_step(1024, WIDTH // 32, "attn")
            self.assertTrue(banded, "a banded layer of an armed step never scanned")
            again = step_streams.census_full_width_step(1024, WIDTH, "attn")
        self.assertFalse(again)
        self.assertIn("census at a whole-width forward", seen.output[0])
        self.assertIn(f"armed={WIDTH}", seen.output[0])

    def test_every_whole_width_linear_attn_stream_is_priced(self):
        # Must-fail control: a kernel that stops declaring its scratch drops the term, and this
        # name lookup is the thing that says so.
        files = (
            "layers/attention/linear/gdn_backend.py",
            "layers/radix_linear_attention.py",
        )
        source = {}
        for name in files:
            with open(os.path.join(SRT, name)) as handle:
                source[name] = handle.read()
        for name in ("linear_attn_proj", "linear_attn_out"):
            priced = [path for path, text in source.items() if f'"{name}"' in text]
            self.assertTrue(priced, f"nothing prices the {name} stream")
        for path, text in source.items():
            tree = ast.parse(text, path)
            called = {
                node.func.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id.startswith("declare_step_stream")
            }
            bound = set()
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or node.module != (
                    "sglang.srt.model_executor.step_streams"
                ):
                    continue
                bound |= {alias.asname or alias.name for alias in node.names}
            self.assertEqual(
                set(),
                called - bound,
                f"{path} declares a step stream through a symbol it never imports",
            )

    def test_the_boot_raises_when_a_step_promises_more_than_the_room(self):
        step_streams.declare_step_stream_bytes("aux_hidden_pack", 20480)
        peak = step_streams.step_stream_peak_bytes()
        with self.assertRaises(ValueError):
            step_streams.audit_boot(peak - 1, 0)
        step_streams.audit_boot(peak, 0)

    def test_the_rows_come_from_the_forwards_own_leaf(self):
        tree = ast.parse(open(MODULE).read(), MODULE)
        home = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "step_rows"
        )
        called = {
            node.func.id
            for node in ast.walk(home)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("get_forward_token_width", called)
        self.assertNotIn("max", called)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_the_aux_packer_declares_what_its_pack_costs_per_row(self):
        from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker

        packer = AuxHiddenStatePacker(4)
        packer.append(_cuda((512, 2560)))
        terms = dict(step_streams.step_stream_terms())
        self.assertEqual(terms["aux_hidden_pack"], 4 * 2560 * 2 * WIDTH)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_one_capture_priced_itself_a_quarter(self):
        from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker

        packer = AuxHiddenStatePacker(1)
        packer.append(_cuda((512, 2560)))
        terms = dict(step_streams.step_stream_terms())
        self.assertEqual(terms["aux_hidden_pack"], 2560 * 2 * WIDTH)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_the_list_form_pays_for_the_captures_and_for_the_cat(self):
        from sglang.srt.layers.aux_hidden_states import (
            AuxHiddenStateList,
            pack_aux_hidden_states,
        )

        captures = AuxHiddenStateList()
        captures.capture(_cuda((512, 2560)))
        captures.capture(_cuda((512, 2560)))
        packed = pack_aux_hidden_states(captures)
        terms = dict(step_streams.step_stream_terms())
        self.assertEqual(terms["aux_hidden_captured"], 2 * 2560 * 2 * WIDTH)
        self.assertEqual(terms["aux_hidden_cat"], 2 * 2560 * 2 * WIDTH)
        self.assertEqual(tuple(packed.shape), (512, 2 * 2560))

    def test_the_scheduler_audit_guard_is_a_one_shot_on_a_method_that_exists(self):
        from sglang.srt.managers.scheduler import Scheduler

        self.assertTrue(callable(Scheduler._audit_step_streams))
        self.assertFalse(Scheduler._step_stream_audited)
        from sglang.srt.managers import scheduler as scheduler_module

        tree = ast.parse(open(os.path.abspath(scheduler_module.__file__)).read())
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "Scheduler"
        )
        run_batch = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "run_batch"
        )
        names = [
            node.attr
            for node in ast.walk(run_batch)
            if isinstance(node, ast.Attribute)
        ]
        self.assertIn("_step_stream_audited", names)
        self.assertEqual(names.count("_step_stream_audited"), 2)
        called = {
            node.func.attr
            for node in ast.walk(run_batch)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertIn("_audit_step_streams", called)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_a_capture_list_names_itself_instead_of_reporting_unheld(self):
        from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList

        captures = AuxHiddenStateList()
        captures.capture(_cuda((2048, 2560)))
        self.assertIn(
            "AuxHiddenStateList[]", step_streams._block_holders(captures[0], [])
        )
        del captures

    def test_the_audit_waits_for_a_forward_that_promised_a_stream(self):
        for _ in range(15):
            self.assertFalse(step_streams.audit_after_forward(1 << 30, 1024))
        with self.assertLogs(level="INFO") as seen:
            self.assertTrue(step_streams.audit_after_forward(1 << 30, 1024))
        self.assertIn("no forward promised", seen.output[0])
        self.assertTrue(step_streams.audit_after_forward(1, 1024))

    def test_a_promised_step_over_the_room_raises_once(self):
        step_streams.declare_step_stream_bytes("aux_hidden_pack", 20480)
        step_streams.report_site_width("aux_hidden_pack", WIDTH)
        peak = step_streams.step_stream_peak_bytes()
        with self.assertRaises(ValueError):
            step_streams.audit_after_forward(peak - 1, 0)
        # Already audited: a later step cannot re-open the verdict the boot was made with.
        step_streams.audit_after_forward(peak - 1, 0)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_a_packed_table_is_measured_on_its_token_axis(self):
        packed = type("Holder", (), {})()
        packed.wide = _cuda((1, 8192, 256))
        packed.narrow = _cuda((1, 512, 256))
        groups, _, _ = step_streams.census_over_inner(1024, None)
        self.assertIn(((1, 8192, 256), "torch.bfloat16", "own"), groups)
        self.assertNotIn(((1, 512, 256), "torch.bfloat16", "own"), groups)
        del packed

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_a_pool_object_is_covered_not_accused(self):
        class Pool:
            def __init__(self):
                self.kv_buffer = [_cuda((16384, 2560))]

        pool = Pool()
        own = type("Holder", (), {})()
        own.leaked = _cuda((16384, 2560))
        big_key = ((16384, 2560), "torch.bfloat16", "own")
        _, _, bigs = step_streams.census_over_inner(1024, 1 << 20, cover=(pool,))
        self.assertEqual(bigs.get(big_key, 0), 1)
        band = pool.kv_buffer[0][1024:3072]
        groups, _, _ = step_streams.census_over_inner(1024, 1 << 20, cover=(pool,))
        self.assertIn(((2048, 2560), "torch.bfloat16", "shared"), groups)
        _, _, both = step_streams.census_over_inner(1024, 1 << 20, cover=(pool, own))
        self.assertNotIn(big_key, both)
        del band, pool, own

    def test_a_value_is_opened_only_as_deep_as_a_pool(self):
        class Pool:
            def __init__(self, buffers):
                self.kv_buffer = buffers

        leaf = torch.zeros((4, 8), dtype=torch.bfloat16)
        self.assertEqual(step_streams.stream_tensors(Pool([leaf])), [leaf])
        too_deep = Pool([Pool([Pool([Pool([leaf])])])])
        self.assertEqual(step_streams.stream_tensors(too_deep), [])
        self.assertEqual(step_streams.stream_tensors(None), [])

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_the_report_ranks_wide_blocks_by_bytes_not_by_rows(self):
        holder = type("Holder", (), {})()
        holder.wide_few = _cuda((4096, 8192))
        holder.more_rows = _cuda((16384, 8))
        lines = step_streams.report(1024, None)
        big = next(i for i, line in enumerate(lines) if "4096x8192" in line)
        small = next(i for i, line in enumerate(lines) if "16384x8 " in line)
        self.assertLess(big, small)
        self.assertIn("0.06 GiB", lines[big])
        del holder

    def test_a_byte_cap_is_a_term_at_any_forward_width(self):
        step_streams.declare_step_stream_cap("qsa_prefill_logits", 128 << 20)
        self.assertEqual(
            step_streams.step_stream_terms(), (("qsa_prefill_logits", 128 << 20),)
        )
        self.assertEqual(step_streams.step_stream_peak_bytes(), 128 << 20)

    def test_a_cap_declared_by_every_layer_stays_one_term(self):
        for _ in range(49):
            step_streams.declare_step_stream_cap("qsa_prefill_logits", 128 << 20)
        self.assertEqual(len(step_streams.step_stream_terms()), 1)

    def test_a_cap_of_nothing_is_refused(self):
        with self.assertRaises(ValueError):
            step_streams.declare_step_stream_cap("free_lunch", 0)

    def test_the_qsa_term_quotes_the_budget_it_enforces(self):
        import importlib.util

        source = open(
            importlib.util.find_spec(
                "sglang.srt.layers.attention.qsa.qsa_indexer"
            ).origin
        ).read()
        self.assertEqual(source.count("1024 * 1024"), 1)
        self.assertIn(
            'declare_step_stream_cap("qsa_prefill_logits", '
            "_QSA_PREFILL_LOGITS_BUDGET_BYTES)",
            source,
        )

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_an_fp32_block_is_censused_like_any_other(self):
        holder = type("Holder", (), {})()
        holder.logits = torch.zeros((4096, 4096), dtype=torch.float32, device="cuda")
        groups, _, _ = step_streams.census_over_inner(1024, None)
        self.assertIn(((4096, 4096), "torch.float32", "own"), groups)
        del holder

    def test_a_class_member_is_not_a_stream(self):
        # What a real pool's members look like: an nn.Module carries buffers, ints, devices and
        # classes beside them, and a class answers to a tensor's attribute names as a *method*.
        class Pool:
            def __init__(self):
                self.tensor_type = torch.Tensor
                self.size = 16
                self.device = "cuda"

        self.assertEqual(step_streams.stream_tensors(Pool()), [])
        self.assertEqual(step_streams.census_over_inner(1024, 1 << 20, cover=(Pool(),))[0], {})

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_a_module_is_opened_through_its_buffers(self):
        class Pool(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("kv", _cuda((2048, 256)))
                self.size = 2048

        pool = Pool()
        self.assertEqual(step_streams.stream_tensors(pool), [pool.kv])
        _, _, bigs = step_streams.census_over_inner(1024, 1 << 20, cover=(pool,))
        self.assertNotIn(((2048, 256), "torch.bfloat16", "own"), bigs)
        del pool

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_a_real_kv_pool_is_openable_as_cover(self):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        pool = MHATokenToKVPool(
            size=64,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=8,
            layer_num=2,
            start_layer=0,
            end_layer=2,
            device="cuda",
            enable_memory_saver=False,
        )
        found = step_streams.stream_tensors(pool)
        self.assertTrue(found)
        groups, _, bigs = step_streams.census_over_inner(2, 1 << 20, cover=(pool,))
        covered = {tuple(t.shape) for t in found}
        self.assertFalse(covered & {key[0] for key in groups if key[2] == "own"})
        self.assertFalse(covered & {key[0] for key in bigs})
        del pool

    def test_the_audit_waits_for_a_site_to_report_the_rows_it_carried(self):
        # A constructor-only promise is not the step's promise: the streams a forward declares
        # for itself have to be in the list before the verdict is made.
        step_streams.declare_step_stream_cap("qsa_prefill_logits", 128 << 20)
        self.assertFalse(step_streams.audit_after_forward(1 << 33, 1024))
        step_streams.report_site_width("mtp_draft_extend_hidden", 64)
        with self.assertLogs(level="INFO") as seen:
            self.assertTrue(step_streams.audit_after_forward(1 << 33, 1024))
        self.assertIn("declared=", "\n".join(seen.output))

    def test_a_dead_proxy_is_not_read_as_a_stream(self):
        import weakref

        block = torch.zeros((WIDTH, 8))
        holder = [weakref.proxy(block)]
        del block
        with self.assertRaises(ReferenceError):
            isinstance(holder[0], torch.Tensor)
        self.assertEqual(step_streams.stream_tensors(holder), [])

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_the_census_still_counts_blocks_past_a_dead_proxy(self):
        import weakref

        gone = torch.zeros((WIDTH, 8), device="cuda")
        holder = [weakref.proxy(gone)]
        del gone
        live = _cuda((WIDTH, 8))
        groups, _, _ = step_streams.census_over_inner(0, None)
        self.assertIn(((WIDTH, 8), "torch.bfloat16", "own"), groups)
        del live, holder

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_a_traced_stand_in_names_no_device_bytes(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        live = _cuda((WIDTH, 8))
        with FakeTensorMode():
            traced = torch.zeros((WIDTH, 16), device="cuda")
        with self.assertLogs(level="INFO") as seen:
            step_streams.audit_boot(1 << 33, 1024)
        text = "\n".join(seen.output)
        self.assertIn("32768x8", text)
        self.assertNotIn("32768x16", text)
        self.assertIn("FakeTensor", text)
        self.assertEqual(step_streams._STAND_INS.get("FakeTensor"), 1)
        del live, traced

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
    def test_a_stand_in_that_refuses_its_address_is_named_not_swallowed(self):
        class NoAddress(torch.Tensor):
            def data_ptr(self, *args, **kwargs):
                raise RuntimeError("Cannot access data pointer of Tensor")

        refusing = _cuda((WIDTH, 8)).as_subclass(NoAddress)
        with self.assertLogs(level="INFO") as seen:
            step_streams.audit_boot(1 << 33, 1024)
        self.assertIn("NoAddress", "\n".join(seen.output))
        self.assertEqual(step_streams._STAND_INS.get("NoAddress"), 1)
        del refusing

    def test_a_family_priced_by_the_logits_entrance_declares_nothing_itself(self):
        from sglang.srt.layers.attention.mqa_logits_utils import mqa_logits_should_chunk

        need, budget = mqa_logits_should_chunk(
            num_rows=65536, num_cols=128, get_budget_bytes=lambda: 1 << 20, rocm=False
        )
        self.assertTrue(need)
        self.assertEqual(budget, 1 << 20)
        self.assertIn(("mqa_logits", 1 << 20), step_streams.step_stream_terms())

    def test_a_narrower_cap_does_not_lower_the_promise(self):
        step_streams.declare_step_stream_cap("mqa_logits", 4 << 20)
        step_streams.declare_step_stream_cap("mqa_logits", 1 << 20)
        self.assertIn(("mqa_logits", 4 << 20), step_streams.step_stream_terms())
        self.assertEqual(step_streams.step_stream_peak_bytes(), 4 << 20)

    def test_a_zero_budget_promises_nothing_because_a_chunk_is_one_row(self):
        from sglang.srt.layers.attention.mqa_logits_utils import (
            mqa_logits_rows_per_chunk,
            mqa_logits_should_chunk,
        )

        mqa_logits_should_chunk(
            num_rows=65536, num_cols=128, get_budget_bytes=lambda: 0, rocm=False
        )
        self.assertEqual(step_streams.step_stream_terms(), ())
        self.assertEqual(
            mqa_logits_rows_per_chunk(num_rows=8, row_bytes=4096, budget_bytes=0), 1
        )


    def test_the_fused_decode_tuple_and_the_split_tensor_price_the_same_row(self):
        # Must-fail control: pricing only the first tuple half, or reading .shape off the
        # fused arm's tuple, is what broke plain decode; the unequal controls say both halves count.
        from sglang.srt.layers.radix_linear_attention import _projected_row_bytes

        qkvz = torch.zeros(8, 64, dtype=torch.bfloat16)
        ba = torch.zeros(8, 16, dtype=torch.bfloat16)
        joined = torch.zeros(8, 80, dtype=torch.bfloat16)
        self.assertEqual(_projected_row_bytes(joined), 80 * 2)
        self.assertEqual(_projected_row_bytes((qkvz, ba)), 80 * 2)
        self.assertNotEqual(_projected_row_bytes((qkvz,)), 80 * 2)
        self.assertEqual(_projected_row_bytes(torch.zeros(0, 80, dtype=torch.bfloat16)), 0)


if __name__ == "__main__":
    unittest.main()
