"""The slice the micro-config tool writes must be loadable as itself.

The point of renumbering layers and cutting the router inside the builder is that the
loader stays ignorant: `sglang serve --model <slice>` reads this directory the way it
reads any checkpoint. Every property below is one way that could quietly stop being
true, and each has a control on the other side -- a renaming that also moved expert
indices, or a truncation that also cut a weight whose first axis just happens to be
the same size, would keep the tool working and put a 4-layer model's numbers in
someone else's layer.
"""

import importlib.util
import unittest
from pathlib import Path

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_spec = importlib.util.spec_from_file_location(
    "make_micro_config",
    Path(__file__).resolve().parents[4] / "tools" / "make_micro_config.py",
)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

PREFIX = "language_model.model."
LAYERS = [1, 2, 3, 4]
CK_EXPERTS = 896
EXPERTS = 64


class TestRenumbering(CustomTestCase):
    def test_layer_numbers_become_model_positions(self):
        cases = {
            "language_model.model.layers.1.input_layernorm.weight":
                "language_model.model.layers.0.input_layernorm.weight",
            "language_model.model.layers.4.self_attn.q_a_proj.weight":
                "language_model.model.layers.3.self_attn.q_a_proj.weight",
            # The expert index is NOT a layer number: only the layer changes.
            "language_model.model.layers.2.block_sparse_moe.experts.17.w1."
            "weight_sparse_packed":
                "language_model.model.layers.1.block_sparse_moe.experts.17.w1."
            "weight_sparse_packed",
            # Layer-free tensors keep their names: they belong to no layer.
            "language_model.model.embed_tokens.weight":
                "language_model.model.embed_tokens.weight",
            "language_model.lm_head.weight": "language_model.lm_head.weight",
        }
        for name, want in cases.items():
            with self.subTest(name=name.split(".")[-3]):
                self.assertEqual(tool.renamed(name, LAYERS, PREFIX), want)

    def test_a_layer_that_was_not_sliced_cannot_be_renamed(self):
        """The control. Skipping the check would write layers.7.* into a directory
        whose config says 4 layers, and sglang would build 8."""
        with self.assertRaises(SystemExit):
            tool.renamed(
                f"{PREFIX}layers.7.self_attn.q_a_proj.weight", LAYERS, PREFIX
            )

    def test_select_only_ever_returns_names_it_can_rename(self):
        """select() and renamed() are the two halves of one promise; if select grows a
        rule that lets another layer through, renamed() must not be the thing that
        finds out at the end of a 20 minute download."""
        index = {
            f"{PREFIX}layers.{layer}.block_sparse_moe.experts.{expert}.w1."
            "weight_sparse_packed": f"shard-{layer}"
            for layer in (0, 1, 2, 3, 4, 5)
            for expert in range(CK_EXPERTS)
        }
        index.update({
            f"{PREFIX}embed_tokens.weight": "shard-0",
            "language_model.lm_head.weight": "shard-0",
            # The last sliced layer is the MLA one, and the one after it is not
            # sliced at all: the two assertions below are about those two names.
            f"{PREFIX}layers.4.self_attn.q_a_proj.weight": "shard-4",
            f"{PREFIX}layers.5.self_attn.q_a_proj.weight": "shard-5",
        })
        chosen = {
            tool.renamed(name, LAYERS, PREFIX)
            for name in tool.select(index, LAYERS, EXPERTS, PREFIX, with_embed=True)
        }
        self.assertTrue(chosen)
        self.assertIn(f"{PREFIX}layers.3.self_attn.q_a_proj.weight", chosen,
                      "checkpoint layer 4 becomes model layer 3, and its MLA tensors "
                      "are what makes that layer's attention class loadable")
        self.assertFalse([n for n in chosen if ".layers.5." in n or ".layers.4." in n],
                         "an unsliced layer's number survived into the slice")
        self.assertLessEqual(
            max(int(n.split(".layers.")[1].split(".")[0]) for n in chosen if ".layers." in n),
            len(LAYERS) - 1,
            "a name numbers a layer the 4-layer config never builds")


class TestWrittenNamesAgainstConfig(CustomTestCase):
    """check_written is what lets the loader be told nothing. Its two failure modes
    are the two ways a slice can look fine on disk and still be unbuildable."""

    NAMES = [
        f"{PREFIX}layers.0.self_attn.q_conv1d.weight",
        f"{PREFIX}layers.0.block_sparse_moe.gate.weight",
        f"{PREFIX}layers.1.self_attn.kv_a_proj_with_mqa.weight",
        f"{PREFIX}layers.1.block_sparse_moe.gate.weight",
    ]

    def _check(self, kda, full, names=None, num_layers=2):
        tool.check_written(names or self.NAMES, kda, full, num_layers, PREFIX)

    def test_agreeing_lists_pass(self):
        self._check(kda=[1], full=[2])

    def test_a_layer_named_as_one_kind_but_listed_as_the_other_is_refused(self):
        for kda, full in (([1, 2], []), ([], [1, 2]), ([2], [1])):
            with self.subTest(kda=kda, full=full):
                with self.assertRaises(SystemExit):
                    self._check(kda=kda, full=full)

    def test_a_name_outside_the_layer_count_is_refused(self):
        """The control on the loop above: without this the check would only ever look
        at layers it was told about, and a stray layers.9.* would go unnoticed."""
        with self.assertRaises(SystemExit):
            self._check(kda=[1], full=[2],
                        names=self.NAMES + [f"{PREFIX}layers.9.mlp.gate_up.weight"])

    def test_a_layer_written_no_attention_tensors_is_refused(self):
        with self.assertRaises(SystemExit):
            self._check(kda=[1], full=[2], names=[f"{PREFIX}layers.0.mlp.down.weight",
                                                  f"{PREFIX}layers.1.self_attn."
                                                  "kv_a_proj_with_mqa.weight"])


class TestExpertAxis(CustomTestCase):
    def _fit(self, name, tensor, experts=EXPERTS, checkpoint=CK_EXPERTS):
        return tool.fit_expert_axis(name, tensor, checkpoint, experts)

    def test_the_router_follows_num_experts(self):
        for leaf in ("weight", "e_score_correction_bias"):
            name = f"{PREFIX}layers.0.block_sparse_moe.gate.{leaf}"
            out = self._fit(name, torch.zeros(CK_EXPERTS, 128))
            self.assertEqual(tuple(out.shape), (EXPERTS, 128), leaf)

    def test_a_weight_thatmerely_has_that_many_rows_is_left_alone(self):
        """Two controls in one: an expert tensor's own first axis (which is an output
        dimension that could collide with the expert count) and a scalar global scale
        must survive untouched, or the tool would be editing weights it did not mean
        to."""
        collide = f"{PREFIX}layers.0.block_sparse_moe.experts.3.w1.weight_scale"
        self.assertEqual(
            tuple(self._fit(collide, torch.zeros(CK_EXPERTS, 4)).shape),
            (CK_EXPERTS, 4),
        )
        scalar = f"{PREFIX}layers.0.block_sparse_moe.experts.3.w1.weight_global_scale"
        self.assertEqual(tuple(self._fit(scalar, torch.tensor(2.0)).shape), ())
        unrelated = f"{PREFIX}layers.0.self_attn.q_a_proj.weight"
        self.assertEqual(
            tuple(self._fit(unrelated, torch.zeros(3072, 128)).shape), (3072, 128)
        )

    def test_nothing_is_cut_when_the_counts_already_agree(self):
        name = f"{PREFIX}layers.0.block_sparse_moe.gate.weight"
        same = torch.zeros(EXPERTS, 128)
        self.assertIs(self._fit(name, same, experts=EXPERTS, checkpoint=EXPERTS), same)


if __name__ == "__main__":
    unittest.main(verbosity=3)
