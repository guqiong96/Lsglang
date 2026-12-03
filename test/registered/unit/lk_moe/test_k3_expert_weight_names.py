"""A packed expert tensor lands in the parameter that actually holds packed bytes.

The checkpoint spells a quantized expert ``...experts.<e>.w1.weight_packed``; the model
owns ``...experts.w13_weight_packed``. Between those two spellings sits
``KimiK3LinearForCausalLM.load_weights``, which rewrites ``weight_packed`` to ``weight``
for compressed-tensors MXFP4 -- whose method really does register the plain name -- and
then looks the result up in ``named_parameters()``. A name that dict does not contain is
skipped *and counted as loaded*, so under an NVFP4 MoE the wrong spelling loses every
expert weight without a word and the model decodes whatever the initialiser left behind.

One call into the real ``load_weights`` decides all four questions below. The stub owns
parameters and nothing else -- the names under test never reach attention or MLP code --
and a parameter's ``weight_loader`` is replaced by a recorder, so what the test reads is
which parameter was chosen and with which expert and shard. The controls are what make
each PASS mean something: an MXFP4-style model must still take the plain name, and a bf16
``w1.weight`` must not be talked into the packed parameter.

    python3 -m pytest test/registered/unit/lk_moe/test_k3_expert_weight_names.py -v
"""

import unittest

import torch
from sglang.srt.models.kimi_k3 import KimiK3LinearForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

E, H, I = 4, 64, 64          # experts, hidden size, intermediate size
PREFIX = "model.layers.1.block_sparse_moe"


class _Cfg:
    """Only the attributes load_weights reads for expert names. Anything more it
    reaches for shows up as an AttributeError, which is louder than a default."""

    is_moe = True
    num_experts = E
    num_hidden_layers = 2
    linear_attn_config = None
    dsa_config = None

    @staticmethod
    def is_kda_layer(layer_id):
        return False


def _stub(param_names):
    """A module tree whose leaf names are exactly the parameters a K3 MoE layer owns:
    FusedMoE sits at ``<layer>.block_sparse_moe.experts``, which is what makes the
    mapping's ``experts.w13_`` prefix a real parameter name."""
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.start_layer, model.model.end_layer = 0, _Cfg.num_hidden_layers
    model.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
    block_sparse_moe = torch.nn.Module()
    experts = torch.nn.Module()
    seen = []
    for name in param_names:
        last = name.rsplit(".", 1)[1]
        param = torch.nn.Parameter(torch.zeros(1, dtype=torch.uint8),
                                   requires_grad=False)

        def record(name=name, param=param):
            def weight_loader(_param, loaded, weight_name, expert_id=None,
                              shard_id=None, **kwargs):
                seen.append((name, weight_name, expert_id, shard_id))
            return weight_loader

        param.weight_loader = record()
        experts.register_parameter(last, param)
    block_sparse_moe.experts = experts
    setattr(model.model.layers[1], "block_sparse_moe", block_sparse_moe)
    model.config = _Cfg()
    model.post_load_weights = lambda: None
    model._check_dsa_indexer_loaded = lambda loaded: None
    return model, seen


def _load(param_names, weights):
    model, seen = _stub(param_names)
    loaded = KimiK3LinearForCausalLM.load_weights(model, iter(weights))
    return seen, loaded


class TestK3ExpertWeightNames(CustomTestCase):
    def test_packed_names_reach_the_packed_parameters(self):
        names = [f"{PREFIX}.experts.w13_weight_packed",
                 f"{PREFIX}.experts.w2_weight_packed"]
        seen, _loaded = _load(names, [
            (f"{PREFIX}.experts.0.w1.weight_packed", torch.zeros(1)),
            (f"{PREFIX}.experts.1.w2.weight_packed", torch.zeros(1)),
        ])
        self.assertEqual([(n, e, s) for n, _, e, s in seen],
                         [(names[0], 0, "w1"), (names[1], 1, "w2")],
                         "a packed expert tensor did not reach the packed parameter")

    def test_plain_model_still_takes_plain_names(self):
        """compressed-tensors MXFP4: the method registers w13_weight, and the ckpt
        still spells it packed. The rename is for this model; it must keep working."""
        names = [f"{PREFIX}.experts.w13_weight", f"{PREFIX}.experts.w2_weight"]
        seen, _ = _load(names, [
            (f"{PREFIX}.experts.2.w3.weight_packed", torch.zeros(1)),
            (f"{PREFIX}.experts.3.w2.weight_packed", torch.zeros(1)),
        ])
        self.assertEqual([(n, e, s) for n, _, e, s in seen],
                         [(names[0], 2, "w3"), (names[1], 3, "w2")])

    def test_bf16_expert_weight_is_not_a_packed_one(self):
        """Control: a plain w1.weight must not be talked into the packed parameter.
        Unquantised experts of a quantised model are absent from the model, so the
        tensor is dropped -- the point is that it is not half-decoded."""
        names = [f"{PREFIX}.experts.w13_weight_packed"]
        seen, _loaded = _load(names, [(f"{PREFIX}.experts.0.w1.weight",
                                       torch.zeros(1))])
        self.assertEqual(seen, [], "a bf16 tensor was written into a packed param")

    def test_a_name_that_matches_nothing_is_reported_as_loaded_anyway(self):
        """Why the case above needed a guard: load_weights counts a name it never
        resolved. This is the behaviour the packed fix has to stay honest against."""
        seen, loaded = _load([f"{PREFIX}.experts.w13_weight_packed"],
                             [(f"{PREFIX}.experts.0.w1.weight_packed",
                               torch.zeros(1))])
        self.assertEqual(len(seen), 1)
        self.assertIn("experts.w13_weight_packed", " ".join(loaded))


if __name__ == "__main__":
    unittest.main(verbosity=3)
