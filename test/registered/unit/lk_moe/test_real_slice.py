"""A real slice loaded on top of a dummy model either lands or says so.

Three things have to be true for "--load-format dummy plus one real layer" to be
worth using instead of a fully dummy run, and each gets its own arm here:

  * what is asked for is what is read. The config accepts paths and CHECKPOINT LAYER
    NUMBERS, and refuses a count or a range -- a typo in which layer is real would
    otherwise change the experiment while the launch looked normal. The control is a
    layer that was not asked for: if it survived the filter, the filter is decoration.
  * the layer number moves with the layer. A checkpoint's layer 31 becoming this
    model's layer 0 is the whole trick, so remapping is where a slice silently
    becomes a different model.
  * every tensor the slice carried has to arrive. sglang's model ``load_weights``
    skips a name it cannot resolve and counts it as loaded, so the check that closes
    this loop is the difference between a real test and a launch that reports random
    bytes as if they were Kimi's weights. The control feeds the same tensors but
    drops one, and the run must refuse.
  * and arriving means arriving DENSE. The K3 checkpoint this is built for stores
    experts as paired-4:8 sparse pairs, so the unpack is part of the slice stream;
    the control reads the same shard under a config that does not declare the format
    and must be refused by name -- sparse bytes decoded as dense look like weights.

    python3 -m pytest test/registered/unit/lk_moe/test_real_slice.py -v
"""

import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from sglang.srt.model_loader.real_slice import (
    _fingerprint,
    check_slice_coverage,
    fit_expert_axis,
    parse_slice_config,
    record_load_calls,
    record_stream,
    remap_layer,
    slice_stream,
    slice_tensors,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

E, L = 2, 4          # experts in the slice, and the checkpoint layer it comes from
DESCRIPTION = {"layout": "pair-bitmask", "version": 1}


class _Cfg:
    """The two attributes of a model config this path reads: the checkpoint's
    quantisation description, and the expert count the model was built with."""

    def __init__(self, description, num_experts=0):
        self.hf_quant_config = {} if description is None else {"paired48_sparse":
                                                               description}
        self.hf_config = SimpleNamespace(num_experts=num_experts)


def _save(directory: Path) -> Path:
    """A checkpoint holding one layer's worth of names, plus the layer-free ones."""
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(71)
    tensors = {
        "model.embed_tokens.weight": torch.randn(8, 16, generator=g),
        "lm_head.weight": torch.randn(8, 16, generator=g),
        f"model.layers.{L}.self_attn.q_proj.weight": torch.randn(16, 16, generator=g),
        f"model.layers.{L}.input_layernorm.weight": torch.randn(16, generator=g),
        # The router, carrying MORE experts than a shrunken config names -- which is
        # what a real checkpoint does: it does not know the config was cut down.
        f"model.layers.{L}.block_sparse_moe.gate.weight": torch.randn(
            E + 4, 16, generator=g),
        f"model.layers.{L}.block_sparse_moe.gate.e_score_correction_bias": (
            torch.randn(E + 4, generator=g)),
    }
    for e in range(E):
        for which in ("w1", "w2"):
            # 1..255, not 0..255: "did every byte land" is what this proves, and a
            # legal zero byte would make that ambiguous.
            tensors[f"model.layers.{L}.block_sparse_moe.experts.{e}.{which}.weight_"
                    f"packed"] = torch.randint(
                        1, 256, (4, 8), dtype=torch.uint8, generator=g)
    # The layer nobody asked for, and an expert outside a truncated config.
    tensors[f"model.layers.{L + 7}.self_attn.q_proj.weight"] = torch.randn(
        16, 16, generator=g)
    tensors[f"model.layers.{L}.block_sparse_moe.experts.{E + 3}.w1.weight_"
            f"packed"] = torch.randint(1, 256, (4, 8), dtype=torch.uint8, generator=g)
    path = directory / "slice.safetensors"
    save_file(tensors, str(path))
    return path


_EXPERT_NAME = re.compile(r"experts\.(\d+)\.w([123])\.(.+)$")


def _default_weight_loader(param, loaded_weight):
    """The real one, with no reshape to hide a size that does not fit: this is where
    a tensor aimed at the wrong parameter becomes the assertion the launch died on."""
    from sglang.srt.model_loader.weight_utils import default_weight_loader

    default_weight_loader(param, loaded_weight)


class _StubModel(torch.nn.Module):
    """Parameter names as a K3 MoE layer owns them, with loaders that do what the
    real ones do -- including the expert signature, which carries expert and shard
    ids, and the way a truncated config makes out-of-range experts unmatchable:
    sglang builds the expert mapping over num_experts only."""

    def __init__(self, layer=0, num_experts=E, expert_shape=(4, 8)):
        super().__init__()
        self.num_experts = num_experts
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Module()
        self.model.embed_tokens.weight = torch.nn.Parameter(torch.zeros(8, 16))
        self.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
        self.lm_head = torch.nn.Module()
        self.lm_head.weight = torch.nn.Parameter(torch.zeros(8, 16))
        attn = torch.nn.Module()
        attn.q_proj = torch.nn.Module()
        attn.q_proj.weight = torch.nn.Parameter(torch.zeros(16, 16))
        norm = torch.nn.Module()
        norm.weight = torch.nn.Parameter(torch.zeros(16))
        experts = torch.nn.Module()
        experts.w13_weight_packed = torch.nn.Parameter(
            torch.zeros(num_experts, *expert_shape), requires_grad=False)
        experts.w2_weight_packed = torch.nn.Parameter(
            torch.zeros(num_experts, *expert_shape), requires_grad=False)
        block = torch.nn.Module()
        block.experts = experts
        # The router: one row per expert, loaded by the plain loader, so an oversized
        # tensor aimed at it fails exactly the way the launch failed.
        gate = torch.nn.Module()
        gate.weight = torch.nn.Parameter(torch.zeros(num_experts, 16))
        gate.e_score_correction_bias = torch.nn.Parameter(torch.zeros(num_experts))
        block.gate = gate
        self.model.layers[layer].self_attn = attn
        self.model.layers[layer].input_layernorm = norm
        self.model.layers[layer].block_sparse_moe = block
        experts.w13_weight_packed.weight_loader = self._expert
        experts.w2_weight_packed.weight_loader = self._expert

    def _expert(self, param, loaded, weight_name, expert_id=None, shard_id=None,
                **kwargs):
        param.data[expert_id].reshape(loaded.shape).copy_(loaded)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        for name, tensor in weights:
            expert = _EXPERT_NAME.search(name)
            if expert is not None:
                index, which, suffix = (int(expert.group(1)), "w" + expert.group(2),
                                        expert.group(3))
                if index >= self.num_experts:
                    continue          # as make_expert_params_mapping would
                # The real mapping is built from the parameters that EXIST, so a name
                # the experts module does not own (weight_sparse_packed, say) has
                # nowhere to go and is skipped -- counted as loaded, as sglang does.
                tail = "w13_" if which in ("w1", "w3") else "w2_"
                pname = f"{name[:expert.start()]}experts.{tail}{suffix}"
                if pname not in params:
                    continue
                getattr(params[pname], "weight_loader", self._expert)(
                    params[pname], tensor, name, expert_id=index, shard_id=which)
                continue
            if name not in params:
                continue              # sglang counts this as loaded anyway
            param = params[name]
            # Exactly how sglang's own models do it: the attribute if there is one,
            # default_weight_loader (two arguments) if there is not.
            getattr(param, "weight_loader", _default_weight_loader)(param, tensor)
        return set(params)


class TestParseSliceConfig(CustomTestCase):
    def test_what_is_not_asked_for_is_refused(self):
        self.assertIsNone(parse_slice_config(None, "dummy"))
        for bad in ({"other_key": {}},
                    {"real_slice": {"paths": ["x.safetensors"]}},
                    {"real_slice": {"layers": [1]}},
                    {"real_slice": {"paths": ["x.safetensors"], "layers": []}},
                    {"real_slice": {"paths": ["x.safetensors"], "layers": [0, "3"]}},
                    {"real_slice": {"paths": ["x.safetensors"], "layers": 1}},
                    {"real_slice": {"paths": ["/nope/not/here"], "layers": [1]}},
                    {"real_slice": {"paths": ["x.bin"], "layers": [1]}},
                    {"real_slice": [1, 2]},
                    {"real_slice": {"paths": ["x"], "layers": [1], "count": 1}}):
            with self.assertRaises(ValueError, msg=f"accepted {bad}"):
                parse_slice_config(bad, "dummy")

    def test_a_directory_becomes_its_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _save(Path(tmp))
            files, layers = parse_slice_config(
                {"real_slice": {"paths": [tmp], "layers": [L]}}, "dummy")
            self.assertEqual(files, [path])
            self.assertEqual(layers, [L])


class TestLayerFilter(CustomTestCase):
    def test_only_the_asked_layer_survives_and_it_moves(self):
        self.assertEqual(remap_layer("model.layers.31.mlp.gate.weight", [31]),
                         "model.layers.0.mlp.gate.weight")
        self.assertIsNone(remap_layer("model.layers.32.mlp.gate.weight", [31]),
                          "a layer nobody asked for survived the filter")
        self.assertEqual(remap_layer("model.layers.3.a.weight", [8, 3]),
                         "model.layers.1.a.weight")
        self.assertEqual(remap_layer("lm_head.weight", [31]), "lm_head.weight")
        self.assertEqual(remap_layer("model.embed_tokens.weight", [31]),
                         "model.embed_tokens.weight")

    def test_the_slice_yields_the_renamed_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _save(Path(tmp))
            weights, keys = slice_tensors([path], [L])
            got = {name: tensor for name, tensor in weights}
            self.assertIn("model.layers.0.block_sparse_moe.experts.0.w1."
                          "weight_packed", got)
            self.assertIn("lm_head.weight", got)
            self.assertIn("model.embed_tokens.weight", got)
            self.assertIn("model.layers.0.self_attn.q_proj.weight", got)
            self.assertFalse(any(f"layers.{L + 7}." in name for name in got),
                             "another layer's tensor came through")
            self.assertFalse(any(f"layers.{L}." in name for name in got),
                             "the asked-for layer kept its checkpoint number")
            self.assertEqual(len(keys), len(got))


class TestCoverage(CustomTestCase):
    def _load(self, tmp, drop=None, num_experts=E, check=None, model=None):
        """``num_experts`` is what the model was built with, which is also what the
        slice's router gets cut to; ``check`` is what the coverage check is told, and
        defaults to the same number. Kept apart because one test needs to disagree."""
        path = _save(Path(tmp))
        weights, keys = slice_stream([path], [L], _Cfg(None, num_experts))
        if model is None:
            model = _StubModel(num_experts=num_experts)
        seen, restore = record_load_calls(model)
        try:
            model.load_weights(
                (w for w in weights if drop is None or drop not in w[0]))
        finally:
            restore()
        check_slice_coverage(keys, seen, num_experts if check is None else check)
        return model, seen

    def test_every_tensor_lands(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, seen = self._load(tmp)
            for name, param in model.named_parameters():
                self.assertEqual(int((param != 0).flatten(1).all(dim=1).sum())
                                 if param.dim() == 3 else int((param != 0).all()),
                                 param.shape[0] if param.dim() == 3 else 1,
                                 f"{name} did not take the slice's bytes")
            self.assertEqual(len(seen), 6 + 2 * E,
                             "the recorder missed a load path, or counted the "
                             "out-of-range expert it should never have seen")

    def test_a_tensor_that_lands_nowhere_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(
                ValueError, "matched no parameter"):
            self._load(tmp, drop="input_layernorm")

    def test_truncating_experts_is_not_an_error(self):
        """A shrunken config owns fewer experts than the slice carries. Expert ids
        past that are the only tensors allowed to go unmatched -- and the exemption
        is per name, not a mode: a tensor lost for any other reason still has to
        refuse while it is in play, and so does the same tensor once the config
        claims enough experts to have needed it."""
        with tempfile.TemporaryDirectory() as tmp:
            self._load(tmp)                      # expert E+3 has nowhere to go
            with self.assertRaisesRegex(ValueError, "matched no parameter"):
                self._load(tmp, check=E + 4)     # same tensors, wider config
            with self.assertRaisesRegex(ValueError, "matched no parameter"):
                self._load(tmp, drop="input_layernorm")


class TestSliceOfASparseCheckpoint(CustomTestCase):
    """The K3 slice this exists for is paired-4:8 SPARSE on disk.

    Two names per projection (``weight_sparse_packed`` and ``weight_sparse_mask``)
    become the dense one, and the dense name is what the model owns, so the unpack has
    to be in this path too and not only in the normal loader's. What this file can
    prove is plumbing, not the bit rule -- that has its own gate in lk_moe: the dense
    tensor has to arrive at the expert slot it belongs to, and a slice that never went
    through the unpack has to be refused by name instead of being decoded as noise.
    """

    ROWS, PACKED = 4, 8      # dense is PACKED * 2 bytes: 4 of every 8 weights survive

    def _sparse(self, directory: Path) -> Path:
        from safetensors.torch import save_file

        tensors = {f"model.layers.{L}.input_layernorm.weight": torch.ones(16)}
        self.offsets = {}
        for e in range(E):
            for i, which in enumerate(("w1", "w2")):
                # A mask that keeps pairs 0 and 2 of every group -- the shape of a
                # real pruner's output, two of the four pair-bits set -- and a code
                # range that no other tensor in the slice uses, so a slot holding
                # another expert's bytes is visible without assuming the bit rule.
                offset = 1 + 32 * (2 * e + i)
                self.offsets[(e, which)] = offset
                head = f"model.layers.{L}.block_sparse_moe.experts.{e}.{which}"
                tensors[f"{head}.weight_sparse_packed"] = (
                    offset + torch.arange(self.ROWS * self.PACKED) % 4
                ).to(torch.uint8).reshape(self.ROWS, self.PACKED)
                tensors[f"{head}.weight_sparse_mask"] = torch.full(
                    (self.ROWS, self.PACKED // 4), 0b10100101, dtype=torch.uint8)
        path = directory / "sparse.safetensors"
        save_file(tensors, str(path))
        return path

    def _load(self, tmp, declared=True):
        path = self._sparse(Path(tmp))
        weights, keys = slice_stream(
            [path], [L], _Cfg(DESCRIPTION if declared else None))
        model = _StubModel(expert_shape=(self.ROWS, self.PACKED * 2))
        seen, restore = record_load_calls(model)
        try:
            model.load_weights(weights)
        finally:
            restore()
        check_slice_coverage(keys, seen, E)
        return model

    def test_a_sparse_slice_reaches_the_dense_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._load(tmp)
            params = dict(model.named_parameters())
            for e in range(E):
                for slot, which in (("w13_weight_packed", "w1"),
                                    ("w2_weight_packed", "w2")):
                    rows = params[f"model.layers.0.block_sparse_moe.experts."
                                  f"{slot}"][e]
                    got = {int(v) for v in rows.unique().tolist()} - {0}
                    lo = self.offsets[(e, which)]
                    self.assertTrue(got, f"{slot} expert {e}: kept the dummy fill")
                    self.assertTrue(got <= set(range(lo, lo + 4)),
                                    f"{slot} expert {e}: holds bytes from another "
                                    "expert's tensor")
                    self.assertEqual(int((rows != 0).sum()), self.ROWS * self.PACKED,
                                     f"{slot} expert {e}: not 4 of every 8 weights")
                    self.assertEqual(tuple(rows.shape),
                                     (self.ROWS, self.PACKED * 2),
                                     f"{slot}: the dense tensor is not twice the "
                                     f"sparse one, so 4:8 did not happen")

    def test_a_sparse_slice_without_the_unpack_is_refused(self):
        """The control: the same shard, a config that does not declare the format. The
        names it carries belong to no parameter, so this must stop rather than hand
        the experts bytes that decode as plausible noise."""
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(
                ValueError, "weight_sparse_packed"):
            self._load(tmp, declared=False)


class TestScalarTensors(CustomTestCase):
    """K3 stores every expert's weight_global_scale and input_global_scale as a 0-D
    float32, so a slice is not all matrices.

    Two things can go wrong on a scalar and neither complains on its own: viewing a
    0-D float as bytes raises, and a fingerprint that quietly produced no bytes would
    make EVERY scale look alike -- the coverage check would then pass however the
    global scales were shuffled.
    """

    def _keys(self, values):
        stream, keys = record_stream(
            iter([(name, torch.tensor(value)) for name, value in values.items()]))
        list(stream)                     # the stream is lazy: pull it
        return keys

    def test_scalars_are_fingerprinted_by_value(self):
        keys = self._keys({"a.weight_global_scale": 1.5, "b.weight_global_scale": 1.5,
                           "c.weight_global_scale": 2.5})
        self.assertEqual(keys["a.weight_global_scale"], keys["b.weight_global_scale"])
        self.assertNotEqual(
            keys["a.weight_global_scale"], keys["c.weight_global_scale"],
            "two different global scales fingerprint the same, so coverage cannot "
            "tell them apart")

    def test_a_scalar_only_slice_is_still_checked(self):
        """A slice of nothing but scalars must still refuse one that never arrived."""
        values = {f"model.layers.{L}.x.{i}.weight_global_scale": 0.5 + i
                  for i in range(4)}
        keys = self._keys(values)
        seen = [keys[name] for name in values if ".x.2." not in name]
        self.assertEqual(len(seen), 3, "the filter dropped nothing, so nothing is "
                                       "being checked")
        with self.assertRaisesRegex(ValueError, "matched no parameter"):
            check_slice_coverage(keys, seen, E)


class TestExpertAxisFitting(CustomTestCase):
    """A slice whose config names FEWER experts than the checkpoint has.

    The router is the only tensor that carries the expert count as an axis -- expert
    weights are one tensor per expert -- and it is the one thing a shrunken config does
    not resize. The first real K3 launch died there: ``Attempted to load weight
    ([896]) into parameter ([64])``, because the gate is loaded by the plain loader,
    which refuses a weight bigger than its parameter.

    Shortening the router is legitimate because the model matches expert weights BY ID,
    so the checkpoint's first N rows plus expert tensors 0..N-1 are one consistent model
    -- a model that can only route to N of the checkpoint's experts, which the loader
    says out loud. Doing the same to a tensor that is not a router would be a silent
    truncation of a real mismatch, so the control below widens something else and has to
    still raise.
    """

    def _load(self, tmp, num_experts, tensors=None):
        from safetensors.torch import save_file

        if tensors is None:
            path = _save(Path(tmp))
        else:
            path = Path(tmp) / "wide.safetensors"
            save_file(tensors, str(path))
        weights, keys = slice_stream([path], [L], _Cfg(None, num_experts))
        model = _StubModel(num_experts=num_experts)
        seen, restore = record_load_calls(model)
        try:
            model.load_weights(weights)
        finally:
            restore()
        check_slice_coverage(keys, seen, num_experts)
        return model, keys

    def test_a_wider_router_reaches_the_smaller_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = _save(Path(tmp))
            from safetensors import safe_open

            with safe_open(str(shard), framework="pt") as handle:
                gate = handle.get_tensor(
                    f"model.layers.{L}.block_sparse_moe.gate.weight")
                bias = handle.get_tensor(
                    f"model.layers.{L}.block_sparse_moe.gate."
                    f"e_score_correction_bias")
            self.assertEqual(tuple(gate.shape), (E + 4, 16))
            model, keys = self._load(tmp, E)
            params = dict(model.named_parameters())
            kept = params[f"model.layers.0.block_sparse_moe.gate.weight"]
            self.assertEqual(tuple(kept.shape), (E, 16))
            self.assertTrue(torch.equal(kept, gate[:E]),
                            "the kept rows are not the checkpoint's first E, so the "
                            "expert ids the table indexes no longer mean anything")
            kept_bias = params[
                "model.layers.0.block_sparse_moe.gate.e_score_correction_bias"]
            self.assertTrue(torch.equal(kept_bias, bias[:E]))
            # What proves the CUT landed is the equality above: a 16-byte fingerprint
            # cannot see rows removed from the END of a tensor, since the first bytes of
            # a prefix copy are unchanged. So coverage passing here says the name and
            # the leading bytes arrived; that they are the RIGHT rows is the assert
            # above, and that is also why taking fingerprints before or after this step
            # could not be told apart -- only the unpack changes names, and it is the
            # transform whose chain position actually matters.
            self.assertEqual(keys[f"model.layers.0.block_sparse_moe.gate.weight"],
                             _fingerprint(kept))

    def test_any_other_oversized_tensor_still_raises(self):
        """The control: widen a tensor that is not a router. If the fitting were done by
        shape rather than by name, this would pass and quietly drop rows of a real
        weight."""
        g = torch.Generator().manual_seed(11)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(AssertionError):
            self._load(tmp, E, tensors={
                f"model.layers.{L}.self_attn.q_proj.weight": torch.randn(
                    16 + 4, 16, generator=g),
                f"model.layers.{L}.input_layernorm.weight": torch.ones(16),
            })

    def test_a_router_shorter_than_the_config_is_not_padded(self):
        """Rows cannot be invented, so the size assertion has to survive: the honest
        answer is the failure, not a zero-filled tail of the routing table."""
        gate = fit_expert_axis(
            iter([("model.layers.0.block_sparse_moe.gate.weight",
                   torch.zeros(E, 16))]), E + 3)
        name, tensor = next(gate)
        self.assertEqual(tuple(tensor.shape), (E, 16), "rows appeared out of nothing")


if __name__ == "__main__":
    unittest.main(verbosity=3)
