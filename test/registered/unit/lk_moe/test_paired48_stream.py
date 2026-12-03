"""Paired-4:8 sparse NVFP4 reaches the loader as one dense tensor per projection.

The bit rule that decides which 4 of 8 weights survived lives in lk_moe, and its gate
is lk_moe/tests/test_paired48_unpack.py. This file owns the plumbing around it, which
is where a mistake would be silent. Two names per projection come in, one goes out:

    X.weight_sparse_packed + X.weight_sparse_mask  ->  X.weight_packed

and the name that goes out is the one every path below already handles -- the w1/w2
shard split, TP sharding, the scale and global-scale tensors, and the numerical gates
written for dense NVFP4. Two properties make that work, and both are tested rather
than assumed:

  * the transform must not care about the ORDER the two halves arrive in. The
    multi-threaded safetensors iterator yields in completion order (weight_utils
    drives it with as_completed), so neighbours in a shard are not neighbours in the
    stream, and a projection's two tensors may even sit in different files;
  * a stream that declares the format and never delivers it must not load quietly. A
    tensor name the model does not own is skipped without a word, so experts that
    never received their weights would stay exactly as initialised.

The expected bytes come from a plain loop over 8-weight groups that transcribes the
rule, and the control is the same loop -- and the same generator, which is the part
that matters -- under the other pairing, bit i naming elements i and i+4 instead of
the adjacent pair. That control cannot be a misreading of the same data: both sides
store codes in ascending dense order, so the only thing that changes is which dense
positions the metadata names.

    python3 -m pytest test/registered/unit/lk_moe/test_paired48_stream.py -v
"""

import random
import unittest

import torch

from sglang.srt.model_loader.paired48 import (
    paired48_description,
    unpack_paired48_weights,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

DESCRIPTION = {"layout": "pair-bitmask", "version": 1}
# Which two of an 8-weight group each metadata bit names. The format uses adjacent
# pairs; the strided reading is the hypothesis the published checkpoint rejected (the
# bit rule in the metadata says otherwise, and decoding it that way kept 12.9 % of
# the source energy against 71.1 %). It appears here as a control only.
PAIRS_ADJACENT = ((0, 1), (2, 3), (4, 5), (6, 7))
PAIRS_STRIDED = ((0, 4), (1, 5), (2, 6), (3, 7))


def dense_bytes(rows, cols, seed):
    """Random E2M1 nibbles as bytes, [rows, cols // 2]: a dense nvfp4 tensor."""
    return torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8,
                         generator=torch.Generator().manual_seed(seed))


def to_nibbles(packed):
    lo, hi = packed & 0xF, packed >> 4
    return torch.stack([lo, hi], dim=2).flatten(1, 2)


def _nibble_to_elements(nib, pairs):
    """The 8 element slots of a group that one metadata nibble retains."""
    return [e for e in range(8)
            for i, pair in enumerate(pairs) if e in pair and nib >> i & 1]


def prune_in_pairs(codes, pairs=PAIRS_ADJACENT):
    """The pruner's side, written for a given placement rule: two of each group's
    four metadata bits, the elements those bits name, and the surviving codes stored
    in ascending dense order. Returns (sparse, mask, keep)."""
    rows, cols = codes.shape
    bits = torch.zeros(rows, cols // 8, 4, dtype=torch.bool)
    for r in range(rows):
        for g in range(cols // 8):
            bits[r, g, random.sample(range(4), 2)] = True
    keep = torch.zeros(rows, cols // 8, 8, dtype=torch.bool)
    for g in range(cols // 8):
        for i, pair in enumerate(pairs):
            keep[:, g, list(pair)] = bits[:, g, i].unsqueeze(1)
    nib = (bits.to(torch.uint8)
           * torch.tensor([1, 2, 4, 8], dtype=torch.uint8)).sum(dim=-1)
    stored = codes[keep.reshape(rows, cols)].reshape(rows, cols // 2)
    return ((stored[:, 0::2] | (stored[:, 1::2] << 4)).contiguous(),
            (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous(),
            keep.reshape(rows, cols))


def reference_dense(sparse, mask, rows, cols, pairs=PAIRS_ADJACENT):
    """The rule transcribed literally -- one 8-weight group at a time, no vectorised
    index arithmetic. Codes are consumed in the order they were stored, so the group
    is walked in ascending dense order."""
    codes = [[n for byte in row for n in (byte & 15, byte >> 4)]
             for row in sparse.tolist()]
    masks = mask.tolist()
    out = []
    for r in range(rows):
        nibbles = [0] * cols
        pos = 0
        for g in range(cols // 8):
            byte = masks[r][g // 2]
            nib = (byte & 15) if g % 2 == 0 else (byte >> 4)
            for e in _nibble_to_elements(nib, pairs):
                nibbles[g * 8 + e] = codes[r][pos]
                pos += 1
        out.append([nibbles[2 * b] | (nibbles[2 * b + 1] << 4)
                    for b in range(cols // 2)])
    return torch.tensor(out, dtype=torch.uint8)


class _Cfg:
    def __init__(self, quantization_config):
        self.hf_quant_config = quantization_config


class TestPaired48Stream(CustomTestCase):
    def _expert(self, rows, cols, seed, pairs=PAIRS_ADJACENT):
        """One expert's w1 as a checkpoint holds it, under a given placement rule:
        the two sparse tensors, what a reader must produce, and the source tensor the
        pruner started from."""
        random.seed(seed)
        dense = to_nibbles(dense_bytes(rows, cols, seed))
        sparse, mask, keep = prune_in_pairs(dense, pairs)
        return {
            "packed": sparse,
            "mask": mask,
            # BYTES, [rows, cols // 2]: the same footing the reader returns on.
            "dense": reference_dense(sparse, mask, rows, cols, pairs),
            "nibbles": to_nibbles(reference_dense(sparse, mask, rows, cols, pairs)),
            "pruned": torch.where(keep, dense, torch.zeros_like(dense)),
        }

    def test_two_names_become_the_dense_one(self):
        rows, cols = 4, 32
        e0 = self._expert(rows, cols, seed=71)
        e1 = self._expert(rows, cols, seed=72)
        self.assertFalse(torch.equal(e0["dense"], e1["dense"]),
                         "the two experts hold the same bytes: a mix-up would pass")
        stream = [
            ("experts.0.w1.weight_sparse_packed", e0["packed"]),
            ("experts.0.w1.weight_sparse_mask", e0["mask"]),
            ("experts.1.w1.weight_sparse_packed", e1["packed"]),
            ("experts.1.w1.weight_sparse_mask", e1["mask"]),
            ("mlp.gate.weight", torch.ones(rows, cols, dtype=torch.float32)),
        ]
        emitted = list(unpack_paired48_weights(iter(stream), DESCRIPTION))
        out = dict(emitted)
        self.assertEqual([name for name, _ in emitted],
                         ["experts.0.w1.weight_packed",
                          "experts.1.w1.weight_packed",
                          "mlp.gate.weight"],
                         "two names did not become the dense one, or a plain tensor "
                         "was disturbed")
        self.assertEqual(out["experts.0.w1.weight_packed"].shape, (rows, cols // 2))
        self.assertEqual(out["experts.0.w1.weight_packed"].dtype, torch.uint8)
        for expert, want in ((0, e0), (1, e1)):
            nibbles = to_nibbles(out[f"experts.{expert}.w1.weight_packed"])
            self.assertEqual(tuple(nibbles.shape), (rows, cols),
                             "the reader did not return cols//2 bytes")
            self.assertTrue(torch.equal(nibbles, want["nibbles"]),
                            f"expert {expert}: the codes are not where the metadata "
                            "puts them")
            self.assertTrue(torch.equal(nibbles, want["pruned"]),
                            f"expert {expert}: unpacking is not inserting a zero "
                            "nibble where the metadata prunes")
        # Control: the same generator and the same reader, under the other pairing.
        # If the library's bytes also match that, the expected tensor was built by
        # accident and every PASS above is vacuous.
        strided = self._expert(rows, cols, seed=71, pairs=PAIRS_STRIDED)
        self.assertFalse(
            torch.equal(to_nibbles(out["experts.0.w1.weight_packed"]),
                        strided["nibbles"]),
            "control DEAD -- both pairings describe the same weights")
        self.assertFalse(torch.equal(strided["mask"], e0["mask"])
                         and torch.equal(strided["packed"], e0["packed"]),
                         "control DEAD -- the strided data is identical")

    def test_order_and_distance_in_the_stream_do_not_matter(self):
        rows, cols = 2, 16
        near = self._expert(rows, cols, seed=71)
        far = self._expert(rows, cols, seed=73)
        self.assertFalse(torch.equal(near["mask"], far["mask"]),
                         "the two projections are indistinguishable")
        near_p = ("layers.0.mlp.experts.0.w1.weight_sparse_packed", near["packed"])
        near_m = ("layers.0.mlp.experts.0.w1.weight_sparse_mask", near["mask"])
        far_p = ("layers.1.mlp.experts.7.w2.weight_sparse_packed", far["packed"])
        far_m = ("layers.1.mlp.experts.7.w2.weight_sparse_mask", far["mask"])
        for order in (
                [near_m, near_p, far_p, far_m],                   # mask first
                [near_m, far_p, far_m, near_p],                   # split by a neighbour
                [near_m, far_m, far_p, near_p],                   # as far apart as possible
        ):
            out = dict(unpack_paired48_weights(iter(order), DESCRIPTION))
            self.assertEqual(sorted(out),
                             ["layers.0.mlp.experts.0.w1.weight_packed",
                              "layers.1.mlp.experts.7.w2.weight_packed"])
            self.assertTrue(torch.equal(
                to_nibbles(out["layers.0.mlp.experts.0.w1.weight_packed"]),
                near["nibbles"]), "the pairing depends on arrival order")
            self.assertTrue(torch.equal(
                to_nibbles(out["layers.1.mlp.experts.7.w2.weight_packed"]),
                far["nibbles"]), "a projection took another one's halves")

    def test_declared_but_absent_is_an_error(self):
        rows, cols = 2, 16
        expert = self._expert(rows, cols, seed=71)
        plain = ("mlp.gate.weight", torch.ones(rows, cols, dtype=torch.float32))
        with self.assertRaisesRegex(ValueError, "carried no"):
            list(unpack_paired48_weights(iter([plain]), DESCRIPTION))
        # One half without the other, either way round: both would otherwise leave an
        # expert half-written, which decodes as noise rather than as an error.
        with self.assertRaises(ValueError):
            list(unpack_paired48_weights(
                iter([("experts.0.w1.weight_sparse_packed", expert["packed"]),
                      plain]), DESCRIPTION))
        with self.assertRaises(ValueError):
            list(unpack_paired48_weights(
                iter([("experts.0.w1.weight_sparse_mask", expert["mask"]),
                      plain]), DESCRIPTION))

    def test_unknown_layout_or_version_refuses(self):
        for description in ({"layout": "pair-bitmask", "version": 2},
                            {"layout": "group-bitmask", "version": 1}):
            with self.assertRaisesRegex(ValueError, "refused"):
                paired48_description(_Cfg({"paired48_sparse": description}))
        self.assertIsNone(paired48_description(_Cfg({})))
        self.assertIsNone(paired48_description(None))
        self.assertEqual(
            paired48_description(_Cfg({"paired48_sparse": DESCRIPTION})),
            DESCRIPTION)


if __name__ == "__main__":
    unittest.main(verbosity=3)
