"""A longer Full-KV hit never credits a recurrent state that no slot holds.

A mixed step writes no decode-track state (schedule_batch.mix_with_running: the tails
get track_mask False and seqlens -1, and the pre-allocated ping-pong slot is handed
back), and the crossing test that asks "is this step a boundary" only fires on the
exact step. So one checkpoint can go unrecorded while the request's KV keeps going:
the path ends up with a Full-KV hit deeper than the deepest state a slot supports.

What keeps that honest is two things, and this file pins both:

  * a node validates a match only while its own state value exists
    (MambaComponent.create_match_validator);
  * when the hit is deeper, the branch depth lies strictly past the state we hold and
    inside the hit, so the gap is recomputed and snapshotted there
    (branching_checkpoint_depth) -- never credited as if the state already existed.

Each arm carries its control: a path whose states are all present must NOT branch,
and a path whose deepest node does hold a state must match deeper. Without those the
assertions would pass on a component that simply never matched anything.

    python3 -m pytest test/registered/unit/mem_cache/test_mamba_state_credit_never_exceeds_slots.py -v
"""

import torch

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.mamba import (
    MambaComponent,
    branching_checkpoint_depth,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
    UnifiedTreeNode,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

GRID = 256


class _ValidatorHost:
    """Just the surface ``create_match_validator`` reads."""

    component_type = ComponentType.MAMBA

    def _mamba_host_only_checkpoint(self):
        return False

    create_match_validator = MambaComponent.create_match_validator


def _chain(state_at):
    """A root -> n1 -> n2 -> n3 path, one grid step each, states where ``state_at`` says.

    ``state_at`` lists the node depths whose Mamba slot still holds a checkpoint.
    """
    root = UnifiedTreeNode({ComponentType.FULL, ComponentType.MAMBA})
    nodes = []
    parent = root
    for depth in (GRID, 2 * GRID, 3 * GRID):
        node = UnifiedTreeNode({ComponentType.FULL, ComponentType.MAMBA})
        node.parent = parent
        node.component_data[ComponentType.FULL].value = torch.arange(depth)
        if depth in state_at:
            node.component_data[ComponentType.MAMBA].value = torch.tensor([depth])
        nodes.append(node)
        parent = node
    return root, nodes


def _deepest_credited_depth(nodes):
    validator = _ValidatorHost().create_match_validator(match_device_only=True)
    credited = 0
    for index, node in enumerate(nodes, start=1):
        if validator(node):
            credited = index * GRID
    return credited


class TestMambaStateCreditNeverExceedsSlots(CustomTestCase):
    def test_a_lost_state_deeper_down_than_the_kv_hit_credits_only_the_state(self):
        # The mixed step skipped the second boundary: the KV reaches 768, but only
        # 256 has a slot behind it.
        _, nodes = _chain(state_at={GRID})
        self.assertEqual(
            _deepest_credited_depth(nodes),
            GRID,
            "a match credited a depth whose recurrent state no slot holds",
        )

    def test_control_the_same_path_with_every_state_matches_deeper(self):
        # Without this the test above would pass for a validator that never matches.
        _, nodes = _chain(state_at={GRID, 2 * GRID, 3 * GRID})
        self.assertEqual(_deepest_credited_depth(nodes), 3 * GRID)

    def test_a_deeper_hit_than_the_state_branches_past_it_and_inside_the_hit(self):
        depth = branching_checkpoint_depth(3 * GRID, GRID, GRID)
        self.assertIsNotNone(depth, "a deeper hit got no branch, so nothing recomputes it")
        self.assertGreater(depth, GRID)
        self.assertLessEqual(depth, 3 * GRID)

    def test_a_hit_the_states_already_cover_needs_no_branch(self):
        self.assertIsNone(branching_checkpoint_depth(3 * GRID, 3 * GRID, GRID))

    def test_a_hit_shorter_than_the_state_never_branches_outside_itself(self):
        # A state cannot be deeper than the hit it is being matched against, but a
        # host-resumed boundary can ask: the branch must stay inside the hit.
        self.assertIsNone(branching_checkpoint_depth(GRID + 8, 2 * GRID, GRID))

    def test_an_unaligned_tail_of_a_hit_does_not_push_the_branch_past_it(self):
        depth = branching_checkpoint_depth(3 * GRID + 100, GRID, GRID)
        self.assertEqual(depth, 3 * GRID)


if __name__ == "__main__":
    import unittest

    unittest.main()
