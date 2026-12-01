"""A thinking turn must replay as itself, or the cache freezes at the prompt boundary.

The radix tree stores the ids the model was actually fed, and for a thinking turn
those are: the assistant marker, the reasoning block opened, its text, the block
closed, the answer. A later turn reuses anything past that turn only if replaying it
reproduces those ids. Two ways this used to go wrong, both measured on V4:

* drop_thinking removed the reasoning of an earlier assistant turn even though the
  client had sent it, leaving a turn that matches nothing;
* with the reasoning dropped, the marker emitted for that turn was the closing one,
  which is what a turn that never thought looks like -- turn 1 ended in the opening
  marker and turn 2 had the closing one at the same id (128821 vs 128822).

Either way the cached length stops at the previous prompt while the prompt keeps
growing. What these tests pin is the property the cache needs rather than any
particular token: turn 2's prompt starts with turn 1's prompt, byte for byte.

Upstream's e22a530859 replaced the in-tree V4 / V4.1 encoders -- the ones that took
a `drop_thinking` flag and where this fork fixed the bug above -- with the external
`deepseek-recipe` package. The rendering is therefore no longer this repository's,
and what can still regress here is the request body sglang hands that package: if it
strips a historical turn's reasoning, the property above breaks exactly as before.
That payload is pinned below, and -- where the package and the V4.1 tokenizer are
installed -- two real turns are encoded and compared.

Run: python -m unittest -v test_dsv4_thinking_history
"""

import importlib.util
import os
import unittest

from sglang.srt.parser import deepseek_recipe_renderer as renderer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

SYSTEM = {"role": "system", "content": "Be terse."}
U1 = {"role": "user", "content": "What is 2+2?"}
U2 = {"role": "user", "content": "And times ten?"}
ANSWER = "Four."
REASONING = "Adding two to two counts up twice."

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"


def _recipe_available() -> bool:
    return importlib.util.find_spec("deepseek_recipe") is not None


def _tokenizer_file():
    """The V4.1 tokenizer; only outside CI does an unreachable Hub skip the test.

    SGLANG_TEST_TOKENIZER_JSON points at a local tokenizer.json for machines that
    hold the checkpoint on disk and cannot reach the Hub -- without it this test
    silently skips there, and a skipped test is the reason the call below was
    written against an API the package never had.
    """
    local = os.environ.get("SGLANG_TEST_TOKENIZER_JSON")
    if local:
        if not os.path.exists(local):
            raise unittest.SkipTest(f"SGLANG_TEST_TOKENIZER_JSON={local} does not exist")
        return local

    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
    except Exception as error:  # noqa: BLE001
        if is_in_ci():
            raise
        raise unittest.SkipTest(f"the tokenizer is not available: {error}")


class TestRecipePayloadKeepsReasoning(CustomTestCase):
    """What sglang hands `deepseek-recipe` must carry the reasoning it was sent.

    The rendering moved out of this repository; the cache property did not. The
    one place sglang can still break it is the request body it normalizes before
    calling the package, so that payload is what gets pinned here.
    """

    def _body(self, assistant):
        return {
            "messages": [SYSTEM, U1, assistant, U2],
            "thinking": True,
        }

    def test_history_reasoning_survives_pre_normalize(self):
        assistant = {"role": "assistant", "content": ANSWER, "reasoning_content": REASONING}
        out = renderer.pre_normalize(self._body(assistant))
        sent = [m for m in out["messages"] if m.get("role") == "assistant"]
        self.assertEqual(len(sent), 1)
        self.assertEqual(
            sent[0].get("reasoning_content"),
            REASONING,
            "sglang stripped a historical turn's reasoning on the way to the renderer",
        )

    def test_control_a_stripping_normalize_would_be_caught(self):
        """Same assertion against a body with no reasoning: the key is really the
        thing being compared, not an always-equal expression."""
        out = renderer.pre_normalize(
            self._body({"role": "assistant", "content": ANSWER})
        )
        sent = [m for m in out["messages"] if m.get("role") == "assistant"]
        self.assertIsNone(sent[0].get("reasoning_content"))


class TestRecipeEncodesThinkingTurns(CustomTestCase):
    """The real thing, when the renderer and the tokenizer are installed."""

    def _encode(self, recipe, messages):
        """The real entry point: `encode` takes the request body `pre_normalize`
        produced, and the thinking flag lives in that body. (This line used to
        call `encode_conversation(messages, thinking_mode=True)`, an API the
        package never had -- it was written against the in-tree encoder upstream
        deleted in e22a530859, and went unnoticed because the test skipped on
        every machine that lacked the package.)"""
        return recipe.encode({"messages": messages, "thinking": True})

    def _recipe(self):
        if not _recipe_available():
            raise unittest.SkipTest(
                "the deepseek-recipe package is not installed; V4/V4.1 prompts are"
                " rendered by it since upstream e22a530859"
            )
        from tokenizers import Tokenizer

        return renderer.DeepSeekRecipe("dsv41", Tokenizer.from_file(_tokenizer_file()))

    def test_second_turn_contains_the_first(self):
        """The prefix property the radix cache needs, on real V4.1 ids."""
        recipe = self._recipe()
        assistant = {
            "role": "assistant",
            "content": ANSWER,
            "reasoning_content": REASONING,
        }
        # What turn 1 leaves in the tree is its prompt with the answer replayed as
        turn1_gen = self._encode(recipe, [SYSTEM, U1])
        turn1_stored = self._encode(recipe, [SYSTEM, U1, assistant])[:-2]
        second = self._encode(recipe, [SYSTEM, U1, assistant, U2])

        self.assertEqual(
            self._encode(recipe, [SYSTEM, U1, assistant])[-2:],
            turn1_gen[-2:],
            "the tail being cut off is the assistant opener plus the open thinking "
            "marker -- if that changes, the -2 above is wrong",
        )
        self.assertTrue(
            second[: len(turn1_stored)] == turn1_stored,
            "turn 2's ids must start with the ids turn 1 put in the tree",
        )
        self.assertTrue(
            second[: len(turn1_gen) - 1] == turn1_gen[:-1],
            "turn 2 must share everything before turn 1's generation marker",
        )
        # Non-vacuous: the assertion above is about positions, so prove the ids do
        # change when the replayed text changes.
        other = self._encode(
            recipe, [SYSTEM, U1, {"role": "assistant", "content": "Nine."}, U2]
        )[:-2]
        self.assertNotEqual(other[: len(turn1_stored)], turn1_stored)

    def test_history_reasoning_is_not_rendered_by_the_recipe(self):
        """MEASURED, 2026-11-20, deepseek-recipe 0.2.0: the reasoning of a replayed
        assistant turn does not reach the prompt at all.

        sglang's own part is correct -- `pre_normalize` hands the package the message
        with `reasoning_content` intact (pinned by
        TestRecipePayloadKeepsReasoning above), but `recipe.ChatCompletionRequest(...).
        convert(...)` renders the turn as content only: identical ids with and without
        the field, and the reasoning text absent from the decoded prompt. The cache
        property above therefore holds trivially here (both turns render the same ids),
        and the reasoning-replay bug this fork fixed in the in-tree encoder is not
        reachable from this repository any more -- it is a property of the external
        package (upstream e22a530859 moved the rendering out).

        Pinned as a test rather than a comment because it is the kind of thing that
        silently changes with a recipe version bump: when a version DOES render it, the
        first assertion below fails and the property test above starts meaning more.
        """
        recipe = self._recipe()
        with_r = self._encode(
            recipe,
            [SYSTEM, U1, {"role": "assistant", "content": ANSWER, "reasoning_content": REASONING}, U2],
        )
        without_r = self._encode(
            recipe, [SYSTEM, U1, {"role": "assistant", "content": ANSWER}, U2]
        )
        self.assertEqual(
            with_r, without_r,
            "deepseek-recipe now renders replayed reasoning: re-check the prefix test "
            "above -- it stops being trivial and must compare the reasoning too",
        )
        # Control: the same body with different ANSWER text does change the ids, so the
        # equality above is about the reasoning field and not a dead encoder.
        different = self._encode(
            recipe,
            [SYSTEM, U1, {"role": "assistant", "content": ANSWER + " Approximately."}, U2],
        )
        self.assertNotEqual(without_r, different)


if __name__ == "__main__":
    unittest.main(verbosity=2)
