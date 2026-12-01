"""A launch recipe's env chain must not be broken by a comment or a stray backslash.

Every recipe here launches as `VAR=1 \\ VAR=2 \\ sglang serve ...`, one continued
command. Bash joins a backslash-newline BEFORE it parses comments, so

    LK_FOO=1 \\
    # why we set it
    sglang serve ...

is not "assignments, a comment, then the command": the joined line ends at the
`#`, which makes the assignments a command of their own and leaves `sglang serve`
running with NONE of them. That is not a cosmetic failure -- the recipe's
CUDA_VISIBLE_DEVICES goes with them, so the server lands on whatever the default
device order picks (a card from another project's pool) and dies in the middle of
loading weights, or worse, serves on the wrong card. A double backslash at the end
of a line does the same thing (`X=1 \\\\` assigns a literal backslash and stops the
continuation). Both were hit on 2026-11-28, once in a hand-edited recipe and once
in a derived one.

The checks are text-only and CPU-only. The control case is a synthetic recipe with
each defect in it: a test that cannot see a broken chain would pass on the real
files and tell us nothing.
"""

import pathlib
import tempfile
import unittest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

LAUNCH_DIR = pathlib.Path(__file__).resolve().parents[3] / "launch"


def env_chain_defects(text):
    """Lines that silently end a continued command early."""
    lines = text.splitlines()
    bad = []
    for i in range(len(lines) - 1):
        stripped = lines[i].rstrip()
        if stripped.endswith("\\") and lines[i + 1].lstrip().startswith("#"):
            bad.append(f"line {i + 2}: a comment follows a continuation")
    for i, line in enumerate(lines):
        without_one = line.rstrip()[:-1] if line.rstrip().endswith("\\") else ""
        if without_one.endswith("\\"):
            bad.append(f"line {i + 1}: more than one trailing backslash")
    return bad


class TestLaunchRecipeEnvChain(unittest.TestCase):
    def test_every_recipe_is_clean(self):
        files = sorted(LAUNCH_DIR.glob("*.sh"))
        self.assertTrue(files, f"no recipes found under {LAUNCH_DIR}")
        broken = {
            f.name: env_chain_defects(f.read_text())
            for f in files
            if env_chain_defects(f.read_text())
        }
        self.assertEqual(broken, {}, f"env chain broken: {broken}")

    def test_the_checker_sees_a_comment_in_the_chain(self):
        # Without this control the test above could be vacuously green.
        broken = "A=1 \\\n# a note\nsglang serve --port 1\n"
        self.assertEqual(
            env_chain_defects(broken), ["line 2: a comment follows a continuation"]
        )

    def test_the_checker_sees_a_double_backslash(self):
        broken = "A=1 \\\\\nB=2 \\\nsglang serve --port 1\n"
        self.assertEqual(
            env_chain_defects(broken), ["line 1: more than one trailing backslash"]
        )

    def test_a_good_recipe_reports_nothing(self):
        good = "A=1 \\\nB=2 \\\nsglang serve --port 1\n"
        self.assertEqual(env_chain_defects(good), [])
        with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as fh:
            fh.write(good)
            path = pathlib.Path(fh.name)
        try:
            self.assertEqual(env_chain_defects(path.read_text()), [])
        finally:
            path.unlink()


if __name__ == "__main__":
    unittest.main()
