"""Every in-tree import name has to exist in the module it names.

The fork loads model and processor modules lazily and swallows their import errors
("Ignore import error when loading ..."), so a symbol that was renamed or removed turns into
a boot-time failure of a model that no test imported. This resolves the names statically:
cheap, CPU only, and it points at the line to change.

Pure-python: no GPU, and the modules being checked are never imported.
"""

import ast
import pathlib
import tempfile
import unittest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

PKG_ROOT = pathlib.Path(__file__).resolve().parents[4] / "python" / "sglang"
SKIP_PARTS = {"build", "__pycache__"}
MAX_STAR_DEPTH = 3


def _sources(root):
    for path in sorted(root.rglob("*.py")):
        if SKIP_PARTS & set(path.parts):
            continue
        yield path


def _from_parts(base, parts):
    target = base.joinpath(*parts) if parts else base
    for candidate in (target.with_suffix(".py"), target / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _module_file(name, root, package_of, level):
    """The source file an import names, or None when it is not this checkout's own."""
    parts = name.split(".") if name else []
    if level:
        base = pathlib.Path(package_of).parent
        for _ in range(level - 1):
            base = base.parent
        return _from_parts(base, parts)
    if not parts or parts[0] != "sglang":
        return None
    return _from_parts(root, parts[1:])


def _bound(target):
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return {element.id for element in target.elts if isinstance(element, ast.Name)}
    return set()


def _touches_globals(node):
    """True when the node injects names at run time, so the static names are incomplete."""
    def binds(child):
        if not isinstance(child, ast.Subscript):
            return False
        target = child.value
        if isinstance(target, ast.Call):
            target = target.func
        return isinstance(target, ast.Name) and target.id == "globals"

    return any(binds(child) for child in ast.walk(node))


def _is_type_checking(node):
    """``if TYPE_CHECKING:`` -- code that never runs, so it cannot break a boot."""
    if isinstance(node, ast.Name):
        return node.id == "TYPE_CHECKING"
    if isinstance(node, ast.Attribute):
        return node.attr == "TYPE_CHECKING"
    return False


def _runtime_nodes(node):
    """Nodes that can run, skipping TYPE_CHECKING branches."""
    if isinstance(node, ast.If) and _is_type_checking(node.test):
        return
    yield node
    for field in ("body", "orelse", "finalbody", "handlers"):
        for child in getattr(node, field, []):
            yield from _runtime_nodes(child)


def _own_names(tree):
    """Names the file itself binds at the top level, plus star imports it does."""
    names, stars, dynamic = set(), [], False
    branches = [(node,) for node in tree.body]
    while branches:
        for node in branches.pop():
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    names |= _bound(target)
            elif isinstance(node, ast.AnnAssign):
                names |= _bound(node.target)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if alias.name == "*":
                        stars.append((node, alias))
                    else:
                        names.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.Try):
                branches.extend(
                    (child,)
                    for child in node.body + node.finalbody
                    + [s for handler in node.handlers for s in handler.body]
                )
            elif isinstance(node, ast.If):
                if not _is_type_checking(node.test):
                    branches.extend((child,) for child in list(node.body) + list(node.orelse))
            elif isinstance(node, (ast.With, ast.For, ast.While)):
                branches.extend(
                    (child,)
                    for child in list(node.body) + list(getattr(node, "orelse", []))
                )
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Try, ast.If, ast.With,
                                 ast.For, ast.While, ast.Assign, ast.AnnAssign)):
                dynamic = dynamic or _touches_globals(node)
    return names, stars, dynamic


def _bindable(target, root, depth=0, seen=None):
    """Names a ``from <target> import x`` could bind; None when the file is too dynamic."""
    if depth > MAX_STAR_DEPTH:
        return None
    seen = seen or set()
    if target in seen:
        return None
    seen.add(target)
    try:
        tree = ast.parse(target.read_text(errors="replace"))
    except (SyntaxError, OSError):
        return None
    names, stars, dynamic = _own_names(tree)
    if target.name == "__init__.py":
        # A package's submodules are bindable through the package name.
        for child in target.parent.iterdir():
            if child.name == "__init__.py":
                continue
            if child.suffix == ".py":
                names.add(child.stem)
            elif (child / "__init__.py").is_file():
                names.add(child.name)
    if dynamic or any(node.name == "__getattr__" for node in tree.body if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef))):
        return None
    for node, _ in stars:
        sub = _module_file(node.module or "", root, target, node.level)
        if sub is None or not sub.is_file():
            return None
        sub_names = _bindable(sub, root, depth + 1, seen)
        if sub_names is None:
            return None
        names |= sub_names
    return names


def unresolved_imports(root):
    """(file, line, target file, name) for every in-tree import that names nothing."""
    cache, problems = {}, []
    for path in _sources(root):
        try:
            tree = ast.parse(path.read_text(errors="replace"))
        except SyntaxError:
            continue
        for node in _runtime_nodes(tree):
            if not isinstance(node, ast.ImportFrom) or node.level:
                continue
            if not (node.module or "").startswith("sglang."):
                continue
            target = _module_file(node.module, root, path, node.level)
            if target is None or not target.is_file():
                continue
            if target not in cache:
                cache[target] = _bindable(target, root)
            names = cache[target]
            if names is None:
                continue
            for alias in node.names:
                if alias.name != "*" and alias.name not in names:
                    problems.append(
                        (str(path.relative_to(root)), node.lineno, target.name, alias.name)
                    )
    return problems


def _fixture(renamed=True):
    work = pathlib.Path(tempfile.mkdtemp()) / "pkgroot"
    work.mkdir(parents=True)
    (work / "provider.py").write_text(
        "kept = 1\nmoved = 2\n" if renamed else "kept = 1\nrenamed_away = 2\n"
    )
    (work / "consumer.py").write_text("from sglang.provider import kept, renamed_away\n")
    (work / "reexport.py").write_text("from sglang.provider import *\n")
    (work / "via_star.py").write_text("from sglang.reexport import kept, renamed_away\n")
    (work / "dynamic.py").write_text(
        "from sglang.provider import kept\nglobals()['renamed_away'] = kept\n"
    )
    (work / "from_dynamic.py").write_text("from sglang.dynamic import anything\n")
    return work


class TestInTreeImportNamesResolve(unittest.TestCase):
    def test_the_check_reports_a_renamed_symbol(self):
        """Written first: without this cell the scan below could pass on a broken scan."""
        self.assertEqual(
            unresolved_imports(_fixture(renamed=True)),
            [("consumer.py", 1, "provider.py", "renamed_away"),
             ("via_star.py", 1, "reexport.py", "renamed_away")],
            "a from-import of a removed symbol is not reported, through a star re-export "
            "included",
        )

    def test_the_check_is_quiet_on_the_same_fixture_restored(self):
        self.assertEqual(unresolved_imports(_fixture(renamed=False)), [])

    def test_a_dynamic_module_is_not_claimed_to_define_anything(self):
        """globals() injection means the static names are not the whole story: skip it."""
        self.assertEqual(
            [p for p in unresolved_imports(_fixture()) if p[0] == "from_dynamic.py"], [])

    def test_no_in_tree_import_names_a_missing_symbol(self):
        problems = unresolved_imports(PKG_ROOT)
        self.assertFalse(
            problems,
            "these imports name a symbol their module does not define, so a lazily imported "
            f"model or backend would fail to load at boot: {problems}",
        )


if __name__ == "__main__":
    unittest.main()
