"""Guardrails that keep the clean parts of the code base clean (static checks, nothing is imported or run).

1. The robot policies do not read the scorer. ``cooke.agents``, ``cooke.policy_vla``,
   ``scripts/vla_servers`` and the robot seat, provider and VLA client modules of ``cooke/robot``
   (``model_robot*.py``, ``vla_*.py``; ``model_robot_providers.py`` holds ``AstraProvider.decide``) must not import
   ``cooke.evaluation`` (or anything below it), ``cleanup_score`` or any ``*_metrics``
   module, neither by absolute nor by relative import, anywhere in the file. A policy that can see how it is scored
   could optimise the score instead of the collaboration. The one reviewed exception is in ``ALLOWED_SCORER_IMPORTS``.

2. The runtime draws random numbers only from seeded generators. In ``cooke``, ``scripts/run``
   and ``cooke/state_engine`` these are rejected:

   - any use of a module-level (global) RNG function of ``numpy.random``: ``np.random.seed``, ``rand``, ``randn``,
     ``randint``, ``random``, ``choice``, ``shuffle``, ``permutation``, ``uniform``, ``normal``, ``get_state``, ...
     (every name in ``numpy.random`` except the generator and bit-generator classes listed in ``NP_RANDOM_CLASSES``);
   - any use of a module-level function of the standard ``random`` module: ``random.seed``, ``random.random``,
     ``random.choice``, ``random.shuffle``, ``random.uniform``, ... (every name except ``Random``, which is the seeded
     instance class), including names imported with ``from random import choice``;
   - an **unseeded** generator: a call of ``default_rng``, ``RandomState``, a bit generator (``PCG64``, ``MT19937``,
     ...), ``SeedSequence`` or ``random.Random`` with no argument, with the literal ``None`` as its first argument, or
     with ``seed=None`` (``x=None`` for ``random.Random``);
   - ``random.SystemRandom`` (operating-system entropy, it cannot be seeded).

   A seed that is a variable is accepted; whether the variable can be ``None`` at run time is not checked.

Known uses that predate these checks are listed in ``ALLOWED_RNG`` with the reason they are kept; runtime behaviour
was not changed to add the checks. A new entry there needs a reason and review.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

POLICY_ROOTS = (
    Path("cooke/agents"),
    Path("scripts/vla_servers"),
)
POLICY_FILE_FOLDER = Path("cooke/robot")
POLICY_FILE_PATTERNS = ("model_robot*.py", "vla_*.py")
POLICY_REQUIRED_FILES = (
    Path("cooke/robot/model_robot_providers.py"),
    Path("cooke/robot/model_robot_vla.py"),
    Path("cooke/robot/vla_policy_client.py"),
)
ALLOWED_SCORER_IMPORTS = {
    (
        "cooke/robot/model_robot_providers.py",
        "ScriptedProvider.__init__",
        "cooke.evaluation",
    ): "package part of the metric_checks import below",
    (
        "cooke/robot/model_robot_providers.py",
        "ScriptedProvider.__init__",
        "cooke.evaluation.metric_checks",
    ): (
        "the free scripted stand-in (not an evaluated model) installs the idle-robot baseline ladder "
        "(HRC_IDLE_ROBOT); it reads no AUC, S or B"
    ),
}
FORBIDDEN_MODULE_PREFIXES = ("cooke.evaluation",)
FORBIDDEN_MODULE_PARTS = ("cleanup_score",)
FORBIDDEN_PART_SUFFIX = "_metrics"

RNG_ROOTS = (
    Path("cooke"),
    Path("scripts/run"),
    Path("cooke/state_engine"),
)
NP_RANDOM_CLASSES = {
    "default_rng",
    "Generator",
    "RandomState",
    "SeedSequence",
    "BitGenerator",
    "PCG64",
    "PCG64DXSM",
    "MT19937",
    "Philox",
    "SFC64",
}
SEEDED_CONSTRUCTORS = NP_RANDOM_CLASSES - {"Generator", "BitGenerator"}
STDLIB_RANDOM_CLASSES = {"Random"}

ALLOWED_RNG = {
    ("scripts/run/smores/run.py", "random.seed"): "seeds the global RNG with --seed before the run (existing)",
    (
        "scripts/run/smores/run.py",
        "np.random.seed",
    ): "seeds the global RNG with --seed before the run (existing)",
    ("scripts/run/two_human/pair_run.py", "random.seed"): "seeds the global RNG with BENCHMARK_SEED (existing)",
    (
        "scripts/run/two_human/pair_run.py",
        "np.random.seed",
    ): "seeds the global RNG with BENCHMARK_SEED (existing)",
    ("cooke/agents/transient_retry.py", "random.SystemRandom"): (
        "jitter of the wall-clock wait before retrying a failed API call; it draws no simulation state (existing)"
    ),
    ("cooke/submission/mock_servers.py", "np.random.default_rng() without a seed"): (
        "the stand-in VLA server's --move answers (a test server outside the benchmark run); unseeded on purpose so "
        "a replay can only match by reusing the recorded answers"
    ),
}


def _python_files(roots: tuple[Path, ...]) -> list[Path]:
    files = []
    for root in roots:
        directory = ROOT / root
        assert directory.is_dir(), f"{root} is missing; update the guardrail roots"
        files.extend(path for path in directory.rglob("*.py") if "__pycache__" not in path.parts)
    return sorted(files)


def _policy_files() -> list[Path]:
    files = set(_python_files(POLICY_ROOTS))
    for pattern in POLICY_FILE_PATTERNS:
        files.update((ROOT / POLICY_FILE_FOLDER).glob(pattern))
    for required in POLICY_REQUIRED_FILES:
        assert ROOT / required in files, f"{required} is missing; update the guardrail file list"
    return sorted(files)


def _parse(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _package_of(path: Path) -> list[str]:
    """Dotted package parts of a file below the repository root (for resolving relative imports)."""
    return list(path.relative_to(ROOT).parent.parts)


def _imported_modules(path: Path, tree: ast.AST) -> list[tuple[int, str]]:
    """Every module a file imports, as absolute dotted names (relative imports resolved against its folder)."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                package = _package_of(path)
                base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            found.append((node.lineno, module))
            found.extend((node.lineno, f"{module}.{alias.name}") for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in ("import_module", "__import__") and isinstance(node.args[0].value, str):
                found.append((node.lineno, node.args[0].value))
    return found


def _enclosing_functions(tree: ast.AST) -> dict[int, str]:
    """Line of each import node -> qualified name of the innermost enclosing class/function ("" at module level)."""
    names: dict[int, str] = {}

    def visit(node: ast.AST, scope: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit(child, scope + [child.name])
            else:
                if isinstance(child, (ast.Import, ast.ImportFrom, ast.Call)):
                    names.setdefault(child.lineno, ".".join(scope))
                visit(child, scope)

    visit(tree, [])
    return names


def _scorer_hits(path: Path, tree: ast.AST) -> list[str]:
    rel = path.relative_to(ROOT).as_posix()
    scopes = _enclosing_functions(tree)
    hits = []
    for line, module in _imported_modules(path, tree):
        if _forbidden(module) and (rel, scopes.get(line, ""), module) not in ALLOWED_SCORER_IMPORTS:
            hits.append(f"{rel}:{line}: imports {module}")
    return hits


def _forbidden(module: str) -> bool:
    parts = module.split(".")
    if any(module == prefix or module.startswith(prefix + ".") for prefix in FORBIDDEN_MODULE_PREFIXES):
        return True
    if any(part in FORBIDDEN_MODULE_PARTS for part in parts):
        return True
    return any(part.endswith(FORBIDDEN_PART_SUFFIX) for part in parts)


def test_forbidden_module_rule_matches_examples():
    assert _forbidden("cooke.evaluation")
    assert _forbidden("cooke.evaluation.hrc_metrics.tasks.fruit")
    assert _forbidden("scripts.run.cleanup.cleanup_score")
    assert _forbidden("cleanup_score")
    assert _forbidden("fruit_secondary_metrics")
    assert _forbidden("cooke.evaluation.canape_metrics")
    assert not _forbidden("cooke.tasks.cleanup.skills")
    assert not _forbidden("cooke.agents.sandwich_assessment")


def test_relative_and_dynamic_imports_are_resolved():
    source = (
        "from ..evaluation import fruit_metrics\nfrom . import providers\n"
        "import importlib\nimportlib.import_module('cleanup_score')\n"
    )
    fake = ROOT / "cooke/agents/_guardrail_probe.py"
    tree = ast.parse(source)
    modules = [module for _, module in _imported_modules(fake, tree)]
    assert "cooke.evaluation" in modules
    assert "cooke.evaluation.fruit_metrics" in modules
    assert "cooke.agents.providers" in modules
    assert "cleanup_score" in modules


def test_provider_files_are_scanned_and_the_exception_is_narrow():
    providers = ROOT / "cooke/robot/model_robot_providers.py"
    assert providers in _policy_files()
    for source in (
        "from cooke.evaluation.progress import auc\n",
        "class AstraProvider:\n    def decide(self):\n"
        "        from cooke.evaluation import metric_checks\n",
        "class ScriptedProvider:\n    def __init__(self):\n"
        "        from cooke.evaluation import hrc_metrics\n",
    ):
        assert _scorer_hits(providers, ast.parse(source)), source
    allowed = (
        "class ScriptedProvider:\n    def __init__(self):\n"
        "        from cooke.evaluation import metric_checks\n"
    )
    assert not _scorer_hits(providers, ast.parse(allowed))
    assert _scorer_hits(ROOT / "cooke/robot/model_robot_vla.py", ast.parse(allowed))


def test_policies_do_not_import_the_scorer():
    files = _policy_files()
    assert len(files) > 10, "the policy folders look empty; the guardrail would check nothing"
    hits = []
    for path in files:
        hits.extend(_scorer_hits(path, _parse(path)))
    assert not hits, "robot policies must not import the scorer:\n" + "\n".join(hits)


class _RngVisitor(ast.NodeVisitor):
    """Collects (line, expression) for each global-RNG use or unseeded generator in one module."""

    def __init__(self):
        self.np_modules: set[str] = set()
        self.np_random_modules: set[str] = set()
        self.random_modules: set[str] = set()
        self.direct: dict[str, str] = {}
        self.hits: list[tuple[int, str]] = []

    def visit_Import(self, node):
        for alias in node.names:
            local = alias.asname or alias.name.split(".")[0]
            if alias.name == "numpy":
                self.np_modules.add(local)
            elif alias.name == "numpy.random":
                if alias.asname:
                    self.np_random_modules.add(alias.asname)
                else:
                    self.np_modules.add("numpy")
            elif alias.name == "random":
                self.random_modules.add(local)
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.level == 0 and node.module == "numpy":
            for alias in node.names:
                if alias.name == "random":
                    self.np_random_modules.add(alias.asname or "random")
        elif node.level == 0 and node.module == "numpy.random":
            for alias in node.names:
                self.direct[alias.asname or alias.name] = f"np.random.{alias.name}"
                if alias.name not in NP_RANDOM_CLASSES:
                    self.hits.append((node.lineno, f"np.random.{alias.name}"))
        elif node.level == 0 and node.module == "random":
            for alias in node.names:
                self.direct[alias.asname or alias.name] = f"random.{alias.name}"
                if alias.name not in STDLIB_RANDOM_CLASSES:
                    self.hits.append((node.lineno, f"random.{alias.name}"))
        self.generic_visit(node)

    def _qualified(self, node) -> str | None:
        """'np.random.<name>' or 'random.<name>' for an expression that names a numpy.random / random attribute."""
        if isinstance(node, ast.Name):
            return self.direct.get(node.id)
        if not isinstance(node, ast.Attribute):
            return None
        value = node.value
        if isinstance(value, ast.Name):
            if value.id in self.np_random_modules:
                return f"np.random.{node.attr}"
            if value.id in self.random_modules:
                return f"random.{node.attr}"
        if (
            isinstance(value, ast.Attribute)
            and value.attr == "random"
            and isinstance(value.value, ast.Name)
            and value.value.id in self.np_modules
        ):
            return f"np.random.{node.attr}"
        return None

    def visit_Attribute(self, node):
        name = self._qualified(node)
        if name is not None:
            module, attr = name.rsplit(".", 1)
            allowed = NP_RANDOM_CLASSES if module == "np.random" else STDLIB_RANDOM_CLASSES
            if attr not in allowed:
                self.hits.append((node.lineno, name))
            return
        self.generic_visit(node)

    def visit_Call(self, node):
        name = self._qualified(node.func)
        if name is not None:
            attr = name.rsplit(".", 1)[1]
            seeded = attr in SEEDED_CONSTRUCTORS or (name.startswith("random.") and attr in STDLIB_RANDOM_CLASSES)
            if seeded and _unseeded(node):
                self.hits.append((node.lineno, f"{name}() without a seed"))
        self.generic_visit(node)


def _unseeded(call: ast.Call) -> bool:
    if call.args:
        first = call.args[0]
        return isinstance(first, ast.Constant) and first.value is None
    seed = next((kw.value for kw in call.keywords if kw.arg in ("seed", "x")), None)
    if seed is None:
        return not call.keywords
    return isinstance(seed, ast.Constant) and seed.value is None


def _rng_hits(source: str) -> list[str]:
    visitor = _RngVisitor()
    visitor.visit(ast.parse(source))
    return [name for _, name in visitor.hits]


@pytest.mark.parametrize(
    "source, expected",
    [
        ("import numpy as np\nnp.random.seed(0)", ["np.random.seed"]),
        ("import numpy as np\nx = np.random.rand(3)", ["np.random.rand"]),
        ("import numpy\nnumpy.random.shuffle(a)", ["np.random.shuffle"]),
        ("import numpy.random as npr\nnpr.choice(3)", ["np.random.choice"]),
        ("from numpy import random as r\nr.uniform()", ["np.random.uniform"]),
        ("from numpy.random import randint", ["np.random.randint"]),
        ("import numpy as np\nrng = np.random.default_rng()", ["np.random.default_rng() without a seed"]),
        ("import numpy as np\nrng = np.random.default_rng(None)", ["np.random.default_rng() without a seed"]),
        ("from numpy.random import default_rng\nrng = default_rng()", ["np.random.default_rng() without a seed"]),
        ("import numpy as np\nnp.random.RandomState()", ["np.random.RandomState() without a seed"]),
        ("import random\nrandom.choice([1, 2])", ["random.choice"]),
        ("import random\nrandom.seed(1)", ["random.seed"]),
        ("from random import shuffle", ["random.shuffle"]),
        ("import random\nr = random.Random()", ["random.Random() without a seed"]),
        ("import random\nrandom.SystemRandom().random()", ["random.SystemRandom"]),
        ("import numpy as np\nrng = np.random.default_rng(seed)\nrng.random()", []),
        ("import numpy as np\nrng = np.random.default_rng([seed, 3])", []),
        ("import numpy as np\ng = np.random.Generator(np.random.PCG64(7))", []),
        ("import numpy as np\ndef f(rng: np.random.Generator): return rng.choice(3)", []),
        ("import random\nrng = random.Random(seed)\nrng.shuffle(x)", []),
        ("from random import Random\ndef f(rng: Random): pass", []),
        ("rng.random(); random_state = 3", []),
    ],
)
def test_rng_rule_matches_examples(source, expected):
    assert _rng_hits(source) == expected


def test_runtime_uses_only_seeded_rngs():
    files = _python_files(RNG_ROOTS)
    assert len(files) > 100, "the runtime folders look empty; the guardrail would check nothing"
    hits, seen = [], set()
    for path in files:
        visitor = _RngVisitor()
        visitor.visit(_parse(path))
        relative = path.relative_to(ROOT).as_posix()
        for line, name in visitor.hits:
            key = (relative, name)
            if key in ALLOWED_RNG:
                seen.add(key)
                continue
            hits.append(f"{relative}:{line}: {name}")
    assert not hits, "global or unseeded RNG in the runtime (use a seeded generator):\n" + "\n".join(hits)
    stale = sorted(set(ALLOWED_RNG) - seen)
    assert not stale, f"ALLOWED_RNG entries that no longer occur; remove them: {stale}"
