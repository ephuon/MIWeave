"""Resolve original expansion evidence by identity across old and new test paths."""

from __future__ import annotations

import ast
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAPPING = ROOT / "tests/fixtures/refactor_stage2/test_mapping.csv"
LEGACY_FILES = frozenset(
    f"tests/integration/test_expansion_{group}.py"
    for group in ("stateless", "observation", "generation", "advanced")
)
REQUIRED_GUARDS = frozenset(
    {
        "test_every_expansion_operator_has_two_positive_and_two_negative_scenarios",
        "test_every_stateful_expansion_operator_has_success_and_failure_cleanup_tests",
    }
)


def expansion_case_names() -> frozenset[str]:
    with MAPPING.open(encoding="utf-8", newline="") as stream:
        return frozenset(
            row["new_nodeid"].split("::", 1)[1]
            for row in csv.DictReader(stream)
            if row["old_nodeid"].split("::", 1)[0] in LEGACY_FILES
        )


def expansion_test_functions(
    root: Path = ROOT / "tests",
    expected: frozenset[str] | None = None,
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    if expected is None:
        expected = frozenset(name.split("[", 1)[0] for name in expansion_case_names())
    found: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    locations: dict[str, Path] = {}
    for path in sorted(root.rglob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name in expected:
                if node.name in found:
                    raise AssertionError(
                        f"duplicate expansion test {node.name}: {locations[node.name]} and {path}"
                    )
                found[node.name] = node
                locations[node.name] = path
    missing = expected - found.keys()
    if missing:
        raise AssertionError("missing expansion tests: " + ", ".join(sorted(missing)))
    return found


def missing_expansion_guards(collected_names: set[str]) -> frozenset[str]:
    cases = expansion_case_names()
    if cases and cases.issubset(collected_names):
        return REQUIRED_GUARDS - collected_names
    return frozenset()
