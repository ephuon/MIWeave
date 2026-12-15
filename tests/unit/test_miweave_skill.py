from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills" / "miweave"


def test_skill_frontmatter_and_line_budget() -> None:
    lines = (SKILL / "SKILL.md").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 220
    assert lines[0] == "---"
    frontmatter = yaml.safe_load("\n".join(lines[1 : lines.index("---", 1)]))
    assert frontmatter["name"] == SKILL.name
    assert isinstance(frontmatter["description"], str)
    assert 0 < len(frontmatter["description"]) <= 1024
    assert {path.stem for path in (SKILL / "workflows").glob("*.md")} == {
        "reproduce",
        "design-operator",
        "diagnose",
    }


def markdown_prose(path: Path) -> str:
    return re.sub(
        r"^```[^\n]*\n.*?^```\s*$",
        "",
        path.read_text(encoding="utf-8"),
        flags=re.MULTILINE | re.DOTALL,
    )


def test_internal_markdown_links_resolve() -> None:
    for path in sorted(SKILL.rglob("*.md")):
        for link in re.findall(r"\[[^\]\n]+\]\(([^)\n]+)\)", markdown_prose(path)):
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc:
                continue
            destination = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
            assert destination.is_relative_to(SKILL), (path, link)
            assert destination.is_file(), (path, link)
            if parsed.fragment and destination.suffix == ".md":
                headings = re.findall(r"^#{1,6} (.+)$", markdown_prose(destination), re.MULTILINE)
                anchors = {
                    re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in headings
                }
                assert unquote(parsed.fragment) in anchors, (path, link)


def run_script(
    skill: Path,
    cwd: Path,
    script: str,
    *arguments: str,
    no_site: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    flags = ["-I", "-S"] if no_site else []
    return subprocess.run(
        [sys.executable, *flags, str(skill / "scripts" / f"{script}.py"), *arguments],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=check,
        timeout=30,
    )


def test_recipe_indices_cover_source_and_are_fresh(tmp_path: Path) -> None:
    result = run_script(SKILL, tmp_path, "sync_recipes_index", "--check")
    assert result.stdout.strip() == "Index is fresh: 30 methods / 39 YAMLs"
    index = json.loads((SKILL / "references" / "recipes-index.json").read_text(encoding="utf-8"))
    assert index["method_count"] == len(index["methods"]) == 30
    assert index["recipe_count"] == 39
    paths = {recipe["file"] for entry in index["methods"] for recipe in entry["recipes"]}
    source_paths = {path.relative_to(ROOT).as_posix() for path in ROOT.glob("reproduce/*/*.yaml")}
    assert paths == source_paths and len(paths) == 39
    assert len({entry["paradigm"] for entry in index["methods"]}) == 7
    for entry in index["methods"]:
        assert entry["micro_protocol"]
        assert (
            bool(entry["prepare_data"])
            == (ROOT / "reproduce" / entry["method"] / "prepare_data.py").is_file()
        )


def test_sync_check_reports_stale_index_without_rewriting(tmp_path: Path) -> None:
    copied = tmp_path / "skills" / "miweave"
    shutil.copytree(SKILL, copied)
    shutil.copytree(ROOT / "reproduce", tmp_path / "reproduce")
    (tmp_path / "reproduce" / "__pycache__").mkdir(exist_ok=True)
    registry = tmp_path / "src" / "mi" / "operators" / "registry.py"
    registry.parent.mkdir(parents=True)
    registry.touch()
    fresh = run_script(copied, tmp_path, "sync_recipes_index", "--check")
    assert fresh.stdout.strip() == "Index is fresh: 30 methods / 39 YAMLs"
    output = copied / "references" / "recipes-index.md"
    output.write_text("stale", encoding="utf-8")
    result = run_script(copied, tmp_path, "sync_recipes_index", "--check", check=False)
    assert result.returncode == 1
    assert "Stale: recipes-index.md" in result.stderr
    assert output.read_text(encoding="utf-8") == "stale"
    missing_yaml = run_script(
        copied, tmp_path, "sync_recipes_index", "--check", no_site=True, check=False
    )
    assert missing_yaml.returncode == 1
    assert "Install PyYAML" in missing_yaml.stderr


@pytest.mark.parametrize("source", ["live", "source_ast", "bundled"])
def test_query_subcommands(tmp_path: Path, source: str) -> None:
    skill = SKILL
    if source == "bundled":
        skill = tmp_path / "external" / "miweave"
        shutil.copytree(SKILL, skill)
    workdir = ROOT if source == "live" else tmp_path

    def query(*args: str) -> subprocess.CompletedProcess[str]:
        return run_script(skill, workdir, "query_miweave", *args, no_site=source != "live")

    report = json.loads(query("env").stdout)
    assert report["skill_dir"] == str(skill.resolve())
    assert report["in_miweave_repo"] == (source != "bundled")
    assert report["repo_root"] == (str(ROOT) if source != "bundled" else None)
    assert report["operator_source"] == source
    assert report["mi_importable"] == (source == "live")
    assert report["method_count"] == 30
    assert report["recipe_count"] == 39

    listing = query("operators", "--json")
    operators = json.loads(listing.stdout)
    assert len(operators) == report["operator_count"]
    assert any(item["name"] == "capture_activations" for item in operators)
    if source == "bundled":
        assert "bundled recipe names only" in listing.stderr
        assert 0 < len(operators) < 64
    else:
        assert len(operators) == 64
        filtered = query(
            "operators",
            "--category",
            "observation",
            "--backend",
            "toy",
            "--operation",
            "activation_capture",
            "--search",
            "capture",
            "--json",
        )
        assert {item["name"] for item in json.loads(filtered.stdout)} == {"capture_activations"}

    operator = json.loads(query("operator", "select_units", "--json").stdout)
    assert operator["known"] == (source != "bundled")
    assert operator["source"] == source
    assert any("threshold_mode" in row for row in operator["limitations"])
    assert any("define_intervention" in row for row in operator["limitations"])
    if source == "live":
        assert operator["inputs"] and operator["outputs"]
        assert set(operator["params_model"]["fields"]) == set(operator["allowed_params"])
        assert set(operator["required_params"]) <= set(operator["allowed_params"])
        assert operator["supported_backends"] and operator["implementation_version"]
        assert "required_operations" in operator and "parallel_strategy" in operator
    elif source == "bundled":
        assert "inputs" not in operator and "params_model" not in operator
        example = json.loads(query("operator", "capture_activations", "--json").stdout)
        assert example["known"] and example["source"] == "bundled"

    ports = query("ports", "--consumes", "DatasetView", "--produces", "ActivationSet", "--json")
    assert {item["name"] for item in json.loads(ports.stdout)} == (
        set() if source == "bundled" else {"capture_activations"}
    )
    recipes = query(
        "recipes",
        "--paradigm",
        "behavioral-directions",
        "--operator",
        "build_contrastive_mean_direction",
        "--search",
        "caa",
        "--json",
    )
    [entry] = json.loads(recipes.stdout)
    assert entry["method"] == "caa"
    assert "special_tokens: none" in entry["micro_protocol"]

    limitations = query(
        "limitations", "--operator", "select_units -> define_intervention", "--search", "component"
    )
    assert len(limitations.stdout.splitlines()) == 1
    assert "records:[{record_id,group_values,layers}]" in limitations.stdout
