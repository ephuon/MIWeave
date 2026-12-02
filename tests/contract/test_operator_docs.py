import json
import re
from pathlib import Path

import pytest
import yaml
from pydantic_core import to_jsonable_python

from mi.core.schema import ExperimentConfig
from mi.core.validation import static_validate
from mi.operators.registry import build_default_registry
from tests.helpers.documentation import LANGUAGES, document_path, heading


@pytest.mark.parametrize("language", LANGUAGES)
def test_registered_operator_names_and_ports_are_documented(language: str) -> None:
    root = Path(__file__).parents[2] / "docs" / "operators"
    registry = build_default_registry()
    for name in registry.names():
        matches = list(root.glob(f"*/{name.replace('.', '_')}.md"))
        assert len(matches) == 1, f"missing or ambiguous operator document for {name}"
        path = document_path(matches[0].relative_to(ROOT).as_posix(), language)
        assert path.is_file(), f"missing operator document for {name}"
        document = path.read_text(encoding="utf-8")
        assert f"`{name}`" in document
        definition = registry.get(name)
        assert definition is not None
        for port in set(definition.inputs) | set(definition.outputs):
            assert port in document, f"{name} does not document port {port}"


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = build_default_registry()


def _document(name: str, language: str) -> tuple[Path, str]:
    path = next((ROOT / "docs/operators").glob(f"*/{name.replace('.', '_')}.md"))
    path = document_path(path.relative_to(ROOT).as_posix(), language)
    return path, path.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", REGISTRY.names())
@pytest.mark.parametrize("language", LANGUAGES)
def test_operator_parameter_tables_cover_current_fields_and_defaults(
    name: str, language: str,
) -> None:
    _path, document = _document(name, language)
    definition = REGISTRY.get(name)
    assert definition is not None
    section = document.split(heading(language, "## Common Parameters\n", "## 常用参数\n"), 1)[1]
    section = section.split("\n## ", 1)[0].split("\n### ", 1)[0]
    rows = re.findall(r"^\| `([^`]+)` \| (.*?) \| (.*?) \| (.*?) \|$", section, re.MULTILINE)
    assert len(rows) == len({row[0] for row in rows}), "duplicate parameter definition"
    table = {row[0]: row for row in rows}
    assert set(table) == set(definition.params_model.model_fields)
    for field, item in definition.params_model.model_fields.items():
        if item.is_required():
            expected = heading(language, "Required", "必填")
        else:
            default = to_jsonable_python(item.get_default(call_default_factory=True))
            encoded = json.dumps(default, ensure_ascii=False, separators=(",", ":"))
            encoded = encoded.replace("|", "\\|")
            expected = f"`{encoded}`"
        assert table[field][2] == expected, f"{name}.{field} has a stale default"
        assert table[field][1] and table[field][3]


@pytest.mark.parametrize("name", REGISTRY.names())
@pytest.mark.parametrize("language", LANGUAGES)
def test_minimal_operator_example_connects_in_its_declared_configuration(
    name: str, language: str,
) -> None:
    path, document = _document(name, language)
    label = heading(language, "complete example configuration", "完整示例配置")
    link = re.search(rf"\[{label}\]\(([^)]+)\)", document)
    example = re.search(r"<!-- operator-example -->\n```yaml\n(.*?)```", document, re.DOTALL)
    assert link is not None and example is not None
    source = (path.parent / link.group(1)).resolve()
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    snippet = yaml.safe_load(example.group(1))
    assert len(snippet) == 1 and snippet[0]["operator"] == name
    position = next(i for i, step in enumerate(raw["steps"]) if step["id"] == snippet[0]["id"])
    raw["steps"][position] = snippet[0]
    config = ExperimentConfig.model_validate(raw, strict=True)
    assert not static_validate(config, REGISTRY, config_path=source)


@pytest.mark.parametrize("name", REGISTRY.names())
@pytest.mark.parametrize("language", LANGUAGES)
def test_operator_minimal_contract_precedes_advanced_material(name: str, language: str) -> None:
    _path, document = _document(name, language)
    titles = [
        ("## Minimal Usage", "## 最小用法"),
        ("## Inputs and Outputs", "## 输入与输出"),
        ("## Model Effects", "## 模型影响"),
        ("## Common Parameters", "## 常用参数"),
        ("## Advanced Usage (Usually Not Needed)", "## 高级用法（一般情况不需要）"),
    ]
    sections = [heading(language, english, chinese) for english, chinese in titles]
    positions = [document.index(section) for section in sections]
    assert positions == sorted(positions)
    main = document[:positions[-1]]
    definition = REGISTRY.get(name)
    assert definition is not None
    for port in set(definition.inputs) | set(definition.outputs):
        assert f"| `{port}` |" in main
