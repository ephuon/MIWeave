"""Keep the bilingual user-documentation tree navigable and technically aligned."""

from __future__ import annotations

import ast
import json
import re
import tomllib
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
import yaml

from tests.helpers.documentation import ROOT

FENCES = re.compile(r"^```([^\n]*)\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
LINKS = re.compile(r"\[[^\]\n]+\]\(([^)\n]+)\)")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
PINNED_HASH = re.compile(r"(?<![0-9a-fA-F])(?:[0-9a-fA-F]{64}|[0-9a-fA-F]{40})(?![0-9a-fA-F])")
STEP_PLACEHOLDER = re.compile(r"\$steps\.<id>\.<[^>]+>")


def _user_documents() -> list[Path]:
    paths = [
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "examples/quickstart/README.md",
        ROOT / "scripts/README.md",
        ROOT / "reproduce/README.md",
        *(ROOT / "docs").glob("*.md"),
        *(ROOT / "docs/operators").rglob("*.md"),
        *(ROOT / "reproduce").glob("*/README*.md"),
    ]
    return sorted(path for path in paths if not path.stem.endswith("_ZH"))


DOCUMENTS = _user_documents()


def _chinese(path: Path) -> Path:
    return path.with_stem(path.stem + "_ZH")


def _outside_fences(text: str) -> str:
    return FENCES.sub("", text)


def _anchors(text: str) -> set[str]:
    anchors = set(re.findall(r'<a\s+(?:id|name)="([^"]+)"', text))
    counts: Counter[str] = Counter()
    for title in re.findall(r"^#{1,6} (.+)$", _outside_fences(text), re.MULTILINE):
        title = re.sub(r"<[^>]*>", "", title)
        base = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        count = counts[base]
        counts[base] += 1
        anchors.add(f"{base}-{count}" if count else base)
    return anchors


def _external_links(text: str) -> Counter[str]:
    return Counter(target for target in LINKS.findall(text) if urlsplit(target).scheme)


def _example_contract(language: str, code: str) -> str | None:
    """Compare executable content while allowing localized comments and diagrams."""
    if language == "text":
        return None
    if language == "python":
        return ast.dump(ast.parse(code))
    if language == "yaml":
        return yaml.serialize_all(yaml.compose_all(code))
    # Shell commands and JSON sample values must remain identical.
    return code


def _english_example_text(language: str, code: str) -> str:
    """Exclude only text data explicitly tagged as a Chinese/Japanese sample."""
    if language != "json" or not HAN.search(code):
        return code
    try:
        value = json.loads(code)
        records = value if isinstance(value, list) else [value]
    except json.JSONDecodeError:
        records = [json.loads(line) for line in code.splitlines() if line.strip()]
    checked = []
    for record in records:
        if (
            isinstance(record, dict)
            and record.get("language") in {"zh", "ja"}
            and isinstance(record.get("text"), str)
        ):
            record = {key: value for key, value in record.items() if key != "text"}
        checked.append(record)
    return json.dumps(checked, ensure_ascii=False)


def _assert_chinese_explanation(text: str) -> None:
    # Model names, parameter names, and protocol identifiers may remain English;
    # a recipe description or prose paragraph must still contain Chinese prose.
    prose = re.sub(r"`[^`\n]+`", "", text)
    prose = LINKS.sub("", prose)
    assert HAN.search(prose), f"missing Chinese explanation: {text.strip()}"


def _assert_english_placeholders(text: str) -> None:
    for inline in re.findall(r"`([^`\n]+)`", _outside_fences(text)):
        for value in re.findall(r"<([^<>\n]+)>", inline):
            assert value.isascii(), f"non-English placeholder identifier: {inline}"
        if inline.startswith("label_space:[") and "..." in inline:
            assert inline == "label_space:[labels...]", inline


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_user_document_has_aligned_language_pair(path: Path) -> None:
    chinese_path = _chinese(path)
    assert chinese_path.is_file(), f"missing Chinese counterpart: {chinese_path}"
    english = path.read_text(encoding="utf-8")
    chinese = chinese_path.read_text(encoding="utf-8")
    navigation = f"[English]({path.name}) | [中文]({chinese_path.name})"
    for text in (english, chinese):
        assert text.splitlines()[2] == navigation
    english_blocks = FENCES.findall(english)
    chinese_blocks = FENCES.findall(chinese)
    assert [language for language, _ in english_blocks] == [
        language for language, _ in chinese_blocks
    ], "code block counts or languages differ"
    for (language, en_code), (_, zh_code) in zip(english_blocks, chinese_blocks, strict=True):
        assert _example_contract(language, en_code) == _example_contract(language, zh_code), (
            f"{language} executable code or sample data differs"
        )
        assert not HAN.search(_english_example_text(language, en_code)), (
            f"untranslated English explanation or placeholder in {language} block"
        )
    levels = r"^(#{1,6}) "
    assert re.findall(levels, _outside_fences(english), re.MULTILINE) == re.findall(
        levels, _outside_fences(chinese), re.MULTILINE
    ), "section hierarchies differ"
    assert _external_links(english) == _external_links(chinese), "external sources differ"
    assert Counter(PINNED_HASH.findall(english)) == Counter(PINNED_HASH.findall(chinese)), (
        "pinned commit, model revision, or checksum differs"
    )
    english_references = Counter(STEP_PLACEHOLDER.findall(english))
    assert english_references == Counter(STEP_PLACEHOLDER.findall(chinese)), (
        "step-output placeholder identifiers differ"
    )
    _assert_english_placeholders(chinese)
    prose = _outside_fences(english).replace(navigation, "")
    prose = prose.replace("English | 中文", "")
    assert not HAN.search(prose), "untranslated English prose or inline placeholder"


METHOD_DOCUMENTS = sorted((ROOT / "reproduce").glob("*/README_ZH.md"))


@pytest.mark.parametrize("path", METHOD_DOCUMENTS, ids=lambda path: path.parent.name)
def test_chinese_method_recipe_and_resource_descriptions_are_translated(path: Path) -> None:
    document = path.read_text(encoding="utf-8")
    recipes = re.findall(r"^## `[^`]+\.yaml`\n(.*?)(?=^## |\Z)", document, re.MULTILINE | re.DOTALL)
    assert recipes, f"no recipe descriptions found: {path}"
    for recipe in recipes:
        _assert_chinese_explanation(recipe.split("```", 1)[0])
    sources = re.findall(
        r"^### 资源来源\n(.*?)(?=^#{1,3} |\Z)", document, re.MULTILINE | re.DOTALL,
    )
    assert sources, f"no resource descriptions found: {path}"
    for source in sources:
        entries = [line[2:] for line in source.splitlines() if line.startswith("- ")]
        assert entries, f"empty resource source section: {path}"
        for entry in entries:
            _assert_chinese_explanation(entry.split("：", 1)[0])


def test_safety_neuron_chinese_method_section_is_fully_translated() -> None:
    document = (ROOT / "reproduce/safety_neuron/README_ZH.md").read_text(encoding="utf-8")
    for title in ("### SafetyNeuron 复现", "## 所需数据", "## 覆盖范围"):
        assert title in document
    body = _outside_fences(document.split("### SafetyNeuron 复现", 1)[1])
    body = re.sub(r"^#{1,6} .*", "", body, flags=re.MULTILINE)
    for unit in re.split(r"\n\s*\n|\n(?=\d+\. )", body):
        if unit.strip():
            _assert_chinese_explanation(unit)


@pytest.mark.parametrize("text", [
    "Reproduce the fixed repository method at commit `" + "a" * 40 + "`.",
    "OpenAI GPT-2 XL snapshot loaded through Transformers",
    "SFT and DPO must share the same tokenizer fingerprint.",
])
def test_chinese_explanation_check_rejects_untranslated_paragraphs(text: str) -> None:
    with pytest.raises(AssertionError, match="missing Chinese explanation"):
        _assert_chinese_explanation(text)


def test_chinese_explanation_check_allows_technical_names() -> None:
    _assert_chinese_explanation("采用 canonical 协议和 `dtype: float32`，使用 Meta Llama 模型。")


@pytest.mark.parametrize("placeholder", [
    "$steps.<id>.<端口>", "$steps.<id>.<输出端口>",
    "reproduce/<方法>/README_ZH.md", "src/<类别>/<算子>/params.py",
    "sha256:<64位十六进制摘要>", "label_space:[标签...]",
])
def test_placeholder_check_rejects_localized_identifiers(placeholder: str) -> None:
    with pytest.raises(AssertionError):
        _assert_english_placeholders(f"说明：`{placeholder}`。")


def test_placeholder_check_allows_english_identifiers_and_chinese_explanations() -> None:
    _assert_english_placeholders(
        "输出为 `$steps.<id>.<port>`；路径为 `reproduce/<method>/README_ZH.md`；"
        "摘要为 `sha256:<64 hexadecimal digits>`，表示 64 位十六进制摘要；"
        "分类标签为 `label_space:[labels...]`。"
    )


def test_pinned_hash_comparison_detects_missing_versions_and_duplicate_occurrences() -> None:
    commit, checksum = "a" * 40, "b" * 64
    original = f"commit {commit}; revision {commit}; checksum {checksum}"
    translated = f"提交 `{commit}`；revision `{commit}`；checksum `{checksum}`"
    expected = Counter(PINNED_HASH.findall(original))
    assert expected == Counter(PINNED_HASH.findall(translated))
    assert expected != Counter(PINNED_HASH.findall(translated.replace(commit, "", 1)))
    assert expected != Counter(PINNED_HASH.findall(translated.replace(checksum, "")))


@pytest.mark.parametrize("language, english, chinese, equivalent", [
    ("python", "x = 1  # Value\n", "x = 1  # 数值\n", True),
    ("python", 'x = "original"\n', 'x = "changed"\n', False),
    ("yaml", "value: 1  # Value\n", "value: 1  # 数值\n", True),
    ("yaml", "value: 1\n", "value: 2\n", False),
    ("yaml", 'value: "1"\n', "value: 1\n", False),
    ("yaml", '"1": value\n', "1: value\n", False),
    ("bash", "mi run experiment.yaml\n", "mi inspect experiment.yaml\n", False),
    ("json", '{"text":"中文样本"}', '{"text":"translated sample"}', False),
    ("text", "→ refine across prompts\n", "→ 跨提示细化\n", True),
])
def test_example_contract_preserves_behavior_while_allowing_translation(
    language: str, english: str, chinese: str, equivalent: bool,
) -> None:
    matches = _example_contract(language, english) == _example_contract(language, chinese)
    assert matches == equivalent


@pytest.mark.parametrize("language, code, untranslated", [
    ("python", "x = 1  # 换成实际值\n", True),
    ("yaml", "position_embeddings: omit  # 加位置嵌入\n", True),
    ("bash", "download --revision <40位commit>\n", True),
    ("text", "→ 逐 prompt 粗筛\n", True),
    ("python", 'hint = "换成实际路径"\n', True),
    ("json", '{"text":"中文样本","language":"zh"}', False),
    ("json", '{"text":"中文样本","language":"en"}', True),
    ("json", '{"id":"中文说明","text":"中文样本","language":"zh"}', True),
])
def test_english_example_check_distinguishes_explanations_from_language_data(
    language: str, code: str, untranslated: bool,
) -> None:
    assert bool(HAN.search(_english_example_text(language, code))) == untranslated


ALL_DOCUMENTS = [p for path in DOCUMENTS for p in (path, _chinese(path))]


@pytest.mark.parametrize("path", ALL_DOCUMENTS, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_user_document_links_resolve_in_the_same_language(path: Path) -> None:
    text = _outside_fences(path.read_text(encoding="utf-8"))
    counterpart = path.with_stem(path.stem.removesuffix("_ZH")) if path.stem.endswith(
        "_ZH"
    ) else _chinese(path)
    user_paths = set(ALL_DOCUMENTS)
    for target in LINKS.findall(text):
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc:
            continue
        destination = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
        assert destination.is_file(), f"{path}: missing target {target}"
        if destination in user_paths and destination != counterpart:
            assert destination.stem.endswith("_ZH") == path.stem.endswith("_ZH"), (
                f"{path}: cross-language link {target}"
            )
        if parsed.fragment and destination.suffix == ".md":
            assert unquote(parsed.fragment) in _anchors(destination.read_text(encoding="utf-8")), (
                f"{path}: missing anchor {target}"
            )


def test_language_naming_and_public_documentation_entrypoint() -> None:
    assert "README_zh.md" not in {path.name for path in ROOT.iterdir()}
    for path in ALL_DOCUMENTS:
        assert "README_zh.md" not in path.read_text(encoding="utf-8")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["urls"]["Documentation"] == (
        "https://github.com/ephuon/MIWeave/blob/main/docs/README.md"
    )
