"""Shared paths and headings for the English and Chinese documentation contracts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANGUAGES = ("en", "zh")


def document_path(relative: str, language: str) -> Path:
    path = ROOT / relative
    if language == "zh":
        path = path.with_stem(path.stem + "_ZH")
    return path


def read_document(relative: str, language: str) -> str:
    return document_path(relative, language).read_text(encoding="utf-8")


def heading(language: str, english: str, chinese: str) -> str:
    return chinese if language == "zh" else english
