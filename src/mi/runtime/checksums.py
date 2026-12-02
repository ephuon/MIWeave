from __future__ import annotations

import hashlib
import re
from pathlib import Path

_SHA256 = re.compile(r"^sha256:([0-9a-fA-F]{64})$")


def parse_checksum(value: str) -> tuple[str, str]:
    match = _SHA256.fullmatch(value)
    if match is None:
        if "<replace-" in value:
            raise ValueError("checksum contains an unresolved placeholder")
        algorithm = value.partition(":")[0] or "<missing>"
        if algorithm != "sha256":
            raise ValueError(f"unsupported checksum algorithm: {algorithm}")
        raise ValueError("sha256 checksum must contain exactly 64 hexadecimal digits")
    return "sha256", match.group(1).lower()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_file_checksum(path: Path, declared: str | None) -> str:
    observed = file_sha256(path)
    if declared is None:
        return f"sha256:{observed}"
    _, expected = parse_checksum(declared)
    if observed != expected:
        raise ValueError(
            f"checksum mismatch: expected sha256:{expected}, observed sha256:{observed}"
        )
    return f"sha256:{observed}"
