"""Check the metadata and license in the actual built release archives."""

from __future__ import annotations

import sys
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def check_metadata(raw: bytes) -> None:
    metadata = BytesParser().parsebytes(raw)
    assert metadata["Name"] == "miweave"
    assert metadata["Version"] == PROJECT["version"]
    assert metadata["Requires-Python"] == ">=3.11"
    assert metadata["Description-Content-Type"] == "text/markdown"
    assert metadata["License-Expression"] == "MIT"
    assert metadata.get_all("License-File") == ["LICENSE"]
    # These must constrain ordinary installs, not only the reference CI environment.
    requirements = metadata.get_all("Requires-Dist", [])
    assert "numpy<2,>=1.26" in requirements
    assert "pyarrow<26,>=14" in requirements
    description = metadata.get_payload(decode=True)
    assert description is not None
    # Wheel metadata can use CRLF on Windows; compare the same UTF-8 Markdown text.
    readme = (ROOT / "README.md").read_text(encoding="utf-8").strip()
    assert description.decode("utf-8").replace("\r\n", "\n").strip() == readme
    assert "Repository, https://github.com/ephuon/MIWeave" in metadata.get_all("Project-URL", [])


def main(directory: Path) -> None:
    wheels = list(directory.glob("*.whl"))
    sdists = list(directory.glob("*.tar.gz"))
    assert len(wheels) == len(sdists) == 1, "expected one wheel and one sdist"
    with zipfile.ZipFile(wheels[0]) as archive:
        names = archive.namelist()
        metadata_path = next(name for name in names if name.endswith(".dist-info/METADATA"))
        check_metadata(archive.read(metadata_path))
        license_path = next(name for name in names if name.endswith(".dist-info/licenses/LICENSE"))
        assert archive.read(license_path) == (ROOT / "LICENSE").read_bytes()
        entry_points = next(name for name in names if name.endswith(".dist-info/entry_points.txt"))
        assert b"mi = mi.cli:main" in archive.read(entry_points)
        assert "mi/__init__.py" in names
        for asset in ("inspector.js", "inspector.css"):
            assert f"mi/webui/assets/{asset}" in names
        assert not any(name.startswith((".l3-submissions/", "outputs/", "runs/")) for name in names)
    with tarfile.open(sdists[0]) as archive:
        prefix = archive.getnames()[0].split("/", maxsplit=1)[0]
        metadata_file = archive.extractfile(f"{prefix}/PKG-INFO")
        assert metadata_file is not None
        check_metadata(metadata_file.read())
        for name in (
            "README.md", "LICENSE", "pyproject.toml", "src/mi/__init__.py",
            "src/mi/webui/assets/inspector.js", "src/mi/webui/assets/inspector.css",
        ):
            assert archive.getmember(f"{prefix}/{name}").isfile()
    print("Wheel and sdist metadata, README, MIT license, and CLI entry point are valid.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
