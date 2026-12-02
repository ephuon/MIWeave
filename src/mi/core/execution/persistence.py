from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from mi.core.artifacts import (
    Artifact,
)
from mi.runtime.context import ExecutionContext


def _persist_run(
    context: ExecutionContext,
    *,
    run_id: str,
    selected: dict[str, Artifact],
    manifest: dict[str, Any],
) -> Path:
    temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=context.output_dir))
    target = context.output_dir / run_id
    try:
        output_dir = temporary / "outputs"
        output_dir.mkdir()
        for index, artifact in enumerate(selected.values()):
            final_path = target / "outputs" / f"{index:03d}.json"
            artifact.storage_location = str(final_path)
            (output_dir / f"{index:03d}.json").write_text(
                json.dumps(
                    artifact.to_dict(),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
        manifest["outputs"] = {name: artifact.to_dict() for name, artifact in selected.items()}
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        for attempt in range(5):
            try:
                os.rename(temporary, target)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return target / "manifest.json"
