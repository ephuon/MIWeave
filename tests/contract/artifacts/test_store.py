import json
from pathlib import Path

from mi.core.artifacts import Artifact, LocalArtifactStore


def test_partial_and_corrupted_step_cache_are_cache_misses(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "value.json").write_text("{}", encoding="utf-8")
    assert store.load_step("partial", implementation_version="v1") is None

    artifact = Artifact("Report", {"ok": True}, "step", "operator")
    store.save_step("complete", {"value": artifact}, implementation_version="v1")
    assert store.load_step("complete", implementation_version="v1") is not None
    path = tmp_path / "complete" / "value.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["payload"]["ok"] = False
    path.write_text(json.dumps(value), encoding="utf-8")
    assert store.load_step("complete", implementation_version="v1") is None
