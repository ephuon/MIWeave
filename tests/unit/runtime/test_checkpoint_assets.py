from pathlib import Path

from mi.core.schema import AssetConfig
from mi.runtime.assets import load_asset
from tests.fixtures.resources import checkpoint_manifest, sha256_file


def test_generated_grokking_manifest_locks_and_resolves_checkpoint_sidecars(
    tmp_path: Path,
) -> None:
    path = checkpoint_manifest(tmp_path / "checkpoints.json")
    entry = {"path": str(path), "sha256": sha256_file(path)}
    config = AssetConfig.model_validate(
        {
            "source": entry["path"],
            "checksum": f"sha256:{entry['sha256']}",
            "revision": entry.get("revision"),
            "kind": "CheckpointSeriesManifest",
        },
        strict=True,
    )

    asset = load_asset("mainline_checkpoints", config, entry["path"])

    assert len(asset.payload["checkpoints"]) == 2
    assert all(Path(item["source"]).is_absolute() for item in asset.payload["checkpoints"])
    assert all(Path(item["source"]).is_file() for item in asset.payload["checkpoints"])
