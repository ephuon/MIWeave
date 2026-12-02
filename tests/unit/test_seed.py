from pathlib import Path

from mi.core.artifacts import LocalArtifactStore
from mi.runtime.context import ExecutionContext


def test_record_seed_is_stable_and_record_specific(tmp_path: Path) -> None:
    context = ExecutionContext(
        Path("x.yaml"),
        model=None,  # type: ignore[arg-type]
        tokenizer=None,  # type: ignore[arg-type]
        datasets={},
        assets={},
        seed=42,
        cache_dir=tmp_path,
        output_dir=tmp_path,
        artifact_store=LocalArtifactStore(tmp_path),
    )
    assert context.seed_for("step", "a", 0) == context.seed_for("step", "a", 0)
    assert context.seed_for("step", "a", 0) != context.seed_for("step", "b", 0)
