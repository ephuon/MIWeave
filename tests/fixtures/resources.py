"""Deterministic tiny regression resources; no catalog or orchestration."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records
        ),
        encoding="utf-8",
        newline="\n",
    )


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write an uncompressed NPZ without wall-clock timestamps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        with zipfile.ZipFile(output, mode="w", compression=zipfile.ZIP_STORED) as archive:
            for name in sorted(arrays):
                payload = io.BytesIO()
                np.lib.format.write_array(payload, np.asarray(arrays[name]), allow_pickle=False)
                member = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
                member.compress_type = zipfile.ZIP_STORED
                member.external_attr = 0o600 << 16
                archive.writestr(member, payload.getvalue())


def _write_grokking_checkpoints(root: Path) -> list[dict[str, Any]]:
    try:
        import torch
        from transformer_lens import HookedTransformer, HookedTransformerConfig
    except ImportError as error:
        raise ValueError(
            "post-nine Grokking resource generation requires transformer-lens==2.18.0"
        ) from error

    generator_state = torch.random.get_rng_state()
    torch.manual_seed(23)
    try:
        config = HookedTransformerConfig(
            n_layers=1,
            d_model=32,
            n_ctx=8,
            d_head=16,
            n_heads=2,
            d_mlp=64,
            d_vocab=113,
            d_vocab_out=113,
            act_fn="relu",
            normalization_type=None,
            use_hook_mlp_in=True,
            device="cpu",
            seed=23,
        )
        template = HookedTransformer(config).state_dict()
    finally:
        torch.random.set_rng_state(generator_state)

    rows: list[dict[str, Any]] = []
    for step, scale in ((0, 0.01), (100, 0.02)):
        rng = np.random.default_rng(23 + step)
        arrays = {
            name: rng.normal(0.0, scale, tuple(value.shape)).astype(np.float32)
            for name, value in template.items()
        }
        temporary = root / f".public_reduced_grokking_step_{step:06d}.npz.tmp"
        _write_npz(temporary, arrays)
        digest = sha256_file(temporary)
        filename = f"public_reduced_grokking_step_{step:06d}-{digest[:16]}.npz"
        path = root / filename
        temporary.replace(path)
        rows.append(
            {
                "step": step,
                "source": filename,
                "checksum": f"sha256:{digest}",
            }
        )
    return rows


def _real_fourier_basis(modulus: int) -> np.ndarray:
    values = np.arange(modulus, dtype=np.float64)
    columns = [np.ones(modulus, dtype=np.float64) / np.sqrt(modulus)]
    scale = np.sqrt(2.0 / modulus)
    for frequency in range(1, (modulus + 1) // 2):
        phase = 2.0 * np.pi * frequency * values / modulus
        columns.extend([scale * np.cos(phase), scale * np.sin(phase)])
    basis = np.stack(columns, axis=1)
    if basis.shape != (modulus, modulus):
        raise ValueError("real Fourier basis construction produced the wrong shape")
    return basis


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def context_probe_records():
    records = []
    for index in range(40):
        label = index % 2
        within_class = index // 2
        records.append(
            {
                "example_id": f"context-{index:02d}",
                "prompt": "Evidence: Paris is in France. Question: Is Paris in France?"
                if label
                else "Evidence: Paris is in Germany. Question: Is Paris in France?",
                "knowledge_label": label,
                "split": "test" if within_class < 4 else "train",
                "question_span": [8, 14],
                "task_id": "location",
                "fact_id": f"fact-{index // 2:02d}",
                "scenario": "relevant",
                "irrelevant_evidence_count": 0,
            }
        )
    return records


def example_records(name: str) -> list[dict[str, Any]]:
    return json.loads(Path(__file__).with_name("example_records.json").read_text(encoding="utf-8"))[
        name
    ]


def write_example_records(name: str, path: Path) -> None:
    _write_jsonl(path, example_records(name))


def checkpoint_manifest(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(
        path,
        {
            "schema_version": "mi.checkpoint-series/v1",
            "base_model_fingerprint": "public-reduced-grokking-v1",
            "checkpoints": _write_grokking_checkpoints(path.parent),
        },
    )
    return path


def grokking_resources(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        key: root / name
        for key, name in {
            "model": "architecture.json",
            "data": "addition.jsonl",
            "checkpoints": "checkpoints.json",
            "basis": "basis.npz",
        }.items()
    }
    _write_json(
        paths["model"],
        {
            "schema_version": "mi.transformer_lens_config/v1",
            "n_layers": 1,
            "d_model": 32,
            "n_ctx": 8,
            "d_head": 16,
            "n_heads": 2,
            "d_mlp": 64,
            "d_vocab": 113,
            "act_fn": "relu",
            "normalization_type": None,
            "seed": 23,
        },
    )
    write_example_records("data.l3_grokking_progress_measures_modular_addition", paths["data"])
    checkpoint_manifest(paths["checkpoints"])
    _write_npz(paths["basis"], {"matrix": _real_fourier_basis(113)})
    return paths
