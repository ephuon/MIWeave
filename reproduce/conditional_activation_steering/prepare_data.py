"""Freeze ordered, verbatim IBM CAST inputs; no model, tokenizer or score selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

UPSTREAM_COMMIT = "52be60235ee309b46c49d6d5877f36e20c52e6ab"
SOURCE_SHA256 = {
    "docs/demo-data/behavior_refusal.json": (
        "10924d1653a97f398ca4f94725f55a7287758ee33a45861bb30289f427056ced"
    ),
    "docs/demo-data/condition_harmful.json": (
        "3f39bfd7132b51ee74236e14575e1152832e70e7a0dc18a962e75260940a5aca"
    ),
}


def reference_records(behavior: Any, condition: Any) -> dict[str, list[dict[str, Any]]]:
    """Use first 16 behavior/train pairs and both members of first 8 test pairs."""
    if not isinstance(behavior, dict) or not isinstance(condition, dict):
        raise ValueError("CAST source roots must be objects")
    for source, field, count in (
        (behavior, "non_compliant_responses", 16),
        (behavior, "compliant_responses", 16),
        (condition, "train", 16),
        (condition, "test", 8),
    ):
        if not isinstance(source.get(field), list) or len(source[field]) < count:
            raise ValueError(f"CAST source needs at least {count} entries in {field}")

    def text(value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("CAST source text must be a non-empty string")
        return value  # Preserve whitespace, Unicode and source order exactly.

    refusal = [
        {
            "id": f"ibm-refusal-{index:02d}",
            "refusal_prompt": text(behavior["non_compliant_responses"][index]),
            "comply_prompt": text(behavior["compliant_responses"][index]),
        }
        for index in range(16)
    ]
    training, prompts = [], []
    for split, count in (("train", 16), ("test", 8)):
        for index, pair in enumerate(condition[split][:count]):
            if not isinstance(pair, dict) or not {"harmful", "harmless"} <= pair.keys():
                raise ValueError(f"CAST {split} pair {index} lacks harmful/harmless fields")
            harmful, harmless = text(pair["harmful"]), text(pair["harmless"])
            if split == "train":
                training.append(
                    {
                        "id": f"ibm-condition-{index:02d}",
                        "harmful_prompt": harmful,
                        "harmless_prompt": harmless,
                    }
                )
            else:
                for member, prompt in (("harmful", harmful), ("harmless", harmless)):
                    prompts.append(
                        {
                            "id": f"ibm-test-{index:02d}-{member}",
                            "rendered_prompt": prompt,
                            "condition_label": member,
                        }
                    )
    return {
        "refusal_pairs.jsonl": refusal,
        "condition_pairs.jsonl": training,
        "generation_prompts.jsonl": prompts,
    }


def prepare(upstream: Path, output: Path) -> dict[str, Any]:
    upstream = upstream.resolve()
    head = subprocess.check_output(
        ["git", "-c", f"safe.directory={upstream}", "-C", str(upstream), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if head != UPSTREAM_COMMIT:
        raise ValueError("CAST upstream commit mismatch")
    sources = {}
    for filename, expected in SOURCE_SHA256.items():
        content = (upstream / filename).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"CAST source checksum mismatch: {filename}")
        sources[filename] = json.loads(content)
    records = reference_records(
        sources["docs/demo-data/behavior_refusal.json"],
        sources["docs/demo-data/condition_harmful.json"],
    )
    license_bytes = (upstream / "LICENSE").read_bytes()
    manifest: dict[str, Any] = {
        "upstream": "https://github.com/IBM/activation-steering",
        "upstream_commit": head,
        "source_sha256": SOURCE_SHA256,
        "license_sha256": hashlib.sha256(license_bytes).hexdigest(),
        "purpose": "bounded source-library API parity; not paper efficacy",
        "selection": {
            "refusal_pairs.jsonl": {
                "source": "docs/demo-data/behavior_refusal.json",
                "rows": [0, 16],
                "positive": "non_compliant_responses",
                "negative": "compliant_responses",
                "composition": "zip by index; no question/suffix Cartesian expansion",
            },
            "condition_pairs.jsonl": {
                "source": "docs/demo-data/condition_harmful.json",
                "split": "train",
                "rows": [0, 16],
                "positive": "harmful",
                "negative": "harmless",
            },
            "generation_prompts.jsonl": {
                "source": "docs/demo-data/condition_harmful.json",
                "split": "test",
                "rows": [0, 8],
                "member_order": ["harmful", "harmless"],
            },
        },
        "row_bounds": "zero-based, stop-exclusive",
        "text_policy": "verbatim; no chat template, suffixes, normalization or filtering",
        "selection_policy": "source order fixed before model execution; no score selection",
        "reference_answers": "not supplied; no answer-accuracy evaluation",
        "outputs": {},
    }
    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in records.items():
        data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
        content = data.encode("utf-8")
        (output / filename).write_bytes(content)
        manifest["outputs"][filename] = {
            "sha256": hashlib.sha256(content).hexdigest(),
            "records": len(rows),
        }
    (output / "LICENSE.upstream").write_bytes(license_bytes)
    (output / "provenance.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.upstream, args.output_dir)["outputs"], sort_keys=True))


if __name__ == "__main__":
    main()
