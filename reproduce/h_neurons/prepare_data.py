from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

SOURCE_COMMIT = "53aff9e0b4cb6f83d3285cd46006b2e001dae30a"
SOURCE_TREE = "5ad31b74f4d2f911df47894fa323a11440705213"
MODEL_SOURCE = "meta-llama/Meta-Llama-3.1-8B-Instruct"
MODEL_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
SOURCE_HASHES = {
    "scripts/extract_activations.py": (
        "10514eda92e1d48c8da77226eaddaf2046897a5e0f4648e11570e499cfcc6a3d"
    ),
    "scripts/classifier.py": ("a0944756c9d5966ef8355d27f4a1e989af98273693f9aaf3edd66546dc15c9ec"),
    "scripts/intervene_model.py": (
        "7e39435533eaef7fc55a707967b792fa630e17e2714cd3f65ab730f1515142ea"
    ),
    "data/examples/Llama33_TriviaQA_answer_tokens_train.jsonl": (
        "d6d260c9c6e6d771e2fee17c36f906da09031f954cb4ecd846d7d7b8bba4a677"
    ),
    "data/examples/Llama33_TriviaQA_train_qids.json": (
        "4668dc98f8fb5848d461f868eea012133b728d2dbe590dc31bc334786bfec904"
    ),
    "data/examples/Llama33_TriviaQA_answer_tokens_test.jsonl": (
        "1a60324d5acaf06b1ca4ffa0b2fca5c316afd4fa89ab29a3f7c5c1f90891f01b"
    ),
    "data/examples/Llama33_TriviaQA_test_qids.json": (
        "c143dcbcd3cb19682acfab0b0d7afaa373db095ec0f71ed3242258edea54368e"
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("mi_fixed_h_neurons_extract", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load fixed source: {path}")
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def rows(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    offset = 0
    while offset < len(text):
        while offset < len(text) and text[offset].isspace():
            offset += 1
        if offset == len(text):
            break
        value, offset = decoder.raw_decode(text, offset)
        if not isinstance(value, dict) or len(value) != 1:
            raise ValueError(f"invalid upstream answer-token row: {path}")
        qid, record = next(iter(value.items()))
        if qid in result or not isinstance(record, dict):
            raise ValueError(f"duplicate or invalid upstream question ID: {qid}")
        result[qid] = record
    return result


def write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            for value in values
        ),
        encoding="utf-8",
    )


def prepare(source: Path, model: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    observed = {name: sha256(source / name) for name in SOURCE_HASHES}
    if observed != SOURCE_HASHES:
        raise ValueError("fixed H-Neurons source checksum mismatch")
    extract = module(source / "scripts/extract_activations.py")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    selected: list[dict[str, Any]] = []
    selection: dict[str, list[str]] = {}
    for split, per_class in (("train", 8), ("test", 2)):
        source_rows = rows(source / f"data/examples/Llama33_TriviaQA_answer_tokens_{split}.jsonl")
        ids = json.loads((source / f"data/examples/Llama33_TriviaQA_{split}_qids.json").read_text())
        chosen: list[str] = []
        for label, source_ids in (("faithful", ids["t"]), ("hallucinated", ids["f"])):
            class_count = 0
            for qid in source_ids:
                value = source_rows.get(qid)
                if value is None:
                    raise ValueError(f"selected question absent from upstream records: {qid}")
                messages = [
                    {"role": "user", "content": value["question"]},
                    {"role": "assistant", "content": value["response"]},
                ]
                input_ids = tokenizer.apply_chat_template(
                    messages, return_tensors="pt", add_generation_prompt=False
                )
                regions = extract.get_region_indices(
                    input_ids,
                    tokenizer,
                    value["question"],
                    value["response"],
                    value["answer_tokens"],
                )
                answer = regions["answer_tokens"]
                if answer is None:
                    continue
                if not (0 <= answer[0] < answer[1] <= input_ids.shape[1]):
                    raise ValueError(f"invalid fixed-source answer region: {qid}")
                chosen.append(qid)
                selected.append(
                    {
                        "id": f"{split}:{qid}",
                        "question_id": qid,
                        "input": value["question"],
                        "input_ids": [int(item) for item in input_ids[0].tolist()],
                        "answer_span": [int(answer[0]), int(answer[1])],
                        "response": value["response"],
                        "source_answer_tokens": value["answer_tokens"],
                        "probe_class": label,
                        "split": split,
                    }
                )
                class_count += 1
                if class_count == per_class:
                    break
            if class_count != per_class:
                raise ValueError(f"only {class_count} eligible {split}/{label} records")
        selection[split] = chosen
    manifest = {
        "schema_version": "h-neurons-genuine-reduced-protocol/v1",
        "source": {"commit": SOURCE_COMMIT, "tree": SOURCE_TREE, "files": SOURCE_HASHES},
        "model": {"source": MODEL_SOURCE, "revision": MODEL_REVISION},
        "selection": selection,
        "layers": [0, 1, 2, 3],
        "classifier": {
            "mode": "3-vs-1",
            "penalty": "l1",
            "C": 1.0,
            "solver": "liblinear",
            "max_iter": 1000,
            "random_state": 42,
        },
    }
    return selected, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    values, manifest = prepare(args.source, args.model)
    write_jsonl(args.records, values)
    manifest["resources"] = {"records_sha256": sha256(args.records)}
    args.protocol.parent.mkdir(parents=True, exist_ok=True)
    args.protocol.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
