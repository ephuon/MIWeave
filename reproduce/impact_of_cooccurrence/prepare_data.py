from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

IMPACT_NOTEBOOK_PATH = (
    "impact/analysis/analysis_codes/cooccurrence/impact_of_cooccurrence_lama_trex.ipynb"
)

MODEL_SOURCE = "EleutherAI/gpt-neo-125m"
MODEL_REVISION = "21def0189f5705e2521767faed922f1f15e7d7db"
KNOWLEDGE_PROBING_COMMIT = "bdbe85bbf4ed37b646619e6802167f7439b83991"
KNOWLEDGE_PROBING_TREE = "74e16ea924a616bd6a50bdc1f354434550101bc9"
IMPACT_COMMIT = "23ddb2cc6e9ec75a9f9e6cd70e37a71452ed7154"
IMPACT_TREE = "1d845915fff064f890dfe0399d7724dc2c948f51"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_SHA256 = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
TEST_SHA256 = "082e19722c3a5ed1a306bb83279a6237295983c74a189837c66c09b3caed3c11"
ALL_SHA256 = "7efcfcae3301cf2db3f10e320a67238186f5413dca5e1d41347e8d47ea2f9729"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    if sha256(path) != expected_sha256:
        raise ValueError(f"source checksum mismatch: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError(f"expected a JSON record list: {path}")
    return value


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


def select_facts(
    records: list[dict[str, Any]], tokenizer: Any, *, count: int, max_length: int
) -> list[dict[str, Any]]:
    by_relation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for source_index, record in enumerate(records):
        required = ("uid", "subj", "rel_id", "output", "truncated_input")
        if any(not isinstance(record.get(field), str) or not record[field] for field in required):
            raise ValueError(f"invalid LAMA-TREx record at source index {source_index}")
        uid = record["uid"]
        if uid in seen:
            raise ValueError(f"duplicate source UID: {uid}")
        seen.add(uid)
        gold_ids = tokenizer.encode(f" {record['output']}", add_special_tokens=False)
        prompt_ids = tokenizer.encode(f" {record['truncated_input']}", add_special_tokens=False)
        if len(gold_ids) == 1 and prompt_ids and len(prompt_ids) + 1 <= max_length:
            by_relation[record["rel_id"]].append(
                {
                    "uid": uid,
                    "source_index": source_index,
                    "subj": record["subj"],
                    "rel_id": record["rel_id"],
                    "output": record["output"],
                    "truncated_input": record["truncated_input"],
                }
            )

    relations = sorted(by_relation)
    selected: list[dict[str, Any]] = []
    round_index = 0
    while len(selected) < count:
        added = False
        for relation in relations:
            values = by_relation[relation]
            if round_index < len(values):
                selected.append(values[round_index])
                added = True
                if len(selected) == count:
                    break
        if not added:
            raise ValueError(f"only {len(selected)} eligible facts; expected {count}")
        round_index += 1
    return selected


def export_corpus(parquet: Path, *, count: int) -> list[dict[str, Any]]:
    if sha256(parquet) != WIKITEXT_SHA256:
        raise ValueError("WikiText parquet checksum mismatch")
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("corpus preparation requires miweave[resources]") from error
    table = pq.read_table(parquet, columns=["text"])
    result: list[dict[str, Any]] = []
    for source_row, text in enumerate(table.column("text").to_pylist()):
        if isinstance(text, str) and text.strip():
            result.append(
                {"id": f"wikitext-train-{source_row}", "source_row": source_row, "text": text}
            )
            if len(result) == count:
                break
    if len(result) != count:
        raise ValueError(f"only {len(result)} non-empty WikiText rows; expected {count}")
    return result


def write_resource(resource_id: str, destination: Path, sources: list[Path]) -> None:
    if resource_id == "data.l3_impact_of_cooccurrence_facts":
        if len(sources) != 2:
            raise ValueError("facts require fixed test.json and model snapshot")
        records = load_json(sources[0], TEST_SHA256)
        tokenizer = AutoTokenizer.from_pretrained(sources[1], local_files_only=True)
        write_jsonl(destination, select_facts(records, tokenizer, count=256, max_length=128))
        return
    if resource_id == "data.l3_impact_of_cooccurrence_all_facts":
        if len(sources) != 1:
            raise ValueError("all_facts requires fixed all.json")
        write_jsonl(destination, load_json(sources[0], ALL_SHA256))
        return
    if resource_id == "data.l3_impact_of_cooccurrence_wikitext":
        if len(sources) != 1:
            raise ValueError("WikiText export requires one fixed parquet")
        write_jsonl(destination, export_corpus(sources[0], count=10000))
        return
    if resource_id == "asset.l3_impact_of_cooccurrence_protocol":
        if len(sources) != 3:
            raise ValueError("protocol requires facts, all_facts, and corpus")
        facts = [json.loads(line) for line in sources[0].read_text().splitlines()]
        corpus = [json.loads(line) for line in sources[2].read_text().splitlines()]
        manifest = {
            "schema_version": "impact-of-cooccurrence-protocol/v1",
            "impact_source": {"commit": IMPACT_COMMIT, "tree": IMPACT_TREE},
            "knowledge_probing_source": {
                "commit": KNOWLEDGE_PROBING_COMMIT,
                "tree": KNOWLEDGE_PROBING_TREE,
            },
            "model": {"source": MODEL_SOURCE, "revision": MODEL_REVISION},
            "tokenizer": {"source": MODEL_SOURCE, "revision": MODEL_REVISION},
            "lama_trex": {"test_sha256": TEST_SHA256, "all_sha256": ALL_SHA256},
            "wikitext": {
                "revision": WIKITEXT_REVISION,
                "parquet_sha256": WIKITEXT_SHA256,
            },
            "source_files": {
                IMPACT_NOTEBOOK_PATH: (
                    "975fed9badae2e6fbbddc53371c1f4d16cd44bd432d899575fa3f89157727fa1"
                ),
                "impact/src/utils/text_processing.py": (
                    "46540b06948ec484e84346583060e904a951e70f0241cb13b86c4ed539948c30"
                ),
                "impact/src/utils/cooccurrence_matrix.py": (
                    "d5219475fc572192ef4a09d78e2c65c44db82666e58f01e46615336a4f3d0ccb"
                ),
                "knowledge_probing/src/utils/clm/dataset.py": (
                    "b4a4ebc61269068bbd676b222561f295b6fc2b6c973d84e721d5edc0c15e6b7a"
                ),
                "knowledge_probing/src/utils/common/evaluation.py": (
                    "2595f99319e7f96c01b24f76c67989d60e3ded4c8cef72a55fdd3628b96361c8"
                ),
            },
            "selection": {
                "method": "single-token-round-robin-by-relation-v1",
                "fact_count": len(facts),
                "max_length": 128,
                "uids": [record["uid"] for record in facts],
                "source_indexes": [record["source_index"] for record in facts],
            },
            "corpus": {
                "method": "first-nonempty-source-order-v1",
                "document_count": len(corpus),
                "source_rows": [record["source_row"] for record in corpus],
            },
            "resources": {
                "facts_sha256": sha256(sources[0]),
                "all_facts_sha256": sha256(sources[1]),
                "corpus_sha256": sha256(sources[2]),
            },
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return
    raise ValueError(f"unsupported fixed co-occurrence resource: {resource_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--knowledge-probing", type=Path, required=True)
    parser.add_argument("--impact-source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--wikitext-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fact-count", type=int, default=256)
    parser.add_argument("--document-count", type=int, default=10000)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    test_path = args.knowledge_probing / "data/LAMA_TREx/test.json"
    all_path = args.knowledge_probing / "data/LAMA_TREx/all.json"
    test_records = load_json(test_path, TEST_SHA256)
    all_records = load_json(all_path, ALL_SHA256)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    selected = select_facts(
        test_records, tokenizer, count=args.fact_count, max_length=args.max_length
    )
    corpus = export_corpus(args.wikitext_parquet, count=args.document_count)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    facts_path = args.output_dir / "lama-trex-selected.jsonl"
    all_facts_path = args.output_dir / "lama-trex-all.jsonl"
    corpus_path = args.output_dir / "wikitext-2-raw-train-10000.jsonl"
    write_jsonl(facts_path, selected)
    write_jsonl(all_facts_path, all_records)
    write_jsonl(corpus_path, corpus)

    source_files = {
        "impact/src/utils/text_processing.py": (
            "46540b06948ec484e84346583060e904a951e70f0241cb13b86c4ed539948c30"
        ),
        "impact/src/utils/cooccurrence_matrix.py": (
            "d5219475fc572192ef4a09d78e2c65c44db82666e58f01e46615336a4f3d0ccb"
        ),
        IMPACT_NOTEBOOK_PATH: ("975fed9badae2e6fbbddc53371c1f4d16cd44bd432d899575fa3f89157727fa1"),
        "knowledge_probing/src/utils/clm/dataset.py": (
            "b4a4ebc61269068bbd676b222561f295b6fc2b6c973d84e721d5edc0c15e6b7a"
        ),
        "knowledge_probing/src/utils/common/evaluation.py": (
            "2595f99319e7f96c01b24f76c67989d60e3ded4c8cef72a55fdd3628b96361c8"
        ),
    }
    observed = {
        "impact/src/utils/text_processing.py": sha256(
            args.impact_source / "src/utils/text_processing.py"
        ),
        "impact/src/utils/cooccurrence_matrix.py": sha256(
            args.impact_source / "src/utils/cooccurrence_matrix.py"
        ),
        IMPACT_NOTEBOOK_PATH: sha256(
            args.impact_source
            / "analysis/analysis_codes/cooccurrence/impact_of_cooccurrence_lama_trex.ipynb"
        ),
        "knowledge_probing/src/utils/clm/dataset.py": sha256(
            args.knowledge_probing / "src/utils/clm/dataset.py"
        ),
        "knowledge_probing/src/utils/common/evaluation.py": sha256(
            args.knowledge_probing / "src/utils/common/evaluation.py"
        ),
    }
    if observed != source_files:
        raise ValueError("fixed source file checksum mismatch")

    manifest = {
        "schema_version": "impact-of-cooccurrence-protocol/v1",
        "impact_source": {"commit": IMPACT_COMMIT, "tree": IMPACT_TREE},
        "knowledge_probing_source": {
            "commit": KNOWLEDGE_PROBING_COMMIT,
            "tree": KNOWLEDGE_PROBING_TREE,
        },
        "model": {"source": MODEL_SOURCE, "revision": MODEL_REVISION},
        "tokenizer": {"source": MODEL_SOURCE, "revision": MODEL_REVISION},
        "lama_trex": {"test_sha256": TEST_SHA256, "all_sha256": ALL_SHA256},
        "wikitext": {"revision": WIKITEXT_REVISION, "parquet_sha256": WIKITEXT_SHA256},
        "source_files": source_files,
        "selection": {
            "method": "single-token-round-robin-by-relation-v1",
            "fact_count": args.fact_count,
            "max_length": args.max_length,
            "uids": [record["uid"] for record in selected],
            "source_indexes": [record["source_index"] for record in selected],
        },
        "corpus": {
            "method": "first-nonempty-source-order-v1",
            "document_count": args.document_count,
            "source_rows": [record["source_row"] for record in corpus],
        },
        "resources": {
            "facts_sha256": sha256(facts_path),
            "all_facts_sha256": sha256(all_facts_path),
            "corpus_sha256": sha256(corpus_path),
        },
    }
    manifest_path = args.output_dir / "protocol-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"manifest": str(manifest_path), "sha256": sha256(manifest_path)}))


if __name__ == "__main__":
    main()
