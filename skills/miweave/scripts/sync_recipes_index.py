#!/usr/bin/env python3
"""Regenerate the bundled recipe index from a MIWeave source checkout."""

import argparse
import json
import re
import sys
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SKILL_DIR.parent.parent
REFERENCES = SKILL_DIR / "references"

# Scientific distinctions that cannot be inferred reliably from YAML keys alone.
PARADIGMS = {
    "activation-observation": {
        "massive_activations": "Capture selected layers/tokens before outlier and replacement "
        "analysis. Keep all-token captures bounded.",
        "systematic_outliers": "Paper weight/attention rules differ from repository column-ratio "
        "and sequence-fraction rules. Audit probability row sums and actual scorer behavior.",
        "llm_latent_language": "Project the last token at each layer through model final norm, "
        "then the vocabulary projection.",
    },
    "unit-attribution": {
        "knowledge_neurons": "Use BERT legacy_tf LayerNorm, the mask prediction position, and "
        "20-point right-endpoint IG. Repository left endpoints are a separate variant.",
        "bias_neurons": "Contrast masked-LM gender groups using left-endpoint IG before "
        "relation refinement and prediction-position suppression or amplification.",
        "language_specific_neurons": "Compute LAPE from mlp.nonlinearity_output activation "
        "frequency, then score per-language perplexity with all-valid-token deactivation.",
        "safety_head_attribution": "SHIPS/SAHARA selects query heads before output-projection "
        "ablation. Preserve the query-head coordinates.",
        "safety_neuron": "RMS selection compares separately loaded DPO and SFT models with a "
        "shared tokenizer. Patch live DPO values into SFT.",
        "sneuron_tst": "Use source-only style-neuron selection from activation frequencies "
        "before contrastive decoding.",
        "h_neurons": "The dedicated reduced identification protocol uses explicit layer IDs, "
        "fixed splits, and a different CETT formula from compute_cett_contributions.",
    },
    "behavioral-directions": {
        "caa": "Use paired differences at layer.output, special_tokens: none and "
        "offset_from_end -2. Injection begins at steering_boundary.",
        "activation_additions": "Build the contrast at residual.pre. Teacher-forced scoring "
        "currently ignores exclude_intervention_positions.",
        "conditional_activation_steering": "Fit PCA at layer.output and apply condition and "
        "behavior at layer.input. The reduced IBM API comparison has no reference answers.",
        "refusal_direction": "Keep projection out, additive activation steering, and residual "
        "writer orthogonalization as distinct interventions.",
        "false_refusal_mitigation": "Preserve nuisance-aware selection before projecting out "
        "the false-refusal direction.",
        "harmfulness_refusal_separation": "Fit separate centroid directions and use a latent "
        "guard for bounded steering.",
        "persona_vectors": "Select the monitored layer after fitting paired persona "
        "directions. Keep steering and preventative training separate.",
    },
    "weight-editing": {
        "rome": "Use the named second moment for rewrite layer 17, a rank-one solve, and an "
        "independent edited model for rewrite/paraphrase/neighborhood scoring. Causal tracing "
        "is a separate protocol.",
        "memit": "Collect one second moment per edit layer, solve the batch update, and "
        "score untouched and edited model handles separately.",
    },
    "representation-probing": {
        "concept_depth": "Probe the last token at MLP input. Paper random 80/20 and repository "
        "explicit train/validation/test splits use independent settings.",
        "context_knowledge_probing": "Preliminary generation and full-span/last-token probes "
        "serve different purposes. Compute V-information from the matching probe scores.",
        "llmsknow": "Capture the last token within answer_span, keep explicit split labels, "
        "and rank sampled answers by the correctness probe.",
    },
    "contrastive-decoding": {
        "dola": "Compare final-layer baseline and dynamic premature-layer selection under "
        "separate candidate-scoring and generation tasks. Output is DolaDecodeResult.",
        "activation_decoding": "Use greedy entropy-guided decoding. Candidate scoring and DoLa "
        "generation have different limits on DoLa controls.",
    },
    "specialized-protocols": {
        "acdc": "Use aligned clean/corrupt IOI pairs. Check the input_output_paths terminal "
        "label issue before postprocessing the default repository graph.",
        "edge_attribution_patching": "Compare ACDC and EAP on the same IOI graph and "
        "differentiable scorer. Align clean and corrupted token positions.",
        "knowledge_circuits": "Use paper-specific typed graph and scorer assets for "
        "component-level ACDC.",
        "pyreft_loreft": "Train with explicit LoReFT positions and apply to prompt-only "
        "generation. Check actual paper_balanced_truncate behavior.",
        "grokking_progress_measures": "Measure a fixed checkpoint series with the typed "
        "modular-addition sources. Fourier outputs currently use float64 logit coefficients.",
        "impact_of_cooccurrence": "Canonical bins need the corresponding corpus counts. The "
        "reduced source protocol uses fixed facts/corpus, separate from Pile statistics.",
    },
}
REPOSITORY_VARIANTS = {
    "context_knowledge_probing_last_token.yaml",  # Bounded last-token adaptation.
    "eap_ioi_comparison.yaml",  # Repository EAP/ACDC comparison.
    "edge_attribution_patching.yaml",  # README identifies the minimal implementation variant.
}


def repo_path(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def readme_summary(readme: str, filename: str) -> str | None:
    heading = re.search(rf"^## `{re.escape(filename)}`\s*\n", readme, re.MULTILINE)
    if heading:
        return " ".join(readme[heading.end() :].split("\n\n", 1)[0].split())
    return None


def recipe(path: Path, readme: str, load_yaml) -> dict:
    config = load_yaml(path.read_text(encoding="utf-8"))
    env = config["environment"]
    return {
        "file": repo_path(path),
        "variant": "repository_variant"
        if (path.stem.endswith("_repository_variant") or path.name in REPOSITORY_VARIANTS)
        else "canonical",
        "description": readme_summary(readme, path.name) or config["experiment"]["description"],
        "operators": [step["operator"] for step in config["steps"]],
        "models": {"default": env["model"], **env.get("models", {})},
        "data": {
            name: {
                key: value
                for key, value in data.items()
                if key in {"source", "loader", "fields", "groups", "pairing", "tokenization"}
            }
            for name, data in env.get("data", {}).items()
        },
    }


def build_index(reproduce: Path, load_yaml) -> dict:
    methods = {
        method: (paradigm, note)
        for paradigm, members in PARADIGMS.items()
        for method, note in members.items()
    }
    if len(methods) != sum(map(len, PARADIGMS.values())):
        raise ValueError("A method is assigned to multiple paradigms")
    directories = {
        path.name: path
        for path in reproduce.iterdir()
        if path.is_dir() and not path.name.startswith(("_", "."))
    }
    if directories.keys() != methods.keys():
        raise ValueError(
            f"Update paradigm mapping for new methods {sorted(directories.keys() - methods.keys())}"
            f" or removed methods {sorted(methods.keys() - directories.keys())}"
        )
    entries = []
    for method, directory in sorted(directories.items()):
        readme = directory / "README.md"
        text = readme.read_text(encoding="utf-8")
        files = sorted(directory.glob("*.yaml"))
        if not files:
            raise ValueError(f"No YAML recipes in {repo_path(directory)}")
        preparation = directory / "prepare_data.py"
        paradigm, note = methods[method]
        entries.append(
            {
                "method": method,
                "paradigm": paradigm,
                "readme": repo_path(readme),
                "prepare_data": repo_path(preparation) if preparation.is_file() else None,
                "micro_protocol": note,
                "recipes": [recipe(path, text, load_yaml) for path in files],
            }
        )
    return {
        "method_count": len(entries),
        "recipe_count": sum(len(entry["recipes"]) for entry in entries),
        "methods": entries,
    }


def render_markdown(index: dict) -> str:
    lines = [
        "# Recipe index",
        "",
        "Generated by [sync_recipes_index.py](../scripts/sync_recipes_index.py).",
        f"Coverage: {index['method_count']} methods / {index['recipe_count']} YAMLs.",
        "",
        "Paths and filenames identify material in a MIWeave source checkout. The bundled "
        "[JSON index](recipes-index.json) includes ordered operators, models, and data mappings.",
        "`canonical` identifies the primary paper protocol or an accompanying paper "
        "sub-experiment. "
        "Check the method notes and source README for fidelity and resource requirements. "
        "Check preparation-script coverage per recipe before reusing its data.",
    ]
    for paradigm in PARADIGMS:
        lines.extend(
            [
                "",
                f"## {paradigm}",
                "",
                "| Method | YAMLs (protocol) | Data prep | Micro-protocol |",
                "| --- | --- | --- | --- |",
            ]
        )
        for entry in index["methods"]:
            if entry["paradigm"] != paradigm:
                continue
            variants = "<br>".join(
                f"`{Path(item['file']).name}` ({item['variant']})" for item in entry["recipes"]
            )
            preparation = "`prepare_data.py`" if entry["prepare_data"] else "Manual"
            lines.append(
                f"| `{entry['method']}` | {variants} | {preparation} | {entry['micro_protocol']} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare output bytes without writing")
    mode.add_argument("--write", action="store_true", help="regenerate bundled files (default)")
    args = parser.parse_args()
    reproduce = REPO_ROOT / "reproduce"
    if not (REPO_ROOT / "src" / "mi" / "operators" / "registry.py").is_file():
        parser.exit(1, "A MIWeave source checkout with reproduce/ is required to sync the index.\n")
    try:
        import yaml
    except ImportError:
        parser.exit(1, "Install PyYAML in the maintenance interpreter to sync the index.\n")
    try:
        index = build_index(reproduce, yaml.safe_load)
        outputs = {
            REFERENCES / "recipes-index.json": json.dumps(index, indent=2, sort_keys=True) + "\n",
            REFERENCES / "recipes-index.md": render_markdown(index),
        }
        stale = []
        for path, text in outputs.items():
            expected = text.encode("utf-8")
            if args.check:
                if not path.is_file() or path.read_bytes() != expected:
                    stale.append(path.name)
            else:
                path.write_bytes(expected)
        if stale:
            parser.exit(1, f"Stale: {', '.join(stale)}. Run sync_recipes_index.py --write.\n")
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"Cannot sync recipe index: {exc}", file=sys.stderr)
        return 1
    action = "Index is fresh" if args.check else "Generated index"
    print(f"{action}: {index['method_count']} methods / {index['recipe_count']} YAMLs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
