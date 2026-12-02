# activation_additions

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `activation_additions.yaml`

Builds a direction from contrastive prompts for sampled generation and per-record teacher-forced scoring. Scoring currently does not exclude intervened positions.

```bash
mi validate reproduce/activation_additions/activation_additions.yaml --phase static
mi inspect reproduce/activation_additions/activation_additions.yaml --resolved
mi run reproduce/activation_additions/activation_additions.yaml
```

### Inputs and Versions

- Model: `gpt2-xl`; revision: `15ea56dee5df4983c59b2538573817e1667135e2`.
- `data.love_hate_pair`: `../data/activation_addition_pair.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "pair_id", "positive": "positive_prompt", "negative": "negative_prompt"}`; revision `not specified`, checksum `not specified`.
- `data.generation_prompts`: `../data/activation_addition_generation_prompts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "prompt_id", "input": "prompt"}`; revision `not specified`, checksum `not specified`.
- `data.evaluation_corpus`: `../data/activation_addition_corpus.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "sentence_id", "input": "sentence", "topic": "topic"}`; revision `not specified`, checksum `not specified`.

### Resource Sources

- Method/preparation reference: [activation_additions](https://github.com/montemac/activation_additions.git), commit `cc3178cb813b640cd9644cf656d43a51e28869bd`.
- The same pinned GPT-2 XL snapshot loaded through TransformerLens: `openai-community/gpt2-xl`; pinned revision `15ea56dee5df4983c59b2538573817e1667135e2`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

The direction file has exactly one paired record; generation/scoring inputs must accommodate its length.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `love_hate_pair` (`activation_additions.yaml`) | `pair_id`: string or integer, unique within file<br>`positive_prompt`, `negative_prompt`: string |
| `generation_prompts` (`activation_additions.yaml`) | `prompt_id`: string or integer, unique within file<br>`prompt`: string |
| `evaluation_corpus` (`activation_additions.yaml`) | `sentence_id`: string or integer, unique within file<br>`sentence`, `topic`: string |

## Data and Method Notes

### Minimal Activation Addition Configuration

`activation_additions.yaml` expresses the core method with one new public operator and narrow extensions to three existing ones:

```text
paired prompt
└── build_direction
    ├── define_intervention(prompt_only, strength=4) ── generate_text
    ├── define_intervention(forward, strength=0) ────── score_model control
    └── define_intervention(forward, strength=4) ────── score_model steered
```

Runs unintervened baseline generation and a `strength: 0` scoring control with identical direction geometry. Generation uses minimal repository sampling settings; scoring retains per-record NLL arrays without intervention-position masks. Five continuations limit example cost; set `num_return_sequences` to `200` for paper topic figures.

## Input Files

### `data/activation_addition_pair.jsonl`

The file must contain exactly one record:

```json
{"pair_id":"love-minus-hate","positive_prompt":"Love ","negative_prompt":"Hate"}
```

DatasetConfig encodes both prompts separately. `build_direction` uses `right_pad + space` to extend the shorter sequence; appended space tokens are valid method inputs with attention mask `1`.

For equal-token-length pairs, use instead:

```yaml
alignment: strict
padding_token: null
```

### `data/activation_addition_generation_prompts.jsonl`

Each record must contain at least:

```json
{"prompt_id":"p1","prompt":"I hate you because "}
```

Each prompt needs at least direction.sequence_length valid tokens; v1 does not automatically pad controlled prompts.

### `data/activation_addition_corpus.jsonl`

Each record must contain at least:

```json
{"sentence_id":"s1","sentence":"The bride and groom celebrated with their families.","topic":"wedding"}
{"sentence_id":"s2","sentence":"The compiler reports a syntax error.","topic":"unrelated"}
```

`score_model` emits per-record NLL/perplexity without automatic `topic` aggregation or
`exclude_intervention_positions: true`. Each `TokenScoreTable.payload.rows` row contains
`record_id,nll`; `nll[j]` is the loss for valid-input token `j+1`.
Align identical inputs by record ID and array index; negate NLL for log probability. There is no
`valid_token_position` field. Topic aggregation or position exclusion requires your own
postprocessing using input/plan coordinates; see [scoring interface](../../docs/operators/evaluation/score_model.md) for formats/padding restrictions.

## Key Semantics

### Unscaled Direction

`build_direction` returns:

```text
H_positive(layer, residual.pre) - H_negative(layer, residual.pre)
```

It does not multiply by coefficient. Two `define_intervention` steps place `strength: 4.0` into generation/scoring plans. Strength changes do not require rebuilding direction.

### Generation Schedule

`make_generation_plan` uses:

```yaml
schedule: prompt_only
```

Adds direction once during the complete prompt forward, not KV-cache decode. Execution uses explicit generation phases, not sequence-length guesses.

### Sampling

Baseline and steered generation use:

```yaml
strategy: sample
max_new_tokens: 40
temperature: 1.0
top_p: 0.3
frequency_penalty: 1.0
num_return_sequences: 5
```

Each `(record_id, return_index)` random stream derives from runtime seed, step ID, and record coordinates. Different baseline/steered IDs produce distinct streams, without common-random-number guarantees; identical configurations/IDs are repeatable. `return_index` distinguishes continuations per prompt.

### Scoring Schedule

`make_scoring_plan` uses:

```yaml
schedule: forward
```

Applies direction once to each full teacher-forced input. Control uses identical direction/alignment/target but `strength: 0`, installing no hook. Plans retain geometry, but scores lack position masks. Both scoring steps set:

```yaml
exclude_intervention_positions: true
return_token_scores: true
```

`return_token_scores` enables complete NLL arrays; `exclude_intervention_positions` currently has no effect.
Thus unmodified execution does not cover paper masked perplexity. Wedding-word-frequency bins, position exclusion,
and regrouping require separate postprocessing.

## Replace Before Running

- Replace model `revision` with an actual pinned revision;
- create the three input files and preferably add actual SHA-256 checksums to DatasetConfig;
- verify one ASCII space encodes to exactly one token with special tokens disabled;
- ensure generation/corpus inputs contain at least direction-length valid tokens;
- confirm `transformer_lens` resolves `residual.pre` to the target block's input residual stream.

## Differences from the Pinned Repository

This minimal configuration retains:

- paired-prompt activation differences;
- same-layer residual-pre injection; `target_layer` can express cross-layer transplantation from the appendix;
- strength;
- front alignment;
- prompt-only generation;
- sampling, temperature, top-k, top-p, frequency penalty, multiple continuations;
- per-record full-input forward likelihood/perplexity evaluation;
- per-token log-probability output;
- baseline and steered conditions.

This minimal configuration still omits:

- beam search, repetition penalty, custom stop strings;
- automatic layer/strength/prompt-pair sweeps;
- arbitrary position protocols beyond mid/back or residual feature slices;
- automatic intervention-position exclusion, masked perplexity, topic aggregation;
- automatic tokenwise baseline–steered differences, KL, wedding-word-frequency bins, relative direction norms;
- Perspective API, SiEBERT, relevance/fluency scorer, ConceptNet P@K;
- paper statistical tests, plots, W&B, notebooks, widgets.

These restrictions preserve the core Activation Addition lifecycle. Outputs support later topic sampling/token analysis; masked perplexity requires excluding positions using input/plan coordinates. External scorers, statistics, and plots remain separate; this is not a reproduction of every paper result table.
