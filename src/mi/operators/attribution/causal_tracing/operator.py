from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.data.token_layout import PositionSelector
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.capture import (
    _capture,
    _continuation_ids,
    _subject_position,
    _tensor,
)
from mi.operators.shared.inputs import _paper_dataset as _dataset
from mi.operators.shared.runtime import _model_scope
from mi.operators.shared.runtime import _paper_runtime as _runtime
from mi.runtime.context import ExecutionContext


def causal_tracing_run(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    replicas = int(params.get("replicas", 10))
    components = list(params.get("components", ["state", "mlp", "attention"]))
    layer_values = params.get("layers", "all")
    layers = (
        list(range(runtime.num_layers))
        if layer_values == "all"
        else ([int(layer_values)] if isinstance(layer_values, int) else list(layer_values))
    )
    if any(layer < 0 or layer >= runtime.num_layers for layer in layers):
        raise ValueError("causal tracing layer is out of range")

    prepared: list[dict[str, Any]] = []
    embedding_values: list[torch.Tensor] = []
    embedding_coordinate = ModelCoordinate(ModelComponent.EMBEDDING_OUTPUT)
    for record in data.records:
        text, subject, target = str(record["input"]), record.get("subject"), str(record["target"])
        prefix, target_ids = _continuation_ids(runtime, text, target)
        if len(target_ids) != 1:
            raise ValueError("causal tracing target must encode to exactly one token")
        _subject_position(runtime, text, subject)
        layout = runtime.tokenizer.layout(text, subject=subject)
        subject_positions = PositionSelector("span", span="subject").select(layout)
        with torch.no_grad(), _model_scope(runtime):
            clean_output = runtime.forward(_tensor(runtime, prefix))
            if int(clean_output.logits[0, -1].argmax()) != target_ids[0]:
                raise ValueError("causal tracing requires a clean greedy-known fact")
            embeddings = _capture(runtime, prefix, embedding_coordinate)
        embedding_values.append(embeddings[0, list(subject_positions)].reshape(-1))
        prepared.append(
            {
                "record": record,
                "ids": prefix,
                "layout": layout,
                "target": target_ids[0],
                "subject_positions": subject_positions,
                "embedding_width": int(embeddings.shape[-1]),
                "clean_probability": float(
                    torch.softmax(clean_output.logits[0, -1], dim=-1)[target_ids[0]]
                ),
                "clean_activations": {},
            }
        )
    if not prepared:
        raise ValueError("causal tracing requires non-empty data")
    empirical_std = torch.cat(embedding_values).float().std(unbiased=False)
    noise_config = params.get("noise", {})
    noise_std = float(noise_config.get("value", 3.0))
    if noise_config.get("mode", "relative_embedding_std") == "relative_embedding_std":
        if not torch.isfinite(empirical_std) or empirical_std <= 0:
            raise ValueError("subject embedding standard deviation must be positive")
        noise_std *= float(empirical_std)

    component_coordinates = {
        "state": ModelComponent.LAYER_OUTPUT,
        "mlp": ModelComponent.MLP_OUTPUT,
        "attention": ModelComponent.ATTENTION_OUTPUT,
    }
    output_records = []
    with torch.no_grad(), _model_scope(runtime):
        for prepared_record in ctx.track(prepared, label="causal_tracing", unit="records"):
            record = prepared_record["record"]
            ids = prepared_record["ids"]
            batch_ids = torch.tensor([ids] * (replicas + 1), device=runtime.device)
            generator = torch.Generator(device="cpu")
            generator.manual_seed(ctx.seed_for(step_id, record["id"]))
            noise = (
                torch.randn(
                    replicas,
                    len(prepared_record["subject_positions"]),
                    prepared_record["embedding_width"],
                    generator=generator,
                    device="cpu",
                ).to(runtime.device)
                * noise_std
            )

            def corrupt(
                value: torch.Tensor,
                prepared_record: dict[str, Any] = prepared_record,
                noise: torch.Tensor = noise,
            ) -> torch.Tensor:
                candidate = value.clone()
                positions = list(prepared_record["subject_positions"])
                candidate[1:, positions, :] += noise.to(candidate.dtype)
                return candidate

            with runtime.replace(embedding_coordinate, corrupt):
                corrupted_output = runtime.forward(batch_ids)
            corrupted_probability = float(
                torch.softmax(corrupted_output.logits[1:, -1], dim=-1)[
                    :, prepared_record["target"]
                ].mean()
            )
            token_values = params.get("tokens", "all_valid")
            if token_values == "all_valid":
                tokens = list(prepared_record["layout"].valid_positions)
            elif token_values == "subject_last":
                tokens = [prepared_record["subject_positions"][-1]]
            else:
                tokens = [int(value) for value in token_values]
            if any(token not in prepared_record["layout"].valid_positions for token in tokens):
                raise ValueError("causal tracing token is out of range")
            scans = []
            for component in components:
                coordinate_component = component_coordinates[component]
                restored = torch.empty(len(tokens), len(layers), dtype=torch.float64)
                ranges: list[dict[str, int]] = []
                for layer_index, layer in enumerate(layers):
                    if component == "state":
                        restore_layers = [layer]
                    else:
                        half = int(params.get("window_size", 10)) // 2
                        end_extra = int(params.get("window_size", 10)) - half
                        restore_layers = list(
                            range(max(0, layer - half), min(runtime.num_layers, layer + end_extra))
                        )
                    ranges.append(
                        {
                            "start": restore_layers[0],
                            "end": restore_layers[-1] + 1,
                        }
                    )
                    clean_cache = {
                        restore_layer: _capture(
                            runtime,
                            ids,
                            ModelCoordinate(coordinate_component, restore_layer),
                        )[0]
                        for restore_layer in restore_layers
                    }
                    for token_index, token in enumerate(tokens):
                        with ExitStack() as stack:
                            stack.enter_context(runtime.replace(embedding_coordinate, corrupt))
                            for restore_layer in restore_layers:
                                clean_value = clean_cache[restore_layer]

                                def restore(
                                    value: torch.Tensor,
                                    clean_value: torch.Tensor = clean_value,
                                    token: int = token,
                                ) -> torch.Tensor:
                                    candidate = value.clone()
                                    candidate[1:, token, :] = clean_value[token]
                                    return candidate

                                stack.enter_context(
                                    runtime.replace(
                                        ModelCoordinate(coordinate_component, restore_layer),
                                        restore,
                                    )
                                )
                            output = runtime.forward(batch_ids)
                        restored[token_index, layer_index] = torch.softmax(
                            output.logits[1:, -1], dim=-1
                        )[:, prepared_record["target"]].mean()
                scans.append(
                    {
                        "component": component,
                        "token_coordinates": tokens,
                        "layer_coordinates": layers,
                        "restored_layer_ranges": ranges,
                        "window_size": 1 if component == "state" else int(params["window_size"]),
                        "restored_probability": restored.tolist(),
                        "indirect_effect": (restored - corrupted_probability).tolist(),
                    }
                )
            output_records.append(
                {
                    "record_id": record["id"],
                    "input_ids": ids,
                    "input_tokens": list(prepared_record["layout"].tokens),
                    "subject_span": {
                        "start": prepared_record["subject_positions"][0],
                        "end": prepared_record["subject_positions"][-1] + 1,
                    },
                    "target_token_id": prepared_record["target"],
                    "clean_probability": prepared_record["clean_probability"],
                    "corrupted_probability": corrupted_probability,
                    "scans": scans,
                }
            )
    return {
        "trace": _artifact(
            "CausalTraceTable",
            {"records": output_records},
            step_id,
            "causal_tracing.run",
            runtime=runtime,
            data=data,
        )
    }
