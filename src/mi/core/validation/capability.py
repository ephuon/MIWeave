from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from mi.core.errors import ValidationIssue, ValidationPhase
from mi.core.schema import ExperimentConfig
from mi.models.coordinates import ModelComponent
from mi.operators.registry import ModelOperation, OperatorRegistry
from mi.runtime.loading import environment_for_model, inspect_model_environment


def capability_validate(
    config: ExperimentConfig,
    registry: OperatorRegistry,
    *,
    config_path: Path,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    model = config.environment.model
    for name, named_model in config.environment.models.items():
        named_environment = environment_for_model(config.environment, named_model)
        try:
            inspect_model_environment(named_environment)
        except Exception as error:
            issues.append(
                ValidationIssue(
                    "MI-CAP-005",
                    ValidationPhase.CAPABILITY,
                    f"cannot inspect named model capabilities: {error}",
                    config_path=str(config_path),
                    field_path=f"environment.models.{name}",
                )
            )
    supported_backend = model.backend in {"toy", "transformers", "transformer_lens"}
    toy_backend = model.backend == "toy" and model.source == "toy"
    if not supported_backend or (model.backend == "toy" and not toy_backend):
        issues.append(
            ValidationIssue(
                "MI-CAP-001",
                ValidationPhase.CAPABILITY,
                "runtime backend is not available",
                config_path=str(config_path),
                field_path="environment.model",
                expected=[
                    {"backend": "toy", "source": "toy"},
                    {"backend": "transformers", "source": "local, cached, or builtin"},
                    {
                        "backend": "transformer_lens",
                        "source": "builtin or explicitly network-enabled",
                    },
                ],
                observed={"backend": model.backend, "source": model.source},
            )
        )
    inspect_model = supported_backend and (model.backend != "toy" or toy_backend)
    for step in config.steps:
        definition = registry.get(step.operator)
        if definition is None:
            continue
        if not definition.implementation_available:
            inspect_model = False
            issues.append(
                ValidationIssue(
                    "MI-OP-002",
                    ValidationPhase.CAPABILITY,
                    f"operator implementation is unavailable: {step.operator}",
                    config_path=str(config_path),
                    field_path=f"steps.{step.id}.operator",
                    step_id=step.id,
                    operator=step.operator,
                )
            )
        elif model.backend not in definition.supported_backends:
            inspect_model = False
            issues.append(
                ValidationIssue(
                    "MI-CAP-004",
                    ValidationPhase.CAPABILITY,
                    f"{step.operator} does not support backend {model.backend!r}",
                    config_path=str(config_path),
                    field_path=f"steps.{step.id}.operator",
                    step_id=step.id,
                    operator=step.operator,
                    expected=sorted(definition.supported_backends),
                    observed=model.backend,
                )
            )
    if not inspect_model:
        return issues
    try:
        metadata = inspect_model_environment(config.environment)
    except Exception as error:
        issues.append(
            ValidationIssue(
                "MI-CAP-005",
                ValidationPhase.CAPABILITY,
                f"cannot inspect model capabilities: {error}",
                config_path=str(config_path),
                field_path="environment.model",
            )
        )
        return issues

    for step in config.steps:
        definition = registry.get(step.operator)
        if definition is None:
            continue
        available_operations = {
            ModelOperation.ACTIVATION_CAPTURE,
            ModelOperation.ACTIVATION_REPLACEMENT,
        }
        if metadata.family in {
            "toy",
            "gpt2",
            "gptj",
            "gpt_neo",
            "llama",
            "mistral",
            "phi",
            "gemma",
            "gemma2",
            "qwen2",
            "transformer_lens_gpt2",
        }:
            available_operations.add(ModelOperation.CAUSAL_LM)
        if metadata.family == "bert":
            available_operations.add(ModelOperation.MASKED_LM)
        if metadata.capabilities.supports_intermediate_logits:
            available_operations.add(ModelOperation.INTERMEDIATE_LOGITS)
        if metadata.capabilities.supports_kv_cache_intervention:
            available_operations.add(ModelOperation.KV_CACHE_INTERVENTION)
        if metadata.capabilities.supports_weight_updates:
            available_operations.add(ModelOperation.WEIGHT_UPDATE)
            available_operations.add(ModelOperation.PUBLIC_PARAMETER)
        if metadata.capabilities.supports_attention_capture:
            available_operations.add(ModelOperation.ATTENTION_CAPTURE)
        if metadata.capabilities.supports_residual_intervention:
            available_operations.add(ModelOperation.RESIDUAL_INTERVENTION)
        if metadata.capabilities.supports_residual_writer_inventory:
            available_operations.add(ModelOperation.RESIDUAL_WRITER_INVENTORY)
        if metadata.capabilities.supports_output_projection:
            available_operations.add(ModelOperation.OUTPUT_PROJECTION)
        if metadata.capabilities.supports_attention_head_intervention:
            available_operations.add(ModelOperation.ATTENTION_HEAD_INTERVENTION)
        if metadata.capabilities.supports_checkpoint_restore:
            available_operations.add(ModelOperation.CHECKPOINT_RESTORE)
        if metadata.capabilities.supports_representation_training:
            available_operations.add(ModelOperation.REPRESENTATION_TRAINING)
        if model.backend == "transformer_lens" or metadata.family == "toy":
            available_operations.add(ModelOperation.TRANSFORMER_LENS_GRAPH)
        required_operations = set(definition.required_operations)
        if step.operator == "dola.decode" and step.params.get("task") == "generate":
            required_operations.add(ModelOperation.KV_CACHE_INTERVENTION)
        missing_operations = sorted(required_operations - available_operations)
        if missing_operations:
            language_mismatch = any(
                operation in {ModelOperation.CAUSAL_LM, ModelOperation.MASKED_LM}
                for operation in missing_operations
            )
            issues.append(
                ValidationIssue(
                    "MI-CAP-006" if language_mismatch else "MI-CAP-007",
                    ValidationPhase.CAPABILITY,
                    f"{step.operator} requires unsupported model operations",
                    config_path=str(config_path),
                    field_path=f"steps.{step.id}.operator",
                    step_id=step.id,
                    operator=step.operator,
                    expected=[operation.value for operation in missing_operations],
                    observed={
                        "family": metadata.family,
                        "operations": sorted(operation.value for operation in available_operations),
                    },
                )
            )
        try:
            params = definition.params_model.model_validate(step.params, strict=True).model_dump(
                mode="python", exclude_none=True
            )
        except ValidationError:
            continue
        if (
            model.backend == "transformers"
            and step.operator == "capture_attention_maps"
            and params.get("quantity") == "logits"
            and ModelComponent.ATTENTION_LOGITS not in metadata.capabilities.supported_coordinates
        ):
            issues.append(
                ValidationIssue(
                    "MI-CAP-008",
                    ValidationPhase.CAPABILITY,
                    "the Transformers adapter does not expose post-RoPE "
                    "pre-softmax attention logits",
                    config_path=str(config_path),
                    field_path=f"steps.{step.id}.params.quantity",
                    step_id=step.id,
                    operator=step.operator,
                    expected="a Transformers family with attention.logits capability",
                    observed="logits",
                )
            )
        components: list[str] = []
        if isinstance(params.get("component"), str):
            components.append(params["component"])
        if isinstance(params.get("components"), list):
            components.extend(params["components"])
        for component in components:
            normalized_component = "layer.input" if component == "residual.pre" else component
            try:
                model_component = ModelComponent(normalized_component)
            except ValueError:
                continue
            if model_component not in metadata.capabilities.supported_coordinates:
                issues.append(
                    ValidationIssue(
                        "MI-CAP-002",
                        ValidationPhase.CAPABILITY,
                        f"{metadata.family} does not support component {component!r}",
                        config_path=str(config_path),
                        step_id=step.id,
                        operator=step.operator,
                        expected=sorted(metadata.capabilities.supported_coordinates),
                        observed=component,
                    )
                )
        layer_values: list[int] = []
        for field in ("layer", "target_layer", "mature_layer"):
            value = params.get(field)
            if field == "mature_layer" and step.operator == "activation_sharpness_decode":
                if (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value == metadata.num_layers
                ):
                    continue
            if isinstance(value, int) and not isinstance(value, bool):
                layer_values.append(value)
        for field in ("layers", "premature_layers"):
            value = params.get(field)
            if isinstance(value, int) and not isinstance(value, bool):
                layer_values.append(value)
            elif isinstance(value, list):
                layer_values.extend(
                    item for item in value if isinstance(item, int) and not isinstance(item, bool)
                )
        for layer in layer_values:
            if layer >= metadata.num_layers:
                issues.append(
                    ValidationIssue(
                        "MI-CAP-003",
                        ValidationPhase.CAPABILITY,
                        f"{metadata.family} layer is out of range: {layer}",
                        config_path=str(config_path),
                        step_id=step.id,
                        operator=step.operator,
                        expected=f"[0, {metadata.num_layers})",
                        observed=layer,
                    )
                )
    return issues
