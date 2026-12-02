from __future__ import annotations

from typing import Any

from mi.core.artifacts import (
    Artifact,
    ArtifactProvenance,
    merge_provenance,
)
from mi.core.errors import MIError, ValidationIssue, ValidationPhase
from mi.runtime.context import ExecutionContext


def _step_provenance(
    values: dict[str, Any],
    *,
    context: ExecutionContext,
    model_dependent: bool,
    allow_multiple_models: bool = False,
) -> ArtifactProvenance:
    inherited = merge_provenance(values.values(), allow_multiple_models=allow_multiple_models)
    model = None if allow_multiple_models else inherited.model_fingerprint
    tokenizer = inherited.tokenizer_fingerprint
    if model_dependent and model is None and not allow_multiple_models:
        model = context.model.fingerprint
    if model is not None and tokenizer is None:
        tokenizer = context.tokenizer.fingerprint
    return ArtifactProvenance(
        model_fingerprint=model,
        tokenizer_fingerprint=tokenizer,
        data_fingerprints=inherited.data_fingerprints,
        asset_fingerprints=inherited.asset_fingerprints,
        coordinate_fingerprint=inherited.coordinate_fingerprint,
    )


def _validate_step_outputs(
    outputs: Any,
    *,
    definition: Any,
    step_id: str,
    operator: str,
    provenance: ArtifactProvenance,
) -> dict[str, Artifact]:
    if not isinstance(outputs, dict):
        raise MIError(
            [
                ValidationIssue(
                    "MI-OUTPUT-003",
                    ValidationPhase.OUTPUT,
                    "operator outputs must be a port-to-Artifact mapping",
                    step_id=step_id,
                    operator=operator,
                    observed=type(outputs).__name__,
                )
            ]
        )
    expected = definition.outputs
    missing = sorted(
        port
        for port, port_definition in expected.items()
        if port_definition.required and port not in outputs
    )
    extra = sorted(set(outputs) - set(expected))
    if missing or extra:
        raise MIError(
            [
                ValidationIssue(
                    "MI-OUTPUT-003",
                    ValidationPhase.OUTPUT,
                    "operator returned an invalid output port set",
                    step_id=step_id,
                    operator=operator,
                    expected={
                        "required": sorted(
                            port for port, value in expected.items() if value.required
                        ),
                        "allowed": sorted(expected),
                    },
                    observed={"missing": missing, "extra": extra},
                )
            ]
        )
    validated: dict[str, Artifact] = {}
    for port, value in outputs.items():
        if not isinstance(value, Artifact):
            raise MIError(
                [
                    ValidationIssue(
                        "MI-OUTPUT-004",
                        ValidationPhase.OUTPUT,
                        f"output {port} is not an Artifact",
                        step_id=step_id,
                        operator=operator,
                        observed=type(value).__name__,
                    )
                ]
            )
        if value.artifact_type != expected[port].type_name:
            raise MIError(
                [
                    ValidationIssue(
                        "MI-OUTPUT-004",
                        ValidationPhase.OUTPUT,
                        f"output {port} has type {value.artifact_type}, "
                        f"expected {expected[port].type_name}",
                        step_id=step_id,
                        operator=operator,
                    )
                ]
            )
        if value.producer_step != step_id or value.producer_operator != operator:
            raise MIError(
                [
                    ValidationIssue(
                        "MI-OUTPUT-007",
                        ValidationPhase.OUTPUT,
                        f"output {port} has incorrect producer metadata",
                        step_id=step_id,
                        operator=operator,
                        expected={"step": step_id, "operator": operator},
                        observed={
                            "step": value.producer_step,
                            "operator": value.producer_operator,
                        },
                    )
                ]
            )
        try:
            value.verify_integrity()
            inherited = provenance
            if value.artifact_type == "ModelHandle" and value.model_fingerprint:
                inherited = ArtifactProvenance(
                    model_fingerprint=value.model_fingerprint,
                    tokenizer_fingerprint=provenance.tokenizer_fingerprint,
                    data_fingerprints=provenance.data_fingerprints,
                    asset_fingerprints=provenance.asset_fingerprints,
                    coordinate_fingerprint=provenance.coordinate_fingerprint,
                )
            value.apply_provenance(inherited)
            value.verify_integrity()
        except ValueError as error:
            raise MIError(
                [
                    ValidationIssue(
                        "MI-OUTPUT-008",
                        ValidationPhase.OUTPUT,
                        f"output {port} failed Artifact validation: {error}",
                        step_id=step_id,
                        operator=operator,
                    )
                ]
            ) from error
        validated[port] = value
    return validated
