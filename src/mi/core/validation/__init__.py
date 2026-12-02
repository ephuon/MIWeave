"""Public entry point for cumulative Core IR validation."""

from .capability import capability_validate
from .dataset import dataset_validate
from .lifecycle import preflight, validate_through
from .output import output_validate
from .parsing import load_config
from .runtime import runtime_validate
from .static import static_validate
from .types import PreflightResult

__all__ = [
    "load_config",
    "static_validate",
    "PreflightResult",
    "capability_validate",
    "dataset_validate",
    "runtime_validate",
    "output_validate",
    "preflight",
    "validate_through",
]
