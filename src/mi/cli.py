from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from transformers.utils import logging as transformers_logging

from mi.core.errors import MIError, ValidationIssue, ValidationPhase
from mi.core.executor import execute
from mi.core.paths import resolve_config_paths
from mi.core.validation import load_config, static_validate, validate_through
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry


def _print_issues(issues: Sequence[ValidationIssue]) -> None:
    for issue in issues:
        value = issue.to_dict()
        print(json.dumps(value, ensure_ascii=False, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mi")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("config", type=Path)
    validate.add_argument(
        "--phase",
        choices=["parse", "static", "resolve", "capability", "dataset", "runtime", "output"],
        default="static",
    )
    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("config", type=Path)
    inspect.add_argument("--resolved", action="store_true")
    run = subparsers.add_parser("run")
    run.add_argument("config", type=Path)
    webui = subparsers.add_parser("webui", help="inspect a recorded base model locally")
    webui.add_argument("--manifest", type=Path)
    webui.add_argument("--host", default="127.0.0.1")
    webui.add_argument("--port", type=int, default=7860)
    webui.add_argument("--device", help="override the recorded observation device")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    transformers_logging.set_verbosity_error()
    if args.command == "webui":
        try:
            from mi.webui.app import launch
        except ModuleNotFoundError as error:
            if error.name not in {"dash", "plotly", "plotly.graph_objects"}:
                raise
            print('WebUI requires optional dependencies: python -m pip install "miweave[webui]"')
            return 2
        if not 1 <= args.port <= 65535:
            print("WebUI port must be between 1 and 65535")
            return 2
        launch(manifest=args.manifest, host=args.host, port=args.port, device=args.device)
        return 0
    config, issues = load_config(args.config)
    if issues:
        _print_issues(issues)
        return 2
    assert config is not None
    registry = build_default_registry()
    install_builtin_implementations(registry)
    if args.command == "validate":
        phase = args.phase
        validation_issues = validate_through(
            config,
            registry,
            config_path=args.config,
            through=ValidationPhase(phase),
        )
        if validation_issues:
            _print_issues(validation_issues)
            issue_phases = {issue.phase.value for issue in validation_issues}
            if issue_phases & {"parse", "static"}:
                return 2
            if "resolve" in issue_phases:
                return 3
            if issue_phases & {"capability", "dataset"}:
                return 4
            return 5
        print("valid")
        return 0
    static_issues = static_validate(config, registry, config_path=args.config)
    if static_issues:
        _print_issues(static_issues)
        return 2
    if args.command == "inspect":
        value = (
            resolve_config_paths(config, config_path=args.config, check_exists=False)[0]
            if args.resolved
            else config.model_dump(mode="json")
        )
        print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    try:
        result = execute(config, config_path=args.config)
    except MIError as error:
        _print_issues(error.issues)
        phases = {issue.phase.value for issue in error.issues}
        if "resolve" in phases:
            return 3
        if phases & {"capability", "dataset"}:
            return 4
        return 5
    if int(os.environ.get("RANK", "0")) != 0:
        return 0
    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "manifest": str(result.manifest_path),
                "cache_hits": result.cache_hits,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0
