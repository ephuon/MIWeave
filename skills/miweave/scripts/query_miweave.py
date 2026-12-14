#!/usr/bin/env python3
"""Read MIWeave operator contracts and bundled recipe knowledge without loading a model."""

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parent.parent
REFERENCES = SKILL_DIR / "references"
REPO_ROOT = SKILL_DIR.parent.parent
OPERATORS_DIR = REPO_ROOT / "src" / "mi" / "operators"


def live_inventory() -> tuple[bool, list[dict], str | None]:
    # Optional runtime imports should not write bytecode into the checkout.
    sys.dont_write_bytecode = True
    try:
        import mi  # noqa: F401
    except Exception as exc:
        return False, [], f"{type(exc).__name__}: {exc}"
    try:
        from mi.operators.builtin import install_builtin_implementations
        from mi.operators.registry import build_default_registry

        registry = build_default_registry()
        install_builtin_implementations(registry)
        records = []
        for name in registry.names():
            definition = registry.get(name)
            if definition is None:
                raise ValueError(f"Registry yielded no definition for {name}")
            module = (definition.implementation or definition.params_model).__module__
            schema = definition.params_model.model_json_schema(mode="validation")
            records.append(
                {
                    "name": name,
                    "category": module.split(".")[2],
                    "inputs": live_ports(definition.inputs),
                    "outputs": live_ports(definition.outputs),
                    "required_params": sorted(definition.required_params),
                    "allowed_params": sorted(definition.allowed_params),
                    "params_model": {
                        "name": definition.params_model.__name__,
                        "fields": schema.get("properties", {}),
                        "json_schema": schema,
                    },
                    "supported_backends": sorted(definition.supported_backends),
                    "required_operations": sorted(definition.required_operations),
                    "parallel_strategy": definition.parallel_strategy,
                    "parallel_version": definition.parallel_version,
                    "implementation_version": definition.implementation_version,
                    "implementation_available": definition.implementation_available,
                    "allows_multiple_models": definition.allows_multiple_models,
                }
            )
        return True, records, None
    except Exception as exc:
        return True, [], f"{type(exc).__name__}: {exc}"


def live_ports(ports: dict) -> dict:
    return {
        name: {
            "type_name": port.type_name,
            "required": port.required,
            "accepts_many": port.accepts_many,
            "accepted_types": sorted(port.accepted_types),
        }
        for name, port in ports.items()
    }


def static_values(node: ast.expr) -> list[str]:
    """Read only the literal collections and enum references used by current specs."""
    if not isinstance(node, ast.Call) or not node.args:
        return []
    sequence = node.args[0]
    if not isinstance(sequence, ast.List | ast.Tuple | ast.Set):
        return []
    return sorted(
        item.attr.lower() if isinstance(item, ast.Attribute) else ast.literal_eval(item)
        for item in sequence.elts
    )


def static_ports(node: ast.expr) -> dict:
    if not isinstance(node, ast.Dict):
        return {}
    result = {}
    for key, value in zip(node.keys, node.values, strict=True):
        if key is None or not isinstance(value, ast.Call) or not value.args:
            continue
        port = {
            "type_name": ast.literal_eval(value.args[0]),
            "required": True,
            "accepts_many": False,
            "accepted_types": [],
        }
        for keyword in value.keywords:
            if keyword.arg == "accepted_types":
                port[keyword.arg] = static_values(keyword.value)
            elif keyword.arg in {"required", "accepts_many"}:
                port[keyword.arg] = ast.literal_eval(keyword.value)
        result[ast.literal_eval(key)] = port
    return result


def static_inventory() -> list[dict]:
    """Extract the literal parts of the spec files without executing source code."""
    records = []
    for path in sorted(OPERATORS_DIR.glob("*/*/spec.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            record: dict[str, Any] = {"category": path.parent.parent.name}
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "IMPLEMENTATION_VERSION"
                    for target in node.targets
                ):
                    record["implementation_version"] = ast.literal_eval(node.value)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                    continue
                if node.func.id != "OperatorDefinition":
                    continue
                for keyword in node.keywords:
                    if keyword.arg in {"name", "parallel_version", "allows_multiple_models"}:
                        record[keyword.arg] = ast.literal_eval(keyword.value)
                    elif keyword.arg in {"inputs", "outputs"}:
                        record[keyword.arg] = static_ports(keyword.value)
                    elif keyword.arg in {"supported_backends", "required_operations"}:
                        record[keyword.arg] = static_values(keyword.value)
                    elif keyword.arg == "parallel_strategy":
                        value = keyword.value
                        record[keyword.arg] = (
                            value.attr.lower() if isinstance(value, ast.Attribute) else None
                        )
            if "name" in record:
                records.append(record)
        except (OSError, SyntaxError, ValueError, TypeError):
            # Future computed definitions require live introspection.
            continue
    return sorted(records, key=lambda record: record["name"])


def limitation_matches(operator: str | None, search: str | None) -> list[str]:
    text = (REFERENCES / "limitations-and-traps.md").read_text(encoding="utf-8")
    terms = [term.strip().casefold() for term in re.split(r"→|->", operator or "") if term.strip()]
    matches = []
    for line in text.splitlines():
        if not line.startswith("| ") or line.startswith(("| ---", "| Connection", "| Operator")):
            continue
        if search and search.casefold() not in line.casefold():
            continue
        references = {name.casefold() for name in re.findall(r"`([\w.]+)`", line)}
        if all(term in references for term in terms):
            matches.append(line)
    return matches


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("env", help="report checkout and live registry availability")
    operators = commands.add_parser("operators", help="list and filter known operators")
    operators.add_argument("--category")
    operators.add_argument("--backend")
    operators.add_argument("--operation")
    operators.add_argument("--search")
    operator = commands.add_parser("operator", help="inspect one operator and its limitations")
    operator.add_argument("name")
    ports = commands.add_parser("ports", help="find operators by input and output types")
    ports.add_argument("--consumes")
    ports.add_argument("--produces")
    recipes = commands.add_parser("recipes", help="search the bundled recipe index")
    recipes.add_argument("--paradigm")
    recipes.add_argument("--operator")
    recipes.add_argument("--search")
    limitations = commands.add_parser("limitations", help="find confirmed runtime boundaries")
    limitations.add_argument("--operator", help="operator name or 'upstream -> downstream'")
    limitations.add_argument("--search")
    for command in (operators, operator, ports, recipes):
        command.add_argument("--json", action="store_true", help="emit JSON on stdout")
    return parser


def dump(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def query_recipes(args: argparse.Namespace, methods: list[dict]) -> None:
    matches = []
    for entry in methods:
        if args.paradigm and args.paradigm != entry["paradigm"]:
            continue
        if args.operator:
            recipes = [item for item in entry["recipes"] if args.operator in item["operators"]]
            if not recipes:
                continue
            entry = {**entry, "recipes": recipes}
        if args.search and args.search.casefold() not in json.dumps(entry).casefold():
            continue
        matches.append(entry)
    if args.json:
        dump(matches)
    elif matches:
        for entry in matches:
            files = ", ".join(f"{item['file']} ({item['variant']})" for item in entry["recipes"])
            print(
                f"{entry['method']} [{entry['paradigm']}]\n  {files}\n  {entry['micro_protocol']}"
            )
    else:
        print("No matching recipes.")


def matching_port(ports: dict, type_name: str | None, *, consumes: bool) -> bool:
    return not type_name or any(
        type_name == port["type_name"] or (consumes and type_name in port["accepted_types"])
        for port in ports.values()
    )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "limitations":
        matches = limitation_matches(args.operator, args.search)
        print("\n".join(matches) or "No matching limitations.")
        return 0
    index = json.loads((REFERENCES / "recipes-index.json").read_text(encoding="utf-8"))
    methods = index["methods"]
    if args.command == "recipes":
        query_recipes(args, methods)
        return 0

    in_repo = (OPERATORS_DIR / "registry.py").is_file() and (REPO_ROOT / "reproduce").is_dir()
    mi_importable, records, error = live_inventory()
    source = "live"
    if error:
        source = "source_ast" if in_repo else "bundled"
        records = static_inventory() if in_repo else []
        if not records:
            source = "bundled"
            names = {
                name
                for entry in methods
                for recipe in entry["recipes"]
                for name in recipe["operators"]
            }
            records = [{"name": name} for name in sorted(names)]

    if args.command == "env":
        dump(
            {
                "skill_dir": str(SKILL_DIR),
                "in_miweave_repo": in_repo,
                "repo_root": str(REPO_ROOT) if in_repo else None,
                "mi_importable": mi_importable,
                "operator_source": source,
                "operator_count": len(records),
                "recipe_count": index["recipe_count"],
                "method_count": index["method_count"],
                "live_registry_error": error,
            }
        )
        return 0

    if error:
        notice = (
            "source AST provides partial declarations"
            if source == "source_ast"
            else "bundled recipe names only, ports and capabilities unavailable"
        )
        print(f"Live registry unavailable ({error}). Using {notice}.", file=sys.stderr)
    if args.command == "operator":
        name = args.name
        record = next((item for item in records if item["name"] == name), None)
        if record is None and source == "live":
            parser.error(f"Unknown operator {name!r}")
        result = {
            **(record or {"name": name}),
            "source": source,
            "known": record is not None,
            "limitations": limitation_matches(name, None),
        }
        if args.json:
            dump(result)
        else:
            for key, value in result.items():
                print(f"{key}: {value if isinstance(value, str) else json.dumps(value, indent=2)}")
        return 0
    if args.command == "operators":
        records = [
            item
            for item in records
            if (not args.category or args.category == item.get("category"))
            and (not args.backend or args.backend in item.get("supported_backends", []))
            and (not args.operation or args.operation in item.get("required_operations", []))
            and (not args.search or args.search.casefold() in item["name"].casefold())
        ]
    if args.command == "ports":
        records = [
            item
            for item in records
            if "inputs" in item
            and "outputs" in item
            and matching_port(item["inputs"], args.consumes, consumes=True)
            and matching_port(item["outputs"], args.produces, consumes=False)
        ]
    if args.json:
        dump(records)
    elif records:
        for item in records:
            if args.command == "ports":
                inputs = ", ".join(
                    f"{key}: {port['type_name']}" for key, port in item["inputs"].items()
                )
                outputs = ", ".join(
                    f"{key}: {port['type_name']}" for key, port in item["outputs"].items()
                )
                print(f"{item['name']} ({inputs}) -> ({outputs})")
            elif "category" in item:
                print(f"{item['name']} [{item['category']}]")
            else:
                print(item["name"])
    else:
        print("No matching operator records in the available metadata.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
