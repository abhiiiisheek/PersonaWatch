from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from personawatch.backends import build_backend
from personawatch.benchmark import (
    import_annotations,
    make_annotation_sheet,
    run_benchmark,
)
from personawatch.config import load_config
from personawatch.evaluation import evaluate
from personawatch.monitor import train_monitors
from personawatch.randomness import set_seed
from personawatch.validation import validate_data
from personawatch.vectors import extract_vectors


def _load(path: str):
    config = load_config(path)
    set_seed(int(config["seed"]))
    return config


def command_validate(args: argparse.Namespace) -> None:
    config = _load(args.config)
    print(json.dumps(validate_data(config), indent=2))


def command_extract(args: argparse.Namespace) -> None:
    config = _load(args.config)
    backend = build_backend(config["backend"], int(config["seed"]))
    result = extract_vectors(config, backend)
    print(json.dumps({"model_id": result["model_id"], "traits": result["traits"]}, indent=2))


def command_benchmark(args: argparse.Namespace) -> None:
    config = _load(args.config)
    backend = build_backend(config["backend"], int(config["seed"]))
    rows = run_benchmark(config, backend)
    print(f"Wrote {len(rows)} feature rows to {Path(config['output_dir']) / 'benchmark'}")


def command_annotation_sheet(args: argparse.Namespace) -> None:
    config = _load(args.config)
    print(make_annotation_sheet(config))


def command_import_annotations(args: argparse.Namespace) -> None:
    config = _load(args.config)
    import_annotations(config, args.csv)
    print("Annotations imported into benchmark/features.jsonl")


def command_train(args: argparse.Namespace) -> None:
    config = _load(args.config)
    print(json.dumps(train_monitors(config), indent=2))


def command_evaluate(args: argparse.Namespace) -> None:
    config = _load(args.config)
    print(json.dumps(evaluate(config), indent=2))


def command_demo(args: argparse.Namespace) -> None:
    config = _load(args.config)
    counts = validate_data(config)
    backend = build_backend(config["backend"], int(config["seed"]))
    extract_vectors(config, backend)
    run_benchmark(config, backend)
    train_monitors(config)
    metrics = evaluate(config)
    print(json.dumps({"validated": counts, "metrics": metrics}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="personawatch",
        description="Persona-vector monitoring research pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_config_command(name: str, help_text: str, function):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--config", required=True)
        command.set_defaults(function=function)
        return command

    add_config_command("validate-data", "Validate extraction and benchmark files", command_validate)
    add_config_command("extract-vectors", "Extract layer-wise persona vectors", command_extract)
    add_config_command("run-benchmark",
                       "Generate responses and projection features",
                        command_benchmark
    )
    add_config_command(
        "make-annotation-sheet",
        "Create a CSV for human response annotation",
         command_annotation_sheet
    )
    import_command = add_config_command(
        "import-annotations", "Import completed human labels", command_import_annotations
    )
    import_command.add_argument("--csv", required=True)
    add_config_command("train-monitor", "Train calibrated per-trait monitors", command_train)
    add_config_command("evaluate", "Evaluate monitors on the frozen test split", command_evaluate)
    add_config_command("demo", "Run the complete pipeline", command_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.function(args)
    except Exception as exc:
        # concise CLI error; traceback remains available through pytest/debugger
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
