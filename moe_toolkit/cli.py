"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from moe_toolkit.bundle import (
    export_bundle,
    reintegrate,
    seal_bundle,
    validate_bundle,
)
from moe_toolkit.mapping import inspect_checkpoint, select
from moe_toolkit.storage import read_json


def parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    root = argparse.ArgumentParser(prog="moe-tool")
    commands = root.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser(
        "inspect", help="Inventory a local checkpoint"
    )
    inspect.add_argument("checkpoint")
    export = commands.add_parser("export", help="Export selected experts")
    export.add_argument("checkpoint")
    export.add_argument(
        "--experts", required=True, help='For example "3:0,2-4,shared/0;4:1"'
    )
    export.add_argument("--output", required=True)
    for name in ("validate", "seal"):
        command = commands.add_parser(name)
        command.add_argument("bundle")
    merge = commands.add_parser("reintegrate", help="Write a new checkpoint")
    merge.add_argument("checkpoint")
    merge.add_argument("bundle")
    merge.add_argument("--output", required=True)
    trace = commands.add_parser("trace", help="Trace local model routing")
    trace.add_argument("checkpoint")
    trace.add_argument(
        "--input",
        required=True,
        help="JSON with input_ids and optional attention_mask",
    )
    trace.add_argument("--output", required=True)
    trace.add_argument("--device", default="cpu")
    trace.add_argument("--decode-steps", type=int, default=0)
    trace.add_argument("--full-scores", action="store_true")
    trace.add_argument("--norms", action="store_true")
    trace.add_argument("--domain", default="")
    trace.add_argument("--replay")
    trace.add_argument(
        "--hidden-cache", help="New directory for bounded hidden samples"
    )
    trace.add_argument("--cache-tokens", type=int, default=256)
    analyze = commands.add_parser("analyze", help="Aggregate a routing trace")
    analyze.add_argument("trace")
    analyze.add_argument("--coactivation", action="store_true")
    experiment = commands.add_parser(
        "evaluate", help="Evaluate fixed-routing interventions"
    )
    experiment.add_argument("checkpoint")
    experiment.add_argument(
        "--input", required=True, help="JSON with datasets and variants"
    )
    experiment.add_argument("--output", required=True)
    experiment.add_argument("--device", default="cpu")
    bench = commands.add_parser(
        "benchmark", help="Measure local CPU and disk workloads"
    )
    bench.add_argument("checkpoint")
    bench.add_argument("--experts", required=True)
    bench.add_argument(
        "--scratch", required=True, help="Existing temporary-work directory"
    )
    bench.add_argument("--output", required=True)
    bench.add_argument("--copy-checkpoint", action="store_true")
    bench.add_argument(
        "--runtime-input", help="Also benchmark routing on these token IDs"
    )
    bench.add_argument("--device", default="cpu")
    return root


def execute(args: argparse.Namespace) -> Any:
    """Execute a parsed command."""
    if args.command == "inspect":
        manifest = inspect_checkpoint(args.checkpoint)
        return {
            "model_type": manifest.config["model_type"],
            "shards": manifest.shards,
            "tensor_count": len(manifest.tensors),
            "experts": [
                {
                    "id": record.identity.name,
                    "activation": record.activation,
                    "projections": {
                        key: value.as_dict()
                        for key, value in record.projections
                    },
                    "router": record.router.as_dict()
                    if record.router
                    else None,
                    "auxiliary": {
                        key: value.as_dict() for key, value in record.auxiliary
                    },
                }
                for record in sorted(
                    manifest.experts.values(), key=lambda r: r.identity
                )
            ],
        }
    if args.command == "export":
        return {
            "output": str(
                export_bundle(
                    args.checkpoint, select(args.experts), args.output
                )
            )
        }
    if args.command == "validate":
        bundle_manifest = validate_bundle(args.bundle)
        return {"valid": True, "tensors": len(bundle_manifest["entries"])}
    if args.command == "seal":
        seal_bundle(args.bundle)
        return {"sealed": True}
    if args.command == "reintegrate":
        return {
            "output": str(
                reintegrate(args.checkpoint, args.bundle, args.output)
            )
        }
    if args.command == "trace":
        from moe_toolkit.trace import run_trace

        run_trace(
            args.checkpoint,
            read_json(Path(args.input)),
            args.output,
            device=args.device,
            decode_steps=args.decode_steps,
            full_scores=args.full_scores,
            norms=args.norms,
            domain=args.domain,
            replay_path=args.replay,
            hidden_cache=args.hidden_cache,
            cache_tokens=args.cache_tokens,
        )
        return {"output": args.output}
    if args.command == "analyze":
        from moe_toolkit.trace import analyze_trace

        return analyze_trace(args.trace, coactivation=args.coactivation)
    if args.command == "evaluate":
        from moe_toolkit.experiments import evaluate, write_evaluation

        spec = read_json(Path(args.input))
        report = evaluate(
            args.checkpoint,
            spec["datasets"],
            variants=spec.get("variants", []),
            device=args.device,
        )
        write_evaluation(args.output, report)
        return {"output": args.output}
    if args.command == "benchmark":
        from moe_toolkit.benchmark import benchmark, benchmark_runtime
        from moe_toolkit.experiments import write_evaluation

        report = benchmark(
            args.checkpoint,
            select(args.experts),
            args.scratch,
            copy_checkpoint=args.copy_checkpoint,
        )
        if args.runtime_input:
            report["runtime"] = benchmark_runtime(
                args.checkpoint,
                read_json(Path(args.runtime_input)),
                device=args.device,
            )
        write_evaluation(args.output, report)
        return {"output": args.output}
    raise ValueError("Unknown command")


def main() -> None:
    """Run the CLI and report expected input errors."""
    args = parser().parse_args()
    try:
        result = execute(args)
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        ImportError,
        RuntimeError,
    ) as exc:
        print(f"moe-tool: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
