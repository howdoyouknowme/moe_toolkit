"""Repeatable local benchmark measurements."""

from __future__ import annotations

import statistics
import tempfile
import time
from collections.abc import Callable, Iterable
from importlib import import_module
from pathlib import Path
from typing import Any

from moe_toolkit.bundle import export_bundle, load_bundle, reintegrate
from moe_toolkit.mapping import ExpertId, inspect_checkpoint
from moe_toolkit.storage import CHUNK


def _rss() -> int | None:
    try:
        psutil = import_module("psutil")
    except ImportError:
        return None
    return int(psutil.Process().memory_info().rss)


def _timed(call: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    result = call()
    return result, time.perf_counter() - start


def _summary(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    return {
        "median_seconds": statistics.median(samples),
        "p95_seconds": ordered[
            min(len(ordered) - 1, int(0.95 * len(ordered)))
        ],
        "samples_seconds": samples,
    }


def benchmark(
    checkpoint: str | Path,
    experts: Iterable[ExpertId],
    scratch: str | Path,
    *,
    repeats: int = 30,
    copy_checkpoint: bool = False,
) -> dict[str, Any]:
    """Measure inventory, export and CPU expert execution."""
    import torch
    from torch.nn import functional as F

    from moe_toolkit.trace import deterministic, environment

    if repeats < 30:
        raise ValueError("Use at least 30 measured iterations")
    deterministic()
    selected = list(experts)
    manifest, inventory = _timed(lambda: inspect_checkpoint(checkpoint))
    rss_before = _rss()
    with tempfile.TemporaryDirectory(
        dir=scratch, prefix="moe-bench-"
    ) as temporary:
        root = Path(temporary)
        bundle, export_time = _timed(
            lambda: export_bundle(checkpoint, selected, root / "bundle")
        )
        bundle_bytes = (bundle / "weights.safetensors").stat().st_size
        bank = load_bundle(bundle)
        identity = selected[0].name
        expert = bank.expert(identity)
        x = torch.zeros((128, expert.gate.shape[1]), dtype=expert.gate.dtype)

        def direct() -> Any:
            gate = F.linear(x, expert.gate)
            if expert.activation == "silu":
                gate = F.silu(gate)
            elif expert.activation == "gelu":
                gate = F.gelu(gate)
            else:
                gate = F.relu(gate)
            return F.linear(gate * F.linear(x, expert.up), expert.down)

        def measure(call: Callable[[], Any]) -> dict[str, Any]:
            for _ in range(5):
                call()
            return _summary([_timed(call)[1] for _ in range(repeats)])

        with torch.inference_mode():
            reference = measure(direct)
            module = measure(lambda: expert(x))
        report: dict[str, Any] = {
            "environment": environment(),
            "inventory_seconds": inventory,
            "tensor_count": len(manifest.tensors),
            "export_seconds": export_time,
            "bundle_bytes": bundle_bytes,
            "rss_before_bytes": rss_before,
            "rss_after_bytes": _rss(),
            "expert": identity,
            "input_shape": list(x.shape),
            "direct": reference,
            "module": module,
            "notes": "Export includes hashing. RSS is sampled, not peak.",
        }
        if copy_checkpoint:
            _, elapsed = _timed(
                lambda: reintegrate(checkpoint, bundle, root / "copy")
            )
            report["reintegration_seconds"] = elapsed
        source = manifest.root / manifest.shards[0]
        baseline = root / "sequential.bin"
        amount = 0
        start = time.perf_counter()
        with source.open("rb") as src, baseline.open("wb") as dst:
            while amount < 64 * 1024 * 1024:
                data = src.read(min(CHUNK, 64 * 1024 * 1024 - amount))
                if not data:
                    break
                dst.write(data)
                amount += len(data)
        elapsed = time.perf_counter() - start
        report["sequential_copy"] = {
            "bytes": amount,
            "seconds": elapsed,
            "bytes_per_second": amount / elapsed,
        }
    return report


def benchmark_runtime(
    checkpoint: str | Path,
    tokens: dict[str, Any],
    *,
    device: str = "cpu",
    repeats: int = 30,
) -> dict[str, Any]:
    """Measure reference and selected-route capture on identical inputs."""
    import torch

    from moe_toolkit.bundle import checkpoint_identity
    from moe_toolkit.runtime import load_reference
    from moe_toolkit.storage import canonical
    from moe_toolkit.trace import (
        TraceWriter,
        deterministic,
        environment,
        instrument_model,
    )

    if repeats < 30:
        raise ValueError("Use at least 30 measured iterations")
    deterministic()
    source = checkpoint_identity(inspect_checkpoint(checkpoint))
    model: Any = load_reference(checkpoint, device)
    ids = torch.tensor(tokens["input_ids"], dtype=torch.long, device=device)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    mask = torch.as_tensor(
        tokens.get("attention_mask", torch.ones_like(ids)), device=device
    )
    if ids.ndim != 2 or ids.shape != mask.shape or not ids.numel():
        raise ValueError("Invalid benchmark input shape")

    class MemoryWriter(TraceWriter):
        """Serialize captured events without filesystem I/O."""

        def write(self, event: dict[str, Any]) -> None:
            canonical(event)

    writer = MemoryWriter("unused", source)

    def forward() -> Any:
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        model(input_ids=ids, attention_mask=mask, use_cache=False)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        return time.perf_counter() - start

    def measure() -> dict[str, Any]:
        for _ in range(5):
            forward()
        return _summary([forward() for _ in range(repeats)])

    with torch.inference_mode():
        baseline = measure()
        with instrument_model(model):
            dispatch = measure()
        with instrument_model(model, writer=writer):
            capture = measure()
    return {
        "source": source,
        "environment": environment(),
        "device": device,
        "input_shape": list(ids.shape),
        "baseline": baseline,
        "instrumented_dispatch": dispatch,
        "selected_capture": capture,
        "capture_overhead": capture["median_seconds"]
        / baseline["median_seconds"]
        - 1,
        "notes": "Capture includes transfers and JSON encoding.",
    }
