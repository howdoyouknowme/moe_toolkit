"""Held-out, fixed-routing intervention experiments."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from moe_toolkit.bundle import checkpoint_identity
from moe_toolkit.mapping import ExpertId, inspect_checkpoint
from moe_toolkit.runtime import load_reference
from moe_toolkit.storage import write_json
from moe_toolkit.trace import (
    RouteTape,
    TapeWriter,
    deterministic,
    environment,
    instrument_model,
)


def evaluate(
    checkpoint: str | Path,
    datasets: Sequence[Mapping[str, Any]],
    *,
    variants: Sequence[Mapping[str, Any]] = (),
    device: str = "cpu",
) -> dict[str, Any]:
    """Compare baseline and fixed-gate interventions on token sequences.

    Each dataset has a name and input_ids. Each variant has a name and changes
    of the form {"layer": int, "expert": int, "replacement": int | None}.
    """
    deterministic()
    manifest = inspect_checkpoint(checkpoint)
    source = checkpoint_identity(manifest)
    model: Any = load_reference(checkpoint, device)
    results: list[dict[str, Any]] = []
    all_variants: list[Mapping[str, Any]] = [
        {"name": "baseline", "changes": []},
        *variants,
    ]
    for dataset in datasets:
        ids = torch.tensor(
            dataset["input_ids"], dtype=torch.long, device=device
        )
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or ids.shape[1] < 2:
            raise ValueError(
                "Evaluation requires sequences with at least two tokens"
            )
        mask = torch.as_tensor(
            dataset.get("attention_mask", torch.ones_like(ids)), device=device
        )
        if mask.shape != ids.shape:
            raise ValueError("Evaluation mask shape mismatch")
        labels = ids[:, 1:].clone()
        labels[(mask[:, 1:] == 0) | (mask[:, :-1] == 0)] = -100
        count = int((labels != -100).sum())
        if count == 0:
            raise ValueError("Evaluation has no valid next-token targets")
        tape = RouteTape()
        writer = TapeWriter(tape)
        for variant_index, variant in enumerate(all_variants):
            changes: dict[tuple[int, int], int | None] = {}
            for change in variant["changes"]:
                key = (int(change["layer"]), int(change["expert"]))
                if key in changes:
                    raise ValueError("Duplicate intervention")
                if ExpertId(*key) not in manifest.experts:
                    raise ValueError("Unknown intervention expert")
                replacement = change["replacement"]
                if (
                    replacement is not None
                    and ExpertId(key[0], replacement) not in manifest.experts
                ):
                    raise ValueError("Unknown replacement expert")
                changes[key] = change["replacement"]
            if str(device).startswith("cuda"):
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            tape.reset()
            with (
                torch.inference_mode(),
                instrument_model(
                    model,
                    interventions=changes,
                    writer=writer if variant_index == 0 else None,
                    replay=tape if variant_index else None,
                ),
            ):
                output = model(
                    input_ids=ids, attention_mask=mask, use_cache=False
                )
                loss = F.cross_entropy(
                    output.logits[:, :-1]
                    .float()
                    .reshape(-1, output.logits.shape[-1]),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
            if variant_index:
                tape.finish()
            if str(device).startswith("cuda"):
                torch.cuda.synchronize(device)
            results.append(
                {
                    "domain": dataset["name"],
                    "variant": variant["name"],
                    "changes": variant["changes"],
                    "tokens": count,
                    "mean_nll": float(loss) / count,
                    "seconds": time.perf_counter() - start,
                    "peak_cuda_bytes": torch.cuda.max_memory_allocated(device)
                    if str(device).startswith("cuda")
                    else None,
                }
            )
    return {"source": source, "environment": environment(), "results": results}


def write_evaluation(path: str | Path, report: Mapping[str, Any]) -> None:
    """Write a report without overwriting an existing file."""
    target = Path(path)
    with target.open("xb"):
        pass
    try:
        write_json(target, report)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
