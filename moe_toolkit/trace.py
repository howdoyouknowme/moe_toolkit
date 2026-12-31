"""Instrument the pinned Transformers MoE dispatch implementations."""

from __future__ import annotations

import json
import math
import os
import platform
import tempfile
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from moe_toolkit.bundle import checkpoint_identity, staged_directory
from moe_toolkit.mapping import inspect_checkpoint
from moe_toolkit.runtime import (
    load_reference,
    save_tensors,
    seed_torch,
    tensor_list,
)
from moe_toolkit.storage import canonical, write_json


def deterministic() -> None:
    """Enable the reference execution settings for this process."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    seed_torch(0)


def environment() -> dict[str, Any]:
    """Describe the numerical environment used for a trace."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "threads": torch.get_num_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


class TraceWriter:
    """Write a bounded-per-forward JSONL trace and publish on success."""

    def __init__(
        self,
        path: str | Path,
        source: Mapping[str, str],
        *,
        full_scores: bool = False,
        norms: bool = False,
        domain: str = "",
    ) -> None:
        self.path = Path(path).resolve()
        self.source = dict(source)
        self.full_scores = full_scores
        self.norms = norms
        self.domain = domain
        self.context: dict[str, Any] = {}
        self.stream: TextIO | None = None
        self.temporary: Path | None = None

    def __enter__(self) -> TraceWriter:
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.path.parent,
            delete=False,
        )
        self.stream = cast(TextIO, stream)
        self.temporary = Path(stream.name)
        self.write(
            {
                "type": "header",
                "format": 1,
                "source": self.source,
                "environment": environment(),
                "domain": self.domain,
            }
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self.stream is not None:
            self.stream.close()
        if self.temporary is not None:
            try:
                if exc_type is None:
                    if self.path.exists():
                        raise FileExistsError(self.path)
                    self.temporary.rename(self.path)
            finally:
                self.temporary.unlink(missing_ok=True)

    def write(self, event: dict[str, Any]) -> None:
        """Write one event."""
        if self.stream is None:
            raise RuntimeError("Trace writer is closed")
        self.stream.write(canonical(event).decode("utf-8") + "\n")

    def record(
        self,
        layer: int,
        shape: tuple[int, ...],
        indices: Tensor,
        weights: Tensor,
        scores: Tensor | None,
        shared: int,
        rules: dict[str, Any],
        norms: Tensor | None = None,
        dispatch: Tensor | None = None,
        selection_scores: Tensor | None = None,
    ) -> None:
        """Record the exact indices and weights used at dispatch."""
        event: dict[str, Any] = {
            "type": "route",
            "layer": layer,
            "shape": list(shape),
            "indices": tensor_list(indices),
            "weights": tensor_list(weights),
            "shared": shared,
            "rules": rules,
            "context": self.context,
        }
        if self.full_scores and scores is not None:
            event["scores"] = tensor_list(scores.float())
        if self.full_scores and selection_scores is not None:
            event["selection_scores"] = tensor_list(selection_scores.float())
        if norms is not None:
            event["output_norms"] = tensor_list(norms.float())
        if dispatch is not None:
            event["dispatch_indices"] = tensor_list(dispatch)
        self.write(event)


def events(path: str | Path) -> Iterator[dict[str, Any]]:
    """Read a trace one event at a time."""
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


class Replay:
    """Consume a trace in original layer and forward order."""

    def __init__(self, path: str | Path, source: Mapping[str, str]) -> None:
        self.events = events(path)
        first = next(self.events)
        if first.get("type") != "header" or first.get("source") != dict(
            source
        ):
            raise ValueError("Replay source mismatch")
        self.context: dict[str, Any] = {}

    def take(
        self, layer: int, shape: tuple[int, ...], device: torch.device
    ) -> tuple[Tensor, Tensor]:
        """Read and validate the next routing event."""
        event = next(self.events)
        if (
            event.get("type") != "route"
            or event["layer"] != layer
            or event["shape"] != list(shape)
        ):
            raise ValueError("Replay layer or shape mismatch")
        if event["context"] != self.context:
            raise ValueError("Replay token context mismatch")
        return (
            torch.tensor(event["indices"], dtype=torch.long, device=device),
            torch.tensor(event["weights"], device=device),
        )

    def finish(self) -> None:
        """Require complete consumption of the trace."""
        if next(self.events, None) is not None:
            raise ValueError("Replay has unused events")


class RouteTape(Replay):
    """Replay in-memory routes captured from an unchanged baseline."""

    def __init__(self) -> None:
        self.routes: list[tuple[int, tuple[int, ...], Tensor, Tensor]] = []
        self.cursor = 0

    def append(
        self,
        layer: int,
        shape: tuple[int, ...],
        indices: Tensor,
        weights: Tensor,
    ) -> None:
        """Store independent routing tensors."""
        self.routes.append(
            (layer, shape, indices.detach().clone(), weights.detach().clone())
        )

    def reset(self) -> None:
        """Rewind the tape for another intervention."""
        self.cursor = 0

    def take(
        self, layer: int, shape: tuple[int, ...], device: torch.device
    ) -> tuple[Tensor, Tensor]:
        """Return the next baseline route."""
        if self.cursor >= len(self.routes):
            raise ValueError("Routing tape exhausted")
        recorded_layer, recorded_shape, indices, weights = self.routes[
            self.cursor
        ]
        if (layer, shape) != (recorded_layer, recorded_shape):
            raise ValueError("Routing tape shape or layer mismatch")
        self.cursor += 1
        return indices.to(device), weights.to(device)

    def finish(self) -> None:
        """Require all baseline routes to have been used."""
        if self.cursor != len(self.routes):
            raise ValueError("Routing tape has unused routes")


class TapeWriter(TraceWriter):
    """Capture baseline routes without writing a trace file."""

    def __init__(self, tape: RouteTape) -> None:
        super().__init__("unused", {})
        self.tape = tape

    def record(
        self,
        layer: int,
        shape: tuple[int, ...],
        indices: Tensor,
        weights: Tensor,
        scores: Tensor | None,
        shared: int,
        rules: dict[str, Any],
        norms: Tensor | None = None,
        dispatch: Tensor | None = None,
        selection_scores: Tensor | None = None,
    ) -> None:
        """Record the tensors used for dispatch."""
        self.tape.append(layer, shape, indices, weights)


class HiddenCache:
    """Collect a bounded number of valid hidden states per layer."""

    def __init__(self, limit: int) -> None:
        if limit <= 0:
            raise ValueError("Hidden cache limit must be positive")
        self.limit = limit
        self.states: dict[int, list[Tensor]] = {}
        self.tokens: dict[int, list[dict[str, Any]]] = {}

    def add(
        self, layer: int, hidden: Tensor, context: Mapping[str, Any]
    ) -> None:
        """Copy valid samples into CPU-owned storage."""
        samples = self.tokens.setdefault(layer, [])
        remaining = self.limit - len(samples)
        if remaining <= 0:
            return
        flat = hidden.detach().reshape(-1, hidden.shape[-1])
        valid = [v for row in context["valid"] for v in row]
        positions = [v for row in context["positions"] for v in row]
        ids = [v for row in context["input_ids"] for v in row]
        indices = [i for i, value in enumerate(valid) if value][:remaining]
        if indices:
            self.states.setdefault(layer, []).append(
                flat[indices].cpu().clone()
            )
            samples.extend(
                {
                    "position": positions[i],
                    "input_id": ids[i],
                    "step": context["step"],
                }
                for i in indices
            )

    def save(self, path: str | Path, source: Mapping[str, str]) -> None:
        """Publish a standalone safetensors cache."""
        with staged_directory(Path(path)) as stage:
            for layer, chunks in self.states.items():
                save_tensors(
                    {"hidden": torch.cat(chunks)},
                    stage / f"layer-{layer}.safetensors",
                )
            write_json(
                stage / "manifest.json",
                {
                    "format": 1,
                    "source": dict(source),
                    "tokens": self.tokens,
                },
            )


class InstrumentedMoE(nn.Module):
    """Reference dispatch with capture, replay and optional interventions."""

    def __init__(
        self,
        block: nn.Module,
        layer: int,
        family: str,
        writer: TraceWriter | None,
        replay: Replay | None,
        interventions: Mapping[tuple[int, int], int | None],
        cache: HiddenCache | None = None,
    ) -> None:
        super().__init__()
        self.block: Any = block
        self.layer = layer
        self.family = family
        self.writer = writer
        self.replay = replay
        self.interventions = interventions
        self.cache = cache
        self.scores: Tensor | None = None
        self.selection_scores: Tensor | None = None
        self.original_topk: Any = None
        if (
            family == "deepseek_v3"
            and writer is not None
            and writer.full_scores
        ):
            gate: Any = self.block.gate
            self.original_topk = gate.get_topk_indices

            def capture(scores: Tensor) -> Tensor:
                self.scores = scores.detach()
                self.selection_scores = (
                    scores + gate.e_score_correction_bias
                ).detach()
                return cast(Tensor, self.original_topk(scores))

            gate.get_topk_indices = capture

    def restore(self) -> None:
        """Restore the original router method."""
        if self.original_topk is not None:
            self.block.gate.get_topk_indices = self.original_topk

    def forward(self, hidden_states: Tensor) -> Any:
        """Run the pinned reference routing and dispatch operations."""
        if self.training:
            raise ValueError("Tracing requires evaluation mode")
        shape = tuple(hidden_states.shape)
        if self.cache is not None and self.writer is not None:
            self.cache.add(self.layer, hidden_states, self.writer.context)
        flat = hidden_states.reshape(-1, shape[-1])
        scores = None
        logits = None
        if self.family == "mixtral":
            logits = self.block.gate(flat)
            scores = F.softmax(logits, dim=1, dtype=torch.float32)
            weights, indices = torch.topk(scores, self.block.top_k, dim=-1)
            weights = (weights / weights.sum(dim=-1, keepdim=True)).to(
                flat.dtype
            )
        else:
            indices, weights = self.block.gate(hidden_states)
            scores = self.scores
        if self.replay is not None:
            indices, recorded = self.replay.take(
                self.layer, shape, flat.device
            )
            if (
                indices.shape != weights.shape
                or recorded.shape != weights.shape
            ):
                raise ValueError("Replay routing dimensions mismatch")
            weights = recorded.to(weights.dtype)
        dispatch = indices
        changes = {
            i: v
            for (layer, i), v in self.interventions.items()
            if layer == self.layer
        }
        if changes:
            dispatch = indices.clone()
            for old, new in changes.items():
                if new is not None and not 0 <= new < len(self.block.experts):
                    raise ValueError("Invalid replacement expert")
                dispatch[indices == old] = -1 if new is None else new
        dtype = flat.dtype if self.family == "mixtral" else weights.dtype
        result = torch.zeros(flat.shape, dtype=dtype, device=flat.device)
        norms = (
            torch.zeros_like(weights, dtype=torch.float32)
            if self.writer and self.writer.norms
            else None
        )
        for index, expert in enumerate(self.block.experts):
            token, slot = torch.where(dispatch == index)
            if token.numel() == 0:
                continue
            value = expert(flat[token]) * weights[token, slot, None]
            if norms is not None:
                norms[token, slot] = value.float().norm(dim=-1)
            result.index_add_(0, token, value.to(dtype))
        result = result.to(flat.dtype).reshape(shape)
        shared = 0
        rules: dict[str, Any] = {"capacity": "unlimited", "dropped": False}
        if self.family == "deepseek_v3":
            result = result + self.block.shared_experts(hidden_states)
            shared = int(self.block.config.n_shared_experts or 0)
            rules.update(
                {
                    key: getattr(self.block.config, key)
                    for key in (
                        "n_group",
                        "topk_group",
                        "norm_topk_prob",
                        "routed_scaling_factor",
                    )
                }
            )
        if self.writer is not None:
            self.writer.record(
                self.layer,
                shape,
                indices,
                weights,
                scores,
                shared,
                rules,
                norms,
                dispatch if changes else None,
                self.selection_scores,
            )
        return (result, logits) if self.family == "mixtral" else result


@contextmanager
def instrument_model(
    model: nn.Module,
    *,
    writer: TraceWriter | None = None,
    replay: Replay | None = None,
    interventions: Mapping[tuple[int, int], int | None] | None = None,
    cache: HiddenCache | None = None,
) -> Generator[None, None, None]:
    """Temporarily instrument supported Transformers 4.51.3 model blocks."""
    from importlib.metadata import version

    if version("transformers") != "4.51.3":
        raise ValueError("Tracing requires transformers==4.51.3")
    reference: Any = model
    family: str = reference.config.model_type
    if family not in {"mixtral", "deepseek_v3"}:
        raise ValueError(f"Unsupported tracing family: {family}")
    replaced: list[tuple[Any, str, nn.Module, InstrumentedMoE]] = []
    try:
        for index, layer in enumerate(reference.model.layers):
            attribute = "block_sparse_moe" if family == "mixtral" else "mlp"
            block = getattr(layer, attribute, None)
            expected = (
                "MixtralSparseMoeBlock"
                if family == "mixtral"
                else "DeepseekV3MoE"
            )
            if (
                not isinstance(block, nn.Module)
                or type(block).__name__ != expected
            ):
                continue
            wrapper = InstrumentedMoE(
                block,
                index,
                family,
                writer,
                replay,
                interventions or {},
                cache,
            )
            wrapper.eval()
            setattr(layer, attribute, wrapper)
            replaced.append((layer, attribute, block, wrapper))
        if not replaced:
            raise ValueError("No supported MoE blocks found")
        yield
    finally:
        for layer, attribute, block, wrapper in reversed(replaced):
            wrapper.restore()
            setattr(layer, attribute, block)


def run_trace(
    checkpoint: str | Path,
    tokens: Mapping[str, Any],
    output: str | Path,
    *,
    device: str = "cpu",
    decode_steps: int = 0,
    full_scores: bool = False,
    norms: bool = False,
    domain: str = "",
    replay_path: str | Path | None = None,
    hidden_cache: str | Path | None = None,
    cache_tokens: int = 256,
) -> None:
    """Trace local token inputs and optional greedy decoding."""
    if decode_steps < 0:
        raise ValueError("decode_steps must be nonnegative")
    deterministic()
    source = checkpoint_identity(inspect_checkpoint(checkpoint))
    replay = Replay(replay_path, source) if replay_path is not None else None
    samples = HiddenCache(cache_tokens) if hidden_cache is not None else None
    if hidden_cache is not None and Path(hidden_cache).exists():
        raise FileExistsError(hidden_cache)
    model: Any = load_reference(checkpoint, device)
    ids = torch.tensor(tokens["input_ids"], dtype=torch.long, device=device)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if ids.ndim != 2 or ids.numel() == 0:
        raise ValueError("input_ids must be a nonempty vector or matrix")
    mask = torch.as_tensor(
        tokens.get("attention_mask", torch.ones_like(ids)), device=device
    )
    if mask.shape != ids.shape or not bool(torch.all(mask[:, -1] != 0)):
        raise ValueError("Use matching attention_mask with left padding only")
    with TraceWriter(
        output, source, full_scores=full_scores, norms=norms, domain=domain
    ) as writer:
        with (
            torch.inference_mode(),
            instrument_model(
                model, writer=writer, replay=replay, cache=samples
            ),
        ):
            current = ids
            cache = None
            for step in range(decode_steps + 1):
                positions = (mask.long().cumsum(-1) - 1).clamp_min(0)[
                    :, -current.shape[1] :
                ]
                valid = mask[:, -current.shape[1] :]
                writer.context = {
                    "positions": tensor_list(positions),
                    "valid": tensor_list(valid),
                    "input_ids": tensor_list(current),
                    "step": step,
                }
                if replay is not None:
                    replay.context = writer.context
                result = model(
                    input_ids=current,
                    attention_mask=mask,
                    position_ids=positions,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = result.past_key_values
                current = result.logits[:, -1:].argmax(-1)
                mask = torch.cat((mask, torch.ones_like(current)), dim=1)
        if replay is not None:
            replay.finish()
    if samples is not None and hidden_cache is not None:
        samples.save(hidden_cache, source)


def analyze_trace(
    path: str | Path, *, coactivation: bool = False
) -> dict[str, Any]:
    """Aggregate routing statistics, excluding padded tokens."""
    layers: dict[str, Any] = {}
    domain = ""
    for event in events(path):
        if event["type"] == "header":
            domain = event.get("domain", "")
        if event["type"] != "route":
            continue
        key = str(event["layer"])
        layer = layers.setdefault(
            key,
            {
                "tokens": 0,
                "counts": {},
                "weight_sum": {},
                "weight_square_sum": {},
                "weight_min": {},
                "weight_max": {},
                "norm_sum": {},
                "pairs": {},
                "shared": event["shared"],
            },
        )
        valid = [
            item for row in event["context"].get("valid", []) for item in row
        ]
        for row, (indices, weights) in enumerate(
            zip(event["indices"], event["weights"], strict=True)
        ):
            if valid and not valid[row]:
                continue
            layer["tokens"] += 1
            for slot, (index, weight) in enumerate(
                zip(indices, weights, strict=True)
            ):
                name = str(index)
                layer["counts"][name] = layer["counts"].get(name, 0) + 1
                layer["weight_sum"][name] = (
                    layer["weight_sum"].get(name, 0.0) + weight
                )
                layer["weight_square_sum"][name] = (
                    layer["weight_square_sum"].get(name, 0.0) + weight * weight
                )
                layer["weight_min"][name] = min(
                    layer["weight_min"].get(name, weight), weight
                )
                layer["weight_max"][name] = max(
                    layer["weight_max"].get(name, weight), weight
                )
                if "output_norms" in event:
                    layer["norm_sum"][name] = (
                        layer["norm_sum"].get(name, 0.0)
                        + event["output_norms"][row][slot]
                    )
            if coactivation:
                for a in indices:
                    for b in indices:
                        if a < b:
                            pair = f"{a},{b}"
                            layer["pairs"][pair] = (
                                layer["pairs"].get(pair, 0) + 1
                            )
    for layer in layers.values():
        total = sum(layer["counts"].values())
        layer["entropy"] = (
            -sum(
                (n / total) * math.log2(n / total)
                for n in layer["counts"].values()
            )
            if total
            else 0.0
        )
    return {"domain": domain, "layers": layers}
