"""Map logical experts to validated checkpoint slices."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from moe_toolkit.storage import (
    FLOATS,
    TensorInfo,
    TensorSlice,
    child,
    header,
    read_json,
)

Kind = Literal["routed", "shared"]


@dataclass(frozen=True)
class ArchitectureAdapter:
    """Describe a supported checkpoint layout."""

    model_type: str
    count_field: str
    width_field: str
    projections: tuple[str, str, str]
    shared_count_field: str | None = None


ADAPTERS = {
    "mixtral": ArchitectureAdapter(
        "mixtral", "num_local_experts", "intermediate_size", ("w1", "w3", "w2")
    ),
    "deepseek_v3": ArchitectureAdapter(
        "deepseek_v3",
        "n_routed_experts",
        "moe_intermediate_size",
        ("gate_proj", "up_proj", "down_proj"),
        "n_shared_experts",
    ),
}


@dataclass(frozen=True, order=True)
class ExpertId:
    """Logical identity within a layer."""

    layer: int
    index: int
    kind: Kind = "routed"

    @property
    def name(self) -> str:
        """Return a stable identifier."""
        return f"{self.layer}.{self.kind}.{self.index}"


@dataclass(frozen=True)
class ExpertRecord:
    """All projections belonging to one expert."""

    identity: ExpertId
    projections: tuple[tuple[str, TensorSlice], ...]
    router: TensorSlice | None
    activation: str
    auxiliary: tuple[tuple[str, TensorSlice], ...] = ()


@dataclass
class CheckpointManifest:
    """Validated metadata for a local checkpoint."""

    root: Path
    config: dict[str, Any]
    tensors: dict[str, tuple[str, TensorInfo]]
    experts: dict[ExpertId, ExpertRecord]
    shards: tuple[str, ...]


def select(text: str) -> list[ExpertId]:
    """Parse layer:indices groups separated by semicolons."""
    selected: set[ExpertId] = set()
    for group in text.split(";"):
        layer_text, indices = group.split(":", 1)
        layer = int(layer_text)
        if layer < 0:
            raise ValueError("Layer must be nonnegative")
        for token in indices.split(","):
            kind: Kind = "routed"
            if token.startswith("shared/"):
                kind = "shared"
                token = token[7:]
            parts = token.split("-")
            if len(parts) not in (1, 2):
                raise ValueError(f"Invalid expert range: {token}")
            start, end = int(parts[0]), int(parts[-1])
            if start < 0 or end < start or end - start > 1_000_000:
                raise ValueError(f"Invalid expert range: {token}")
            selected.update(
                ExpertId(layer, i, kind) for i in range(start, end + 1)
            )
    return sorted(selected)


def _inventory(root: Path) -> dict[str, tuple[str, TensorInfo]]:
    index = root / "model.safetensors.index.json"
    weights: dict[str, str] | None
    if index.exists():
        weights = cast(dict[str, str], read_json(index)["weight_map"])
        shards = sorted(set(weights.values()))
    else:
        weights = None
        shards = ["model.safetensors"]
    result: dict[str, tuple[str, TensorInfo]] = {}
    for shard in shards:
        for key, info in header(child(root, shard)).items():
            if key in result or (
                weights is not None and weights.get(key) != shard
            ):
                raise ValueError(f"Inconsistent checkpoint index: {key}")
            result[key] = (shard, info)
    if weights is not None and set(weights) != set(result):
        raise ValueError("Checkpoint index references missing tensors")
    return result


def _slice(
    tensors: dict[str, tuple[str, TensorInfo]],
    key: str,
    bounds: tuple[tuple[int, int], ...] | None = None,
) -> TensorSlice:
    if key not in tensors:
        raise ValueError(f"Missing tensor: {key}")
    shard, info = tensors[key]
    if info.dtype not in FLOATS:
        raise ValueError(f"Unsupported expert dtype {info.dtype}: {key}")
    return TensorSlice(
        shard,
        key,
        info.shape,
        info.dtype,
        bounds
        if bounds is not None
        else tuple((0, dim) for dim in info.shape),
    )


def _shape(view: TensorSlice, shape: tuple[int, ...]) -> TensorSlice:
    if view.view_shape != shape:
        raise ValueError(
            f"Unexpected shape for {view.key}: {view.view_shape} != {shape}"
        )
    return view


def _parameter(tensors: dict[str, tuple[str, TensorInfo]], key: str) -> str:
    """Resolve a linear module's weight or a directly stored parameter."""
    if f"{key}.weight" in tensors:
        return f"{key}.weight"
    return key


def inspect_checkpoint(path: str | Path) -> CheckpointManifest:
    """Inspect supported local Mixtral and DeepSeek V3 layouts."""
    root = Path(path).resolve()
    config = read_json(root / "config.json")
    family = config.get("model_type")
    if family not in ADAPTERS:
        raise ValueError(f"Unsupported model_type: {family}")
    adapter = ADAPTERS[family]
    if config.get("quantization_config"):
        raise ValueError("Quantized checkpoints require a separate adapter")
    tensors = _inventory(root)
    hidden = int(config["hidden_size"])
    count = int(config[adapter.count_field])
    width = int(config[adapter.width_field])
    activation = str(config.get("hidden_act", "silu"))
    if activation not in {"silu", "gelu", "relu"}:
        raise ValueError(f"Unsupported activation: {activation}")
    layers: set[tuple[int, str]] = set()
    expert_indices: dict[tuple[int, str], set[int]] = {}
    pattern = re.compile(
        r"^model\.layers\.(\d+)\.(block_sparse_moe|mlp)\.(?:experts\.|shared_experts\.)"
    )
    for key in tensors:
        if match := pattern.match(key):
            location = (int(match[1]), match[2])
            layers.add(location)
            if match[0].endswith(".experts."):
                component = key[match.end() :].split(".", 1)[0]
                if component.isdigit():
                    expert_indices.setdefault(location, set()).add(
                        int(component)
                    )
    if not layers:
        raise ValueError("No supported expert tensors found")
    if len({layer for layer, _ in layers}) != len(layers):
        raise ValueError("Multiple expert blocks found in one layer")
    if "num_hidden_layers" in config:
        first = (
            int(config.get("first_k_dense_replace", 3))
            if family == "deepseek_v3"
            else 0
        )
        expected = set(range(first, int(config["num_hidden_layers"])))
        if {layer for layer, _ in layers} != expected:
            raise ValueError(
                "Expert layers do not match the model configuration"
            )
    records: dict[ExpertId, ExpertRecord] = {}
    for layer, block in sorted(layers):
        prefix = f"model.layers.{layer}.{block}"
        router = _shape(
            _slice(tensors, f"{prefix}.gate.weight"), (count, hidden)
        )
        packed = f"{prefix}.experts.gate_up_proj" in tensors
        indices = expert_indices.get((layer, block), set())
        if indices and (packed or max(indices) >= count):
            raise ValueError(f"Unexpected expert indices in {prefix}")
        if packed:
            _shape(
                _slice(tensors, f"{prefix}.experts.gate_up_proj"),
                (count, 2 * width, hidden),
            )
            _shape(
                _slice(tensors, f"{prefix}.experts.down_proj"),
                (count, hidden, width),
            )
        for index in range(count):
            if packed:
                gate = _slice(
                    tensors,
                    f"{prefix}.experts.gate_up_proj",
                    ((index, index + 1), (0, width), (0, hidden)),
                )
                up = _slice(
                    tensors,
                    f"{prefix}.experts.gate_up_proj",
                    ((index, index + 1), (width, 2 * width), (0, hidden)),
                )
                down = _slice(
                    tensors,
                    f"{prefix}.experts.down_proj",
                    ((index, index + 1), (0, hidden), (0, width)),
                )
            else:
                gate, up, down = (
                    _slice(
                        tensors,
                        _parameter(
                            tensors, f"{prefix}.experts.{index}.{name}"
                        ),
                    )
                    for name in adapter.projections
                )
                _shape(gate, (width, hidden))
                _shape(up, (width, hidden))
                _shape(down, (hidden, width))
            row = _slice(
                tensors, router.key, ((index, index + 1), (0, hidden))
            )
            identity = ExpertId(layer, index)
            bias_key = f"{prefix}.gate.e_score_correction_bias"
            auxiliary: tuple[tuple[str, TensorSlice], ...] = ()
            if bias_key in tensors:
                _shape(_slice(tensors, bias_key), (count,))
                auxiliary = (
                    (
                        "router_bias",
                        _slice(tensors, bias_key, ((index, index + 1),)),
                    ),
                )
            records[identity] = ExpertRecord(
                identity,
                (("gate", gate), ("up", up), ("down", down)),
                row,
                activation,
                auxiliary,
            )
        shared = (
            int(config.get(adapter.shared_count_field) or 0)
            if adapter.shared_count_field
            else 0
        )
        if shared:
            base = f"{prefix}.shared_experts"
            gate_key = _parameter(tensors, f"{base}.gate_proj")
            up_key = _parameter(tensors, f"{base}.up_proj")
            down_key = _parameter(tensors, f"{base}.down_proj")
            _shape(_slice(tensors, gate_key), (shared * width, hidden))
            _shape(_slice(tensors, up_key), (shared * width, hidden))
            _shape(_slice(tensors, down_key), (hidden, shared * width))
            for index in range(shared):
                span = (index * width, (index + 1) * width)
                gate = _slice(tensors, gate_key, (span, (0, hidden)))
                up = _slice(tensors, up_key, (span, (0, hidden)))
                down = _slice(tensors, down_key, ((0, hidden), span))
                identity = ExpertId(layer, index, "shared")
                records[identity] = ExpertRecord(
                    identity,
                    (("gate", gate), ("up", up), ("down", down)),
                    None,
                    activation,
                )
    return CheckpointManifest(
        root,
        config,
        tensors,
        records,
        tuple(sorted({v[0] for v in tensors.values()})),
    )
