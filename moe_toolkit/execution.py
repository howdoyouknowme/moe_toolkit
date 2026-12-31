"""Standalone expert modules."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Expert(nn.Module):
    """A standalone gated feed-forward expert operating on hidden states."""

    def __init__(
        self, gate: Tensor, up: Tensor, down: Tensor, activation: str
    ) -> None:
        super().__init__()
        self.gate = nn.Parameter(gate.clone(), requires_grad=False)
        self.up = nn.Parameter(up.clone(), requires_grad=False)
        self.down = nn.Parameter(down.clone(), requires_grad=False)
        self.activation = activation

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Evaluate the expert without a router."""
        gate = F.linear(hidden_states, self.gate)
        if self.activation == "silu":
            gate = F.silu(gate)
        elif self.activation == "gelu":
            gate = F.gelu(gate)
        elif self.activation == "relu":
            gate = F.relu(gate)
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")
        return F.linear(gate * F.linear(hidden_states, self.up), self.down)


class ExpertBank(nn.Module):
    """Independently runnable collection of experts."""

    def __init__(
        self,
        experts: dict[str, Expert],
        router_rows: dict[str, Tensor],
        router_biases: dict[str, Tensor],
    ) -> None:
        super().__init__()
        self.experts = nn.ModuleDict(
            {key.replace(".", "_"): value for key, value in experts.items()}
        )
        self.identities = tuple(sorted(experts))
        self._router_keys = tuple(sorted(router_rows))
        self._bias_keys = tuple(sorted(router_biases))
        for key, tensor in router_rows.items():
            self.register_buffer(f"row_{key.replace('.', '_')}", tensor)
        for key, tensor in router_biases.items():
            self.register_buffer(f"bias_{key.replace('.', '_')}", tensor)

    @property
    def router_rows(self) -> dict[str, Tensor]:
        """Return the exported router rows on the bank's current device."""
        return {
            key: self.get_buffer(f"row_{key.replace('.', '_')}")
            for key in self._router_keys
        }

    @property
    def router_biases(self) -> dict[str, Tensor]:
        """Return the exported router correction biases."""
        return {
            key: self.get_buffer(f"bias_{key.replace('.', '_')}")
            for key in self._bias_keys
        }

    def expert(self, identity: str) -> Expert:
        """Get an expert by its original logical identifier."""
        if identity not in self.identities:
            raise KeyError(identity)
        result = self.experts[identity.replace(".", "_")]
        if not isinstance(result, Expert):
            raise TypeError("Unexpected expert module")
        return result

    def forward(
        self,
        hidden_states: Tensor,
        experts: Sequence[str] | None = None,
        coefficients: Tensor | None = None,
    ) -> Tensor:
        """Run one expert or combine explicitly selected experts."""
        selected = tuple(experts) if experts is not None else self.identities
        if not selected:
            raise ValueError("Select at least one expert")
        if len(selected) == 1 and coefficients is None:
            return cast(Tensor, self.expert(selected[0])(hidden_states))
        if coefficients is None or coefficients.shape[-1] != len(selected):
            raise ValueError("Provide a coefficient for each selected expert")
        values = torch.stack(
            [self.expert(key)(hidden_states) for key in selected], dim=-2
        )
        return (values * coefficients.unsqueeze(-1)).sum(dim=-2)


def load_bank(path: str | Path, manifest: dict[str, Any]) -> ExpertBank:
    """Construct a bank from the validated bundle manifest."""
    loader: Any = import_module("safetensors.torch").load_file
    tensors: dict[str, Tensor] = loader(
        str(Path(path) / "weights.safetensors"), device="cpu"
    )
    grouped: dict[str, dict[str, Tensor]] = {}
    activations: dict[str, str] = {}
    for entry in manifest["entries"]:
        identity = entry["expert"]
        grouped.setdefault(identity, {})[entry["role"]] = tensors[
            entry["name"]
        ]
        activations[identity] = entry["activation"]
    experts = {
        key: Expert(
            value["gate"], value["up"], value["down"], activations[key]
        )
        for key, value in grouped.items()
    }
    rows = {
        key: value["router"].clone()
        for key, value in grouped.items()
        if "router" in value
    }
    biases = {
        key: value["router_bias"].clone()
        for key, value in grouped.items()
        if "router_bias" in value
    }
    return ExpertBank(experts, rows, biases)


def load_bundle(path: str | Path | None = None) -> ExpertBank:
    """Load a bundle using this file independently of the toolkit package."""
    root = Path(path) if path is not None else Path(__file__).parent
    manifest: dict[str, Any] = json.loads(
        (root / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest["format"] != 1:
        raise ValueError("Unsupported bundle format")
    checksum = hashlib.sha256()
    with (root / "weights.safetensors").open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            checksum.update(block)
    if checksum.hexdigest() != manifest["weights_digest"]:
        raise ValueError("Bundle checksum mismatch")
    return load_bank(root, manifest)
