"""Load the local Transformers reference runtime."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from operator import methodcaller
from pathlib import Path
from typing import Any, cast

from torch import Tensor, nn


def seed_torch(seed: int) -> None:
    """Seed PyTorch through its public API."""
    seed_function = cast(
        Callable[[int], Any], import_module("torch").manual_seed
    )
    seed_function(seed)


def tensor_list(tensor: Tensor) -> list[Any]:
    """Convert a detached tensor to JSON-compatible values."""
    return cast(list[Any], methodcaller("tolist")(tensor.detach().cpu()))


def load_tensors(path: str | Path) -> dict[str, Tensor]:
    """Load CPU tensors through the safetensors API."""
    module = import_module("safetensors.torch")
    loader = cast(Callable[..., dict[str, Tensor]], module.load_file)
    return loader(str(path), device="cpu")


def save_tensors(tensors: dict[str, Tensor], path: str | Path) -> None:
    """Write tensors through the safetensors API."""
    module = import_module("safetensors.torch")
    writer = cast(Callable[..., None], module.save_file)
    writer(tensors, str(path))


def load_reference(checkpoint: str | Path, device: str) -> nn.Module:
    """Load a local model without executing checkpoint-provided Python."""
    transformers = import_module("transformers")
    factory: Any = transformers.AutoModelForCausalLM
    model: Any = factory.from_pretrained(
        str(checkpoint),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype="auto",
        attn_implementation="eager",
    )
    return cast(nn.Module, model.to(device).eval())
