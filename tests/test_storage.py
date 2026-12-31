"""Storage layout and shard regression tests."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from safetensors.torch import save_file

from moe_toolkit.bundle import export_bundle, reintegrate
from moe_toolkit.mapping import ExpertId, inspect_checkpoint
from moe_toolkit.storage import TensorInfo, TensorSlice, regions


@given(
    st.lists(st.integers(min_value=1, max_value=5), min_size=1, max_size=4),
    st.integers(min_value=0, max_value=1000),
)
def test_rectangles(shape: list[int], seed: int) -> None:
    """Compare byte ranges with independently enumerated coordinates."""
    bounds = tuple((seed % dim, dim) for dim in shape)
    info = TensorInfo(tuple(shape), "I32", 0, math.prod(shape) * 4)
    view = TensorSlice("shard", "tensor", tuple(shape), "I32", bounds)
    actual = [
        index
        for offset, size in regions(info, view)
        for index in range(offset // 4, (offset + size) // 4)
    ]
    strides = [math.prod(shape[i + 1 :]) for i in range(len(shape))]
    expected = [
        sum(
            index * stride
            for index, stride in zip(coordinates, strides, strict=True)
        )
        for coordinates in itertools.product(*(range(a, b) for a, b in bounds))
    ]
    assert actual == expected


def test_sharded_checkpoint(tmp_path: Path) -> None:
    """Map and export tensors from an indexed checkpoint."""
    root = tmp_path / "source"
    root.mkdir()
    config = {
        "model_type": "mixtral",
        "hidden_size": 2,
        "intermediate_size": 3,
        "num_local_experts": 1,
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    prefix = "model.layers.0.block_sparse_moe"
    shards = {
        "part-1.safetensors": {
            f"{prefix}.gate.weight": torch.ones(1, 2),
            f"{prefix}.experts.0.w1.weight": torch.ones(3, 2),
        },
        "part-2.safetensors": {
            f"{prefix}.experts.0.w3.weight": torch.ones(3, 2),
            f"{prefix}.experts.0.w2.weight": torch.ones(2, 3),
        },
    }
    weight_map = {}
    for name, tensors in shards.items():
        save_file(tensors, str(root / name))
        weight_map.update(dict.fromkeys(tensors, name))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    assert len(inspect_checkpoint(root).shards) == 2
    bundle = export_bundle(root, [ExpertId(0, 0)], tmp_path / "bundle")
    copy = reintegrate(root, bundle, tmp_path / "copy")
    assert all(
        (root / name).read_bytes() == (copy / name).read_bytes()
        for name in shards
    )


def test_quantization_rejected(tmp_path: Path) -> None:
    """Reject unsupported quantized checkpoint configurations early."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "mixtral",
                "quantization_config": {"bits": 4},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Quantized"):
        inspect_checkpoint(tmp_path)
