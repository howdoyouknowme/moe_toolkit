"""Checkpoint, bundle and dispatch regression tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from moe_toolkit.bundle import (
    export_bundle,
    load_bundle,
    reintegrate,
    save_bundle,
    seal_bundle,
    validate_bundle,
)
from moe_toolkit.mapping import ExpertId, inspect_checkpoint, select
from moe_toolkit.storage import TensorInfo, TensorSlice, regions
from moe_toolkit.trace import TraceWriter, analyze_trace, deterministic


def fixture_checkpoint(
    root: Path, family: str = "mixtral", packed: bool = False
) -> Path:
    """Create a small checkpoint with identifiable expert weights."""
    root.mkdir()
    torch.manual_seed(7)
    hidden, width, count = 4, 6, 3
    config = {
        "model_type": family,
        "hidden_size": hidden,
        "hidden_act": "silu",
    }
    if family == "mixtral":
        config.update(num_local_experts=count, intermediate_size=width)
        prefix = "model.layers.2.block_sparse_moe"
    else:
        config.update(
            n_routed_experts=count,
            moe_intermediate_size=width,
            n_shared_experts=2,
        )
        prefix = "model.layers.2.mlp"
    tensors = {f"{prefix}.gate.weight": torch.randn(count, hidden)}
    if family == "deepseek_v3":
        tensors[f"{prefix}.gate.e_score_correction_bias"] = torch.randn(count)
    if packed:
        tensors[f"{prefix}.experts.gate_up_proj"] = torch.randn(
            count, 2 * width, hidden
        )
        tensors[f"{prefix}.experts.down_proj"] = torch.randn(
            count, hidden, width
        )
    else:
        names = (
            ("w1", "w3", "w2")
            if family == "mixtral"
            else ("gate_proj", "up_proj", "down_proj")
        )
        for index in range(count):
            for name, shape in zip(
                names,
                ((width, hidden), (width, hidden), (hidden, width)),
                strict=True,
            ):
                tensors[f"{prefix}.experts.{index}.{name}"] = torch.randn(
                    shape
                )
    if family == "deepseek_v3":
        for name, shape in zip(
            ("gate_proj", "up_proj", "down_proj"),
            ((2 * width, hidden), (2 * width, hidden), (hidden, 2 * width)),
            strict=True,
        ):
            tensors[f"{prefix}.shared_experts.{name}"] = torch.randn(shape)
    tensors["model.norm.weight"] = torch.ones(hidden)
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(tensors, str(root / "model.safetensors"))
    return root


@pytest.mark.parametrize(
    ("family", "packed"),
    [
        ("mixtral", False),
        ("mixtral", True),
        ("deepseek_v3", False),
    ],
)
def test_roundtrip_and_execution(
    tmp_path: Path, family: str, packed: bool
) -> None:
    """Preserve weights and execute exported experts independently."""
    root = fixture_checkpoint(tmp_path / "source", family, packed)
    manifest = inspect_checkpoint(root)
    assert ExpertId(2, 1) in manifest.experts
    ids = [ExpertId(2, 1)]
    if family == "deepseek_v3":
        ids.append(ExpertId(2, 1, "shared"))
    first = export_bundle(root, ids, tmp_path / "bundle")
    second = export_bundle(root, reversed(ids), tmp_path / "bundle2")
    for name in ("manifest.json", "weights.safetensors"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    bank = load_bundle(first)
    expert = bank.expert("2.routed.1")
    hidden = torch.randn(5, 4)
    record = manifest.experts[ExpertId(2, 1)]
    tensors = load_file(str(root / "model.safetensors"))
    selected = []
    for _, view in record.projections:
        value = tensors[view.key][tuple(slice(a, b) for a, b in view.bounds)]
        selected.append(value.reshape(value.shape[-2:]))
    gate, up, down = selected
    expected = torch.nn.functional.linear(
        torch.nn.functional.silu(torch.nn.functional.linear(hidden, gate))
        * torch.nn.functional.linear(hidden, up),
        down,
    )
    assert torch.equal(expert(hidden), expected)
    copied = reintegrate(root, first, tmp_path / "copy")
    assert (root / "model.safetensors").read_bytes() == (
        copied / "model.safetensors"
    ).read_bytes()


def test_edit_and_seal(tmp_path: Path) -> None:
    """Only selected tensor regions change after reintegration."""
    root = fixture_checkpoint(tmp_path / "source", packed=True)
    bundle = export_bundle(root, [ExpertId(2, 1)], tmp_path / "bundle")
    weights = bundle / "weights.safetensors"
    tensors = {
        key: value.clone() for key, value in load_file(str(weights)).items()
    }
    tensors["2.routed.1.gate"] += 1
    replacement = bundle / "replacement"
    save_file(tensors, str(replacement))
    replacement.replace(weights)
    with pytest.raises(ValueError, match="checksum"):
        validate_bundle(bundle)
    seal_bundle(bundle)
    copied = reintegrate(root, bundle, tmp_path / "copy")
    before = load_file(str(root / "model.safetensors"))
    after = load_file(str(copied / "model.safetensors"))
    key = "model.layers.2.block_sparse_moe.experts.gate_up_proj"
    before[key][1, :6] += 1
    assert all(torch.equal(before[name], after[name]) for name in before)
    assert not torch.equal(
        load_file(str(root / "model.safetensors"))[key], after[key]
    )


def test_edit_loaded_module(tmp_path: Path) -> None:
    """Save an independently edited module and reintegrate it."""
    root = fixture_checkpoint(tmp_path / "source")
    original = export_bundle(root, [ExpertId(2, 0)], tmp_path / "bundle")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import loader; assert loader.load_bundle().identities",
        ],
        cwd=original,
        check=True,
    )
    bank = load_bundle(original)
    bank.expert("2.routed.0").gate.add_(1)
    edited = save_bundle(bank, original, tmp_path / "edited")
    assert torch.equal(
        load_bundle(edited).expert("2.routed.0").gate,
        bank.expert("2.routed.0").gate,
    )
    reintegrate(root, edited, tmp_path / "copy")


def test_reject_changed_source_and_overwrite(tmp_path: Path) -> None:
    """Reject stale sources and existing destinations."""
    root = fixture_checkpoint(tmp_path / "source")
    bundle = export_bundle(root, [ExpertId(2, 0)], tmp_path / "bundle")
    with pytest.raises(FileExistsError):
        export_bundle(root, [ExpertId(2, 0)], bundle)
    config = root / "config.json"
    config.write_text(
        config.read_text(encoding="utf-8") + " ", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="identity"):
        reintegrate(root, bundle, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_regions() -> None:
    """Rectangular slices produce correct contiguous byte ranges."""
    info = TensorInfo((2, 3, 4), "I32", 10, 96)
    view = TensorSlice("x", "y", info.shape, "I32", ((0, 2), (1, 3), (1, 3)))
    assert list(regions(info, view)) == [(30, 8), (46, 8), (78, 8), (94, 8)]
    with pytest.raises(ValueError):
        list(
            regions(info, TensorSlice("x", "y", info.shape, "I32", ((0, 3),)))
        )


def test_selection() -> None:
    """Parse ranges and shared expert identities."""
    assert set(select("2:0,2-3,shared/0;3:1")) == {
        ExpertId(2, 0),
        ExpertId(2, 2),
        ExpertId(2, 3),
        ExpertId(2, 0, "shared"),
        ExpertId(3, 1),
    }


def test_trace_analysis(tmp_path: Path) -> None:
    """Exclude padding from aggregate statistics."""
    deterministic()
    path = tmp_path / "trace.jsonl"
    with TraceWriter(path, {}) as writer:
        writer.context = {"valid": [[0, 1]]}
        writer.record(
            2,
            (1, 2, 4),
            torch.tensor([[0, 1], [1, 2]]),
            torch.tensor([[0.5, 0.5], [0.25, 0.75]]),
            None,
            1,
            {},
        )
    layer = analyze_trace(path, coactivation=True)["layers"]["2"]
    assert layer["tokens"] == 1
    assert layer["counts"] == {"1": 1, "2": 1}
    assert layer["pairs"] == {"1,2": 1}


def test_cli(tmp_path: Path) -> None:
    """Exercise the command-line checkpoint workflow."""
    root = fixture_checkpoint(tmp_path / "source")
    bundle, copied = tmp_path / "bundle", tmp_path / "copy"

    def run(*args: str) -> dict:
        result = subprocess.run(
            [sys.executable, "-m", "moe_toolkit.cli", *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(result.stdout)

    assert run("inspect", str(root))["model_type"] == "mixtral"
    run("export", str(root), "--experts", "2:0-1", "--output", str(bundle))
    assert run("validate", str(bundle))["valid"]
    run("reintegrate", str(root), str(bundle), "--output", str(copied))
    assert copied.exists()
