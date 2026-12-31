"""Canonical expert bundles and copy-on-write checkpoint reintegration."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from moe_toolkit.execution import ExpertBank

from moe_toolkit.mapping import (
    CheckpointManifest,
    ExpertId,
    inspect_checkpoint,
)
from moe_toolkit.storage import (
    CHUNK,
    TensorSlice,
    child,
    copy_view,
    digest,
    header,
    read_json,
    regions,
    write_header,
    write_json,
)

FORMAT = 1


@contextmanager
def staged_directory(destination: Path) -> Generator[Path, None, None]:
    """Publish a complete directory only after successful construction."""
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".moe-", dir=destination.parent))
    try:
        yield temporary
        if destination.exists():
            raise FileExistsError(destination)
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _outside(root: Path, destination: Path) -> None:
    if destination.resolve().is_relative_to(root.resolve()):
        raise ValueError("Output must be outside the source checkpoint")


def checkpoint_identity(manifest: CheckpointManifest) -> dict[str, str]:
    """Hash source weights and configuration for reintegration validation."""
    names = set(manifest.shards) | {"config.json"}
    if (manifest.root / "model.safetensors.index.json").exists():
        names.add("model.safetensors.index.json")
    return {name: digest(child(manifest.root, name)) for name in sorted(names)}


def _entries(
    manifest: CheckpointManifest, experts: Iterable[ExpertId]
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    identities = sorted(set(experts))
    if not identities:
        raise ValueError("Select at least one expert")
    for identity in identities:
        if identity not in manifest.experts:
            raise ValueError(f"Unknown expert: {identity.name}")
        record = manifest.experts[identity]
        projections = list(record.projections)
        if record.router is not None:
            projections.append(("router", record.router))
        projections.extend(record.auxiliary)
        for role, view in projections:
            shape = view.view_shape
            if len(shape) == 3 and shape[0] == 1:
                shape = shape[1:]
            entries.append(
                {
                    "name": f"{identity.name}.{role}",
                    "expert": identity.name,
                    "role": role,
                    "activation": record.activation,
                    "shape": list(shape),
                    "dtype": view.dtype,
                    "source": view.as_dict(),
                }
            )
    return entries


def export_bundle(
    checkpoint: str | Path,
    experts: Iterable[ExpertId],
    output: str | Path,
) -> Path:
    """Stream selected expert weights into a deterministic bundle."""
    manifest = inspect_checkpoint(checkpoint)
    destination = Path(output)
    _outside(manifest.root, destination)
    entries = _entries(manifest, experts)
    identity = checkpoint_identity(manifest)
    specs = {e["name"]: (e["dtype"], tuple(e["shape"])) for e in entries}
    with staged_directory(destination) as stage:
        shutil.copyfile(
            Path(__file__).with_name("execution.py"), stage / "loader.py"
        )
        with (stage / "weights.safetensors").open("wb") as target:
            write_header(target, specs)
            for entry in sorted(entries, key=lambda item: item["name"]):
                view = TensorSlice.from_dict(entry["source"])
                info = manifest.tensors[view.key][1]
                with child(manifest.root, view.shard).open("rb") as source:
                    entry["source_digest"] = copy_view(
                        source, target, info, view
                    )
        write_json(
            stage / "manifest.json",
            {
                "format": FORMAT,
                "source": identity,
                "entries": entries,
                "weights_digest": digest(stage / "weights.safetensors"),
                "loader_digest": digest(stage / "loader.py"),
            },
        )
        validate_bundle(stage)
    return destination.resolve()


def validate_bundle(
    path: str | Path, *, check_digest: bool = True
) -> dict[str, Any]:
    """Validate bundle structure, tensor metadata and its checksum."""
    root = Path(path)
    manifest = cast(dict[str, Any], read_json(root / "manifest.json"))
    if manifest["format"] != FORMAT:
        raise ValueError("Unsupported bundle format")
    if digest(root / "loader.py") != manifest["loader_digest"]:
        raise ValueError("Bundle loader checksum mismatch")
    weights = root / "weights.safetensors"
    tensors = header(weights)
    entries = manifest["entries"]
    names = [entry["name"] for entry in entries]
    if (
        not names
        or len(set(names)) != len(names)
        or set(names) != set(tensors)
    ):
        raise ValueError("Bundle tensor names do not match manifest")
    for entry in entries:
        info = tensors[entry["name"]]
        if list(info.shape) != entry["shape"] or info.dtype != entry["dtype"]:
            raise ValueError(
                f"Bundle tensor metadata mismatch: {entry['name']}"
            )
    if check_digest and digest(weights) != manifest["weights_digest"]:
        raise ValueError(
            "Bundle checksum mismatch; use seal after intentional edits"
        )
    return manifest


def seal_bundle(path: str | Path) -> None:
    """Accept edits after validating unchanged tensor metadata."""
    root = Path(path)
    manifest = validate_bundle(root, check_digest=False)
    manifest["weights_digest"] = digest(root / "weights.safetensors")
    temporary = root / "manifest.json.tmp"
    try:
        write_json(temporary, manifest)
        os.replace(temporary, root / "manifest.json")
    finally:
        temporary.unlink(missing_ok=True)


def load_bundle(path: str | Path) -> ExpertBank:
    """Load a validated bundle into independently owned PyTorch modules."""
    from moe_toolkit.execution import load_bank

    root = Path(path)
    manifest = validate_bundle(root)
    return load_bank(root, manifest)


def save_bundle(
    bank: ExpertBank, source: str | Path, output: str | Path
) -> Path:
    """Write a new bundle containing the bank's edited parameters."""
    import torch

    from moe_toolkit.runtime import load_tensors

    root = Path(source).resolve()
    destination = Path(output).resolve()
    _outside(root, destination)
    manifest = validate_bundle(root)
    tensors = load_tensors(root / "weights.safetensors")
    specs = {
        entry["name"]: (entry["dtype"], tuple(entry["shape"]))
        for entry in manifest["entries"]
    }
    with staged_directory(destination) as stage:
        shutil.copyfile(root / "loader.py", stage / "loader.py")
        with (stage / "weights.safetensors").open("wb") as target:
            write_header(target, specs)
            for entry in sorted(
                manifest["entries"], key=lambda item: item["name"]
            ):
                identity, role = entry["expert"], entry["role"]
                expert = bank.expert(identity)
                if role in {"gate", "up", "down"}:
                    value = getattr(expert, role)
                elif role == "router":
                    value = bank.router_rows[identity]
                elif role == "router_bias":
                    value = bank.router_biases[identity]
                else:
                    raise ValueError(f"Unknown bundle role: {role}")
                value = value.detach().cpu().contiguous()
                original = tensors[entry["name"]]
                if (
                    value.shape != original.shape
                    or value.dtype != original.dtype
                ):
                    raise ValueError(
                        f"Edited tensor metadata changed: {entry['name']}"
                    )
                raw = memoryview(value.view(torch.uint8).reshape(-1).numpy())
                for offset in range(0, len(raw), CHUNK):
                    target.write(raw[offset : offset + CHUNK])
        manifest["weights_digest"] = digest(stage / "weights.safetensors")
        write_json(stage / "manifest.json", manifest)
        validate_bundle(stage)
    return destination


def _identity(name: str) -> ExpertId:
    layer, kind, index = name.split(".")
    if kind == "routed":
        return ExpertId(int(layer), int(index), "routed")
    if kind == "shared":
        return ExpertId(int(layer), int(index), "shared")
    raise ValueError(f"Invalid expert identity: {name}")


def _patch(
    source: Path,
    destination: Path,
    manifest: CheckpointManifest,
    entries: list[dict[str, Any]],
) -> None:
    bundle_header = header(source / "weights.safetensors")
    with (source / "weights.safetensors").open("rb") as bundle:
        for entry in entries:
            view = TensorSlice.from_dict(entry["source"])
            info = manifest.tensors[view.key][1]
            selected = bundle_header[entry["name"]]
            bundle.seek(selected.offset)
            with child(destination, view.shard).open("r+b") as target:
                for offset, size in regions(info, view):
                    target.seek(offset)
                    remaining = size
                    while remaining:
                        block = bundle.read(min(CHUNK, remaining))
                        if not block:
                            raise ValueError("Truncated bundle")
                        target.write(block)
                        remaining -= len(block)


def reintegrate(
    checkpoint: str | Path, bundle: str | Path, output: str | Path
) -> Path:
    """Patch a new copy after validating source identity and mapping."""
    manifest = inspect_checkpoint(checkpoint)
    root = Path(bundle).resolve()
    destination = Path(output).resolve()
    _outside(manifest.root, destination)
    if destination.is_relative_to(root):
        raise ValueError("Output must be outside the bundle")
    data = validate_bundle(root)
    if data["source"] != checkpoint_identity(manifest):
        raise ValueError("Source checkpoint identity mismatch")
    expected = _entries(
        manifest, (_identity(e["expert"]) for e in data["entries"])
    )
    actual = [
        {k: v for k, v in e.items() if k != "source_digest"}
        for e in data["entries"]
    ]
    if actual != expected:
        raise ValueError("Bundle mapping differs from source checkpoint")
    for path in manifest.root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Checkpoint contains a symbolic link: {path}")
    with staged_directory(destination) as stage:
        shutil.copytree(manifest.root, stage, dirs_exist_ok=True)
        for name, checksum in data["source"].items():
            if digest(child(stage, name)) != checksum:
                raise ValueError(f"Source changed during copy: {name}")
        _patch(root, stage, manifest, data["entries"])
        inspect_checkpoint(stage)
        write_json(
            stage / "moe_reintegration.json",
            {
                "format": FORMAT,
                "source": data["source"],
                "bundle_weights_digest": data["weights_digest"],
                "patched": [e["name"] for e in data["entries"]],
            },
        )
    return destination
