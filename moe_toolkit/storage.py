"""Bounded-memory safetensors inspection and byte copying."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import struct
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, cast

SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}
FLOATS = frozenset({"F16", "BF16", "F32", "F64"})
CHUNK = 8 * 1024 * 1024


def canonical(value: Any) -> bytes:
    """Encode JSON deterministically."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    """Write canonical JSON."""
    path.write_bytes(canonical(value))


def digest(path: Path) -> str:
    """Hash a file without loading it into memory."""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(CHUNK):
            result.update(block)
    return result.hexdigest()


def child(root: Path, name: str) -> Path:
    """Resolve a checkpoint-relative file name without escaping its root."""
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or Path(name).is_absolute():
        raise ValueError(f"Invalid relative path: {name}")
    return path


@dataclass(frozen=True)
class TensorInfo:
    """Physical tensor metadata."""

    shape: tuple[int, ...]
    dtype: str
    offset: int
    size: int


@dataclass(frozen=True)
class TensorSlice:
    """A rectangular view into one physical tensor."""

    shard: str
    key: str
    shape: tuple[int, ...]
    dtype: str
    bounds: tuple[tuple[int, int], ...]

    @property
    def view_shape(self) -> tuple[int, ...]:
        """Return the dimensions of the selected region."""
        return tuple(stop - start for start, stop in self.bounds)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON representation."""
        return {
            "shard": self.shard,
            "key": self.key,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "bounds": [list(pair) for pair in self.bounds],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TensorSlice:
        """Decode a serialized slice."""
        return cls(
            str(data["shard"]),
            str(data["key"]),
            tuple(data["shape"]),
            str(data["dtype"]),
            tuple(tuple(pair) for pair in data["bounds"]),
        )


def header(path: Path) -> dict[str, TensorInfo]:
    """Read and validate a safetensors header without reading tensor data."""
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        length = struct.unpack("<Q", prefix)[0]
        if length > min(file_size - 8, 100_000_000):
            raise ValueError(f"Invalid safetensors header length: {path}")
        data = cast(dict[str, dict[str, Any]], json.loads(stream.read(length)))
    base = 8 + length
    result: dict[str, TensorInfo] = {}
    intervals: list[tuple[int, int]] = []
    for key, value in data.items():
        if key == "__metadata__":
            continue
        shape = tuple(cast(list[int], value["shape"]))
        dtype = cast(str, value["dtype"])
        start, stop = cast(list[int], value["data_offsets"])
        if (
            dtype not in SIZES
            or any(type(dim) is not int or dim < 0 for dim in shape)
            or type(start) is not int
            or type(stop) is not int
            or start < 0
            or stop < start
            or stop - start != math.prod(shape) * SIZES[dtype]
            or base + stop > file_size
        ):
            raise ValueError(f"Invalid tensor metadata: {key}")
        result[key] = TensorInfo(shape, dtype, base + start, stop - start)
        if stop > start:
            intervals.append((start, stop))
    previous = 0
    for start, stop in sorted(intervals):
        if start != previous:
            raise ValueError(
                f"Overlapping or noncontiguous tensor data: {path}"
            )
        previous = stop
    if base + previous != file_size:
        raise ValueError(f"Unexpected trailing tensor data: {path}")
    return result


def regions(info: TensorInfo, view: TensorSlice) -> Iterator[tuple[int, int]]:
    """Yield contiguous byte ranges for a rectangular slice."""
    if info.shape != view.shape or info.dtype != view.dtype:
        raise ValueError(f"Tensor metadata changed: {view.key}")
    if len(view.bounds) != len(info.shape):
        raise ValueError(f"Invalid slice rank: {view.key}")
    for (start, stop), dim in zip(view.bounds, info.shape, strict=True):
        if not 0 <= start <= stop <= dim:
            raise ValueError(f"Invalid slice bounds: {view.key}")
    if not info.shape:
        yield info.offset, SIZES[info.dtype]
        return
    if any(start == stop for start, stop in view.bounds):
        return
    strides = [math.prod(info.shape[i + 1 :]) for i in range(len(info.shape))]
    axis = len(info.shape) - 1
    while axis > 0 and view.bounds[axis] == (0, info.shape[axis]):
        axis -= 1
    prefixes = itertools.product(*(range(a, b) for a, b in view.bounds[:axis]))
    for prefix in prefixes:
        index = sum(
            i * stride for i, stride in zip(prefix, strides, strict=False)
        )
        index += view.bounds[axis][0] * strides[axis]
        count = (view.bounds[axis][1] - view.bounds[axis][0]) * strides[axis]
        yield (
            info.offset + index * SIZES[info.dtype],
            count * SIZES[info.dtype],
        )


def copy_view(
    source: BinaryIO,
    target: BinaryIO,
    info: TensorInfo,
    view: TensorSlice,
) -> str:
    """Copy a view to the current output position and hash its bytes."""
    checksum = hashlib.sha256()
    for offset, size in regions(info, view):
        source.seek(offset)
        remaining = size
        while remaining:
            block = source.read(min(CHUNK, remaining))
            if not block:
                raise ValueError("Unexpected end of tensor")
            target.write(block)
            checksum.update(block)
            remaining -= len(block)
    return checksum.hexdigest()


def write_header(
    stream: BinaryIO, specs: Mapping[str, tuple[str, tuple[int, ...]]]
) -> None:
    """Write a canonical safetensors header in sorted key order."""
    entries = {}
    offset = 0
    for key, (dtype, shape) in sorted(specs.items()):
        size = math.prod(shape) * SIZES[dtype]
        entries[key] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size
    raw = canonical(entries)
    raw += b" " * (-len(raw) % 8)
    stream.write(struct.pack("<Q", len(raw)))
    stream.write(raw)
