"""Minimal, dependency-free reader for GGUF metadata.

QuantFit only needs architecture details and the file size. This module reads
the GGUF header, metadata key/value pairs, and tensor dimensions. It never reads
tensor data, so it is safe to use on multi-gigabyte model files.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from typing import BinaryIO, Dict, List, Optional, Tuple

from .presets import QUANTIZATIONS, ModelSpec, Quantization

GB = 1_000_000_000

_GGUF_MAGIC = b"GGUF"
_SUPPORTED_VERSIONS = (2, 3)
_MAX_METADATA_ENTRIES = 1_000_000
_MAX_TENSORS = 2_000_000
_MAX_STRING_BYTES = 64 * 1024 * 1024
_MAX_ARRAY_ITEMS = 100_000_000
_MAX_CAPTURED_ITEMS = 1_000_000
_MAX_DIMS = 8

_TYPE_UINT8 = 0
_TYPE_INT8 = 1
_TYPE_UINT16 = 2
_TYPE_INT16 = 3
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_TYPE_UINT64 = 10
_TYPE_INT64 = 11
_TYPE_FLOAT64 = 12

_FIXED_TYPES = {
    _TYPE_UINT8: ("<B", 1),
    _TYPE_INT8: ("<b", 1),
    _TYPE_UINT16: ("<H", 2),
    _TYPE_INT16: ("<h", 2),
    _TYPE_UINT32: ("<I", 4),
    _TYPE_INT32: ("<i", 4),
    _TYPE_FLOAT32: ("<f", 4),
    _TYPE_BOOL: ("<?", 1),
    _TYPE_UINT64: ("<Q", 8),
    _TYPE_INT64: ("<q", 8),
    _TYPE_FLOAT64: ("<d", 8),
}


class GGUFError(ValueError):
    """Raised when a file is not a readable GGUF model."""


@dataclass(frozen=True)
class GGUFInfo:
    file_name: str
    file_size_bytes: int
    architecture: str
    name: str
    layers: int
    heads: int
    kv_heads: int
    kv_heads_by_layer: Optional[Tuple[int, ...]]
    head_dim: int
    hidden_size: int
    max_context: int
    params_b: float
    tensor_count: int
    version: int
    warnings: Tuple[str, ...] = ()

    @property
    def file_size_gb(self) -> float:
        return self.file_size_bytes / GB

    @property
    def derived_bpw(self) -> Optional[float]:
        if self.params_b <= 0:
            return None
        return self.file_size_bytes * 8.0 / (self.params_b * GB)


class _Reader:
    def __init__(self, handle: BinaryIO, size: int) -> None:
        self.handle = handle
        self.size = size
        self.position = 0

    def read(self, count: int) -> bytes:
        if count < 0 or self.position + count > self.size:
            raise GGUFError("Unexpected end of file while reading GGUF metadata.")
        data = self.handle.read(count)
        if len(data) != count:
            raise GGUFError("Unexpected end of file while reading GGUF metadata.")
        self.position += count
        return data

    def skip(self, count: int) -> None:
        if count < 0 or self.position + count > self.size:
            raise GGUFError("Unexpected end of file while reading GGUF metadata.")
        self.handle.seek(count, os.SEEK_CUR)
        self.position += count

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def u32(self) -> int:
        return self.unpack("<I")

    def u64(self) -> int:
        return self.unpack("<Q")

    def string(self) -> str:
        length = self.u64()
        if length > _MAX_STRING_BYTES:
            raise GGUFError("GGUF string is unreasonably large.")
        return self.read(length).decode("utf-8", errors="replace")


def _skip_value(reader: _Reader, value_type: int, depth: int = 0) -> None:
    if depth > _MAX_DIMS:
        raise GGUFError("GGUF metadata arrays are nested too deeply.")
    if value_type in _FIXED_TYPES:
        reader.skip(_FIXED_TYPES[value_type][1])
        return
    if value_type == _TYPE_STRING:
        length = reader.u64()
        if length > _MAX_STRING_BYTES:
            raise GGUFError("GGUF string is unreasonably large.")
        reader.skip(length)
        return
    if value_type == _TYPE_ARRAY:
        element_type = reader.u32()
        count = reader.u64()
        if count > _MAX_ARRAY_ITEMS:
            raise GGUFError("GGUF metadata array is unreasonably large.")
        if element_type in _FIXED_TYPES:
            reader.skip(_FIXED_TYPES[element_type][1] * count)
        elif element_type == _TYPE_STRING:
            for _ in range(count):
                length = reader.u64()
                if length > _MAX_STRING_BYTES:
                    raise GGUFError("GGUF string is unreasonably large.")
                reader.skip(length)
        elif element_type == _TYPE_ARRAY:
            for _ in range(count):
                _skip_value(reader, element_type, depth + 1)
        else:
            raise GGUFError(f"Unknown GGUF array element type {element_type}.")
        return
    raise GGUFError(f"Unknown GGUF metadata type {value_type}.")


def _read_array(reader: _Reader, depth: int = 0):
    if depth > _MAX_DIMS:
        raise GGUFError("GGUF metadata arrays are nested too deeply.")
    element_type = reader.u32()
    count = reader.u64()
    if count > _MAX_CAPTURED_ITEMS:
        raise GGUFError("GGUF metadata array is too large to inspect.")
    if element_type in _FIXED_TYPES:
        fmt, size = _FIXED_TYPES[element_type]
        return [struct.unpack(fmt, reader.read(size))[0] for _ in range(count)]
    if element_type == _TYPE_STRING:
        return [reader.string() for _ in range(count)]
    if element_type == _TYPE_ARRAY:
        return [_read_array(reader, depth + 1) for _ in range(count)]
    raise GGUFError(f"Unknown GGUF array element type {element_type}.")


def _read_value(reader: _Reader, value_type: int):
    if value_type in _FIXED_TYPES:
        return reader.unpack(_FIXED_TYPES[value_type][0])
    if value_type == _TYPE_STRING:
        return reader.string()
    if value_type == _TYPE_ARRAY:
        return _read_array(reader)
    raise GGUFError(f"Unknown GGUF metadata type {value_type}.")


def _as_int(value) -> Optional[int]:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list) and value:
        first = value[0]
        if isinstance(first, int) and not isinstance(first, bool):
            return int(first)
    return None


def _detect_quantization(file_name: str) -> Optional[Quantization]:
    lowered = file_name.lower()
    for quant in QUANTIZATIONS:
        if quant.name.lower() in lowered:
            return quant
    return None


def quantization_for_gguf(
    info: GGUFInfo, requested_name: Optional[str] = None
) -> Quantization:
    """Build a display quantization whose bits/weight come from the real file."""
    detected = _detect_quantization(info.file_name)
    if requested_name and requested_name.strip().lower() != "auto":
        from .presets import get_quantization

        base = get_quantization(requested_name)
        if detected is not None and detected.name != base.name:
            raise ValueError(
                f"The filename suggests {detected.name}, but --quant asked for "
                f"{base.name}. Omit --quant or match the file."
            )
    else:
        base = detected

    bpw = info.derived_bpw if info.derived_bpw is not None else 0.0
    if base is None:
        return Quantization(
            name="GGUF",
            bpw=bpw,
            quality="measured",
            description="Bits per weight measured from the GGUF file on disk.",
        )
    return Quantization(
        name=base.name,
        bpw=bpw if bpw > 0 else base.bpw,
        quality=base.quality,
        description=f"Measured from {info.file_name}. {base.description}",
    )


def model_spec_from_gguf(info: GGUFInfo) -> ModelSpec:
    return ModelSpec(
        key="gguf",
        name=info.name,
        params_b=info.params_b,
        layers=info.layers,
        heads=info.heads,
        kv_heads=info.kv_heads,
        head_dim=info.head_dim,
        hidden_size=info.hidden_size,
        max_context=info.max_context,
        notes=f"Architecture read from a GGUF file ({info.architecture}).",
        weights_gb_override=info.file_size_gb,
        kv_heads_by_layer=info.kv_heads_by_layer,
        source="gguf",
    )


def read_gguf(path: str) -> GGUFInfo:
    """Read architecture metadata and tensor dimensions from a GGUF file."""
    file_size = os.path.getsize(path)
    if file_size < 24:
        raise GGUFError("File is too small to be a GGUF model.")

    with open(path, "rb") as handle:
        reader = _Reader(handle, file_size)
        if reader.read(4) != _GGUF_MAGIC:
            raise GGUFError("Not a GGUF file (missing GGUF magic bytes).")
        version = reader.u32()
        if version not in _SUPPORTED_VERSIONS:
            raise GGUFError(
                f"Unsupported GGUF version {version}. QuantFit supports versions 2 and 3."
            )
        tensor_count = reader.u64()
        metadata_count = reader.u64()
        if tensor_count > _MAX_TENSORS:
            raise GGUFError("GGUF tensor count is unreasonably large.")
        if metadata_count > _MAX_METADATA_ENTRIES:
            raise GGUFError("GGUF metadata entry count is unreasonably large.")

        metadata: Dict[str, object] = {}
        for _ in range(metadata_count):
            key = reader.string()
            value_type = reader.u32()
            if key.startswith("tokenizer."):
                _skip_value(reader, value_type)
                continue
            if value_type == _TYPE_ARRAY and not key.endswith(
                ".attention.head_count_kv"
            ):
                _skip_value(reader, value_type)
                continue
            metadata[key] = _read_value(reader, value_type)

        total_elements = 0
        for _ in range(tensor_count):
            reader.string()
            dimension_count = reader.u32()
            if dimension_count > _MAX_DIMS:
                raise GGUFError("GGUF tensor has too many dimensions.")
            elements = 1
            for _ in range(dimension_count):
                elements *= reader.u64()
            reader.u32()
            reader.u64()
            total_elements += elements

    architecture = metadata.get("general.architecture")
    if not isinstance(architecture, str) or not architecture:
        raise GGUFError("GGUF metadata is missing general.architecture.")

    warnings: List[str] = []
    split_count = _as_int(metadata.get("split.count"))
    if split_count is not None and split_count > 1:
        split_no = _as_int(metadata.get("split.no"))
        if split_no is not None:
            shard = f"shard {split_no + 1} of {split_count}"
        else:
            shard = f"one of {split_count} shards"
        warnings.append(
            f"This is {shard} of a split GGUF file; file size and parameter "
            "count cover only this shard."
        )
    layers = _as_int(metadata.get(f"{architecture}.block_count"))
    heads = _as_int(metadata.get(f"{architecture}.attention.head_count"))
    hidden_size = _as_int(
        metadata.get(f"{architecture}.embedding_length")
    )
    max_context = _as_int(
        metadata.get(f"{architecture}.context_length")
    )
    head_dim = _as_int(
        metadata.get(f"{architecture}.attention.key_length")
    )
    if head_dim is None:
        head_dim = _as_int(
            metadata.get(f"{architecture}.attention.value_length")
        )
    if head_dim is None and hidden_size and heads:
        head_dim = hidden_size // heads
        warnings.append(
            "Head dimension was derived from embedding length and head count."
        )

    kv_raw = metadata.get(f"{architecture}.attention.head_count_kv")
    kv_heads_by_layer: Optional[Tuple[int, ...]] = None
    kv_heads: Optional[int] = None
    if isinstance(kv_raw, list) and kv_raw:
        values = tuple(int(item) for item in kv_raw if isinstance(item, int))
        if len(values) == layers and values:
            kv_heads_by_layer = values
            kv_heads = max(values)
        elif values:
            kv_heads = values[0]
            warnings.append(
                "Per-layer KV head counts did not match the layer count; "
                "used the first value."
            )
    else:
        kv_heads = _as_int(kv_raw)

    if heads is None and kv_heads is not None:
        heads = kv_heads
        warnings.append("Attention head count was missing; used the KV head count.")
    if kv_heads is None and heads is not None:
        kv_heads = heads
        warnings.append("KV head count was missing; assumed the attention head count.")
    if max_context is None or max_context <= 0:
        max_context = 8192
        warnings.append(
            "Context length was missing or invalid; assumed 8,192 tokens."
        )

    missing = []
    if layers is None or layers <= 0:
        missing.append(f"{architecture}.block_count")
    if heads is None or heads <= 0:
        missing.append(f"{architecture}.attention.head_count")
    if kv_heads is None or kv_heads < 0:
        missing.append(f"{architecture}.attention.head_count_kv")
    if head_dim is None or head_dim <= 0:
        missing.append(f"{architecture}.attention.key_length")
    if missing:
        raise GGUFError(
            "GGUF metadata is missing required architecture values: "
            + ", ".join(missing)
        )
    if total_elements <= 0:
        raise GGUFError(
            "GGUF file contains no tensor dimensions, so size cannot be checked."
        )

    name = metadata.get("general.name")
    if not isinstance(name, str) or not name:
        name = os.path.splitext(os.path.basename(path))[0]

    return GGUFInfo(
        file_name=os.path.basename(path),
        file_size_bytes=file_size,
        architecture=architecture,
        name=name,
        layers=layers,
        heads=heads,
        kv_heads=kv_heads,
        kv_heads_by_layer=kv_heads_by_layer,
        head_dim=head_dim,
        hidden_size=hidden_size if hidden_size and hidden_size > 0 else heads * head_dim,
        max_context=max_context,
        params_b=total_elements / GB,
        tensor_count=tensor_count,
        version=version,
        warnings=tuple(warnings),
    )
