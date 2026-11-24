# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""GGuf utils."""

import json
import struct
from contextlib import suppress
from pathlib import Path
from typing import Any

import aiofiles
from pydantic import BaseModel

from server.utils.core import positive_context_window_or_none
from server.utils.vram_calculator import ArchParams

_GGUF_SCALAR_FMTS: dict[int, str] = {
    0: "<B",
    7: "<B",  # UINT8, BOOL
    1: "<b",  # INT8
    2: "<H",
    3: "<h",  # UINT16, INT16
    4: "<I",
    5: "<i",
    6: "<f",  # UINT32, INT32, FLOAT32
    10: "<Q",
    11: "<q",
    12: "<d",  # UINT64, INT64, FLOAT64
}


def _parse_gguf_value(data: bytes, offset: int, val_type: int) -> tuple[Any, int]:
    match val_type:
        case t if fmt := _GGUF_SCALAR_FMTS.get(t):
            return struct.unpack_from(fmt, data, offset)[0], offset + struct.calcsize(fmt)
        case 8:  # STRING
            str_len = struct.unpack_from("<Q", data, offset)[0]
            offset += 8
            val = data[offset : offset + str_len].decode("utf-8", errors="replace")
            return val, offset + str_len
        case 9:  # ARRAY
            item_type = struct.unpack_from("<I", data, offset)[0]
            count = struct.unpack_from("<Q", data, offset + 4)[0]
            offset += 12
            for _ in range(count):
                _, offset = _parse_gguf_value(data, offset, item_type)
            return None, offset
        case _:
            msg = f"Unknown GGUF value type: {val_type}"
            raise ValueError(msg)


def _parse_gguf_metadata(data: bytes) -> dict[str, Any]:
    """Parse key-value metadata from a GGUF binary blob.

    GGUF is the binary format used by llama.cpp for quantized model weights.
    Spec: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md

    The header layout (little-endian):a
      bytes 0-3   magic "GGUF"
      bytes 4-7   version (uint32, must be 1/2/3)
      bytes 8-11  tensor count (uint64, skipped here)
      bytes 12-19 n_kv — number of metadata key-value pairs (uint64)
      bytes 20+   key-value pairs: each is (str_key, uint32_type, value)

    Example output for a Llama 3 8B Q4_K_M file:
      {
        "general.architecture":          "llama",
        "llama.context_length":          131072,
        "llama.embedding_length":        4096,
        "llama.block_count":             32,
        "llama.attention.head_count":    32,
        "llama.attention.head_count_kv": 8,
      }
    """
    if data[:4] != b"GGUF":
        return {}
    version = struct.unpack_from("<I", data, 4)[0]
    if version not in (1, 2, 3):
        return {}
    n_kv = struct.unpack_from("<Q", data, 12)[0]
    offset = 24
    metadata: dict[str, Any] = {}
    for _ in range(n_kv):
        if offset + 8 > len(data):
            break
        key_len = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        if offset + key_len > len(data):
            break
        key = data[offset : offset + key_len].decode("utf-8", errors="replace")
        offset += key_len
        if offset + 4 > len(data):
            break
        val_type = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        try:
            value, offset = _parse_gguf_value(data, offset, val_type)
            metadata[key] = value
        except Exception:
            break
    return metadata


class GgufTruncatedError(ValueError):
    """The chunk ends before the end of the tensor table; the caller reads a longer chunk."""


class GgufTensor(BaseModel):
    name: str
    dims: tuple[int, ...]
    type: int
    offset: int
    nbytes: int


class GgufHeader(BaseModel):
    """The structure of a GGUF file: metadata, the length of its arrays and the tensor table."""

    version: int
    file_size: int
    # Scalars, strings other than tokenizer data and numeric arrays of up to `_GGUF_MAX_KEPT_ARRAY` items.
    metadata: dict[str, Any]
    # The length of every array (the vocabulary is `tokenizer.ggml.tokens`), also of the ones not kept.
    array_lengths: dict[str, int]
    tensors: list[GgufTensor]
    data_start: int

    @property
    def architecture(self) -> str | None:
        """The `general.architecture` key."""
        arch = self.metadata.get("general.architecture")
        return arch if isinstance(arch, str) else None

    def tensor(self, name: str) -> GgufTensor | None:
        """Return the tensor with that name, if the file has it."""
        return next((t for t in self.tensors if t.name == name), None)

    @property
    def token_embedding(self) -> GgufTensor | None:
        """The token table."""
        return self.tensor("token_embd.weight")

    @property
    def output_is_tied(self) -> bool:
        """True when the file has no output matrix of its own, so the engine uses the token table for it."""
        return self.tensor("output.weight") is None


_GGUF_MAX_KEPT_ARRAY = 256
_GGUF_MAX_KEPT_STRING = 200
_GGUF_DEFAULT_ALIGNMENT = 32
_GGUF_STRING_TYPE = 8
_GGUF_ARRAY_TYPE = 9
_GGUF_NUMERIC_FMTS: dict[int, str] = {**_GGUF_SCALAR_FMTS, 7: "<?"}


def _read_gguf_string(data: bytes, offset: int) -> tuple[str, int]:
    length = struct.unpack_from("<Q", data, offset)[0]
    end = offset + 8 + length
    if end > len(data):
        raise GgufTruncatedError
    return data[offset + 8 : end].decode("utf-8", errors="replace"), end


def _read_gguf_array(data: bytes, offset: int) -> tuple[list[Any] | None, int, int]:
    """Read an array and return its items when they are few and numeric, its length and the next offset."""
    item_type, count = struct.unpack_from("<IQ", data, offset)
    offset += 12
    if item_type == _GGUF_STRING_TYPE:
        for _ in range(count):
            _, offset = _read_gguf_string(data, offset)
        return None, count, offset
    fmt = _GGUF_NUMERIC_FMTS.get(item_type)
    if fmt is None:
        msg = f"Unsupported GGUF array item type: {item_type}"
        raise ValueError(msg)
    end = offset + count * struct.calcsize(fmt)
    if end > len(data):
        raise GgufTruncatedError
    if count > _GGUF_MAX_KEPT_ARRAY:
        return None, count, end
    return list(struct.unpack_from(f"<{count}{fmt[1]}", data, offset)), count, end


def _read_gguf_metadata(data: bytes, offset: int, n_kv: int) -> tuple[dict[str, Any], dict[str, int], int]:
    metadata: dict[str, Any] = {}
    array_lengths: dict[str, int] = {}
    for _ in range(n_kv):
        key, offset = _read_gguf_string(data, offset)
        val_type = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        if val_type == _GGUF_ARRAY_TYPE:
            items, count, offset = _read_gguf_array(data, offset)
            array_lengths[key] = count
            if items is not None:
                metadata[key] = items
        elif val_type == _GGUF_STRING_TYPE:
            text, offset = _read_gguf_string(data, offset)
            if not key.startswith("tokenizer.") and len(text) < _GGUF_MAX_KEPT_STRING:
                metadata[key] = text
        else:
            fmt = _GGUF_NUMERIC_FMTS.get(val_type)
            if fmt is None:
                msg = f"Unknown GGUF value type: {val_type}"
                raise ValueError(msg)
            metadata[key], offset = struct.unpack_from(fmt, data, offset)[0], offset + struct.calcsize(fmt)
    return metadata, array_lengths, offset


def _read_gguf_tensor_table(data: bytes, offset: int, n_tensors: int) -> tuple[list[tuple[str, tuple[int, ...], int, int]], int]:
    raw: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name, offset = _read_gguf_string(data, offset)
        n_dims = struct.unpack_from("<I", data, offset)[0]
        dims = struct.unpack_from(f"<{n_dims}Q", data, offset + 4)
        offset += 4 + 8 * n_dims
        tensor_type, tensor_offset = struct.unpack_from("<IQ", data, offset)
        offset += 12
        raw.append((name, dims, tensor_type, tensor_offset))
    return raw, offset


def parse_gguf_header(data: bytes, file_size: int) -> GgufHeader:
    """Parse the metadata and the tensor table of a GGUF file from its first bytes.

    `file_size` is the size of the whole file: a tensor's size is the distance to the next tensor's offset
    (the last one runs to the end of the file), which holds for every tensor type including the ones not known here.
    Raises `GgufTruncatedError` when `data` ends before the tensor table does, and `ValueError` for anything that is not GGUF or
    has an alignment that is not a positive integer.
    Spec: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
    """
    if data[:4] != b"GGUF":
        msg = "Not a GGUF file"
        raise ValueError(msg)
    try:
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
        if version not in (2, 3):
            msg = f"Unsupported GGUF version: {version}"
            raise ValueError(msg)
        metadata, array_lengths, offset = _read_gguf_metadata(data, 24, n_kv)
        raw, offset = _read_gguf_tensor_table(data, offset, n_tensors)
    except struct.error as exc:
        raise GgufTruncatedError from exc
    alignment = metadata.get("general.alignment", _GGUF_DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment <= 0:
        msg = f"Invalid general.alignment: {alignment!r}"
        raise ValueError(msg)
    data_start = (offset + alignment - 1) // alignment * alignment
    ends = sorted({t[3] for t in raw})
    end_of = {start: (ends[i + 1] if i + 1 < len(ends) else file_size - data_start) for i, start in enumerate(ends)}
    tensors = [GgufTensor(name=n, dims=d, type=t, offset=o, nbytes=end_of[o] - o) for n, d, t, o in raw]
    return GgufHeader(
        version=version, file_size=file_size, metadata=metadata, array_lengths=array_lengths, tensors=tensors, data_start=data_start
    )


async def get_gguf_arch_params(file_path: Path | str) -> ArchParams | None:
    """Parse hidden_size, attention heads and layer count from a GGUF file."""
    with suppress(Exception):
        async with aiofiles.open(file_path, mode="rb") as f:
            chunk = await f.read(1_000_000)

        metadata = _parse_gguf_metadata(chunk)

        def find_int(suffix: str) -> int | None:
            return next((v for k, v in metadata.items() if k.endswith(suffix) and isinstance(v, int)), None)

        hidden_size = find_int(".embedding_length")
        num_heads = find_int(".attention.head_count")
        num_kv_heads = find_int(".attention.head_count_kv")
        num_layers = find_int(".block_count")

        if hidden_size is not None and num_heads is not None and num_layers is not None:
            return ArchParams(
                hidden_size=hidden_size,
                num_attention_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                num_hidden_layers=num_layers,
            )

    return None


async def get_gguf_context_window(file_path: Path | str) -> int | None:
    """Find context length in a .gguf file."""
    try:
        async with aiofiles.open(file_path, mode="rb") as f:
            chunk = await f.read(1_000_000)

        metadata = _parse_gguf_metadata(chunk)
        window = next((v for k, v in metadata.items() if k.endswith(".context_length") and isinstance(v, int)), None)
        return positive_context_window_or_none(window)

    except Exception:
        return None


async def get_model_dir_context_window(model_dir: Path | str) -> int | None:
    """Read max_position_embeddings from config.json."""
    model_dir_path = Path(model_dir) if isinstance(model_dir, str) else model_dir
    config_path = model_dir_path / "config.json"

    try:
        async with aiofiles.open(config_path) as f:
            content = await f.read()
            config_data = json.loads(content)

            # Extract the specific parameter
            value = config_data.get("max_position_embeddings")

            return positive_context_window_or_none(int(value) if value is not None else None)

    except (FileNotFoundError, json.JSONDecodeError, ValueError, KeyError):
        # Gracefully handle missing files, malformed JSON, or non-int values
        return None


async def detect_context_window_from_path(model_path: Path | str) -> int | None:
    """Detect context window under given path."""
    if str(model_path).endswith(".gguf"):
        return await get_gguf_context_window(model_path)
    return await get_model_dir_context_window(model_path)
