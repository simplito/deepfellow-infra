# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Build the first bytes of a GGUF file (metadata and tensor table) for tests, without any tensor data."""

import struct
from typing import Any

TensorSpec = tuple[str, tuple[int, ...], int, int]  # name, dims, ggml type, nbytes


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _value(value: Any) -> bytes:
    match value:
        case bool():
            return struct.pack("<IB", 7, value)
        case int():
            return struct.pack("<II", 4, value)
        case float():
            return struct.pack("<If", 6, value)
        case str():
            return struct.pack("<I", 8) + _string(value)
        case [str(), *_]:
            return struct.pack("<IIQ", 9, 8, len(value)) + b"".join(_string(v) for v in value)
        case [bool(), *_]:
            return struct.pack("<IIQ", 9, 7, len(value)) + bytes(value)
        case list():
            return struct.pack("<IIQ", 9, 4, len(value)) + b"".join(struct.pack("<I", v) for v in value)
        case _:
            msg = f"Unsupported test value: {value!r}"
            raise TypeError(msg)


def build_gguf_header(metadata: dict[str, Any], tensors: list[TensorSpec]) -> tuple[bytes, int]:
    """Return the header bytes and the size of the whole file, the tensors laid out in order with the sizes given."""
    infos = b""
    offset = 0
    for name, dims, tensor_type, nbytes in tensors:
        infos += (
            _string(name)
            + struct.pack("<I", len(dims))
            + b"".join(struct.pack("<Q", d) for d in dims)
            + struct.pack("<IQ", tensor_type, offset)
        )
        offset += nbytes
    head = (
        b"GGUF"
        + struct.pack("<IQQ", 3, len(tensors), len(metadata))
        + b"".join(_string(k) + _value(v) for k, v in metadata.items())
        + infos
    )
    data_start = (len(head) + 31) // 32 * 32
    return head, data_start + offset
