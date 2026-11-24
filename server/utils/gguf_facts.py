# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Reduce a parsed GGUF header to the compact facts the memory estimate needs (see `GgufStructure` and `GgufFileFacts`)."""

import re

from server.models.registries import GgufFileFacts, GgufStructure
from server.utils.files import GgufHeader, GgufTensor

_BLOCK_TENSOR_RE = re.compile(r"blk\.(\d+)\.(.+)\.weight$")
_BLOCK_PREFIX_RE = re.compile(r"blk\.(\d+)\.")
_ATTENTION_TENSORS = ("attn_k", "attn_qkv")


def _layer_roles(tensors: list[GgufTensor]) -> tuple[set[int], set[int]]:
    """Return the layers that own attention tensors and the layers that own recurrent-state tensors.

    A hybrid model keeps a fused attention-like projection in its linear layers too,
    so a layer with state tensors is not an attention layer.
    """
    attention: set[int] = set()
    recurrent: set[int] = set()
    for tensor in tensors:
        match = _BLOCK_TENSOR_RE.match(tensor.name)
        if not match:
            continue
        layer, what = int(match.group(1)), match.group(2)
        if what in _ATTENTION_TENSORS:
            attention.add(layer)
        if what.startswith("ssm_") or what in ("shortconv.in_proj", "shortconv.conv") or "conv1d" in what:
            recurrent.add(layer)
    return attention - recurrent, recurrent


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _trunk_tensors(tensors: list[GgufTensor], trunk_layers: int) -> list[GgufTensor]:
    """Return the tensors without the layers behind the trunk: the next-token-prediction head, which the engine does not load by default."""
    kept: list[GgufTensor] = []
    for tensor in tensors:
        match = _BLOCK_PREFIX_RE.match(tensor.name)
        if match is None or int(match.group(1)) < trunk_layers:
            kept.append(tensor)
    return kept


def summarize_gguf(header: GgufHeader) -> tuple[GgufStructure, GgufFileFacts] | None:
    """Return the structure and the file facts of a model, or `None` when its metadata lacks a key every estimate needs.

    A file may carry the layers of a next-token-prediction head (`nextn_predict_layers`) after the layers of the model. llama.cpp loads no
    tensor of them and keeps no cache for them unless it is asked to, so they are left out; a file of such layers alone is no model.
    """
    arch = header.architecture
    if arch is None:
        return None

    def get(key: str) -> object:
        return header.metadata.get(f"{arch}.{key}")

    context_length, block_count, embedding_length, head_count = (
        _int_or_none(get(k)) for k in ("context_length", "block_count", "embedding_length", "attention.head_count")
    )
    if context_length is None or block_count is None or embedding_length is None or head_count is None:
        return None
    token_table = header.token_embedding
    if token_table is None:
        return None

    head_layers = _int_or_none(get("nextn_predict_layers")) or 0
    block_count -= head_layers
    tensors = _trunk_tensors(header.tensors, block_count)
    if head_layers and (block_count <= 0 or not any(_BLOCK_PREFIX_RE.match(t.name) for t in tensors)):
        return None
    attention_layers, recurrent_layers = _layer_roles(tensors)
    kv_heads = get("attention.head_count_kv")
    pattern = get("attention.sliding_window_pattern")
    causal = get("attention.causal")
    structure = GgufStructure(
        arch=arch,
        context_length=context_length,
        block_count=block_count,
        embedding_length=embedding_length,
        head_count=head_count,
        head_count_kv=[int(v) for v in kv_heads] if isinstance(kv_heads, list) else _int_or_none(kv_heads),
        key_length=_int_or_none(get("attention.key_length")),
        value_length=_int_or_none(get("attention.value_length")),
        key_length_swa=_int_or_none(get("attention.key_length_swa")),
        value_length_swa=_int_or_none(get("attention.value_length_swa")),
        sliding_window=_int_or_none(get("attention.sliding_window")),
        sliding_window_pattern=[bool(v) for v in pattern] if isinstance(pattern, list) else None,
        shared_kv_layers=_int_or_none(get("attention.shared_kv_layers")),
        attn_layers=None if not recurrent_layers and attention_layers == set(range(block_count)) else sorted(attention_layers),
        ssm_layers=sorted(recurrent_layers) or None,
        ssm_inner_size=_int_or_none(get("ssm.inner_size")),
        ssm_state_size=_int_or_none(get("ssm.state_size")),
        ssm_group_count=_int_or_none(get("ssm.group_count")),
        ssm_conv_kernel=_int_or_none(get("ssm.conv_kernel")),
        shortconv_l_cache=_int_or_none(get("shortconv.l_cache")),
        causal=causal if isinstance(causal, bool) else None,
        kv_lora_rank=_int_or_none(get("attention.kv_lora_rank")),
    )
    per_layer = header.tensor("per_layer_token_embd.weight")
    facts = GgufFileFacts(
        file_bytes=header.file_size,
        tensor_bytes=sum(t.nbytes for t in tensors),
        token_embd_bytes=token_table.nbytes,
        per_layer_embd_bytes=per_layer.nbytes if per_layer else None,
        output_tied=header.output_is_tied,
    )
    return structure, facts
