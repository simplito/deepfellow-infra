# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import json
from typing import Any

from server.models.registries import GgufFileFacts, GgufStructure
from server.utils.files import parse_gguf_header
from server.utils.gguf_facts import summarize_gguf
from tests.unit.utils.gguf_builder import TensorSpec, build_gguf_header

_MIB = 2**20
_LLAMA = {
    "general.architecture": "llama",
    "llama.context_length": 131072,
    "llama.embedding_length": 2048,
    "llama.block_count": 2,
    "llama.attention.head_count": 32,
    "llama.attention.head_count_kv": 8,
    "tokenizer.ggml.tokens": ["a"] * 1000,
}


def _block(layer: int, *names: str) -> list[TensorSpec]:
    return [(f"blk.{layer}.{name}.weight", (64, 64), 8, 4 * _MIB) for name in names]


def _summarize_or_none(metadata: dict[str, Any], tensors: list[TensorSpec]) -> tuple[GgufStructure, GgufFileFacts] | None:
    head, size = build_gguf_header(metadata, tensors)
    return summarize_gguf(parse_gguf_header(head, size))


def _summarize(metadata: dict[str, Any], tensors: list[TensorSpec]) -> tuple[GgufStructure, GgufFileFacts]:
    result = _summarize_or_none(metadata, tensors)
    assert result is not None
    return result


def test_summary_of_a_model_whose_output_is_tied_to_the_token_table() -> None:
    tensors: list[TensorSpec] = [
        ("token_embd.weight", (2048, 1000), 14, 8 * _MIB),
        *_block(0, "attn_k", "ffn_down"),
        *_block(1, "attn_k", "ffn_down"),
    ]

    structure, facts = _summarize(_LLAMA, tensors)

    assert (structure.arch, structure.block_count, structure.head_count, structure.head_count_kv) == ("llama", 2, 32, 8)
    assert structure.attn_layers is None
    assert structure.ssm_layers is None
    assert facts.output_tied is True
    assert facts.tensor_bytes == 24 * _MIB
    assert facts.token_embd_bytes == 8 * _MIB
    assert facts.per_layer_embd_bytes is None


def test_summary_of_a_model_with_a_separate_output_matrix() -> None:
    tensors: list[TensorSpec] = [
        ("token_embd.weight", (2048, 1000), 8, 8 * _MIB),
        ("output.weight", (2048, 1000), 8, 8 * _MIB),
        *_block(0, "attn_k"),
    ]

    _, facts = _summarize(_LLAMA, tensors)

    assert facts.output_tied is False
    assert facts.tensor_bytes == 20 * _MIB


def test_summary_of_a_hybrid_model_tells_the_attention_layers_from_the_recurrent_ones() -> None:
    metadata = {
        **_LLAMA,
        "general.architecture": "qwen35",
        "qwen35.context_length": 262144,
        "qwen35.embedding_length": 2048,
        "qwen35.block_count": 4,
    }
    metadata |= {
        "qwen35.attention.head_count": 8,
        "qwen35.attention.head_count_kv": 2,
        "qwen35.ssm.inner_size": 4096,
        "qwen35.ssm.state_size": 128,
    }
    metadata |= {"qwen35.ssm.group_count": 16, "qwen35.ssm.conv_kernel": 4}
    tensors: list[TensorSpec] = [("token_embd.weight", (2048, 1000), 8, 8 * _MIB)]
    for layer in (0, 1, 2):
        tensors += _block(layer, "attn_qkv", "ssm_conv1d", "ssm_out")
    tensors += _block(3, "attn_k", "ffn_down")

    structure, _ = _summarize(metadata, tensors)

    assert structure.attn_layers == [3]
    assert structure.ssm_layers == [0, 1, 2]
    assert (structure.ssm_inner_size, structure.ssm_state_size, structure.ssm_group_count, structure.ssm_conv_kernel) == (4096, 128, 16, 4)


def test_summary_keeps_a_per_layer_array_of_kv_heads_and_the_per_layer_embedding_bytes() -> None:
    metadata = {
        **_LLAMA,
        "llama.attention.head_count_kv": [8, 0],
        "llama.attention.sliding_window": 512,
        "llama.attention.sliding_window_pattern": [True, False],
    }
    tensors: list[TensorSpec] = [
        ("token_embd.weight", (2048, 1000), 8, 8 * _MIB),
        ("per_layer_token_embd.weight", (2048, 1000), 8, 6 * _MIB),
        *_block(0, "attn_k"),
    ]

    structure, facts = _summarize(metadata, tensors)

    assert structure.head_count_kv == [8, 0]
    assert structure.sliding_window == 512
    assert structure.sliding_window_pattern == [True, False]
    assert facts.per_layer_embd_bytes == 6 * _MIB


def test_summary_is_none_when_a_key_every_estimate_needs_is_missing() -> None:
    metadata = {k: v for k, v in _LLAMA.items() if k != "llama.block_count"}

    assert _summarize_or_none(metadata, [("token_embd.weight", (2048, 1000), 8, 8 * _MIB)]) is None


def test_summary_is_none_without_a_token_table() -> None:
    assert _summarize_or_none(_LLAMA, _block(0, "attn_k")) is None


def test_summary_stays_compact() -> None:
    metadata = {
        **_LLAMA,
        "general.architecture": "qwen35",
        "qwen35.context_length": 262144,
        "qwen35.embedding_length": 2048,
        "qwen35.block_count": 24,
    }
    metadata |= {
        "qwen35.attention.head_count": 8,
        "qwen35.attention.head_count_kv": 2,
        "qwen35.attention.key_length": 256,
        "qwen35.attention.value_length": 256,
    }
    metadata |= {"qwen35.ssm.inner_size": 4096, "qwen35.ssm.state_size": 128, "qwen35.ssm.group_count": 16, "qwen35.ssm.conv_kernel": 4}
    tensors: list[TensorSpec] = [("token_embd.weight", (2048, 248320), 8, 8 * _MIB)]
    for layer in range(24):
        tensors += _block(layer, "attn_k") if layer % 4 == 3 else _block(layer, "attn_qkv", "ssm_conv1d")

    structure, facts = _summarize(metadata, tensors)

    # The design counted about 370 bytes per repository and 74 per file; the file facts also hold
    # the file size and the token table's type and rows.
    assert len(json.dumps(structure.model_dump(), separators=(",", ":"))) < 500
    assert len(json.dumps(facts.model_dump(), separators=(",", ":"))) < 160


def test_summary_is_none_without_an_architecture() -> None:
    assert (
        _summarize_or_none(
            {k: v for k, v in _LLAMA.items() if k != "general.architecture"}, [("token_embd.weight", (2048, 1000), 8, 8 * _MIB)]
        )
        is None
    )


def _with_mtp_layer(extra_tensors: list[TensorSpec]) -> list[TensorSpec]:
    return [("token_embd.weight", (2048, 1000), 8, 8 * _MIB), *_block(0, "attn_k"), *_block(1, "attn_k"), *extra_tensors]


def test_summary_leaves_out_the_layer_of_the_next_token_prediction_head() -> None:
    metadata = {**_LLAMA, "llama.block_count": 3, "llama.nextn_predict_layers": 1}
    head = [*_block(2, "attn_k", "ffn_down"), ("blk.2.nextn.eh_proj.weight", (64, 64), 8, 4 * _MIB)]

    structure, facts = _summarize(metadata, _with_mtp_layer(head))

    assert structure.block_count == 2
    assert structure.attn_layers is None
    assert facts.tensor_bytes == (8 + 4 + 4) * _MIB


def test_a_file_with_the_head_and_a_file_without_it_have_the_same_structure_and_weights() -> None:
    with_head = [*_block(2, "attn_k"), ("blk.2.nextn.eh_proj.weight", (64, 64), 8, 4 * _MIB)]

    with_structure, with_facts = _summarize({**_LLAMA, "llama.block_count": 3, "llama.nextn_predict_layers": 1}, _with_mtp_layer(with_head))
    without_structure, without_facts = _summarize({**_LLAMA, "llama.block_count": 2, "llama.nextn_predict_layers": 0}, _with_mtp_layer([]))

    assert with_structure == without_structure
    assert with_facts == without_facts.model_copy(update={"file_bytes": with_facts.file_bytes})


def test_a_file_of_the_next_token_prediction_head_alone_is_no_model() -> None:
    metadata = {**_LLAMA, "llama.block_count": 3, "llama.nextn_predict_layers": 1}
    tensors: list[TensorSpec] = [("token_embd.weight", (2048, 1000), 8, 8 * _MIB), *_block(2, "attn_k")]

    assert _summarize_or_none(metadata, tensors) is None


def test_summary_of_a_model_whose_layers_are_not_named_blk_is_kept() -> None:
    tensors: list[TensorSpec] = [("token_embd.weight", (2048, 1000), 8, 8 * _MIB), ("enc.blk.0.attn_k.weight", (64, 64), 8, 4 * _MIB)]

    structure, facts = _summarize({**_LLAMA, "llama.block_count": 1}, tensors)

    assert structure.block_count == 1
    assert facts.tensor_bytes == 12 * _MIB
