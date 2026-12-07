# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from server.utils.files import GgufHeader, parse_gguf_header
from server.utils.ollama_facts import summarize_ollama
from tests.unit.utils.gguf_builder import TensorSpec, build_gguf_header

_MIB = 2**20
_LLAMA = {
    "general.architecture": "llama",
    "llama.context_length": 131072,
    "llama.embedding_length": 2048,
    "llama.block_count": 1,
    "llama.attention.head_count": 32,
    "llama.attention.head_count_kv": 8,
    "tokenizer.ggml.tokens": ["a"] * 1000,
}


def _header(tensors: list[TensorSpec]) -> GgufHeader:
    head, size = build_gguf_header(_LLAMA, tensors)
    return parse_gguf_header(head, size)


def test_facts_of_an_ollama_model_add_the_token_table_and_the_manifest_layers_to_those_of_the_file() -> None:
    header = _header(
        [("token_embd.weight", (2048, 1000), 14, 8 * _MIB), ("blk.0.attn_k.weight", (64, 64), 8, 4 * _MIB)],
    )

    summary = summarize_ollama(header, projector_bytes=640 * _MIB, draft_bytes=93 * _MIB)

    assert summary is not None
    structure, facts = summary
    assert structure.arch == "llama"
    assert (facts.tensor_bytes, facts.token_embd_bytes, facts.output_tied) == (12 * _MIB, 8 * _MIB, True)
    assert (facts.token_embd_type, facts.token_embd_rows) == (14, 1000)
    assert (facts.projector_bytes, facts.draft_bytes) == (640 * _MIB, 93 * _MIB)


def test_a_model_without_a_projector_or_a_draft_layer_stores_neither() -> None:
    header = _header(
        [("token_embd.weight", (2048, 1000), 8, 8 * _MIB), ("blk.0.attn_k.weight", (64, 64), 8, 4 * _MIB)],
    )

    summary = summarize_ollama(header, projector_bytes=None, draft_bytes=None)

    assert summary is not None
    assert "projector_bytes" not in summary[1].model_dump()
    assert "draft_bytes" not in summary[1].model_dump()


def test_a_model_without_a_token_table_has_no_facts() -> None:
    header = _header([("blk.0.attn_k.weight", (64, 64), 8, 4 * _MIB)])

    assert summarize_ollama(header, projector_bytes=None, draft_bytes=None) is None
