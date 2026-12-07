# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from collections.abc import Callable, Sequence
from typing import Any

import pytest

from scripts.vram_validation.harness import tolerance_mib
from server.models.registries import GgufFileFacts, GgufStructure
from server.services.llamacpp_estimate import estimate_llamacpp
from server.services.ollama_estimate import estimate_ollama
from server.utils.memory_estimate.contract import MIB, MemoryEstimate, NoEstimate, UnsupportedModel
from server.utils.memory_estimate.gguf_core import kv_cache_mib, recurrent_state_mib, weights_in_memory_mib, weights_on_gpu_mib
from tests.unit.utils.vram_validation import ValidationRow, load_gguf_set, load_ollama_set

# Every profile that runs on the GGUF core, with the rows of its stored set and the way it turns a row into a figure.
GGUF_PROFILES: dict[str, tuple[Callable[[], Sequence[ValidationRow[Any]]], Callable[[Any], MemoryEstimate]]] = {
    "llamacpp": (
        lambda: load_gguf_set("llamacpp").rows,
        lambda row: estimate_llamacpp(row.structure, row.facts, on_gpu=row.on_gpu, context=row.context),
    ),
    "ollama": (
        lambda: load_ollama_set().rows,
        lambda row: estimate_ollama(row.structure, row.facts, on_gpu=row.on_gpu, host_cpu=row.host_cpu, context=row.context),
    ),
}


def _structure(**overrides: object) -> GgufStructure:
    fields: dict[str, object] = {
        "arch": "llama",
        "context_length": 8192,
        "block_count": 4,
        "embedding_length": 256,
        "head_count": 8,
        "head_count_kv": 2,
    }
    return GgufStructure.model_validate({**fields, **overrides})


def _facts(**overrides: object) -> GgufFileFacts:
    fields: dict[str, object] = {"file_bytes": 110 * MIB, "tensor_bytes": 100 * MIB, "token_embd_bytes": 20 * MIB, "output_tied": True}
    return GgufFileFacts.model_validate({**fields, **overrides})


@pytest.mark.parametrize(("engine", "profile"), GGUF_PROFILES.items())
def test_every_row_of_the_stored_set_is_within_the_tolerance(
    engine: str, profile: tuple[Callable[[], Sequence[ValidationRow[Any]]], Callable[[Any], MemoryEstimate]]
) -> None:
    load_rows, estimate = profile
    rows = load_rows()

    outside = [
        (row.model, row.group, round((figure.mib or 0) - row.measured_mib))
        for row in rows
        if (figure := estimate(row)).mib is None or abs(figure.mib - row.measured_mib) > tolerance_mib(row.measured_mib)
    ]

    assert outside == []


def test_weights_on_the_gpu_leave_the_token_table_on_the_host_when_the_output_is_separate() -> None:
    assert weights_on_gpu_mib(_facts(output_tied=True)) == 100
    assert weights_on_gpu_mib(_facts(output_tied=False)) == 80
    assert weights_on_gpu_mib(_facts(per_layer_embd_bytes=30 * MIB)) == 70


def test_weights_in_memory_count_an_untied_token_table_only_when_the_engine_loads_it() -> None:
    facts = _facts(output_tied=False)

    assert weights_in_memory_mib(facts, with_untied_token_table=False, with_per_layer_table=True) == 80
    assert weights_in_memory_mib(facts, with_untied_token_table=True, with_per_layer_table=True) == 100
    assert weights_in_memory_mib(_facts(output_tied=True), with_untied_token_table=False, with_per_layer_table=True) == 100


def test_weights_in_memory_count_the_per_layer_embeddings_only_when_the_engine_loads_them() -> None:
    facts = _facts(per_layer_embd_bytes=30 * MIB)

    assert weights_in_memory_mib(facts, with_untied_token_table=False, with_per_layer_table=False) == 70
    assert weights_in_memory_mib(facts, with_untied_token_table=False, with_per_layer_table=True) == 100
    assert weights_in_memory_mib(_facts(), with_untied_token_table=False, with_per_layer_table=False) == 100


def test_kv_cache_of_full_attention_grows_with_the_context() -> None:
    structure = _structure()  # 4 layers x 2 KV heads x (32 + 32) x 2 bytes = 1 KiB per token

    assert kv_cache_mib(structure, 4096, 4) == 4 * 2 * 64 * 2 * 4096 / MIB
    assert kv_cache_mib(structure, 8192, 4) == 2 * kv_cache_mib(structure, 4096, 4)


def test_kv_cache_of_a_window_layer_holds_one_window_per_slot_and_is_capped_by_the_context() -> None:
    structure = _structure(sliding_window=100, sliding_window_pattern=[True, False, False, False])
    per_cell = 2 * 64 * 2 / MIB  # one layer, one cell

    assert kv_cache_mib(structure, 100_000, 4) == pytest.approx(per_cell * (100 * 4 + 512) + 3 * per_cell * 100_000)
    assert kv_cache_mib(structure, 300, 4) == pytest.approx(4 * per_cell * 300)


def test_kv_cache_uses_the_pattern_of_the_architecture_when_the_file_has_none() -> None:
    structure = _structure(arch="gemma2", sliding_window=100, block_count=2)
    per_cell = 2 * 64 * 2 / MIB

    assert kv_cache_mib(structure, 100_000, 1) == pytest.approx(per_cell * (100 + 512) + per_cell * 100_000)


def test_kv_cache_of_a_window_model_with_no_known_pattern_is_unsupported() -> None:
    with pytest.raises(UnsupportedModel) as exc_info:
        kv_cache_mib(_structure(arch="phi3", sliding_window=100), 4096, 4)

    assert exc_info.value.reason == NoEstimate.UNKNOWN_WINDOW_PATTERN


def test_kv_cache_skips_the_layers_that_share_another_layers_cache() -> None:
    assert kv_cache_mib(_structure(shared_kv_layers=2), 4096, 1) == kv_cache_mib(_structure(block_count=2), 4096, 1)


def test_kv_cache_takes_the_heads_of_each_layer_from_an_array() -> None:
    assert kv_cache_mib(_structure(head_count_kv=[2, 0, 0, 2]), 4096, 1) == kv_cache_mib(_structure(block_count=2), 4096, 1)


def test_recurrent_state_counts_per_slot_and_not_per_token() -> None:
    structure = _structure(
        attn_layers=[3], ssm_layers=[0, 1, 2], ssm_inner_size=64, ssm_state_size=16, ssm_group_count=2, ssm_conv_kernel=4
    )
    per_layer = 64 * 16 * 4 + 3 * (64 + 2 * 2 * 16) * 4

    assert recurrent_state_mib(structure) == 3 * per_layer / MIB
    assert kv_cache_mib(structure, 0, 4) == 4 * 3 * per_layer / MIB


@pytest.mark.parametrize(
    ("overrides", "reason"), [({"causal": False}, NoEstimate.ENCODER), ({"kv_lora_rank": 512}, NoEstimate.LATENT_ATTENTION)]
)
def test_an_encoder_and_latent_attention_are_named_before_the_architecture_is_found_unvalidated(
    overrides: dict[str, object], reason: NoEstimate
) -> None:
    estimate = estimate_llamacpp(_structure(**overrides), _facts(), on_gpu=True)

    assert (estimate.mib, estimate.reason) == (None, reason)


def test_a_recurrent_model_with_no_state_keys_is_unsupported() -> None:
    with pytest.raises(UnsupportedModel) as exc_info:
        recurrent_state_mib(_structure(ssm_layers=[0, 1]))

    assert exc_info.value.reason == NoEstimate.UNVALIDATED_ARCHITECTURE


def test_a_short_convolution_state_depends_on_the_width_of_the_model_and_not_on_the_context() -> None:
    structure = _structure(attn_layers=[3], ssm_layers=[0, 1, 2], shortconv_l_cache=4)

    assert recurrent_state_mib(structure) == 3 * 3 * 256 * 4 / MIB
