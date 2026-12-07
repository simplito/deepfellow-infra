# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from collections import defaultdict
from typing import Any
from unittest.mock import patch

import pytest

from server.models.registries import GgufStructure, OllamaFileFacts
from server.services.ollama_estimate import IMAGE_VERSION, VALIDATED_ARCHITECTURES, default_context, estimate_ollama, host_cpu_family
from server.utils.memory_estimate.contract import MIB, NoEstimate
from tests.unit.utils.vram_validation import load_ollama_set

_STRUCTURE: dict[str, Any] = {
    "arch": "llama",
    "context_length": 8192,
    "block_count": 4,
    "embedding_length": 256,
    "head_count": 8,
    "head_count_kv": 2,
}
_FACTS: dict[str, Any] = {
    "file_bytes": 110 * MIB,
    "tensor_bytes": 100 * MIB,
    "token_embd_bytes": 20 * MIB,
    "output_tied": True,
    "token_embd_type": 8,  # Q8_0
    "token_embd_rows": 1000,
}
_KV_AT_4096 = 4 * 2 * 64 * 2 * 4096 / MIB  # 4 layers x 2 KV heads x (32 + 32) x 2 bytes x 4096 tokens, one slot
_FLAT_CPU = 84


def _figure(*, on_gpu: bool = False, host_cpu: str = "x86_64", context: int = 4096, **overrides: Any) -> float:
    structure = GgufStructure.model_validate({**_STRUCTURE, **overrides.pop("structure", {})})
    facts = OllamaFileFacts.model_validate({**_FACTS, **overrides})
    figure = estimate_ollama(structure, facts, on_gpu=on_gpu, host_cpu=host_cpu, context=context).mib
    assert figure is not None
    return figure


def test_the_validated_architectures_are_the_ones_of_the_stored_set_with_their_loads_and_errors() -> None:
    validation_set = load_ollama_set()
    errors: dict[str, list[float]] = defaultdict(list)
    for row in validation_set.rows:
        figure = estimate_ollama(row.structure, row.facts, on_gpu=row.on_gpu, host_cpu=row.host_cpu, context=row.context).mib
        assert figure is not None
        errors[row.structure.arch].append(abs(figure - row.measured_mib))

    assert set(VALIDATED_ARCHITECTURES) == set(errors)
    assert validation_set.image_version == IMAGE_VERSION
    for arch, entry in VALIDATED_ARCHITECTURES.items():
        assert entry.image == IMAGE_VERSION
        assert entry.loads == len(errors[arch])
        assert entry.worst_error_mib >= max(errors[arch])


@pytest.mark.parametrize(
    ("vram_gib", "context"),
    [(0, 4096), (16, 4096), (22.9, 4096), (23, 32768), (24, 32768), (46.9, 32768), (47, 262144), (48, 262144), (300, 262144)],
)
def test_the_default_context_of_ollama_follows_the_vram_it_sees_as_its_own_rule_does(vram_gib: float, context: int) -> None:
    assert default_context(vram_gib) == context


def test_a_gpu_figure_is_the_weights_the_kv_cache_of_one_slot_and_the_flat_part() -> None:
    # tied: the token table is on the GPU; flat 340 MiB and 1 KiB per context token
    assert _figure(on_gpu=True) == pytest.approx(100 + _KV_AT_4096 + 340 + 4)


def test_a_cpu_figure_holds_every_tensor_because_ollama_loads_the_untied_token_table_too() -> None:
    assert _figure(output_tied=False) == pytest.approx(100 + _KV_AT_4096 + _FLAT_CPU)
    assert _figure(on_gpu=True, output_tied=False) == pytest.approx(100 - 20 + _KV_AT_4096 + 340 + 4)


def test_the_projector_and_the_draft_layers_of_the_manifest_are_loaded_next_to_the_model() -> None:
    layers: dict[str, Any] = {"projector_bytes": 640 * MIB, "draft_bytes": 93 * MIB}

    assert _figure(on_gpu=True, **layers) - _figure(on_gpu=True) == pytest.approx(733)
    assert _figure(**layers) - _figure() == pytest.approx(733)


def test_the_context_of_the_figure_is_4096_and_a_shorter_window_of_the_model_caps_it() -> None:
    short = _figure(structure={"context_length": 2048})

    assert short == pytest.approx(100 + _KV_AT_4096 / 2 + _FLAT_CPU)
    assert _figure(on_gpu=True, structure={"context_length": 2048}) == pytest.approx(100 + _KV_AT_4096 / 2 + 340 + 2)


_LONG_WINDOW: dict[str, Any] = {"structure": {"context_length": 131072}}


def _no_figure(*, context: int, **structure: Any) -> tuple[float | None, NoEstimate | None]:
    estimate = estimate_ollama(
        GgufStructure.model_validate({**_STRUCTURE, "context_length": 131072, **structure}),
        OllamaFileFacts.model_validate(_FACTS),
        on_gpu=True,
        host_cpu="x86_64",
        context=context,
    )
    return estimate.mib, estimate.reason


@pytest.mark.parametrize("context", [8192, 16384, 32768])
def test_a_longer_context_grows_the_kv_cache_and_the_part_per_context_token(context: int) -> None:
    kv = _KV_AT_4096 * context / 4096

    assert _figure(on_gpu=True, context=context, **_LONG_WINDOW) == pytest.approx(100 + kv + 340 + context / 1024)
    assert _figure(context=context, **_LONG_WINDOW) == pytest.approx(100 + kv + _FLAT_CPU)


@pytest.mark.parametrize("context", [32769, 65536, 262144])
def test_a_context_above_the_ones_that_were_measured_gets_no_figure(context: int) -> None:
    assert _no_figure(context=context) == (None, NoEstimate.UNVALIDATED_CONTEXT)


def test_a_model_whose_own_window_is_below_the_limit_keeps_its_figure_whatever_the_context_of_the_instance() -> None:
    # Ollama caps the context at the window of the model before it picks the batch: the window of the test model is 8192 tokens
    assert _figure(on_gpu=True, context=262144) == pytest.approx(100 + _KV_AT_4096 * 2 + 340 + 8)


def test_a_context_that_is_not_positive_gets_no_figure() -> None:
    assert _no_figure(context=0) == (None, NoEstimate.UNVALIDATED_CONTEXT)


def test_gemma4_gets_no_figure_above_4096_tokens_where_its_draft_context_and_warm_up_are_not_counted() -> None:
    assert _no_figure(context=8192, arch="gemma4") == (None, NoEstimate.UNVALIDATED_CONTEXT)
    assert _figure(on_gpu=True, context=4096, structure={"arch": "gemma4"}) == pytest.approx(100 + _KV_AT_4096 + 340 + 4)


def test_gemma4_holds_a_copy_of_the_token_table_on_a_cpu_and_none_on_a_gpu() -> None:
    gemma: dict[str, Any] = {"structure": {"arch": "gemma4"}}

    assert _figure(**gemma) - _figure(output_tied=True, structure={"arch": "gemma4"}, token_embd_type=1) == pytest.approx(0)
    assert _figure(**gemma) == pytest.approx(100 + _KV_AT_4096 + _FLAT_CPU + 20)
    assert _figure(on_gpu=True, **gemma) == pytest.approx(100 + _KV_AT_4096 + 340 + 4)


@pytest.mark.parametrize(
    ("host_cpu", "table_type", "rows", "copy"),
    [
        pytest.param("aarch64", 14, 1000 - 1000 % 8, True, id="arm64_repacks_a_tied_q6_k_table_of_rows_divisible_by_8"),
        pytest.param("aarch64", 14, 1004, False, id="arm64_q6_k_needs_the_rows_divisible_by_8"),
        pytest.param("aarch64", 8, 1004, True, id="arm64_q8_0_needs_the_rows_divisible_by_4"),
        pytest.param("aarch64", 8, 1002, False, id="arm64_q8_0_rows_not_divisible_by_4"),
        pytest.param("aarch64", 1, 1000, False, id="arm64_does_not_repack_an_f16_table"),
        pytest.param("x86_64", 14, 1000, False, id="x86_does_not_repack_q6_k"),
        pytest.param("x86_64", 8, 1000, False, id="x86_does_not_repack_q8_0"),
        pytest.param("x86_64", 2, 1000, True, id="x86_repacks_a_tied_q4_0_table"),
        pytest.param("x86_64", 10, 1000, False, id="x86_without_avx512_does_not_repack_q2_k"),
        pytest.param("x86_64+avx512", 10, 1000, True, id="x86_with_avx512_repacks_q2_k"),
        pytest.param("x86_64-no-avx2", 2, 1000, False, id="x86_without_avx2_does_not_repack_q4_0"),
        pytest.param("x86_64-no-avx2", 20, 1000, False, id="x86_without_avx2_does_not_repack_iq4_nl"),
        pytest.param("x86_64-no-avx2", 12, 1000, False, id="x86_without_avx2_does_not_repack_q4_k"),
        pytest.param("x86_64-no-avx2", 39, 1000, False, id="x86_without_avx2_does_not_repack_mxfp4"),
        pytest.param("riscv64", 2, 1000, False, id="a_host_with_no_rule_gets_no_copy"),
    ],
)
def test_a_cpu_holds_a_second_copy_of_a_repackable_tied_token_table(host_cpu: str, table_type: int, rows: int, copy: bool) -> None:
    facts: dict[str, Any] = {"token_embd_type": table_type, "token_embd_rows": rows}

    assert _figure(host_cpu=host_cpu, **facts) - (100 + _KV_AT_4096 + _FLAT_CPU) == pytest.approx(20 if copy else 0)


def test_a_separate_output_matrix_has_no_second_copy_of_the_token_table() -> None:
    assert _figure(host_cpu="aarch64", output_tied=False, token_embd_type=14, token_embd_rows=1000 - 1000 % 8) == pytest.approx(
        100 + _KV_AT_4096 + _FLAT_CPU
    )


def test_the_second_copy_is_a_cpu_matter_and_the_gpu_figure_does_not_change_with_the_host() -> None:
    facts: dict[str, Any] = {"token_embd_type": 14, "token_embd_rows": 1000 - 1000 % 8}

    assert _figure(on_gpu=True, host_cpu="aarch64", **facts) == _figure(on_gpu=True, host_cpu="x86_64", **facts)


def test_an_architecture_without_a_measurement_gets_no_figure() -> None:
    estimate = estimate_ollama(
        GgufStructure.model_validate({**_STRUCTURE, "arch": "phi3"}), OllamaFileFacts.model_validate(_FACTS), on_gpu=True, host_cpu="x86_64"
    )

    assert (estimate.mib, estimate.reason) == (None, NoEstimate.UNVALIDATED_ARCHITECTURE)


def test_an_encoder_gets_no_figure_whatever_its_architecture_says() -> None:
    estimate = estimate_ollama(
        GgufStructure.model_validate({**_STRUCTURE, "arch": "bert", "causal": False}),
        OllamaFileFacts.model_validate(_FACTS),
        on_gpu=True,
        host_cpu="x86_64",
    )

    assert (estimate.mib, estimate.reason) == (None, NoEstimate.ENCODER)


@pytest.mark.parametrize(
    ("machine", "avx512", "avx2", "family"),
    [
        ("arm64", False, False, "aarch64"),
        ("aarch64", True, True, "aarch64"),
        ("x86_64", False, True, "x86_64"),
        ("x86_64", True, True, "x86_64+avx512"),
        ("AMD64", True, True, "x86_64+avx512"),
        ("x86_64", True, False, "x86_64+avx512"),  # AVX-512 implies AVX2, whatever the flag says
        ("x86_64", False, False, "x86_64-no-avx2"),
        ("AMD64", False, False, "x86_64-no-avx2"),
        ("riscv64", True, True, "riscv64"),
        ("riscv64", False, False, "riscv64"),
    ],
)
def test_the_host_cpu_family_is_named_as_the_repack_rules_name_it(machine: str, avx512: bool, avx2: bool, family: str) -> None:
    with patch("server.services.ollama_estimate.platform.machine", return_value=machine):
        assert host_cpu_family(avx512=avx512, avx2=avx2) == family


def test_the_host_cpu_family_assumes_avx2_when_it_is_not_told() -> None:
    with patch("server.services.ollama_estimate.platform.machine", return_value="x86_64"):
        assert host_cpu_family(avx512=False) == "x86_64"
