# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from collections import defaultdict

from server.models.registries import GgufFileFacts, GgufStructure
from server.services.llamacpp_estimate import IMAGE_VERSION, VALIDATED_ARCHITECTURES, estimate_llamacpp
from server.utils.memory_estimate.contract import MIB, NoEstimate
from tests.unit.utils.vram_validation import load_gguf_set

_STRUCTURE = {"arch": "llama", "context_length": 8192, "block_count": 4, "embedding_length": 256, "head_count": 8, "head_count_kv": 2}
_FACTS = {"file_bytes": 110 * MIB, "tensor_bytes": 100 * MIB, "token_embd_bytes": 20 * MIB, "output_tied": True}


def test_the_validated_architectures_are_the_ones_of_the_stored_set_with_their_loads_and_errors() -> None:
    validation_set = load_gguf_set("llamacpp")
    errors: dict[str, list[float]] = defaultdict(list)
    for row in validation_set.rows:
        figure = estimate_llamacpp(row.structure, row.facts, on_gpu=row.on_gpu, context=row.context).mib
        assert figure is not None
        errors[row.structure.arch].append(abs(figure - row.measured_mib))

    assert set(VALIDATED_ARCHITECTURES) == set(errors)
    assert validation_set.image_version == IMAGE_VERSION
    for arch, entry in VALIDATED_ARCHITECTURES.items():
        assert entry.image == IMAGE_VERSION
        assert entry.loads == len(errors[arch])
        assert entry.worst_error_mib >= max(errors[arch])


def test_the_figure_is_the_one_at_the_native_context_whatever_the_card() -> None:
    structure, facts = GgufStructure.model_validate(_STRUCTURE), GgufFileFacts.model_validate(_FACTS)

    native = estimate_llamacpp(structure, facts, on_gpu=True)
    cut = estimate_llamacpp(structure, facts, on_gpu=True, context=4096)

    assert native.mib is not None
    assert cut.mib is not None
    assert native.mib > cut.mib
    assert native.mib == estimate_llamacpp(structure, facts, on_gpu=True, context=8192).mib


def test_a_cpu_figure_has_the_smaller_flat_part_and_no_context_token_term() -> None:
    structure, facts = GgufStructure.model_validate(_STRUCTURE), GgufFileFacts.model_validate(_FACTS)

    gpu, cpu = estimate_llamacpp(structure, facts, on_gpu=True), estimate_llamacpp(structure, facts, on_gpu=False)

    assert gpu.mib is not None
    assert cpu.mib is not None
    assert gpu.mib - cpu.mib == 340 + 8192 / 1024 - 125


def test_an_architecture_without_a_measurement_gets_no_figure() -> None:
    structure = GgufStructure.model_validate({**_STRUCTURE, "arch": "phi3"})

    estimate = estimate_llamacpp(structure, GgufFileFacts.model_validate(_FACTS), on_gpu=True)

    assert (estimate.mib, estimate.reason) == (None, NoEstimate.UNVALIDATED_ARCHITECTURE)
