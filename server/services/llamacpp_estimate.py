# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""The memory estimate profile of llama.cpp: the constants, defaults and gate that are specific to its engine and image.

The arithmetic is shared with Ollama and lives in `server.utils.memory_estimate.gguf_core`. A change of the default image is a change of
this file and of the stored validation set it points at (design.md, Decisions 8 and 10).
"""

from server.models.registries import GgufFileFacts, GgufStructure
from server.utils.memory_estimate.contract import MemoryEstimate, NoEstimate, UnsupportedModel, ValidatedArchitecture
from server.utils.memory_estimate.gguf_core import kv_cache_mib, weights_in_memory_mib, weights_on_gpu_mib

IMAGE_VERSION = "b12098"  # the build the constants were measured on; the default image of the service is newer, see design.md Risks

# `llama-server` runs four slots on one shared KV cache when Infra passes no `--parallel`.
SLOTS = 4
# CUDA context plus the engine's buffers, whatever the model (297-379 MiB over 14 loads), and the mask of the micro-batch per context token.
GPU_FLAT_MIB = 340
GPU_MIB_PER_CONTEXT_TOKEN = 1 / 1024
# The CPU figure is the working set: the engine's buffers, whatever the model (60-130 MiB).
CPU_FLAT_MIB = 125

# Architectures with a measurement; anything else gets no figure. Phi-3 is left out until a second model of its kind is measured.
# `loads` and `worst_error_mib` come from the stored validation set, which a test re-checks.
VALIDATED_ARCHITECTURES: dict[str, ValidatedArchitecture] = {
    arch: ValidatedArchitecture(image=IMAGE_VERSION, loads=loads, worst_error_mib=worst)
    for arch, loads, worst in (
        ("llama", 11, 47),
        ("qwen2", 7, 168),
        ("qwen3", 5, 65),
        ("qwen35", 3, 42),
        ("qwen35moe", 3, 614),
        ("gemma3", 5, 86),
        ("gemma4", 6, 113),
        ("gpt-oss", 3, 95),
        ("lfm3", 3, 16),
        ("mellum", 1, 29),
        ("hunyuan-dense", 1, 39),
    )
}


def estimate_llamacpp(structure: GgufStructure, facts: GgufFileFacts, *, on_gpu: bool, context: int | None = None) -> MemoryEstimate:
    """Return the memory llama.cpp needs for a catalogue model, or why there is no figure.

    The figure is for the native context. `context` is for a check against a run that was cut to a shorter one: the estimate shown
    to a user never follows the cut (design.md, Decision 6).
    """
    tokens = context or structure.context_length
    try:
        kv = kv_cache_mib(structure, tokens, SLOTS)  # names an encoder or latent attention before the architecture is found unvalidated
    except UnsupportedModel as exc:
        return MemoryEstimate.none(exc.reason)
    if structure.arch not in VALIDATED_ARCHITECTURES:
        return MemoryEstimate.none(NoEstimate.UNVALIDATED_ARCHITECTURE)
    if on_gpu:
        return MemoryEstimate.figure(weights_on_gpu_mib(facts) + kv + GPU_FLAT_MIB + GPU_MIB_PER_CONTEXT_TOKEN * tokens)
    weights = weights_in_memory_mib(facts, with_untied_token_table=False, with_per_layer_table=False)
    return MemoryEstimate.figure(weights + kv + CPU_FLAT_MIB)
