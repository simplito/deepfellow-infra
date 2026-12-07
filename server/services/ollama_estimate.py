# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""The memory estimate profile of Ollama: the constants, defaults and gate that are specific to its engine and image.

The arithmetic is shared with llama.cpp and lives in `server.utils.memory_estimate.gguf_core`. Ollama runs `llama-server`, but starts it
its own way: one slot, a context of its own, no mmap on a CPU, and it loads the projector and the draft layers of the manifest too
(design.md, Decisions 4, 6 and 9). A change of the default image is a change of this file and of the stored validation set.

Ollama also sets the physical batch of `llama-server` from the context (512 up to 4096 tokens, 1024 up to 32768, 2048 above, lowered when
the model takes too much of the free memory), and the compute buffers grow with it. The flat part below fits the batch of 512; measured up
to 32768 tokens, the figure stays inside the tolerance for every architecture but gemma-4.
"""

import platform

from server.models.registries import GgufStructure, OllamaFileFacts
from server.utils.memory_estimate.contract import MIB, MemoryEstimate, NoEstimate, UnsupportedModel, ValidatedArchitecture
from server.utils.memory_estimate.gguf_core import kv_cache_mib, weights_in_memory_mib, weights_on_gpu_mib

IMAGE_VERSION = "0.40.14"  # the version the constants were measured on; the default image of the service is newer, see design.md Risks

# The context Ollama starts a model with on a GPU under 23 GiB, the one the constants were fitted at.
CONTEXT = 4096
# The largest context that was measured: 8192, 16384 and 32768 tokens on 17 models of 14 architectures, all inside the tolerance
# (design.md). 32768 is also the default of a GPU from 24 GiB. Above it Ollama raises the batch to 2048 and the compute buffers grow
# several times over (gemma-4 at 65536 tokens: -23%), so a bigger context gets no figure.
MAX_CONTEXT = 32768
# Architectures that were measured only at a shorter context: gemma-4 loads a draft context and a warm-up of its multimodal projector,
# which the figure does not count and which grow with the context (gemma4:e2b: -7.5% at 4096 tokens, -10.9% at 8192, -23% at 65536).
ARCHITECTURE_MAX_CONTEXT = {"gemma4": CONTEXT}
SLOTS = 1
GPU_FLAT_MIB = 340
GPU_MIB_PER_CONTEXT_TOKEN = 1 / 1024
CPU_FLAT_MIB = 84

# The CPU repacks a token table of a tied model for the output matrix and holds a second copy of it, which is anonymous memory because
# Ollama runs without mmap. ggml type -> the multiple of the rows that lets the CPU repack the table, as
# `ggml_repack_get_optimal_repack_type` decides (llama.cpp b12098, ggml/src/ggml-cpu/repack.cpp). Types: Q4_0 2, Q8_0 8, Q2_K 10, Q4_K 12,
# Q5_K 13, Q6_K 14, IQ4_NL 20, MXFP4 39, Q1_0 41. x86 repacks Q4_0, Q4_K, IQ4_NL and MXFP4 only with AVX2 and Q2_K only with AVX512;
# an x86 host without AVX2 (an old CPU, a VM with a generic CPU model) repacks nothing. That family is taken from the source, not measured.
_X86_ROWS_MULTIPLE = {2: 8, 20: 8, 39: 8, 12: 8}
REPACK_ROWS_MULTIPLE: dict[str, dict[int, int]] = {
    "aarch64": {2: 4, 8: 4, 20: 4, 39: 4, 41: 4, 12: 8, 13: 8, 14: 8},
    "x86_64": _X86_ROWS_MULTIPLE,
    "x86_64+avx512": {**_X86_ROWS_MULTIPLE, 10: 8},
    "x86_64-no-avx2": {},
}

VALIDATED_ARCHITECTURES: dict[str, ValidatedArchitecture] = {
    arch: ValidatedArchitecture(image=IMAGE_VERSION, loads=loads, worst_error_mib=worst)
    for arch, loads, worst in (
        ("chatglm", 6, 179),
        ("cohere2", 4, 240),
        ("exaone", 6, 188),
        ("gemma2", 6, 251),
        ("gemma3", 8, 301),
        ("gemma4", 8, 270),
        ("gpt-oss", 7, 42),
        ("granite", 9, 172),
        ("granitemoe", 7, 77),
        ("lfm3", 7, 88),
        ("llama", 19, 187),
        ("qwen2", 11, 118),
        ("qwen3", 9, 109),
        ("qwen35", 10, 333),
        ("starcoder2", 6, 42),
    )
}


def default_context(vram_gib: float) -> int:
    """Return the context Ollama starts models with when nobody sets one, from the total VRAM of the GPUs it sees (none on a CPU).

    The rule is Ollama's own (`server/routes.go`, v0.40.16): 262144 tokens from 47 GiB, 32768 from 23 GiB, else 4096; the thresholds are a
    GiB below 48 and 24 so that small differences in the exact value do not matter.
    """
    if vram_gib >= 47:
        return 262144
    if vram_gib >= 23:
        return 32768
    return CONTEXT


def host_cpu_family(*, avx512: bool, avx2: bool = True) -> str:
    """Return the CPU family of the host as the repack rules name it: `aarch64`, `x86_64`, `x86_64+avx512` or `x86_64-no-avx2`.

    `platform` says `arm64` on macOS and `AMD64` on Windows. AVX2 matters on x86 only, and AVX-512 implies it.
    """
    machine = {"arm64": "aarch64", "amd64": "x86_64"}.get(platform.machine().lower(), platform.machine().lower())
    if machine != "x86_64":
        return machine
    if avx512:
        return "x86_64+avx512"
    return "x86_64" if avx2 else "x86_64-no-avx2"


def _repacked_table_mib(structure: GgufStructure, facts: OllamaFileFacts, host_cpu: str) -> float:
    """Return the size of the second copy of the token table that a CPU holds, or 0 when the file does not get one.

    gemma-4 holds a copy of the token table with every output (see `estimate_ollama`), which this one is not added to.
    """
    multiple = REPACK_ROWS_MULTIPLE.get(host_cpu, {}).get(facts.token_embd_type)
    if structure.arch == "gemma4" or not facts.output_tied or multiple is None or facts.token_embd_rows % multiple:
        return 0.0
    return facts.token_embd_bytes / MIB


def estimate_ollama(
    structure: GgufStructure, facts: OllamaFileFacts, *, on_gpu: bool, host_cpu: str, context: int = CONTEXT
) -> MemoryEstimate:
    """Return the memory Ollama needs for a catalogue model, or why there is no figure.

    `context` is the context the instance starts models with, and the model's own window caps it (Ollama does the same before it picks the
    batch). The figure was measured up to `MAX_CONTEXT` tokens of that capped context (less for the architectures of
    `ARCHITECTURE_MAX_CONTEXT`). A CPU figure depends on the host (`host_cpu`, see `host_cpu_family`) through the repacked copy of the token
    table.
    """
    tokens = min(context, structure.context_length)
    if not 0 < tokens <= ARCHITECTURE_MAX_CONTEXT.get(structure.arch, MAX_CONTEXT):
        return MemoryEstimate.none(NoEstimate.UNVALIDATED_CONTEXT)
    try:
        kv = kv_cache_mib(structure, tokens, SLOTS)  # names an encoder or latent attention before the architecture is found unvalidated
    except UnsupportedModel as exc:
        return MemoryEstimate.none(exc.reason)
    if structure.arch not in VALIDATED_ARCHITECTURES:
        return MemoryEstimate.none(NoEstimate.UNVALIDATED_ARCHITECTURE)
    layers = ((facts.projector_bytes or 0) + (facts.draft_bytes or 0)) / MIB
    if on_gpu:
        return MemoryEstimate.figure(weights_on_gpu_mib(facts) + layers + kv + GPU_FLAT_MIB + GPU_MIB_PER_CONTEXT_TOKEN * tokens)
    weights = weights_in_memory_mib(facts, with_untied_token_table=True, with_per_layer_table=True)
    token_copy = facts.token_embd_bytes / MIB if structure.arch == "gemma4" else _repacked_table_mib(structure, facts, host_cpu)
    return MemoryEstimate.figure(weights + layers + kv + CPU_FLAT_MIB + token_copy)
