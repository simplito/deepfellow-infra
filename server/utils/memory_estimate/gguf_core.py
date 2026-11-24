# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""The arithmetic of the memory estimate that llama.cpp and Ollama share, from the structure and the tensor sizes of a GGUF file.

Weights come from the tensor table, the KV cache is computed per layer from what the file states (design.md, Decisions 2 and 3).
Nothing here depends on the engine's own working memory or defaults: those live in the profile of each service.
"""

from collections.abc import Callable

from server.models.registries import GgufFileFacts, GgufStructure
from server.utils.memory_estimate.contract import MIB, NoEstimate, UnsupportedModel

KV_BYTES_PER_VALUE = 2  # f16, the default KV cache type
MICRO_BATCH_CELLS = 512  # a window layer's cache also holds one micro-batch of cells
RECURRENT_STATE_BYTES = 4  # the state of a linear-attention or state-space layer is f32

# The layer pattern of sliding-window models that the file does not state, as llama.cpp's own code encodes it. `True` is a window layer.
# gemma2 and cohere2 were written from the engine's source before any measurement, gemma3 and gpt-oss from the first measurements.
WINDOW_RULES: dict[str, Callable[[int], bool]] = {
    "gemma3": lambda layer: layer % 6 != 5,
    "gpt-oss": lambda layer: layer % 2 == 0,
    "gemma2": lambda layer: layer % 2 == 0,
    "cohere2": lambda layer: layer % 4 != 3,
}


def check_mechanisms(structure: GgufStructure) -> None:
    """Raise `UnsupportedModel` for a mechanism the cores do not describe: an encoder, latent attention."""
    if structure.causal is False:
        raise UnsupportedModel(NoEstimate.ENCODER)
    if structure.kv_lora_rank is not None:
        raise UnsupportedModel(NoEstimate.LATENT_ATTENTION)


def weights_on_gpu_mib(facts: GgufFileFacts) -> float:
    """Return the weights the engine puts on the GPU.

    Every tensor except the per-layer embeddings and, when the file has a separate output matrix, the token table, which stays in
    host memory because only the rows of the tokens in use are read.
    """
    return (facts.tensor_bytes - (facts.per_layer_embd_bytes or 0) - (0 if facts.output_tied else facts.token_embd_bytes)) / MIB


def weights_in_memory_mib(facts: GgufFileFacts, *, with_untied_token_table: bool, with_per_layer_table: bool) -> float:
    """Return the weights a CPU engine holds.

    Every tensor, an untied token table and the per-layer embeddings only when the engine loads them (Ollama loads the token table;
    llama.cpp maps both and reads the rows of the tokens in use).
    """
    untied_table = 0 if facts.output_tied or with_untied_token_table else facts.token_embd_bytes
    per_layer_table = 0 if with_per_layer_table else facts.per_layer_embd_bytes or 0
    return (facts.tensor_bytes - untied_table - per_layer_table) / MIB


def recurrent_state_mib(structure: GgufStructure) -> float:
    """Return the fixed state of the linear-attention and state-space layers for one sequence; it does not grow with the context."""
    layers = len(structure.ssm_layers or [])
    if not layers:
        return 0.0
    if structure.ssm_inner_size and structure.ssm_state_size and structure.ssm_conv_kernel and structure.ssm_group_count is not None:
        inner, state, kernel, groups = (
            structure.ssm_inner_size,
            structure.ssm_state_size,
            structure.ssm_conv_kernel,
            structure.ssm_group_count,
        )
        per_layer = inner * state * RECURRENT_STATE_BYTES + (kernel - 1) * (inner + 2 * groups * state) * RECURRENT_STATE_BYTES
    elif structure.shortconv_l_cache:
        per_layer = (structure.shortconv_l_cache - 1) * structure.embedding_length * RECURRENT_STATE_BYTES
    else:
        raise UnsupportedModel(NoEstimate.UNVALIDATED_ARCHITECTURE)
    return layers * per_layer / MIB


def _is_window_layer(structure: GgufStructure, layer: int) -> bool:
    if not structure.sliding_window:
        return False
    if structure.sliding_window_pattern is not None:
        return structure.sliding_window_pattern[layer]
    rule = WINDOW_RULES.get(structure.arch)
    if rule is None:
        raise UnsupportedModel(NoEstimate.UNKNOWN_WINDOW_PATTERN)
    return rule(layer)


def kv_cache_mib(structure: GgufStructure, context: int, slots: int) -> float:
    """Return the KV cache and the recurrent state for `slots` sequences sharing one cache of `context` tokens.

    A layer that shares another layer's cache keeps none; a window layer holds one window per slot (plus a micro-batch), a full layer
    holds the context; a linear-attention layer holds a fixed state per slot.
    """
    check_mechanisms(structure)
    layers = range(structure.block_count) if structure.attn_layers is None else structure.attn_layers
    keeping_kv = [layer for layer in layers if layer < structure.block_count - (structure.shared_kv_layers or 0)]
    kv_heads = structure.head_count_kv if structure.head_count_kv is not None else structure.head_count
    key_length = structure.key_length or structure.embedding_length // structure.head_count
    value_length = structure.value_length or key_length
    window_key_length = structure.key_length_swa or key_length
    window_value_length = structure.value_length_swa or value_length
    total = 0.0
    for layer in keeping_kv:
        heads = kv_heads[layer] if isinstance(kv_heads, list) else kv_heads
        if _is_window_layer(structure, layer):
            cells = min(context, (structure.sliding_window or 0) * slots + MICRO_BATCH_CELLS)
            total += heads * (window_key_length + window_value_length) * KV_BYTES_PER_VALUE * cells
        else:
            total += heads * (key_length + value_length) * KV_BYTES_PER_VALUE * context
    return total / MIB + slots * recurrent_state_mib(structure)
