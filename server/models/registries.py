# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Shapes for the static model-registry JSON files (e.g. `static/llamacpp-min.json`).

Shared between the generator scripts (`scripts/get_llamacpp_models.py`) that write these files
and the services (`server/services/llamacpp_service.py`) that read them, so a field rename on one
side is caught by pyright/pydantic on the other instead of silently drifting.
"""

from typing import Any

from pydantic import BaseModel, SerializerFunctionWrapHandler, model_serializer


class _WithoutEmptyFields(BaseModel):
    """A model written without its `None` fields, so facts a model does not have take no room in the catalogue."""

    @model_serializer(mode="wrap")
    def _serialize_without_none(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        return {key: value for key, value in data.items() if value is not None}


class GgufStructure(_WithoutEmptyFields):
    """What the memory estimate reads from a GGUF model's metadata, the same for every file (quantization) of a repository.

    Stored with the catalogue by the release-time build (`scripts/get_llamacpp_models.py`), so a user's Infra never reads a file header
    to show an estimate. A key the model does not have stays `None` and is left out of the JSON.
    """

    arch: str
    context_length: int
    block_count: int
    embedding_length: int
    head_count: int
    # One value for every layer, or one per layer (hybrid and per-layer-width models).
    head_count_kv: int | list[int] | None = None
    key_length: int | None = None
    value_length: int | None = None
    key_length_swa: int | None = None
    value_length_swa: int | None = None
    sliding_window: int | None = None
    # `True` marks a window layer. Absent when the architecture has a fixed pattern that the estimate knows by name.
    sliding_window_pattern: list[bool] | None = None
    shared_kv_layers: int | None = None
    # Layers that own attention tensors and layers that own recurrent-state tensors; `None` means all and none of the layers.
    attn_layers: list[int] | None = None
    ssm_layers: list[int] | None = None
    ssm_inner_size: int | None = None
    ssm_state_size: int | None = None
    ssm_group_count: int | None = None
    ssm_conv_kernel: int | None = None
    shortconv_l_cache: int | None = None
    # Keys that name a mechanism the estimate does not cover (`check_mechanisms` reads them, design.md Decision 5).
    causal: bool | None = None
    kv_lora_rank: int | None = None


class GgufFileFacts(_WithoutEmptyFields):
    """The raw tensor sizes of one GGUF file.

    The weights an engine holds are derived from them at estimate time, so a change in which tensors an engine keeps on the host
    needs no rebuild of the catalogue.
    """

    # The size of the file when the facts were read: an entry whose size changed is read again.
    file_bytes: int
    tensor_bytes: int
    token_embd_bytes: int
    per_layer_embd_bytes: int | None = None
    # `True` when the file has no output matrix of its own, so the engine reuses the token table for it.
    output_tied: bool


class OllamaFileFacts(GgufFileFacts):
    """The facts of an Ollama model: those of its GGUF file, and what Ollama adds to it or reads from its manifest."""

    # The ggml type and the number of rows of the token table: a CPU repacks a table of some types when its rows divide evenly,
    # and holds a second copy of it, which Ollama (no mmap) counts as anonymous memory.
    token_embd_type: int
    token_embd_rows: int
    # The sizes of the projector and the draft layers of the manifest: Ollama loads them next to the model.
    projector_bytes: int | None = None
    draft_bytes: int | None = None


class LlamacppRegistryEntry(BaseModel):
    name: str
    url: str
    size: str
    jinja: bool = False
    # Confirmed capability for the *installed* model, as read by `llamacpp_service.py`. Always
    # None from `scripts/get_llamacpp_models.py`: mmproj presence in the catalog repo listing is
    # not proof the installed model is actually served with vision support (llama.cpp never
    # downloads or wires up the mmproj file today - see `has_mmproj` below), so this must never be
    # set from that signal alone. llama.cpp has no audio-projector convention, so `supports_audio`
    # isn't tracked here.
    supports_vision: bool | None = None
    # Presence-only catalog hint from `scripts/get_llamacpp_models.py`: True when a companion
    # mmproj GGUF was found alongside this base model's file in the same HF repo listing (no
    # mmproj download, no proof it's actually usable). None means unresolved (e.g. an entry
    # predating this field, or no mmproj found). Not surfaced as `supports_vision` - see above.
    has_mmproj: bool | None = None
    # Tensor sizes of this file, read once by the release-time build. None for an entry added by a user's refresh or one whose
    # header could not be read: such a model gets no memory estimate.
    facts: GgufFileFacts | None = None
    # `True` when the release-time build read this file once and found no facts in it (not a text model, a structure other than the one of
    # its repository): the build does not read it again while its size stays the same. A header that could not be fetched is not marked.
    facts_unavailable: bool = False

    @property
    def repo_id(self) -> str | None:
        """The Hugging Face repository (`org/name`) of the file, or `None` for a URL that is not one of its files."""
        _, found, rest = self.url.partition("huggingface.co/")
        repo, resolve, _ = rest.partition("/resolve/")
        return repo if found and resolve else None

    @model_serializer(mode="wrap")
    def _serialize_without_empty_facts(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # An entry with no facts is written as it was before facts existed, so a refresh does not add a `facts: null` to every entry.
        data: dict[str, Any] = handler(self)
        if data.get("facts") is None:
            data.pop("facts", None)
        if not data.get("facts_unavailable"):
            data.pop("facts_unavailable", None)
        return data


class LlamacppRegistry(BaseModel):
    llms: list[LlamacppRegistryEntry] = []
    # Keyed by the Hugging Face repository (`org/name`) of the entries' URLs.
    structures: dict[str, GgufStructure] = {}
