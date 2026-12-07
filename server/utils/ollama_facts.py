# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""The facts of an Ollama model for the memory estimate: those of its GGUF file, and the layers that its manifest lists next to it."""

from server.models.registries import GgufStructure, OllamaFileFacts
from server.utils.files import GgufHeader
from server.utils.gguf_facts import summarize_gguf


def summarize_ollama(
    header: GgufHeader, *, projector_bytes: int | None, draft_bytes: int | None
) -> tuple[GgufStructure, OllamaFileFacts] | None:
    """Return the structure and the facts of an Ollama model from the header of its model layer, or `None` when it has none.

    The projector and the draft layers are separate blobs: only their sizes in the manifest are needed.
    """
    summary = summarize_gguf(header)
    token_table = header.token_embedding
    if summary is None or token_table is None:
        return None
    structure, facts = summary
    return structure, OllamaFileFacts(
        **facts.model_dump(),
        token_embd_type=token_table.type,
        token_embd_rows=token_table.dims[1],
        projector_bytes=projector_bytes,
        draft_bytes=draft_bytes,
    )
