# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import json
from pathlib import Path

from server.models.registries import GgufFileFacts, GgufStructure, LlamacppRegistry, LlamacppRegistryEntry

_STATIC = Path(__file__).parents[3] / "static" / "llamacpp-min.json"
_STRUCTURE = {"arch": "llama", "context_length": 131072, "block_count": 16, "embedding_length": 2048, "head_count": 32, "head_count_kv": 8}
_FACTS = {
    "file_bytes": 1_000_500,
    "tensor_bytes": 1_000_000,
    "token_embd_bytes": 100_000,
    "output_tied": True,
}


def test_registry_without_facts_still_loads() -> None:
    registry = LlamacppRegistry.model_validate(
        {"llms": [{"name": "org/model-q8-0", "url": "https://huggingface.co/org/model/resolve/main/m.gguf", "size": "1.0GB"}]}
    )

    assert registry.llms[0].facts is None
    assert registry.structures == {}


def test_the_mark_of_a_file_without_facts_is_written_only_when_it_is_set() -> None:
    entry = {"name": "org/model-q8-0", "url": "https://huggingface.co/org/model/resolve/main/m.gguf", "size": "1.0GB"}

    assert LlamacppRegistryEntry.model_validate(entry).model_dump() == {
        **entry,
        "jinja": False,
        "supports_vision": None,
        "has_mmproj": None,
    }
    assert LlamacppRegistryEntry.model_validate({**entry, "facts_unavailable": True}).model_dump()["facts_unavailable"] is True


def test_registry_with_facts_and_structures_loads() -> None:
    entry = {"name": "org/model-q8-0", "url": "https://huggingface.co/org/model/resolve/main/m.gguf", "size": "1.0GB", "facts": _FACTS}

    registry = LlamacppRegistry.model_validate({"llms": [entry], "structures": {"org/model": _STRUCTURE}})

    assert registry.llms[0].facts == GgufFileFacts.model_validate(_FACTS)
    assert registry.structures["org/model"] == GgufStructure.model_validate(_STRUCTURE)
    assert registry.structures["org/model"].head_count_kv == 8


def test_shipped_llamacpp_catalogue_loads() -> None:
    registry = LlamacppRegistry.model_validate(json.loads(_STATIC.read_text(encoding="utf-8")))

    assert registry.llms


def test_entry_without_facts_is_written_as_it_was_before_facts_existed() -> None:
    entry = {"name": "org/model-q8-0", "url": "https://huggingface.co/org/model/resolve/main/m.gguf", "size": "1.0GB"}

    registry = LlamacppRegistry.model_validate({"llms": [entry, {**entry, "name": "org/model-q4", "facts": _FACTS}]})

    written = [e.model_dump() for e in registry.llms]
    assert "facts" not in written[0]
    assert written[1]["facts"] == _FACTS
