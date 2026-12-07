# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from collections import Counter
from collections.abc import Callable
from typing import Any

import pytest

from tests.unit.utils.vram_validation import ValidationSet, load_gguf_set, load_ollama_set

# The rows of each stored set by group, as the Context of design.md counts them.
EXPECTED_GROUPS: dict[str, dict[str, int]] = {
    "llamacpp": {"gpu-fit": 25, "gpu-wave2": 9, "cpu-x86": 5, "cpu-arm64": 2, "cpu-x86-live": 7},
    "ollama": {
        "gpu-fit": 11,
        "gpu-wave2": 7,
        "cpu-x86": 10,
        "cpu-x86-infra": 6,
        "cpu-arm64": 5,
        "cpu-x86-repack": 2,
        "gpu-live": 15,
        "cpu-x86-live": 15,
        "cpu-arm64-live": 8,
        "gpu-context-live": 44,
    },
}

LOADERS: dict[str, Callable[[], ValidationSet[Any]]] = {
    "llamacpp": lambda: load_gguf_set("llamacpp"),
    "ollama": load_ollama_set,
}


@pytest.mark.parametrize("engine", EXPECTED_GROUPS)
def test_every_row_of_a_stored_set_has_all_its_fields_and_a_source_note(engine: str) -> None:
    validation_set = LOADERS[engine]()

    assert validation_set.image_version
    for row in validation_set.rows:
        assert row.engine == engine
        assert row.model
        assert row.image
        assert row.hardware
        assert row.metric
        assert row.source
        assert row.context > 0
        assert row.measured_mib > 0
        assert row.structure.block_count > 0
        assert row.facts.tensor_bytes > 0


@pytest.mark.parametrize("engine", EXPECTED_GROUPS)
def test_a_stored_set_has_the_rows_the_design_counts(engine: str) -> None:
    rows = LOADERS[engine]().rows

    assert dict(Counter(row.group for row in rows)) == EXPECTED_GROUPS[engine]
