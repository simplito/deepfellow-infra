# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

from collections import Counter

import pytest

from tests.unit.utils.vram_validation import load_gguf_set

# The rows of each stored set by group, as the Context of design.md counts them.
EXPECTED_GROUPS: dict[str, dict[str, int]] = {
    "llamacpp": {"gpu-fit": 25, "gpu-wave2": 9, "cpu-x86": 5, "cpu-arm64": 2, "cpu-x86-live": 7},
}


@pytest.mark.parametrize("engine", EXPECTED_GROUPS)
def test_every_row_of_a_stored_set_has_all_its_fields_and_a_source_note(engine: str) -> None:
    validation_set = load_gguf_set(engine)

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
    rows = load_gguf_set(engine).rows

    assert dict(Counter(row.group for row in rows)) == EXPECTED_GROUPS[engine]
