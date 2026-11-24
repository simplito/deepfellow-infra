# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import pytest

from server.models.models import RetrieveModelOut
from server.utils.memory_estimate.contract import MemoryEstimate, NoEstimate


def test_a_figure_is_in_gib_with_two_decimals() -> None:
    assert MemoryEstimate.figure(1536).gib == 1.5
    assert MemoryEstimate.figure(1000).gib == 0.98


@pytest.mark.parametrize("reason", list(NoEstimate))
def test_every_reason_for_no_figure_is_null_in_the_api(reason: NoEstimate) -> None:
    estimate = MemoryEstimate.none(reason)

    assert estimate.gib is None
    assert estimate.mib is None
    assert estimate.reason == reason


def test_the_api_field_keeps_its_type() -> None:
    assert RetrieveModelOut.model_fields["vram_estimate_gb"].annotation == (float | None)
    assert RetrieveModelOut.model_fields["vram_estimate_gb"].default is None
