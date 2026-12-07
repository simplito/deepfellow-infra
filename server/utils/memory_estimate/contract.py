# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""The output contract of every memory estimate: a figure, or no figure with the reason (design.md, Decision 5 and 10)."""

from enum import StrEnum

from pydantic import BaseModel

MIB = 2**20
GIB = 2**30


class NoEstimate(StrEnum):
    """Why a model gets no figure. Every reason is `null` in the API: a plausible wrong number is worse than an empty one."""

    NO_FACTS = "no_facts"
    UNVALIDATED_ARCHITECTURE = "unvalidated_architecture"
    ENCODER = "encoder"
    LATENT_ATTENTION = "latent_attention"
    UNKNOWN_WINDOW_PATTERN = "unknown_window_pattern"
    UNVALIDATED_CONTEXT = "unvalidated_context"


class UnsupportedModel(Exception):  # noqa: N818
    """Raised by a core when a model uses a mechanism it does not describe; a profile turns it into `MemoryEstimate.none`."""

    def __init__(self, reason: NoEstimate) -> None:
        super().__init__(reason.value)
        self.reason = reason


class MemoryEstimate(BaseModel, frozen=True):
    """The memory a model needs, in MiB, or `None` with the reason there is no figure."""

    mib: float | None = None
    reason: NoEstimate | None = None

    @classmethod
    def figure(cls, mib: float) -> "MemoryEstimate":
        """Return an estimate with a figure."""
        return cls(mib=mib)

    @classmethod
    def none(cls, reason: NoEstimate) -> "MemoryEstimate":
        """Return an estimate with no figure."""
        return cls(reason=reason)

    @property
    def gib(self) -> float | None:
        """The figure in GiB rounded to two decimals, which is what `vram_estimate_gb` carries; `None` when there is no figure."""
        return None if self.mib is None else round(self.mib * MIB / GIB, 2)


class ValidatedArchitecture(BaseModel, frozen=True):
    """An architecture a profile returns a figure for, with the evidence: the image it was measured on and the error it showed."""

    image: str
    loads: int
    worst_error_mib: int
