# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""The stored validation sets of the memory estimate: one JSON file per engine under `data/vram_validation/`.

A row is one measured load: the facts of the model as the catalogue stores them, the engine and its image, the hardware, the context the
engine ran at and the memory it held. A profile is checked against the rows of its engine (design.md, Decision 8).
"""

from pathlib import Path

from pydantic import BaseModel, Field

from server.models.registries import GgufFileFacts, GgufStructure

DATA_DIR = Path(__file__).parent / "data" / "vram_validation"


class GgufValidationRow(BaseModel):
    model: str
    engine: str
    image: str
    hardware: str
    # The row's place in the validation: the loads the constants were fitted on, the held-out loads of a later wave, a CPU and an arm64 set.
    group: str
    # The context the engine ran at, which is shorter than the native one when the engine cut it.
    context: int
    slots: int = 4
    measured_mib: float
    # What was read: the GPU memory after the load, or the container limit that keeps the speed on a CPU.
    metric: str
    structure: GgufStructure
    facts: GgufFileFacts
    # Memory of parts outside the model file that an engine loads with it (the projector and draft layers of Ollama).
    extra_mib: float = 0
    source: str = Field(min_length=1)
    note: str | None = None
    measured_bracket_mib: list[float] | None = None

    @property
    def on_gpu(self) -> bool:
        return self.hardware.startswith("gpu")


class GgufValidationSet(BaseModel):
    engine: str
    image_version: str
    rows: list[GgufValidationRow]


def load_gguf_set(engine: str) -> GgufValidationSet:
    return GgufValidationSet.model_validate_json((DATA_DIR / f"{engine}.json").read_text(encoding="utf-8"))
