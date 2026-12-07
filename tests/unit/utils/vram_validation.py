# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""The stored validation sets of the memory estimate: one JSON file per engine under `data/vram_validation/`.

A row is one measured load: the facts of the model as the catalogue stores them, the engine and its image, the hardware, the context the
engine ran at and the memory it held. A profile is checked against the rows of its engine (design.md, Decision 8).
"""

from pathlib import Path

from pydantic import BaseModel, Field

from server.models.registries import GgufFileFacts, GgufStructure, OllamaFileFacts

DATA_DIR = Path(__file__).parent / "data" / "vram_validation"


class ValidationRow[Facts: GgufFileFacts](BaseModel):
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
    facts: Facts
    source: str = Field(min_length=1)
    note: str | None = None
    measured_bracket_mib: list[float] | None = None

    @property
    def on_gpu(self) -> bool:
        return self.hardware.startswith("gpu")

    @property
    def host_cpu(self) -> str:
        """The CPU family the load ran on, as the repack rules of the Ollama profile name it."""
        if "arm64" in self.hardware:
            return "aarch64"
        return "x86_64+avx512" if "avx512" in self.hardware else "x86_64"


class ValidationSet[Facts: GgufFileFacts](BaseModel):
    engine: str
    image_version: str
    rows: list[ValidationRow[Facts]]


GgufValidationRow = ValidationRow[GgufFileFacts]
OllamaValidationRow = ValidationRow[OllamaFileFacts]


def load_gguf_set(engine: str) -> ValidationSet[GgufFileFacts]:
    return ValidationSet[GgufFileFacts].model_validate_json((DATA_DIR / f"{engine}.json").read_text(encoding="utf-8"))


def load_ollama_set() -> ValidationSet[OllamaFileFacts]:
    return ValidationSet[OllamaFileFacts].model_validate_json((DATA_DIR / "ollama.json").read_text(encoding="utf-8"))
