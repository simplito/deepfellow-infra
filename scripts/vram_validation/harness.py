# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Measure what a llama.cpp model holds after Infra installs it and compare it with the estimate (design.md, Decision 8).

The prediction of every model is written before the first install, so that it cannot be adjusted to the measurement. Shell commands and
Infra's API go through two small callables, so the parts that decide something are tested without a GPU or a running Infra.
"""

import json
import re
import time
import urllib.parse
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from server.models.registries import LlamacppRegistry
from server.services.llamacpp_estimate import estimate_llamacpp

TOLERANCE_FRACTION = 0.10
TOLERANCE_FLOOR_MIB = 250
SETTLE_SECONDS = 8  # the memory a load holds is read this long after the install returns
Shell = Callable[[str], str]
Infra = Callable[[str, str, dict[str, object] | None], tuple[int, object]]


class Prediction(BaseModel):
    model: str
    hardware: str
    made_at: str
    # The figure of the estimate, which is the need at the native context; None when the model gets none.
    figure_mib: float | None
    native_context: int | None


class Measurement(BaseModel):
    model: str
    hardware: str
    install_status: int
    context: int | None = None
    # The GPU memory that the load added.
    held_mib: float | None = None
    # The memory of the container's cgroup on a CPU right after the load. The figure is the working set (design.md, Decision 9), which is
    # neither of the two: the anonymous memory leaves the mapped weights out, the resident size counts file pages the system can drop.
    anon_mib: float | None = None
    file_mib: float | None = None


class Comparison(BaseModel):
    model: str
    hardware: str
    predicted_mib: float | None
    figure_at_engine_context_mib: float | None
    # What the estimate is compared with: the GPU memory that the load added, or on a CPU the working set found by the memory-limit ladder.
    real_mib: float | None
    error_mib: float | None
    error_percent: float | None
    within_tolerance: bool | None
    anon_mib: float | None = None
    resident_mib: float | None = None


def tolerance_mib(measured_mib: float) -> float:
    """Return the error that still counts as accurate: 10% of the measurement or 250 MiB, whichever is larger."""
    return max(TOLERANCE_FRACTION * measured_mib, TOLERANCE_FLOOR_MIB)


def make_predictions(models: list[str], registry: LlamacppRegistry, hardware: str) -> list[Prediction]:
    """Return the estimate of every model from the facts stored in the catalogue, as it is shown to a user."""
    by_name = {e.name: e for e in registry.llms}
    made_at = datetime.now(UTC).isoformat(timespec="seconds")
    predictions: list[Prediction] = []
    for name in models:
        entry = by_name.get(name)
        structure = registry.structures.get(entry.repo_id or "") if entry else None
        if entry is None or entry.facts is None or structure is None:
            predictions.append(Prediction(model=name, hardware=hardware, made_at=made_at, figure_mib=None, native_context=None))
            continue
        figure = estimate_llamacpp(structure, entry.facts, on_gpu=hardware == "gpu").mib
        predictions.append(
            Prediction(model=name, hardware=hardware, made_at=made_at, figure_mib=figure, native_context=structure.context_length)
        )
    return predictions


def write_jsonl(path: Path, rows: list[BaseModel]) -> None:
    """Append the rows to a JSON-lines file."""
    with path.open("a", encoding="utf-8") as f:
        f.writelines(row.model_dump_json() + "\n" for row in rows)


def parse_engine_context(log: str) -> int | None:
    """Return the context per slot that `llama-server` started with, from its log; the engine may cut it below the native one.

    The estimate takes it as the whole context of the shared KV cache, which holds while the four slots share one unified cache, as they
    do by default (design.md, Context): with a split cache each slot would have a quarter of `n_ctx` and this would be too small.
    """
    match = re.search(r"n_slots = (\d+), n_ctx_slot = (\d+)", re.sub(r"\x1b\[[0-9;]*m", "", log))
    return int(match.group(2)) if match else None


def parse_cgroup_memory(stat: str) -> tuple[float, float]:
    """Return the anonymous and the file-backed memory of a container in MiB, from the `memory.stat` of its cgroup (v2)."""
    values = {key: int(value) for key, value in (line.split() for line in stat.splitlines() if line.strip())}
    return values.get("anon", 0) / 2**20, values.get("file", 0) / 2**20


def container_for(model: str, shell: Shell) -> str:
    """Return the name of the container Infra started for a llama.cpp model, or an empty string."""
    prefix = "llamacpp-" + re.sub(r"[^a-z0-9]+", "_", model.lower())
    return next((name for name in shell("docker ps -a --format '{{.Names}}'").split() if name.startswith(prefix)), "")


def gpu_used_mib(shell: Shell) -> int:
    """Return the memory in use on the first GPU, in MiB."""
    return int(shell("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").split()[0])


def measure(model: str, hardware: str, infra: Infra, shell: Shell, sleep: Callable[[float], None] = time.sleep) -> Measurement:
    """Install a model through Infra, read what it holds, and uninstall it again."""
    quoted = urllib.parse.quote(model, safe="")
    path = f"/admin/services/llamacpp/models/_?model_id={quoted}"
    baseline = gpu_used_mib(shell) if hardware == "gpu" else 0
    status, _ = infra("POST", path, {"stream": False, "ignore_warnings": False, "spec": None})
    measurement = Measurement(model=model, hardware=hardware, install_status=status)
    container = container_for(model, shell)
    if status == 200 and container:
        sleep(SETTLE_SECONDS)
        measurement.context = parse_engine_context(shell(f"docker logs {container} 2>&1"))
        if hardware == "gpu":
            measurement.held_mib = gpu_used_mib(shell) - baseline
        else:
            measurement.anon_mib, measurement.file_mib = parse_cgroup_memory(
                shell(f"docker exec {container} cat /sys/fs/cgroup/memory.stat")
            )
    infra("DELETE", path, {"purge": False})
    return measurement


def compare(
    prediction: Prediction, measurement: Measurement, registry: LlamacppRegistry, working_set_mib: float | None = None
) -> Comparison:
    """Compare a prediction with the real need, also at the context the engine really ran at.

    On a GPU the real need is what the load added. On a CPU it is the working set found by the memory-limit ladder (design.md, Decision 9);
    without it there is no verdict, and the anonymous and the resident memory of the container only stand beside the figure.

    The verdict is for the figure at the context the engine ran at, because that is the load that was measured. The figure that a user
    sees is for the native context and is not what a load cut to a shorter context holds (design.md, Decision 6).
    """
    entry = next((e for e in registry.llms if e.name == prediction.model), None)
    structure = registry.structures.get(entry.repo_id or "") if entry else None
    at_engine = None
    if entry and entry.facts and structure and measurement.context:
        at_engine = estimate_llamacpp(structure, entry.facts, on_gpu=prediction.hardware == "gpu", context=measurement.context).mib
    real = measurement.held_mib if prediction.hardware == "gpu" else working_set_mib
    figure = at_engine if at_engine is not None else prediction.figure_mib
    resident = None if measurement.anon_mib is None else measurement.anon_mib + (measurement.file_mib or 0)
    result = Comparison(
        model=prediction.model,
        hardware=prediction.hardware,
        predicted_mib=prediction.figure_mib,
        figure_at_engine_context_mib=at_engine,
        real_mib=real,
        error_mib=None,
        error_percent=None,
        within_tolerance=None,
        anon_mib=measurement.anon_mib,
        resident_mib=resident,
    )
    if real is not None and figure is not None:
        result.error_mib = figure - real
        result.error_percent = 100 * result.error_mib / real
        result.within_tolerance = abs(result.error_mib) <= tolerance_mib(real)
    return result


def render_table(comparisons: list[Comparison]) -> str:
    """Return a Markdown table of the comparisons."""

    def cell(value: float | None, digits: int = 0) -> str:
        return "-" if value is None else f"{value:.{digits}f}"

    lines = [
        "| model | hardware | predicted MiB | at engine context MiB | real MiB | error MiB | error % | within tolerance "
        "| anon MiB | resident MiB |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    verdicts = {None: "-", True: "yes", False: "NO"}
    lines.extend(
        f"| {c.model} | {c.hardware} | {cell(c.predicted_mib)} | {cell(c.figure_at_engine_context_mib)} | {cell(c.real_mib)} | "
        f"{cell(c.error_mib)} | {cell(c.error_percent, 1)} | {verdicts[c.within_tolerance]} | {cell(c.anon_mib)} | {cell(c.resident_mib)} |"
        for c in comparisons
    )
    return "\n".join(lines)


def run(
    models: list[str],
    hardware: str,
    registry: LlamacppRegistry,
    infra: Infra,
    shell: Shell,
    out_dir: Path,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Write the predictions, measure every model, write the measurements and return the table."""
    predictions = make_predictions(models, registry, hardware)
    write_jsonl(out_dir / "predictions.jsonl", list(predictions))
    measurements = [measure(p.model, hardware, infra, shell, sleep) for p in predictions]
    write_jsonl(out_dir / "measurements.jsonl", list(measurements))
    table = render_table([compare(p, m, registry) for p, m in zip(predictions, measurements, strict=True)])
    (out_dir / "table.md").write_text(table + "\n", encoding="utf-8")
    return table


def read_jsonl[T: BaseModel](path: Path, row: type[T]) -> list[T]:
    """Read the rows of a JSON-lines file written by `write_jsonl`."""
    return [row.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_working_sets(items: list[str]) -> dict[str, float]:
    """Read `MODEL=MIB` pairs: the working set that the memory-limit ladder found for a model."""
    return {name: float(value) for name, _, value in (item.rpartition("=") for item in items)}


def rebuild_table(out_dir: Path, registry: LlamacppRegistry, working_sets: dict[str, float]) -> str:
    """Write the table again from the files of an earlier run and the working sets the ladder found; the last row of a model counts."""
    predictions = {(p.model, p.hardware): p for p in read_jsonl(out_dir / "predictions.jsonl", Prediction)}
    measurements = {(m.model, m.hardware): m for m in read_jsonl(out_dir / "measurements.jsonl", Measurement)}
    table = render_table(
        [compare(p, measurements[key], registry, working_sets.get(p.model)) for key, p in predictions.items() if key in measurements]
    )
    (out_dir / "table.md").write_text(table + "\n", encoding="utf-8")
    return table


def read_registry(path: Path) -> LlamacppRegistry:
    """Read the catalogue the estimate is taken from."""
    return LlamacppRegistry.model_validate(json.loads(path.read_text(encoding="utf-8")))
