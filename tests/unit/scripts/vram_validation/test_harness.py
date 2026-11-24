# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import json
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from scripts.vram_validation.__main__ import infra, shell
from scripts.vram_validation.harness import (
    Comparison,
    Measurement,
    Prediction,
    compare,
    container_for,
    gpu_used_mib,
    make_predictions,
    measure,
    parse_cgroup_memory,
    parse_engine_context,
    parse_working_sets,
    read_jsonl,
    read_registry,
    rebuild_table,
    render_table,
    run,
    tolerance_mib,
    write_jsonl,
)
from server.models.registries import GgufFileFacts, GgufStructure, LlamacppRegistry, LlamacppRegistryEntry
from server.services.llamacpp_estimate import estimate_llamacpp

_STRUCTURE = GgufStructure(arch="llama", context_length=8192, block_count=4, embedding_length=256, head_count=8, head_count_kv=2)
_FACTS = GgufFileFacts(file_bytes=110 * 2**20, tensor_bytes=100 * 2**20, token_embd_bytes=20 * 2**20, output_tied=True)
_URL = "https://huggingface.co/org/model/resolve/main/m.gguf"
_REGISTRY = LlamacppRegistry(
    llms=[
        LlamacppRegistryEntry(name="org/model-q8-0", url=_URL, size="1GB", facts=_FACTS),
        LlamacppRegistryEntry(name="org/other-q8-0", url=_URL.replace("model", "other"), size="1GB"),
    ],
    structures={"org/model": _STRUCTURE},
)


class _FakeLab:
    """Stands in for the shell (nvidia-smi, docker) and for Infra's API; `gpu` is the memory in use after the install."""

    def __init__(self, gpu: tuple[int, ...] = (100, 1100), status: int = 200, log: str = "n_slots = 4, n_ctx_slot = 4096") -> None:
        self.gpu = list(gpu)
        self.status = status
        self.log = log
        self.calls: list[tuple[str, str]] = []

    def shell(self, command: str) -> str:
        if command.startswith("nvidia-smi"):
            return str(self.gpu.pop(0))
        if command.startswith("docker ps"):
            return "df-llamacpp-1 llamacpp-org_model_q8_0_ab12 other"
        if command.startswith("docker logs"):
            return self.log
        return "anon 1048576\nfile 2097152\nslab 5\n"

    def infra(self, method: str, path: str, body: dict[str, object] | None) -> tuple[int, object]:
        self.calls.append((method, path))
        assert body is not None
        return (self.status if method == "POST" else 200), None


def test_the_tolerance_is_ten_percent_or_250_mib_whichever_is_larger() -> None:
    assert (tolerance_mib(1000), tolerance_mib(5000)) == (250, 500)


def test_predictions_are_the_estimate_shown_to_a_user_and_none_for_a_model_without_facts() -> None:
    predictions = make_predictions(["org/model-q8-0", "org/other-q8-0", "missing"], _REGISTRY, "gpu")

    assert predictions[0].figure_mib == estimate_llamacpp(_STRUCTURE, _FACTS, on_gpu=True).mib
    assert predictions[0].native_context == 8192
    assert [(p.figure_mib, p.native_context) for p in predictions[1:]] == [(None, None), (None, None)]
    assert make_predictions(["org/model-q8-0"], _REGISTRY, "cpu")[0].figure_mib == estimate_llamacpp(_STRUCTURE, _FACTS, on_gpu=False).mib


def test_write_jsonl_appends_one_row_per_line(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    prediction = Prediction(model="m", hardware="gpu", made_at="t", figure_mib=1.5, native_context=8)

    write_jsonl(path, [prediction])
    write_jsonl(path, [prediction])

    assert [json.loads(line)["model"] for line in path.read_text(encoding="utf-8").splitlines()] == ["m", "m"]


@pytest.mark.parametrize(
    ("log", "expected"),
    [
        ("srv load_model: initializing, n_slots = 4, n_ctx_slot = 49408, kv_unified = 'true'", 49408),
        ("\x1b[0mn_slots = 1, n_ctx_slot = 4096", 4096),
        ("nothing", None),
    ],
)
def test_the_context_the_engine_started_with_is_read_from_its_log(log: str, expected: int | None) -> None:
    assert parse_engine_context(log) == expected


def test_container_memory_is_read_from_the_cgroup_in_mib() -> None:
    assert parse_cgroup_memory("anon 1048576\nfile 3145728\n\nslab 9\n") == (1.0, 3.0)
    assert parse_cgroup_memory("slab 9\n") == (0.0, 0.0)


def test_the_container_of_a_model_is_found_by_its_name() -> None:
    lab = _FakeLab()

    assert container_for("org/model-q8-0", lab.shell) == "llamacpp-org_model_q8_0_ab12"
    assert container_for("nobody", lab.shell) == ""


def test_gpu_used_is_the_first_number_nvidia_smi_prints() -> None:
    assert gpu_used_mib(lambda _: "1234\n5678") == 1234


def test_measure_on_a_gpu_reads_the_increase_and_the_context_and_uninstalls() -> None:
    lab = _FakeLab()

    result = measure("org/model-q8-0", "gpu", lab.infra, lab.shell, sleep=lambda _: None)

    assert (result.held_mib, result.context, result.install_status) == (1000, 4096, 200)
    assert [method for method, _ in lab.calls] == ["POST", "DELETE"]
    assert lab.calls[0][1] == "/admin/services/llamacpp/models/_?model_id=org%2Fmodel-q8-0"


def test_measure_on_a_cpu_reads_the_anonymous_and_file_memory_of_the_container() -> None:
    lab = _FakeLab()

    result = measure("org/model-q8-0", "cpu", lab.infra, lab.shell, sleep=lambda _: None)

    assert (result.anon_mib, result.file_mib, result.held_mib) == (1.0, 2.0, None)


@pytest.mark.parametrize("lab", [_FakeLab(gpu=(100,), status=500), _FakeLab(gpu=(100,))], ids=["install failed", "no container"])
def test_measure_reads_nothing_when_the_install_failed_or_left_no_container(lab: _FakeLab) -> None:
    model = "org/model-q8-0" if lab.status == 500 else "unknown"

    result = measure(model, "gpu", lab.infra, lab.shell, sleep=lambda _: None)

    assert (result.held_mib, result.context) == (None, None)
    assert lab.calls[-1][0] == "DELETE"


def test_compare_uses_the_context_the_engine_ran_at_and_the_tolerance() -> None:
    prediction = make_predictions(["org/model-q8-0"], _REGISTRY, "gpu")[0]
    figure_at_4096 = estimate_llamacpp(_STRUCTURE, _FACTS, on_gpu=True, context=4096).mib
    assert figure_at_4096 is not None

    close = compare(
        prediction,
        Measurement(model=prediction.model, hardware="gpu", install_status=200, context=4096, held_mib=figure_at_4096 + 40),
        _REGISTRY,
    )
    far = compare(
        prediction,
        Measurement(model=prediction.model, hardware="gpu", install_status=200, context=4096, held_mib=figure_at_4096 + 900),
        _REGISTRY,
    )

    assert (close.figure_at_engine_context_mib, close.error_mib, close.within_tolerance) == (figure_at_4096, pytest.approx(-40), True)
    assert far.within_tolerance is False


def test_compare_falls_back_to_the_native_figure_without_a_context() -> None:
    prediction = make_predictions(["org/model-q8-0"], _REGISTRY, "gpu")[0]
    assert prediction.figure_mib is not None

    result = compare(
        prediction, Measurement(model=prediction.model, hardware="gpu", install_status=200, held_mib=prediction.figure_mib), _REGISTRY
    )

    assert (result.figure_at_engine_context_mib, result.error_mib, result.within_tolerance) == (None, 0, True)


@pytest.mark.parametrize("model", ["org/other-q8-0", "missing"])
def test_compare_has_no_verdict_for_a_model_with_no_figure_or_no_measurement(model: str) -> None:
    prediction = make_predictions([model], _REGISTRY, "gpu")[0]

    result = compare(prediction, Measurement(model=model, hardware="gpu", install_status=200, context=4096, held_mib=500), _REGISTRY)
    unmeasured = compare(prediction, Measurement(model=model, hardware="gpu", install_status=500), _REGISTRY)

    assert result.within_tolerance is None
    assert unmeasured.real_mib is None


def test_compare_on_a_cpu_uses_the_working_set_and_shows_the_container_memory_beside_it() -> None:
    prediction = make_predictions(["org/model-q8-0"], _REGISTRY, "cpu")[0]
    assert prediction.figure_mib is not None
    measurement = Measurement(model=prediction.model, hardware="cpu", install_status=200, anon_mib=40, file_mib=160)

    close = compare(prediction, measurement, _REGISTRY, working_set_mib=prediction.figure_mib + 30)
    far = compare(prediction, measurement, _REGISTRY, working_set_mib=prediction.figure_mib + 900)

    assert (close.real_mib, close.error_mib, close.within_tolerance) == (prediction.figure_mib + 30, pytest.approx(-30), True)
    assert (close.anon_mib, close.resident_mib) == (40, 200)
    assert far.within_tolerance is False


def test_compare_on_a_cpu_has_no_verdict_without_the_working_set_however_close_the_container_memory_is() -> None:
    prediction = make_predictions(["org/model-q8-0"], _REGISTRY, "cpu")[0]
    assert prediction.figure_mib is not None
    measurement = Measurement(model=prediction.model, hardware="cpu", install_status=200, anon_mib=prediction.figure_mib, file_mib=0)

    result = compare(prediction, measurement, _REGISTRY)

    assert (result.real_mib, result.error_mib, result.within_tolerance) == (None, None, None)
    assert (result.anon_mib, result.resident_mib) == (prediction.figure_mib, prediction.figure_mib)


def test_the_table_has_a_row_per_comparison_with_dashes_for_what_is_missing() -> None:
    rows = [
        Comparison(
            model="a",
            hardware="gpu",
            predicted_mib=1000,
            figure_at_engine_context_mib=None,
            real_mib=1010,
            error_mib=-10,
            error_percent=-1.0,
            within_tolerance=True,
        ),
        Comparison(
            model="b",
            hardware="gpu",
            predicted_mib=None,
            figure_at_engine_context_mib=None,
            real_mib=None,
            error_mib=None,
            error_percent=None,
            within_tolerance=None,
        ),
        Comparison(
            model="c",
            hardware="cpu",
            predicted_mib=9,
            figure_at_engine_context_mib=9,
            real_mib=90,
            error_mib=-81,
            error_percent=-90.0,
            within_tolerance=False,
            anon_mib=20,
            resident_mib=300,
        ),
    ]

    lines = render_table(rows).splitlines()

    assert lines[2] == "| a | gpu | 1000 | - | 1010 | -10 | -1.0 | yes | - | - |"
    assert lines[3] == "| b | gpu | - | - | - | - | - | - | - | - |"
    assert lines[4].endswith("| NO | 20 | 300 |")


def test_a_run_writes_the_predictions_before_it_installs_anything(tmp_path: Path) -> None:
    lab = _FakeLab()
    order: list[str] = []

    def infra(method: str, path: str, body: dict[str, object] | None) -> tuple[int, object]:
        order.append("predictions written" if (tmp_path / "predictions.jsonl").exists() else "predictions missing")
        return lab.infra(method, path, body)

    table = run(["org/model-q8-0"], "gpu", _REGISTRY, infra, lab.shell, tmp_path, sleep=lambda _: None)

    assert order[0] == "predictions written"
    assert "org/model-q8-0" in table
    assert {p.name for p in tmp_path.iterdir()} == {"predictions.jsonl", "measurements.jsonl", "table.md"}


def test_jsonl_rows_are_read_back_and_working_sets_are_read_from_model_equals_mib_pairs(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    prediction = Prediction(model="m", hardware="gpu", made_at="t", figure_mib=1.5, native_context=8)
    write_jsonl(path, [prediction])
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    assert read_jsonl(path, Prediction) == [prediction]
    assert parse_working_sets(["org/model-q8-0=1234.5", "a=b=7"]) == {"org/model-q8-0": 1234.5, "a=b": 7}


def test_the_table_is_rebuilt_from_the_files_of_a_run_with_the_working_sets_of_the_ladder(tmp_path: Path) -> None:
    lab = _FakeLab()
    run(["org/model-q8-0"], "cpu", _REGISTRY, lab.infra, lab.shell, tmp_path, sleep=lambda _: None)
    prediction = make_predictions(["org/model-q8-0"], _REGISTRY, "cpu")[0]
    assert prediction.figure_mib is not None
    write_jsonl(tmp_path / "predictions.jsonl", [Prediction(model="orphan", hardware="cpu", made_at="t", figure_mib=1, native_context=1)])

    table = rebuild_table(tmp_path, _REGISTRY, {"org/model-q8-0": prediction.figure_mib})

    assert "| org/model-q8-0 | cpu |" in table
    assert "| yes | 1 | 3 |" in table
    assert "orphan" not in table
    assert (tmp_path / "table.md").read_text(encoding="utf-8") == table + "\n"


def test_read_registry_reads_the_catalogue(tmp_path: Path) -> None:
    path = tmp_path / "llamacpp-min.json"
    path.write_text(_REGISTRY.model_dump_json(), encoding="utf-8")

    assert read_registry(path) == _REGISTRY


def test_the_shell_returns_the_output_of_the_command() -> None:
    assert shell("echo hello") == "hello"


def test_infra_sends_the_admin_key_and_returns_the_status_and_the_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DF_INFRA_ADMIN_API_KEY", "secret")
    response = MagicMock(status=200)
    response.read.return_value = b'{"ok": true}'
    response.__enter__.return_value = response

    with patch("urllib.request.urlopen", return_value=response) as urlopen:
        result = infra("POST", "/admin/x", {"a": 1})

    request = urlopen.call_args.args[0]
    assert result == (200, {"ok": True})
    assert request.get_header("Authorization") == "Bearer secret"
    assert request.full_url.endswith("/admin/x")


def test_infra_returns_the_status_of_an_error_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DF_INFRA_ADMIN_API_KEY", "secret")
    error = urllib.error.HTTPError("http://x", 404, "not found", MagicMock(), None)
    error.read = MagicMock(return_value=b"no such model")  # pyright: ignore[reportAttributeAccessIssue]

    with patch("urllib.request.urlopen", side_effect=error):
        assert infra("GET", "/admin/x", None) == (404, "no such model")
