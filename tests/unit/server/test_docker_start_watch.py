# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from aiodocker import DockerError
from aiohttp import ClientError

from server.docker import (
    DockerOptions,
    DockerService,
    StartProgress,
    StartWatch,
    _fmt_seconds,  # pyright: ignore[reportPrivateUsage]
    _healthcheck_exec_args,  # pyright: ignore[reportPrivateUsage]
    _monotonic,  # pyright: ignore[reportPrivateUsage]
    _parse_docker_timestamp,  # pyright: ignore[reportPrivateUsage]
    _sleep,  # pyright: ignore[reportPrivateUsage]
    _split_timestamped_lines,  # pyright: ignore[reportPrivateUsage]
    _timestamp_ns,  # pyright: ignore[reportPrivateUsage]
)
from server.utils.core import CommandResult, CommandResult2
from server.utils.exceptions import AppError

_HEALTH_TEST = "curl --fail http://localhost:8000/health || exit 1"
_STARTED_AT = "2026-11-23T10:00:00.000000000Z"


@dataclass
class FakeClock:
    now: float = 1000.0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class FakeDocker:
    """Answers `docker exec` / `docker logs` with queued results; an empty queue means "no change"."""

    health_codes: list[int] = field(default_factory=list[int])
    log_batches: list[str] = field(default_factory=list[str])
    tail: str = "tail line 1\ntail line 2"
    commands: list[list[str]] = field(default_factory=list[list[str]])

    async def run_command(self, cmd: list[str]) -> CommandResult:
        self.commands.append(cmd)
        if cmd[:2] == ["docker", "exec"]:
            return CommandResult(exit_code=self.health_codes.pop(0) if self.health_codes else 1, stdout="", stderr="")
        if cmd[:2] == ["docker", "logs"] and "--tail" in cmd:
            return CommandResult(exit_code=0, stdout=self.tail, stderr="")
        if cmd[:2] == ["docker", "logs"]:
            return CommandResult(exit_code=0, stdout=self.log_batches.pop(0) if self.log_batches else "", stderr="")
        return CommandResult(exit_code=0, stdout="", stderr="")


def _state(status: str = "running", restart_count: int = 0, exit_code: int = 0, started_at: str = _STARTED_AT) -> dict[str, Any]:
    return {
        "State": {"Status": status, "Restarting": False, "ExitCode": exit_code, "StartedAt": started_at},
        "RestartCount": restart_count,
    }


def _watch(deadline_s: int = 1800, stall_s: int = 600, **kwargs: Any) -> StartWatch:
    return StartWatch(deadline_s=deadline_s, stall_s=stall_s, **kwargs)


def _options(watch: StartWatch | None) -> DockerOptions:
    return DockerOptions(
        name="df-vllm-model",
        container_name="df-vllm-model",
        image="vllm/vllm-openai:v0.34.0",
        image_port=8000,
        healthcheck={"test": _HEALTH_TEST, "interval": "80s", "start_period": "30m"},
        start_watch=watch,
    )


@pytest.fixture
def docker_service(tmp_path: Path) -> DockerService:
    config = MagicMock()
    config.compose_prefix = ""
    config.container_name_prefix = ""
    config.container_name_suffix = ""
    config.docker_subnet = ""
    config.get_storage_dir.return_value = tmp_path
    with patch("server.docker.get_docker_auths", return_value={}):
        return DockerService(
            config=config,
            port_service=MagicMock(),
            docker_compose_cmd="docker compose",
            has_gpu_support=True,
            os="linux",
            architecture="amd64",
            is_rootless=False,
            host_platform="linux/amd64",
        )


@pytest.fixture
def clock() -> Iterator[FakeClock]:
    fake = FakeClock()
    with (
        patch("server.docker._monotonic", side_effect=fake.monotonic),
        patch("server.docker._sleep", side_effect=fake.sleep),
        patch("server.docker.datetime") as mock_datetime,
    ):
        mock_datetime.now.return_value = datetime(2026, 11, 23, 10, 0, 0, tzinfo=UTC)
        mock_datetime.fromisoformat = datetime.fromisoformat
        yield fake


@pytest.fixture
def fake_docker() -> Iterator[FakeDocker]:
    fake = FakeDocker()
    with patch("server.docker.Utils.run_command", side_effect=fake.run_command):
        yield fake


@pytest.fixture(autouse=True)
def no_platform_mismatch() -> Iterator[None]:
    with patch.object(DockerService, "_platform_mismatch", new_callable=AsyncMock, return_value=None):
        yield


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_returns_when_healthcheck_succeeds(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.return_value = _state()
    fake_docker.health_codes = [1, 1, 0]

    await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    exec_commands = [cmd for cmd in fake_docker.commands if cmd[:2] == ["docker", "exec"]]
    assert exec_commands == [["docker", "exec", "df-vllm-model", "sh", "-c", _HEALTH_TEST]] * 3
    assert clock.now == 1010.0


@pytest.mark.asyncio
@patch.object(DockerService, "get_docker_compose_logs", new_callable=AsyncMock)
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_fails_at_once_when_container_exits(
    mock_inspect_container: AsyncMock,
    mock_get_docker_compose_logs: AsyncMock,
    docker_service: DockerService,
    clock: FakeClock,
    fake_docker: FakeDocker,
):
    mock_inspect_container.side_effect = [_state(), _state(status="exited", exit_code=1)]
    mock_get_docker_compose_logs.return_value = "INFO loading\nValueError: estimated maximum model length is 4096"

    with pytest.raises(AppError) as exc_info:
        await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    assert str(exc_info.value) == (
        "Container df-vllm-model exited while starting (exit code 1):\nValueError: estimated maximum model length is 4096"
    )
    assert clock.now == 1000.0


@pytest.mark.asyncio
@patch.object(DockerService, "get_docker_compose_logs", new_callable=AsyncMock, return_value="")
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_fails_when_restart_count_increases(
    mock_inspect_container: AsyncMock,
    mock_get_docker_compose_logs: AsyncMock,
    docker_service: DockerService,
    clock: FakeClock,
    fake_docker: FakeDocker,
):
    mock_inspect_container.side_effect = [_state(restart_count=2), _state(restart_count=2), _state(restart_count=3)]

    with pytest.raises(AppError) as exc_info:
        await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    assert str(exc_info.value) == "Container df-vllm-model crashed and was restarted while starting"
    assert mock_get_docker_compose_logs.call_count == 1


@pytest.mark.asyncio
@patch.object(DockerService, "get_docker_compose_logs", new_callable=AsyncMock, return_value="")
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_fails_when_container_disappears(
    mock_inspect_container: AsyncMock,
    mock_get_docker_compose_logs: AsyncMock,
    docker_service: DockerService,
    clock: FakeClock,
    fake_docker: FakeDocker,
):
    mock_inspect_container.side_effect = [_state(), DockerError(404, "No such container")]

    with pytest.raises(AppError) as exc_info:
        await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    assert str(exc_info.value) == "Container df-vllm-model disappeared while starting"


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_fails_when_logs_stall(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.return_value = _state()
    watch = _watch(stall_s=600, timeout_hint="Set healthcheck_start_period to wait longer.")

    with pytest.raises(AppError) as exc_info:
        await docker_service._watch_container_start(Path("compose.yaml"), _options(watch), None)  # pyright: ignore[reportPrivateUsage]

    assert str(exc_info.value) == (
        "Container df-vllm-model stalled: no log line for 10 min.\n"
        "Set healthcheck_start_period to wait longer.\n"
        "Last 30 log lines:\ntail line 1\ntail line 2"
    )
    assert clock.now == 1605.0
    assert fake_docker.commands[-1] == ["docker", "logs", "--tail", "30", "df-vllm-model"]


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_keeps_waiting_through_silence_shorter_than_stall(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.return_value = _state()
    silent_polls = 72  # 6 minutes at 5 s
    first, last = "2026-11-23T10:00:01.000000000Z loading weights", "2026-11-23T10:06:10.000000000Z done"
    fake_docker.log_batches = [first, *[""] * silent_polls, last]
    fake_docker.health_codes = [1] * (silent_polls + 2) + [0]

    await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch(stall_s=600)), None)  # pyright: ignore[reportPrivateUsage]

    assert clock.now == 1000.0 + 5 * (silent_polls + 2)


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_fails_after_deadline(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.return_value = _state()
    fake_docker.log_batches = [f"2026-11-23T10:{i // 12:02d}:{i % 12 * 5:02d}.000000000Z line {i}" for i in range(1, 400)]

    with pytest.raises(AppError) as exc_info:
        await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch(deadline_s=1800)), None)  # pyright: ignore[reportPrivateUsage]

    assert str(exc_info.value).startswith("Container df-vllm-model was not ready within 30 min.\nLast 30 log lines:")
    assert clock.now == 2805.0


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_counts_time_from_container_start(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    started_20_min_ago = "2026-11-23T09:40:00.000000000Z"
    mock_inspect_container.return_value = _state(started_at=started_20_min_ago)
    fake_docker.log_batches = [f"2026-11-23T10:{i // 12:02d}:{i % 12 * 5:02d}.000000000Z line {i}" for i in range(1, 400)]

    with pytest.raises(AppError) as exc_info:
        await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch(deadline_s=1800)), None)  # pyright: ignore[reportPrivateUsage]

    assert "was not ready within 30 min" in str(exc_info.value)
    assert clock.now == 1605.0


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_retries_failed_inspect(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.side_effect = [_state(), OSError("docker socket busy"), DockerError(500, "boom"), _state()]
    fake_docker.health_codes = [0]

    await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    assert mock_inspect_container.call_count == 4
    assert clock.now == 1010.0


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_propagates_cancellation(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.return_value = _state()

    with (
        patch("server.docker._sleep", new_callable=AsyncMock, side_effect=asyncio.CancelledError),
        pytest.raises(asyncio.CancelledError),
    ):
        await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_reports_new_log_lines_and_heartbeat(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.return_value = _state()
    fake_docker.log_batches = [
        f"{_STARTED_AT} first line\n2026-11-23T10:00:02.000000000Z loading weights\n2026-11-23T10:00:01.000000000Z second line",
        "2026-11-23T10:00:02.000000000Z loading weights",
    ]
    fake_docker.health_codes = [1] * 8 + [0]
    _mock_on_progress = MagicMock()

    await docker_service._watch_container_start(  # pyright: ignore[reportPrivateUsage]
        Path("compose.yaml"), _options(_watch(on_progress=_mock_on_progress, progress_heartbeat_s=30)), None
    )

    assert _mock_on_progress.call_args_list == [
        call(StartProgress(elapsed_s=0, last_log="loading weights", new_lines=["second line", "loading weights"])),
        call(StartProgress(elapsed_s=30, last_log="loading weights", new_lines=[])),
    ]


@pytest.mark.asyncio
@patch.object(DockerService, "_watch_container_start", new_callable=AsyncMock)
@patch.object(DockerService, "_assert_compose_healthy", new_callable=AsyncMock)
@patch.object(DockerService, "_ensure_compose_running", new_callable=AsyncMock)
@patch.object(DockerService, "has_docker_compose_difference", new_callable=AsyncMock, return_value=(True, 8000))
@patch.object(DockerService, "is_docker_compose_running", new_callable=AsyncMock, return_value=False)
@pytest.mark.parametrize(
    ("watch", "adopted", "watched", "asserted"),
    [
        (_watch(), False, 1, 0),
        (None, False, 0, 1),
        (_watch(), True, 0, 0),
    ],
)
async def test_install_and_run_docker_waits_with_watch_only_when_asked(
    mock_is_docker_compose_running: AsyncMock,
    mock_has_docker_compose_difference: AsyncMock,
    mock_ensure_compose_running: AsyncMock,
    mock_assert_compose_healthy: AsyncMock,
    mock_watch_container_start: AsyncMock,
    watch: StartWatch | None,
    adopted: bool,
    watched: int,
    asserted: int,
    docker_service: DockerService,
):
    mock_ensure_compose_running.return_value = (CommandResult2(stdout="", stderr=""), 8000, adopted)

    await docker_service.install_and_run_docker(_options(watch))

    assert mock_watch_container_start.call_count == watched
    assert mock_assert_compose_healthy.call_count == asserted


@pytest.mark.asyncio
@pytest.mark.parametrize(("watch", "expected_wait"), [(_watch(), False), (None, True)])
@patch.object(DockerService, "start_docker_compose", new_callable=AsyncMock)
async def test_start_compose_skips_wait_only_with_watch(
    mock_start_docker_compose: AsyncMock, watch: StartWatch | None, expected_wait: bool, docker_service: DockerService
):
    await docker_service._start_compose(Path("compose.yaml"), _options(watch))  # pyright: ignore[reportPrivateUsage]

    expected = call(Path("compose.yaml")) if expected_wait else call(Path("compose.yaml"), wait=False)
    assert mock_start_docker_compose.call_args == expected


@pytest.mark.asyncio
@patch("server.docker.Utils.run_command", new_callable=AsyncMock)
async def test_start_docker_compose_omits_wait_flag_when_not_waiting(mock_run_command: AsyncMock, docker_service: DockerService):
    mock_run_command.return_value = CommandResult(exit_code=0, stdout="", stderr="")

    await docker_service.start_docker_compose(Path("compose.yaml"), wait=False)

    assert mock_run_command.call_args == call(["docker", "compose", "-f", "compose.yaml", "up", "-d"])


@pytest.mark.asyncio
async def test_generate_docker_compose_content_ignores_start_watch(docker_service: DockerService):
    with_watch = await docker_service.generate_docker_compose_content(_options(_watch(on_progress=MagicMock())), 8000)
    without_watch = await docker_service.generate_docker_compose_content(_options(None), 8000)

    assert with_watch == without_watch


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-11-23T10:00:00.123456789Z", datetime(2026, 11, 23, 10, 0, 0, 123456, tzinfo=UTC)),
        ("2026-11-23T10:00:00Z", datetime(2026, 11, 23, 10, 0, 0, tzinfo=UTC)),
        ("2026-11-23T12:00:00.5+02:00", datetime(2026, 11, 23, 10, 0, 0, 500000, tzinfo=UTC)),
        ("0001-01-01T00:00:00Z", datetime(1, 1, 1, tzinfo=UTC)),
        ("", None),
        ("not a date", None),
    ],
)
def test_parse_docker_timestamp_handles_docker_formats(value: str, expected: datetime | None):
    result = _parse_docker_timestamp(value)

    assert result == expected
    if result is not None:
        assert result.utcoffset() is not None
        assert expected is not None
        assert result - expected == timedelta(0)


@pytest.mark.parametrize(
    ("test", "expected"),
    [
        (_HEALTH_TEST, ["sh", "-c", _HEALTH_TEST]),
        (["CMD-SHELL", "curl -f localhost"], ["sh", "-c", "curl -f localhost"]),
        (["CMD", "curl", "-f", "localhost"], ["curl", "-f", "localhost"]),
        (["NONE"], None),
        ([], None),
    ],
)
def test_healthcheck_exec_args_follows_compose_forms(test: str | list[str], expected: list[str] | None):
    result = _healthcheck_exec_args(test)

    assert result == expected


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (45, "45 s"),
        (90, "90 s"),
        (600, "10 min"),
        (3600, "1 h"),
        (5400, "1 h 30 min"),
        (125, "125 s"),
    ],
)
def test_fmt_seconds_formats_durations(seconds: float, expected: str):
    result = _fmt_seconds(seconds)

    assert result == expected


@pytest.mark.asyncio
async def test_watch_container_start_requires_watch_and_container_name(docker_service: DockerService):
    options = _options(None)

    with pytest.raises(ValueError, match=r"needs options\.start_watch"):
        await docker_service._watch_container_start(Path("compose.yaml"), options, None)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_treats_running_container_without_healthcheck_as_ready(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.return_value = _state()
    options = _options(_watch())
    options.healthcheck = None

    await docker_service._watch_container_start(Path("compose.yaml"), options, None)  # pyright: ignore[reportPrivateUsage]

    assert [cmd for cmd in fake_docker.commands if cmd[:2] == ["docker", "exec"]] == []
    assert clock.now == 1000.0


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_reads_all_logs_when_start_time_unknown(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.return_value = _state(started_at="")
    fake_docker.health_codes = [1, 0]

    await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    assert ["docker", "logs", "--timestamps", "df-vllm-model"] in fake_docker.commands


@pytest.mark.asyncio
@patch("server.docker.Utils.run_command", new_callable=AsyncMock)
@pytest.mark.parametrize("error", [TimeoutError(), OSError("no docker")])
async def test_probe_container_health_is_false_when_exec_fails(
    mock_run_command: AsyncMock, error: Exception, docker_service: DockerService
):
    mock_run_command.side_effect = error

    result = await docker_service._probe_container_health("df-vllm-model", ["sh", "-c", "true"], _watch())  # pyright: ignore[reportPrivateUsage]

    assert result is False


@pytest.mark.asyncio
@patch("server.docker.Utils.run_command", new_callable=AsyncMock)
@pytest.mark.parametrize(
    "outcome",
    [TimeoutError(), OSError("no docker"), CommandResult(exit_code=1, stdout="", stderr="Error: No such container")],
)
async def test_read_new_log_lines_is_empty_when_logs_fail(
    mock_run_command: AsyncMock, outcome: Exception | CommandResult, docker_service: DockerService
):
    mock_run_command.side_effect = [outcome]

    result = await docker_service._read_new_log_lines("df-vllm-model", _STARTED_AT, _watch())  # pyright: ignore[reportPrivateUsage]

    assert result == []


@pytest.mark.asyncio
@patch("server.docker.Utils.run_command", new_callable=AsyncMock)
async def test_read_new_log_lines_merges_streams_and_skips_blank_lines(mock_run_command: AsyncMock, docker_service: DockerService):
    mock_run_command.return_value = CommandResult(
        exit_code=0,
        stdout=f"{_STARTED_AT} repeated\n\n2026-11-23T10:00:03.000000000Z out",
        stderr="2026-11-23T10:00:02.000000000Z err",
    )

    result = await docker_service._read_new_log_lines("df-vllm-model", _STARTED_AT, _watch())  # pyright: ignore[reportPrivateUsage]

    assert result == [("2026-11-23T10:00:02.000000000Z", "err"), ("2026-11-23T10:00:03.000000000Z", "out")]


@pytest.mark.asyncio
@patch("server.docker.Utils.run_command", new_callable=AsyncMock)
async def test_raise_start_timeout_omits_missing_tail_and_hint(mock_run_command: AsyncMock, docker_service: DockerService):
    mock_run_command.side_effect = OSError("no docker")

    with pytest.raises(AppError) as exc_info:
        await docker_service._raise_start_timeout("df-vllm-model", _options(None), _watch(), "was not ready within 30 min")  # pyright: ignore[reportPrivateUsage]

    assert str(exc_info.value) == "Container df-vllm-model was not ready within 30 min."


@pytest.mark.asyncio
async def test_clock_helpers_use_real_time():
    before = _monotonic()

    await _sleep(0)

    assert _monotonic() >= before


@pytest.mark.asyncio
@patch("server.docker.Utils.run_command", new_callable=AsyncMock)
async def test_read_new_log_lines_keeps_last_redraw_of_progress_bars(mock_run_command: AsyncMock, docker_service: DockerService):
    mock_run_command.return_value = CommandResult(
        exit_code=0,
        stdout="",
        stderr=(
            "2026-11-23T10:00:02.000000000Z Loading shards:   0% | 0/1\rLoading shards: 100% | 1/1\r\n"
            "2026-11-23T10:00:03.000000000Z (EngineCore pid=145) INFO Loading weights took 0.57 seconds\n"
            "continuation without a timestamp\n"
        ),
    )

    result = await docker_service._read_new_log_lines("df-vllm-model", _STARTED_AT, _watch())  # pyright: ignore[reportPrivateUsage]

    assert result == [
        ("2026-11-23T10:00:02.000000000Z", "Loading shards: 100% | 1/1"),
        ("2026-11-23T10:00:03.000000000Z", "(EngineCore pid=145) INFO Loading weights took 0.57 seconds"),
    ]


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_resumes_logs_after_progress_bar_line(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.return_value = _state()
    fake_docker.log_batches = [
        "2026-11-23T10:00:02.000000000Z Loading shards:   0%\rLoading shards: 100%",
        "2026-11-23T10:00:09.000000000Z Starting torch.compile",
    ]
    fake_docker.health_codes = [1, 1, 1, 0]

    await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    log_commands = [cmd for cmd in fake_docker.commands if cmd[:3] == ["docker", "logs", "--timestamps"]]
    assert log_commands[1] == ["docker", "logs", "--timestamps", "--since", "2026-11-23T10:00:02.000000000Z", "df-vllm-model"]
    assert log_commands[2] == ["docker", "logs", "--timestamps", "--since", "2026-11-23T10:00:09.000000000Z", "df-vllm-model"]


def test_split_timestamped_lines_ignores_empty_line_after_carriage_returns():
    result = _split_timestamped_lines("2026-11-23T10:00:02Z \r\r")

    assert result == [("2026-11-23T10:00:02Z", "")]


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_accepts_docker_healthy_without_probing(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    healthy = _state(started_at="2026-11-21T10:00:00.000000000Z")
    healthy["State"]["Health"] = {"Status": "healthy"}
    mock_inspect_container.return_value = healthy

    await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    assert [cmd for cmd in fake_docker.commands if cmd[:2] == ["docker", "exec"]] == []
    assert clock.now == 1000.0


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_retries_failed_baseline_inspect(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.side_effect = [OSError("socket busy"), DockerError(500, "boom"), _state(), _state()]
    fake_docker.health_codes = [0]

    await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    assert mock_inspect_container.call_count == 4
    assert clock.now == 1010.0


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_fails_when_baseline_inspect_keeps_failing(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.side_effect = ClientError("server disconnected")

    with pytest.raises(AppError) as exc_info:
        await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    assert str(exc_info.value) == "Could not inspect container df-vllm-model after starting it: server disconnected"
    assert mock_inspect_container.call_count == 3


@pytest.mark.asyncio
@patch.object(DockerService, "get_docker_compose_logs", new_callable=AsyncMock, return_value="")
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_fails_when_container_missing_at_start(
    mock_inspect_container: AsyncMock,
    mock_get_docker_compose_logs: AsyncMock,
    docker_service: DockerService,
    clock: FakeClock,
    fake_docker: FakeDocker,
):
    mock_inspect_container.side_effect = DockerError(404, "No such container")

    with pytest.raises(AppError) as exc_info:
        await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    assert str(exc_info.value) == "Container df-vllm-model disappeared while starting"


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_retries_client_error_while_polling(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.side_effect = [_state(), ClientError("server disconnected"), _state()]
    fake_docker.health_codes = [0]

    await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    assert clock.now == 1005.0


@pytest.mark.asyncio
@patch("server.docker.Utils.run_command", new_callable=AsyncMock)
@pytest.mark.parametrize(
    ("since", "output", "expected"),
    [
        (
            "2026-11-23T10:00:05.12Z",
            "2026-11-23T10:00:05.120000000Z same\n2026-11-23T10:00:05.120000001Z later",
            [("2026-11-23T10:00:05.120000001Z", "later")],
        ),
        (
            "2026-11-23T10:00:05Z",
            "2026-11-23T11:00:06.000000000+01:00 local\n2026-11-23T10:00:04.000000000Z before",
            [("2026-11-23T11:00:06.000000000+01:00", "local")],
        ),
        (
            "2026-11-23T10:00:05Z",
            "2026-11-23T10:00:07Z second\n2026-11-23T05:00:06-05:00 first",
            [("2026-11-23T05:00:06-05:00", "first"), ("2026-11-23T10:00:07Z", "second")],
        ),
    ],
)
async def test_read_new_log_lines_compares_timestamps_as_times(
    mock_run_command: AsyncMock, since: str, output: str, expected: list[tuple[str, str]], docker_service: DockerService
):
    mock_run_command.return_value = CommandResult(exit_code=0, stdout=output, stderr="")

    result = await docker_service._read_new_log_lines("df-vllm-model", since, _watch())  # pyright: ignore[reportPrivateUsage]

    assert result == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1970-01-01T00:00:01.000000001Z", 1_000_000_001),
        ("1970-01-01T01:00:01+01:00", 1_000_000_000),
        ("1970-01-01T00:00:00.5Z", 500_000_000),
        ("not a timestamp", None),
    ],
)
def test_timestamp_ns_keeps_nanoseconds_and_offsets(value: str, expected: int | None):
    result = _timestamp_ns(value)

    assert result == expected


@pytest.mark.asyncio
@patch.object(DockerService, "_inspect_container", new_callable=AsyncMock)
async def test_watch_container_start_waits_while_container_is_not_yet_running(
    mock_inspect_container: AsyncMock, docker_service: DockerService, clock: FakeClock, fake_docker: FakeDocker
):
    mock_inspect_container.side_effect = [_state(status="created"), _state(status="created"), _state()]
    fake_docker.health_codes = [0]

    await docker_service._watch_container_start(Path("compose.yaml"), _options(_watch()), None)  # pyright: ignore[reportPrivateUsage]

    assert len([cmd for cmd in fake_docker.commands if cmd[:2] == ["docker", "exec"]]) == 1
    assert clock.now == 1005.0
