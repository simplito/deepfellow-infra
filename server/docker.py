# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Docker backend."""

import asyncio
import json
import os
import platform
import re
import shlex
import shutil
import socket
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn, NotRequired, TypedDict, cast

import yaml
from aiodocker import Docker, DockerError
from aiodocker.networks import DockerNetwork
from aiohttp import ClientError
from fastapi import HTTPException
from pydantic import BaseModel

from server.config import AppSettings
from server.portservice import PortService
from server.utils.core import CommandResult2, Stream, StreamChunk, StreamChunkProgress, Utils, get_cpu_architecture, get_os
from server.utils.exceptions import (
    AppError,
    DockerComposeStartError,
    DockerImageAuthorizationError,
    DockerImageDoesNotExistError,
    DockerPlatformMismatchError,
)
from server.utils.hardware import HardwarePartInfo, IntelGpuInfo, NvidiaGpuInfo
from server.utils.loading import Progress
from server.utils.logger import logger
from server.utils.sentry import attach_tags, capture_exception, is_expected_error, mark_reported, sentry_tags

ARCH_ALIASES = {
    "x86_64": ("amd64", None),
    "aarch64": ("arm64", "v8"),
    "armhf": ("arm", "v7"),
    "armv7l": ("arm", "v7"),
    "armv7": ("arm", "v7"),
    "i386": ("386", None),
}

ARCHES_WITH_REQUIRED_VARIANT = ["arm", "arm64"]

# Cap on how many trailing characters of docker compose logs are surfaced in the short
# exception message shown in the WebUI when no line matches _ERROR_LINE_MARKERS.
_SHORT_LOG_CHARS = 500

# Cap on how many trailing characters of docker compose logs are written to logger.error.
# Much larger than _SHORT_LOG_CHARS since this is for server-side debugging, not the WebUI,
# but a failed model download can still emit megabytes of progress lines — stay bounded.
_MAX_LOGGED_CHARS = 20_000

# Substrings that mark a log line as actually describing the failure, as opposed to routine
# startup chatter — used to pick a short, relevant excerpt instead of an arbitrary tail cut.
_ERROR_LINE_MARKERS = ("error", "fatal", "exception", "traceback", "panic", "critical")

# How many matched error lines to keep, most recent first.
_MAX_ERROR_LINES = 5

# Substrings that indicate the NVIDIA container toolkit is not installed.
_GPU_TOOLKIT_PATTERNS = (
    "could not select device driver",
    "nvidia-container-cli",
    "nvidia container cli",
)

# The image needs a newer CUDA than the host driver supports (container toolkit; CUDA runtime, PyTorch).
_CUDA_REQUIREMENT_RE = re.compile(r"unsatisfied condition: cuda>=(\d+\.\d+)")
#: First docker release supporting the bridge `gateway_mode_*=isolated` network option.
_MIN_GATEWAY_ISOLATION_VERSION = (28, 0)
_GATEWAY_MODE_IPV4_OPTION = "com.docker.network.bridge.gateway_mode_ipv4"
_GATEWAY_MODE_IPV6_OPTION = "com.docker.network.bridge.gateway_mode_ipv6"
#: A 400 from network creation that is about the gateway mode option, e.g. "failed to parse
#: com.docker.network.bridge.gateway_mode_ipv6 value: isolated (unknown gateway mode isolated)" or "gateway mode 'isolated'
#: can only be used for an internal network"; any other 400 (e.g. no free address pool) is not a rejected isolation.
_GATEWAY_MODE_ERROR_RE = re.compile(r"gateway[ _]mode", re.IGNORECASE)


#: First patched release of each docker line for CVE-2024-29018 (the internal DNS resolver forwards a container's queries to
#: external nameservers even on an `internal` network, so data can leak out through DNS); every line not listed below is unpatched.
_DNS_LEAK_FIXED_VERSIONS = ((23, 0, 11), (25, 0, 5), (26, 0, 0))
_DNS_LEAK_WARNING = (
    "Docker {found} is affected by CVE-2024-29018: its internal DNS resolver forwards queries of a container on an isolated network "
    "to external nameservers, so a container can still leak data through DNS. Upgrade Docker to 26.0.0 or newer "
    "(or 25.0.5 / 23.0.11), or don't run untrusted containers without internet access."
)


_CUDA_DRIVER_TOO_OLD = ("cuda driver version is insufficient", "the nvidia driver on your system is too old")

# Substrings that indicate the GPU driver itself has failed.
_GPU_DRIVER_PATTERNS = (
    "failed to initialize nvml",
    "no devices were found",
    "nvml error",
    "driver/library version mismatch",
)

# Matches Docker's actual name-conflict wording, e.g.:
#   Conflict. The container name "/ollama" is already in use by container "abc123"...
# Anchored on "container name ... is already in use" rather than the bare "is already in use"
# substring, so unrelated errors that happen to share that tail (e.g. port-bind failures) aren't
# misclassified as a name conflict and routed into orphan-adoption.
_CONTAINER_NAME_CONFLICT_RE = re.compile(r"container name .*is already in use", re.IGNORECASE)

# A DNS label's limit - with docker_subnet a suffixed container name is the hostname DF Infra connects to (get_container_host).
_MAX_HOSTNAME_LENGTH = 63

_EXEC_FORMAT_ERROR_RE = re.compile(r"(?<!/)exec (?:\S+|user process caused): exec format error", re.IGNORECASE)

_DOCKER_TIMESTAMP_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})$")
_DOCKER_LOG_LINE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})) ?(.*)$")

DEFAULT_VARIANTS = {
    "arm": "v7",
    "arm64": "v8",
}

_BYTE_SIZE_UNITS = {"b": 1, "k": 1024, "kb": 1024, "m": 1024**2, "mb": 1024**2, "g": 1024**3, "gb": 1024**3, "t": 1024**4, "tb": 1024**4}


def _format_version(version: tuple[int, ...]) -> str:
    return ".".join(map(str, version))


def _is_vulnerable_to_internal_dns_leak(version: tuple[int, ...]) -> bool:
    """Return True for a docker version older than the fix of its line for CVE-2024-29018."""
    padded = (*version, 0, 0, 0)[:3]
    for fixed in _DNS_LEAK_FIXED_VERSIONS:
        if padded[0] == fixed[0]:
            return padded < fixed
    return padded[0] < 26


def _diagnose_gpu_error(text: str) -> str | None:
    """Return a user-facing message if *text* contains a known GPU failure, else None."""
    lower = text.lower()
    # Before the toolkit patterns: this error also mentions nvidia-container-cli.
    if (required := _CUDA_REQUIREMENT_RE.search(lower)) or any(p in lower for p in _CUDA_DRIVER_TOO_OLD):
        needs = f"CUDA {required[1]}" if required else "a newer CUDA version"
        driver = "the NVIDIA driver (580 or newer for CUDA 13)" if required and required[1].startswith("13.") else "the NVIDIA driver"
        return (
            f"The image needs {needs}, which the host's NVIDIA driver does not support. Update {driver} or choose an older image version."
        )
    if any(p in lower for p in _GPU_TOOLKIT_PATTERNS):
        return (
            "GPU is unavailable: the NVIDIA container toolkit is not installed on this host. "
            "Install it with: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
        )
    if any(p in lower for p in _GPU_DRIVER_PATTERNS):
        return (
            "GPU driver failure detected. The NVIDIA drivers may have crashed or been updated "
            "without a reboot. Run `nvidia-smi` on the host to verify driver status."
        )
    return None


def _short_log_snippet(logs: str) -> str:
    """Return the last _SHORT_LOG_CHARS characters of *logs*, for a bounded user-facing message."""
    if len(logs) <= _SHORT_LOG_CHARS:
        return logs
    return f"...(see server logs for full output)...\n{logs[-_SHORT_LOG_CHARS:]}"


def _bounded_for_logging(text: str) -> str:
    """Return the last _MAX_LOGGED_CHARS characters of *text*, so a runaway container can't flood the server log."""
    if len(text) <= _MAX_LOGGED_CHARS:
        return text
    return f"...(truncated, {len(text) - _MAX_LOGGED_CHARS} chars omitted)...\n{text[-_MAX_LOGGED_CHARS:]}"


def _extract_error_excerpt(logs: str) -> str:
    """Return the most relevant lines of *logs* for a short user-facing message.

    Picks lines that look like they actually describe the failure (see _ERROR_LINE_MARKERS)
    instead of an arbitrary tail cut, so unrelated startup chatter doesn't crowd out the cause.
    Falls back to a plain tail snippet when nothing matches.
    """
    matches = [line for line in logs.splitlines() if any(marker in line.lower() for marker in _ERROR_LINE_MARKERS)]
    if not matches:
        return _short_log_snippet(logs)
    return "\n".join(matches[-_MAX_ERROR_LINES:])


def _is_container_name_conflict(text: str) -> bool:
    """Return True if *text* indicates a docker container name collision."""
    return _CONTAINER_NAME_CONFLICT_RE.search(text) is not None


def normalize_docker_platform(platform_str: str) -> str:
    """Normalize the docker platform to format os/arch[/variant] with aliases."""
    parts = platform_str.split("/")
    if len(parts) == 2:
        os_part, arch_part = parts
        variant_part = None
    elif len(parts) == 3:
        os_part, arch_part, variant_part = parts
    else:
        msg = f"Invalid platform format: {platform_str}"
        raise ValueError(msg)

    (arch_normalized, variant_x) = ARCH_ALIASES.get(arch_part, (arch_part, variant_part))
    if variant_part and variant_x is not None and variant_x != variant_part:
        msg = f"Platform '{platform_str}' has mismatched variant '{arch_normalized}' '{variant_part}' != '{variant_x}"
        raise ValueError(msg)
    variant_part = variant_part or variant_x
    variant_normalized = variant_part if variant_part else DEFAULT_VARIANTS.get(arch_normalized)
    if arch_normalized in ARCHES_WITH_REQUIRED_VARIANT and not variant_normalized:
        msg = f"Platform '{platform_str}' requires a variant for architecture '{arch_normalized}'"
        raise ValueError(msg)
    return f"{os_part}/{arch_normalized}/{variant_normalized}" if variant_normalized else f"{os_part}/{arch_normalized}"


def _platform_start_error(
    options: "DockerOptions", host_platform: str, mismatch: str | None, output: str, failure: str
) -> DockerPlatformMismatchError | None:
    """Build the short error for a container that failed because its image is not built for the host, or None."""
    if mismatch:
        return DockerPlatformMismatchError(f"{mismatch} Container {options.name} {failure}.")
    if _EXEC_FORMAT_ERROR_RE.search(output):
        return DockerPlatformMismatchError(
            f"The docker image {options.image} cannot run on this host: its binaries are not built for {host_platform} "
            f"(exec format error). Container {options.name} {failure}."
        )
    return None


def _fmt_seconds(seconds: float) -> str:
    """Format a duration for messages: `90 s`, `10 min`, `1 h 30 min`."""
    total = int(seconds)
    if total < 120 or total % 60:
        return f"{total} s"
    minutes = total // 60
    if minutes < 60:
        return f"{minutes} min"
    hours, rest = divmod(minutes, 60)
    return f"{hours} h {rest} min" if rest else f"{hours} h"


def _strip_tag_keep_digest(image: str) -> str:
    """For a `repo[:tag]@digest` reference, drop the tag component and return `repo@digest`.

    `docker manifest inspect` rejects a combined tag+digest reference for a single-platform image,
    so it must be reduced to `repo@digest` first - the digest alone is already unambiguous. A colon
    before the last "/" segment is a registry host:port, not a tag separator, so only a colon in the
    final path segment (before the "@") counts as one.
    """
    if "@" not in image:
        return image
    left, digest = image.split("@", 1)
    repo, sep, tag = left.rpartition(":")
    if sep and "/" not in tag:
        left = repo
    return f"{left}@{digest}"


def get_docker_auths() -> dict[str, str]:
    """Get docker auth."""
    config_path = Path.home() / ".docker" / "config.json"
    if not config_path.exists():
        return {}
    try:
        # .read_text() handles opening and closing the file automatically
        config: dict[str, Any] = json.loads(config_path.read_text())
        auths_raw: dict[str, dict[str, str]] = config.get("auths", {})
        return {host: host_data["auth"] for host, host_data in auths_raw.items() if host_data.get("auth")}
    except (OSError, json.JSONDecodeError):
        return {}


@dataclass(frozen=True)
class ContainerStatus:
    exists: bool
    state: str
    health: str
    restart_count: int
    exit_code: int = 0
    oom_killed: bool = False


@dataclass(frozen=True)
class DockerImageNameInfo:
    registry: str
    namespace: str
    image_name: str

    @classmethod
    def parse(cls, full_image: str) -> "DockerImageNameInfo":
        """Parse docker image name to registry, namespace and image_name."""
        parts = full_image.split("/")

        registry = "docker.io"  # Default
        namespace = "library"  # Default for official Docker Hub images
        image_name = ""

        # Check if the first part is a registry host
        # Registries usually have a '.' (ghcr.io) or a ':' (localhost:5000)
        if len(parts) > 1 and ("." in parts[0] or ":" in parts[0]):
            registry = parts[0]
            remaining = parts[1:]
        else:
            remaining = parts

        # Handle namespace and image name
        if len(remaining) == 2:
            namespace = remaining[0]
            image_name = remaining[1]
        elif len(remaining) == 1:
            image_name = remaining[0]
        else:
            # For complex paths like ECR or deeply nested registries
            namespace = "/".join(remaining[:-1])
            image_name = remaining[-1]

        return cls(registry, namespace, image_name)


def _normalize_env_vars(env_vars: Mapping[str, object] | None) -> dict[str, str]:
    """Return env_vars as the strings Compose made of them back when they went into the compose file as YAML scalars.

    Model option factories pass raw spec values: an int from a `number` field, or None for a cleared one. None leaves
    the variable unset, as YAML null did, and a bool becomes "true"/"false" rather than Python's "True"/"False".
    """
    return {
        key: ("true" if value else "false") if isinstance(value, bool) else str(value)
        for key, value in (env_vars or {}).items()
        if value is not None
    }


@dataclass(frozen=True)
class StartProgress:
    """A snapshot of a starting container, passed to `StartWatch.on_progress`."""

    elapsed_s: int
    last_log: str | None
    new_lines: list[str]


@dataclass(frozen=True)
class StartWatch:
    """Have DF Infra itself wait for the container to start, instead of `docker compose up --wait`.

    The container is ready once its healthcheck command succeeds. The start fails at once when the container exits
    or restarts, when it writes no log line for `stall_s` seconds, or when it is not ready after `deadline_s` seconds
    from its start. `timeout_hint` is appended to the stall/deadline error message.
    """

    deadline_s: int
    stall_s: int
    on_progress: Callable[[StartProgress], None] | None = None
    timeout_hint: str | None = None
    poll_interval_s: float = 5.0
    progress_heartbeat_s: float = 30.0
    command_timeout_s: float = 30.0
    tail_lines: int = 30


class DockerOptions:
    def __init__(
        self,
        name: str,
        container_name: str | None,
        image: str,
        image_port: int,
        command: str | list[str] | None = None,
        hardware: Sequence[HardwarePartInfo] | None = None,
        volumes: list[str] | None = None,
        restart: str | None = None,
        env_vars: Mapping[str, object] | None = None,
        api_endpoint: str | None = None,
        ulimits: dict[str, str] | None = None,
        shm_size: str | None = None,
        entrypoint: str | None = None,
        healthcheck: dict[str, str] | None = None,
        user: str | None = None,
        subnet: str | None = None,
        internet_access: bool = True,
        start_watch: StartWatch | None = None,
    ):
        self.name = name
        self.image = image
        self.command = command
        self.image_port = image_port
        self.env_vars = env_vars
        self.api_endpoint = api_endpoint
        self.container_name = container_name
        self.restart = restart
        self.volumes = volumes
        self.hardware = hardware
        self.ulimits = ulimits
        self.shm_size = shm_size
        self.entrypoint = entrypoint
        self.healthcheck = healthcheck
        self.user = user
        self.subnet = subnet
        self.internet_access = internet_access
        self.start_watch = start_watch

    @property
    def env_vars(self) -> dict[str, str]:
        """Container environment, always as strings (see _normalize_env_vars)."""
        return self._env_vars

    @env_vars.setter
    def env_vars(self, env_vars: Mapping[str, object] | None) -> None:
        self._env_vars = _normalize_env_vars(env_vars)

    @property
    def service_name(self) -> str:
        """Compose service key, which Compose also registers as a DNS alias on the network.

        A suffixed container uses its own name here too: the unsuffixed one is shared with every other DF Infra
        instance's container for the same service, so an instance reaching its (unsuffixed) container by that
        name would otherwise get answers from this one as well.
        """
        return Utils.sanitize_service_name(_suffixed_container_name(self) or self.name)


def _suffixed_container_name(options: DockerOptions) -> str | None:
    """Return options.container_name if it carries a container_name_suffix, else None.

    Suffixed means the name extends options.name; unsuffixed and legacy-prefixed names (which don't start with
    options.name) keep behaving as before this suffix existed.
    """
    container_name = options.container_name
    if not container_name or container_name == options.name or not container_name.startswith(options.name):
        return None
    return container_name


def _watches_start(options: DockerOptions) -> bool:
    """Whether DF Infra waits for this container's start itself (see StartWatch) instead of `compose up --wait`."""
    return options.start_watch is not None and bool(options.container_name)


def _monotonic() -> float:
    return time.monotonic()


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _parse_docker_timestamp(value: str) -> datetime | None:
    """Parse Docker's RFC 3339 timestamp with nanoseconds (e.g. `StartedAt`), which `fromisoformat` can't take as is."""
    match = _DOCKER_TIMESTAMP_RE.match(value)
    if not match:
        return None
    base, fraction, zone = match.groups()
    micro = (fraction or "0")[:6].ljust(6, "0")
    return datetime.fromisoformat(f"{base}.{micro}{'+00:00' if zone == 'Z' else zone}")


def _timestamp_ns(value: str) -> int | None:
    """Return a Docker RFC 3339 timestamp as nanoseconds since the epoch - full precision, unlike `datetime`."""
    match = _DOCKER_TIMESTAMP_RE.match(value)
    if not match:
        return None
    base, fraction, zone = match.groups()
    seconds = int(datetime.fromisoformat(f"{base}{'+00:00' if zone == 'Z' else zone}").timestamp())
    return seconds * 1_000_000_000 + int((fraction or "0")[:9].ljust(9, "0"))


def _healthcheck_exec_args(test: str | list[str]) -> list[str] | None:
    """Turn a compose healthcheck `test` into arguments for `docker exec`, or None if it runs nothing."""
    if isinstance(test, str):
        return ["sh", "-c", test]
    if test and test[0] == "CMD-SHELL":
        return ["sh", "-c", " ".join(test[1:])]
    if test and test[0] == "CMD":
        return test[1:]
    return None


def _split_timestamped_lines(output: str) -> list[tuple[str, str]]:
    """Split `docker logs --timestamps` output into (timestamp, text) pairs, sorted by timestamp.

    Only "\n" ends a log line: progress bars redraw with "\r" inside one line, and only the last redraw is kept as
    its text. A piece that doesn't start with a timestamp is skipped, as it can't be ordered or resumed from.
    """
    lines: list[tuple[str, str]] = []
    for raw in output.split("\n"):
        if match := _DOCKER_LOG_LINE_RE.match(raw):
            redraws = [part for part in match[2].split("\r") if part.strip()]
            lines.append((match[1], redraws[-1].strip() if redraws else ""))
    lines.sort(key=lambda line: _timestamp_ns(line[0]) or 0)
    return lines


class DockerNotInstalledError(Exception):
    pass


class DockerComposeDevice(TypedDict):
    driver: str
    count: NotRequired[int]
    device_ids: NotRequired[list[str]]
    capabilities: list[str]


class DockerComposeReservations(TypedDict):
    devices: list[DockerComposeDevice]


class DockerComposeResource(TypedDict):
    reservations: DockerComposeReservations


class DockerComposeDeploy(TypedDict):
    resources: DockerComposeResource


class DockerComposeService(TypedDict):
    image: str
    container_name: NotRequired[str]
    ports: NotRequired[list[str]]
    environment: NotRequired[dict[str, str]]
    healthcheck: NotRequired[dict[str, str]]
    command: NotRequired[str | list[str]]
    volumes: NotRequired[list[str]]
    restart: NotRequired[str]
    shm_size: NotRequired[str]
    entrypoint: NotRequired[str]
    user: NotRequired[str]
    deploy: NotRequired[DockerComposeDeploy]
    devices: NotRequired[list[str]]
    group_add: NotRequired[list[str]]
    networks: NotRequired[list[str]]


class DockerComposeNetwork(TypedDict):
    external: bool


class DockerComposeContent(TypedDict):
    name: NotRequired[str]
    services: dict[str, DockerComposeService]
    networks: NotRequired[dict[str, DockerComposeNetwork]]


class DockerImage(BaseModel):
    name: str
    size: str


class DockerPath(BaseModel):
    local_path: Path
    docker_path: Path

    def add(self, path: Path) -> "DockerPath":
        """Add path part."""
        return DockerPath(local_path=self.local_path / path, docker_path=self.docker_path / path)


def _extract_published_host_port(ports: dict[str, Any] | None, image_port: int) -> int | None:
    """Return the loopback-bound host port for f"{image_port}/tcp" in a container's NetworkSettings.Ports, else None.

    Only a binding whose HostIp is 127.0.0.1 counts - generate_docker_compose_content always publishes
    as "127.0.0.1:{port}:{image_port}", so a container exposed more broadly (e.g. to 0.0.0.0, reachable
    from the whole network) isn't the same configuration, even though its port is technically also
    reachable from the host.
    """
    if not ports:
        return None
    bindings = ports.get(f"{image_port}/tcp")
    if not bindings:
        return None
    for binding in bindings:
        if binding.get("HostIp") != "127.0.0.1":
            continue
        host_port = binding.get("HostPort")
        if not host_port:
            continue
        try:
            return int(host_port)
        except (TypeError, ValueError):
            continue
    return None


def _container_env_matches(container_env: list[str], expected: dict[str, str]) -> bool:
    """Return True if every key/value in *expected* is present with an identical value in *container_env*.

    *container_env* is a list of "KEY=VALUE" strings, as in a container's Config.Env. Extra
    entries in *container_env* beyond what's in *expected* (e.g. image-default env vars) are ignored.
    """
    actual: dict[str, str] = {}
    for entry in container_env:
        key, sep, value = entry.partition("=")
        if sep:
            actual[key] = value
    return all(actual.get(key) == value for key, value in expected.items())


def _parse_bind_volume(volume: str) -> tuple[str, str, bool] | None:
    """Parse a compose-style "host:container[:mode]" bind-mount string into (host_path, container_path, expect_rw)."""
    parts = volume.split(":")
    if len(parts) == 2:
        host, container = parts
        mode = "rw"
    elif len(parts) == 3:
        host, container, mode = parts
    else:
        return None
    return host, container, "ro" not in mode.split(",")


def _container_volumes_match(mounts: list[dict[str, Any]], expected_volumes: list[str]) -> bool:
    """Return True if every configured bind-mount volume string has a matching bind Mount on the live container."""
    binds = [mount for mount in mounts if mount.get("Type") == "bind"]
    for volume in expected_volumes:
        parsed = _parse_bind_volume(volume)
        if parsed is None:
            return False
        host, container, expect_rw = parsed
        if not any(
            mount.get("Source") == host and mount.get("Destination") == container and bool(mount.get("RW")) == expect_rw for mount in binds
        ):
            return False
    return True


def _escape_compose_dollars(value: str) -> str:
    """Double every "$" so Compose writes it literally instead of interpolating it."""
    return value.replace("$", "$$")


def _container_command_matches(actual_cmd: list[str] | None, configured_command: str | list[str] | None) -> bool:
    """Return True if *configured_command* matches a container's live Config.Cmd.

    No command configured always matches - command wasn't part of what was requested, so there's
    nothing to compare. A configured list (e.g. a `bash -c "..."` wrapper) is compared as-is; a
    configured string is split with shell-word rules first, since that's how docker compose turns a
    string `command:` into the argv Docker actually records. A string that fails to split (unbalanced
    quotes - possible for the free-text "Docker command" field on custom/MCP services) never matches,
    same as any other mismatch.
    """
    if not configured_command:
        return True
    if isinstance(configured_command, list):
        expected_cmd = configured_command
    else:
        try:
            expected_cmd = shlex.split(configured_command)
        except ValueError:
            return False
    return actual_cmd == expected_cmd


def _parse_byte_size(value: str) -> int | None:
    """Parse a compose-style byte-size string (e.g. "16gb", "512m", "1024") into a byte count, or None if unparseable."""
    match = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([a-zA-Z]*)\s*", value)
    if not match:
        return None
    number, unit = match.groups()
    multiplier = 1 if not unit else _BYTE_SIZE_UNITS.get(unit.lower())
    if multiplier is None:
        return None
    return int(float(number) * multiplier)


def _container_user_matches(config: dict[str, Any], configured_user: str | None) -> bool:
    """Return True if *configured_user* matches a container's live Config.User.

    No user configured always matches - user wasn't part of what was requested, so there's nothing
    to compare (mirrors _container_command_matches for an unconfigured command).
    """
    if not configured_user:
        return True
    return config.get("User") == configured_user


def _container_shm_size_matches(host_config: dict[str, Any], configured_shm_size: str | None) -> bool:
    """Return True if *configured_shm_size* matches the live container's HostConfig.ShmSize.

    *configured_shm_size* is a compose byte-size string, e.g. "16gb". No shm_size configured always
    matches - Docker reports its own default ShmSize on every
    container regardless, so there's nothing meaningful to compare it against.
    """
    if not configured_shm_size:
        return True
    expected_bytes = _parse_byte_size(configured_shm_size)
    return expected_bytes is not None and host_config.get("ShmSize") == expected_bytes


def _container_restart_policy_matches(host_config: dict[str, Any], configured_restart: str | None) -> bool:
    """Return True if *configured_restart* matches the live container's HostConfig.RestartPolicy.Name.

    *configured_restart* is a compose restart string, e.g. "unless-stopped" or "on-failure:5". No
    restart policy configured always matches - nothing was requested to compare against.
    """
    if not configured_restart:
        return True
    name, _sep, _max_retries = configured_restart.partition(":")
    return (host_config.get("RestartPolicy") or {}).get("Name") == name


def _container_attached_to_network(networks: dict[str, Any] | None, subnet: str) -> bool:
    """Return True if a container's live NetworkSettings.Networks includes *subnet*.

    In subnet mode the app addresses services by container name over this specific docker network
    (see get_container_host), so attachment to it is what "reachable" actually means - the analogue
    of the published-port check used outside subnet mode.
    """
    return bool(networks) and subnet in networks


def _container_gpu_matches(host_config: dict[str, Any], hardware: Sequence[HardwarePartInfo] | None) -> bool:
    """Return True if a container's live HostConfig GPU reservations match *hardware*.

    Mirrors what generate_docker_compose_content writes: Nvidia GPUs become a HostConfig.DeviceRequests
    entry with driver "nvidia" and an explicit DeviceIDs list, compared here as an exact set; Intel
    GPUs become a /dev/dri HostConfig.Devices mapping, compared here by presence only (the compose
    side doesn't encode which Intel card, just that one is wired in). A mismatch means the live
    container could be holding VRAM on a different GPU than *hardware* now requests (or none at all),
    which is unsafe to adopt silently.

    A count-based Nvidia request (e.g. "--gpus all", recorded as DeviceIDs: null with a non-zero
    Count) can reserve GPUs without naming any device ID, so it can't be verified against
    *expected_nvidia_ids* at all — it's rejected outright rather than being read as "no GPU reserved".
    """
    nvidia_requests = [request for request in (host_config.get("DeviceRequests") or []) if request.get("Driver") == "nvidia"]
    if any(not request.get("DeviceIDs") and request.get("Count", 0) != 0 for request in nvidia_requests):
        return False

    expected_nvidia_ids = sorted(str(gpu.id) for gpu in (hardware or []) if isinstance(gpu, NvidiaGpuInfo))
    actual_nvidia_ids = sorted(device_id for request in nvidia_requests for device_id in request.get("DeviceIDs") or [])
    if expected_nvidia_ids != actual_nvidia_ids:
        return False

    expects_intel = any(isinstance(gpu, IntelGpuInfo) for gpu in (hardware or []))
    has_intel_device = any(device.get("PathOnHost") == "/dev/dri" for device in host_config.get("Devices") or [])
    return expects_intel == has_intel_device


def _matches_for_adoption(  # noqa: C901
    inspect_data: dict[str, Any], options: DockerOptions, expected_image_id: str, network: str | None = None
) -> int | None:
    """Return the port to reuse if *inspect_data* is a confident match for *options*, else None.

    A confident match requires: the live container's resolved image ID (top-level Image, a sha256
    digest fixed at container-creation time) equals *expected_image_id* — the current image ID that
    options.image resolves to locally. Comparing Config.Image (the name:tag string, e.g. "x:latest")
    instead would be too loose: a mutable tag can be repointed at a newer pull later, so an orphaned
    container created from a stale pull of "x:latest" would still show Config.Image == "x:latest"
    while actually running different software. The container is running; if a healthcheck is
    configured, live health is "healthy" (not just running); every configured env var present with
    an identical value; every configured bind-mount volume present; the configured command and
    entrypoint (if any) match the live command/entrypoint — this matters most for vLLM/SGLang, which
    encode the model path, revision, and context length in `command` rather than image or env vars;
    the configured user, shm_size, and restart policy (if any) match their live Config/HostConfig
    counterparts — otherwise a container built under a stale config could get adopted while still
    running as the wrong user or with the wrong shared-memory size; the live GPU device reservations
    match options.hardware (see _container_gpu_matches) — otherwise a container already holding VRAM
    on the wrong GPU could get silently adopted; and either the container is attached to *network* (in subnet
    mode: options.subnet, or its isolated twin when internet access is off; defaults to options.subnet) or
    options.image_port is published to the host (otherwise). In subnet mode the port isn't used, so -1 is
    returned as a placeholder instead of None (which signals "no match").

    options.ulimits is intentionally not compared: generate_docker_compose_content never actually
    writes it into the compose file, so there is nothing on the live container to compare it against.
    """
    config = inspect_data.get("Config", {}) or {}
    state = inspect_data.get("State", {}) or {}
    network_settings = inspect_data.get("NetworkSettings", {}) or {}
    host_config = inspect_data.get("HostConfig", {}) or {}

    if inspect_data.get("Image") != expected_image_id:
        return None
    if state.get("Status") != "running":
        return None
    if options.healthcheck and (state.get("Health", {}) or {}).get("Status") != "healthy":
        return None
    if not _container_env_matches(config.get("Env") or [], options.env_vars):
        return None
    if not _container_volumes_match(inspect_data.get("Mounts") or [], options.volumes or []):
        return None
    if not _container_command_matches(config.get("Cmd"), options.command):
        return None
    if not _container_command_matches(config.get("Entrypoint"), options.entrypoint):
        return None
    if not _container_user_matches(config, options.user):
        return None
    if not _container_shm_size_matches(host_config, options.shm_size):
        return None
    if not _container_restart_policy_matches(host_config, options.restart):
        return None
    if not _container_gpu_matches(host_config, options.hardware):
        return None

    if options.subnet:
        networks = network_settings.get("Networks")
        if not _container_attached_to_network(networks, network or options.subnet):
            return None
        if not options.internet_access and set(networks or {}) != {network}:
            # Isolation was requested: a container that also sits on another network may still reach the internet.
            return None
        return -1
    return _extract_published_host_port(network_settings.get("Ports"), options.image_port)


class DockerService:
    auths: dict[str, str]
    build_timeout = 30 * 60  # 30 minutes

    def __init__(
        self,
        config: AppSettings,
        port_service: PortService,
        docker_compose_cmd: str,
        has_gpu_support: bool,
        os: str,
        architecture: str,
        is_rootless: bool,
        host_platform: str,
    ):
        self.config = config
        self.port_service = port_service
        self.docker_compose_cmd = docker_compose_cmd
        self.has_gpu_support = has_gpu_support
        self.is_rootless = is_rootless
        self.os = os
        self.architecture = architecture
        self.host_platform = host_platform
        self.auths = get_docker_auths()
        self._isolated_network_locks: dict[str, asyncio.Lock] = {}

    def calculate_total_layer_size(self, manifest: dict[str, Any]) -> int:
        """Parse an docker image manifest and calculates the total size.

        Sum up the 'size' of all entries in the 'layers' array.

        Args:
            manifest: data in format:

        Returns:
            int: total size in bytes
        """
        layers = manifest.get("layers")

        if not layers:
            logger.debug("Image Manifest JSON structure missing 'layers' array.")
            return 0

        total_size = 0
        for layer in layers:
            layer_size = layer.get("size", 0)
            # We only count layer sizes that are integers (i.e., not missing)
            if isinstance(layer_size, int):
                total_size += layer_size

        return total_size

    def get_platform_digest(self, manifest: dict[str, Any]) -> str | None:
        """Parse the docker platform index and finds the digest matching the target platform.

        Cases:
            1. There is no manifests, there are layers -> return None.
            2. There is only one manifest and we return sha from it.
            3. There is manifest with same os and same architecture.
            4. There is manifest with same architecture but different os and there is no manifest with same os and architecture.
            5. We use first manifest with unknown os and unknown architecture when above are not met
            6. We use first manifest when when above are not met

        Args:
            manifest: return from docker builx imagetools inspect --raw {image}

        Returns:
            full docker sha with sha256:

        """
        manifests = manifest.get("manifests", [])

        if not manifests:
            return None

        # If there is only one digest then we the take it.
        if len(manifests) == 1:
            return manifests[0].get("digest")

        first_unknown_digest = None
        matching_architecture_digest = None

        for manifest in manifests:
            # Check for a precise platform match
            platform_info = manifest.get("platform")
            if platform_info:
                manifest_architecture = platform_info.get("architecture")
                manifest_os = platform_info.get("os")
                digest = manifest.get("digest")

                if manifest_architecture == self.architecture:
                    if manifest_os == self.os:
                        # If os and architecture agree then we take it.
                        return digest

                    # if os doesn't agree we might use it later
                    matching_architecture_digest = digest

                # Capture the first 'unknown/unknown' for the fallback logic
                if manifest_os == "unknown" and manifest_architecture == "unknown" and first_unknown_digest is None:
                    first_unknown_digest = digest

        # Fallback logic based on user request:
        # 1. Use digest with right architecture
        if matching_architecture_digest:
            return matching_architecture_digest

        # 1. Use the first 'unknown/unknown' digest found.
        if first_unknown_digest:
            return first_unknown_digest

        # 2. Use the first digest in the whole list if no exact match and no unknown/unknown match.
        #    We re-parse the data or check the first entry if the list isn't empty.
        return manifests[0].get("digest")

    async def get_docker_manifest(self, image: str) -> dict[str, Any]:
        """Get docker indexes list.

        Args:
            image: docker image ex. ubuntu

        Returns:
            output from docker builx imagetools inspect --raw {image} in python dict format.
        """
        cmd_parts = ["docker", "buildx", "imagetools", "inspect", image, "--raw"]
        output = await Utils.run_command(cmd_parts)
        if output.exit_code != 0:
            if "not found" in output.stderr:
                raise DockerImageDoesNotExistError(image)
            if "authorization failed" in output.stderr or "failed to authorize" in output.stderr:
                raise DockerImageAuthorizationError(image)
            raise RuntimeError("Invalid exit code for command", (output.exit_code, cmd_parts, output.stdout, output.stderr))
        if output.stderr:
            logger.exception(output.stderr)
            raise AppError("Something went wrong. Check logs.")

        try:
            output_json = dict(json.loads(output.stdout))
        except json.JSONDecodeError as err:
            logger.exception("Error when con went to json")
            raise AppError("Something went wrong. Check logs.") from err

        return output_json

    def replace_image_digest(self, image: str, digest: str | None) -> str:
        """Replace docker image sha or add it on the end if it is."""
        if digest:
            if "sha256:" in image:
                image = re.sub(r"@sha256:[^\s]*", "", image)
            return f"{image}@{digest}"
        return image

    async def get_docker_image_size(self, image: str) -> int:
        """Get docker image size in bytes."""
        platforms_manifest = await self.get_docker_manifest(image)
        platform_digest = self.get_platform_digest(platforms_manifest)
        platform_image = image
        if platform_digest:
            platform_image = self.replace_image_digest(image, platform_digest)
        layers_manifest = await self.get_docker_manifest(platform_image)
        return self.calculate_total_layer_size(layers_manifest)

    async def get_local_docker_image_size(self, image: str) -> int | None:
        """Get size in bytes of a locally available image."""
        try:
            result = await Utils.run_command_for_success(["docker", "image", "inspect", image, "--format", "{{.Size}}"])
            return int(result.stdout.strip())
        except Exception:
            return None

    async def _get_single_platform(self, image: str) -> list[str]:
        """Resolve a single-platform (non-manifest-list) image's platform via `docker manifest inspect -v`.

        `get_docker_manifest()` (`docker buildx imagetools inspect`) can only read a *manifest* by
        digest, not a *blob* by digest - so it cannot be used to fetch a single-platform image's
        config blob (which is where `os`/`architecture` actually live) even though the blob's own
        digest is easy to read off the outer manifest. `docker manifest inspect -v` resolves the
        platform directly, in one call, without that indirection.
        """
        ref = _strip_tag_keep_digest(image)
        result = await Utils.run_command(["docker", "manifest", "inspect", "-v", ref])
        if result.exit_code != 0:
            logger.warning("docker manifest inspect -v %s failed (exit %d): %s", ref, result.exit_code, result.stderr)
            return []
        try:
            data = json.loads(result.stdout)
            descriptor = data[0] if isinstance(data, list) else data
            platform_info = descriptor.get("Descriptor", {}).get("platform") if isinstance(descriptor, dict) else None
        except (json.JSONDecodeError, IndexError) as err:
            logger.warning("Could not parse docker manifest inspect -v output for %s: %s", ref, err)
            return []
        if not platform_info:
            return []
        os_type = platform_info.get("os", "")
        architecture = platform_info.get("architecture", "")
        if not architecture:
            return []
        variant = platform_info.get("variant", "")
        return [normalize_docker_platform(f"{os_type}/{architecture}{'/' + variant if variant else ''}")]

    async def get_image_platforms(self, image: str) -> list[str]:
        """Get platform of a Docker image in format 'os/architecture'.

        Args:
            image: Docker image name (e.g., 'ubuntu:latest', 'vllm/vllm-openai:latest')

        Returns:
            Platform string like 'linux/arm64' or 'linux/amd64', or None if image not found.
        """
        try:
            # Inspect the image to get its metadata
            result = await Utils.run_command_for_success(["docker", "image", "inspect", image])

            # Parse JSON output
            image_data = json.loads(result.stdout)

            if not image_data or len(image_data) == 0:
                return []
        except Exception:
            main_manifest = await self.get_docker_manifest(image)
            manifests = main_manifest.get("manifests", [])
            if not manifests:
                return await self._get_single_platform(image)
            platforms = set[str]()
            for manifest in manifests:
                platform_info = manifest.get("platform")
                if platform_info:
                    variant = platform_info.get("variant", "")
                    os = platform_info.get("os", "")
                    architecture = platform_info.get("architecture", "")
                    if os != "unknown" and architecture != "unknown":
                        image = normalize_docker_platform(f"{os}/{architecture}{'/' + variant if variant else ''}")
                        platforms.add(image)
            return list(platforms)
        else:
            # Get OS and Architecture from the first image
            os_type = image_data[0].get("Os", "linux").lower()
            arch = image_data[0].get("Architecture", "").lower()
            return [normalize_docker_platform(f"{os_type}/{arch}")] if arch else []

    def _describe_platform_mismatch(self, image: str, platforms: list[str]) -> str | None:
        """Describe why `image` can't run on this host, or None when its platforms are unknown or include the host's."""
        if not platforms or self.host_platform in platforms:
            return None
        return (
            f"The docker image {image} is not compatible with the current system, "
            f"platform mismatch, {self.host_platform} not in [{','.join(platforms)}]."
        )

    async def _platform_mismatch(self, image: str) -> str | None:
        """Describe the platform mismatch of `image` with this host; None when there is none or it can't be determined."""
        with suppress(Exception):
            return self._describe_platform_mismatch(image, await self.get_image_platforms(image))
        return None

    async def get_image_warnings(self, image: str) -> list[str]:
        """Get warnings about run given image on current platform."""
        warnings: list[str] = []
        try:
            mismatch = self._describe_platform_mismatch(image, await self.get_image_platforms(image))
            if mismatch:
                warnings.append(mismatch)
        except DockerImageDoesNotExistError:
            warnings.append(f"Docker image does not exist {image}.")
        except DockerImageAuthorizationError:
            warnings.append(f"Cannot access docker image, authorization failed {image}.")
        return warnings

    async def get_user_for_docker(self) -> str:
        """Get user for docker."""
        return "0:0" if self.is_rootless else f"{os.getuid()}:{os.getgid()}"

    async def start_docker_compose(self, docker_compose_file_path: Path, *, wait: bool = True) -> CommandResult2:
        """Start given docker compose; with `wait`, return only once its containers are running/healthy."""
        docker_compose_cmd = self.docker_compose_cmd
        cmd_parts = [*docker_compose_cmd.split(), "-f", str(docker_compose_file_path), "up", "-d", *(["--wait"] if wait else [])]
        result = await Utils.run_command(cmd_parts)
        if result.exit_code != 0:
            raise DockerComposeStartError(result.stdout, result.stderr)
        return CommandResult2(stdout=result.stdout, stderr=result.stderr)

    async def stop_docker(self, options: DockerOptions) -> None:
        """Stop the service's compose stack, or stop/remove the container directly if it has no compose file.

        Falls back to stopping/removing the container directly (see DFINFRA-281 for why a service may have no
        compose file, e.g. an adopted container). Logs a warning and does nothing if neither a compose file nor
        a container name is available.
        """
        docker_compose_file_path = self.get_docker_compose_file_path(options.name)
        if docker_compose_file_path.exists():
            await self.stop_docker_compose(docker_compose_file_path)
        elif options.container_name:
            await self._stop_and_remove_container(options.container_name)
        else:
            logger.warning("Cannot stop %r: no compose file and no container name to fall back to", options.name)

    async def stop_docker_compose(self, docker_compose_file_path: Path) -> None:
        """Stop given docker compose."""
        docker_compose_cmd = self.docker_compose_cmd
        cmd_parts = [*docker_compose_cmd.split(), "-f", str(docker_compose_file_path), "down", "--remove-orphans"]
        await Utils.run_command_for_success(cmd_parts)

    async def restart_docker_compose(self, options: DockerOptions) -> None:
        """Restart the compose-managed service for options, or the container directly if no compose file exists for it.

        Raises HTTPException(400) if neither a compose file nor a container name is available to restart —
        unlike stop_docker/uninstall_docker, there's no idempotent "nothing to do" reading for a restart.
        """
        docker_compose_file_path = self.get_docker_compose_file_path(options.name)
        if docker_compose_file_path.exists():
            docker_compose_cmd = self.docker_compose_cmd
            cmd_parts = [*docker_compose_cmd.split(), "-f", str(docker_compose_file_path), "restart"]
            await Utils.run_command_for_success(cmd_parts)
        elif options.container_name:
            await self._restart_container(options.container_name)
        else:
            msg = f"Cannot restart {options.name}: no compose file and no container name"
            raise HTTPException(400, msg)

    async def get_docker_compose_logs(self, docker_compose_file_path: Path) -> str:
        """Get docker compose logs."""
        docker_compose_cmd = self.docker_compose_cmd
        cmd_parts = [*docker_compose_cmd.split(), "-f", str(docker_compose_file_path), "logs"]
        result = await Utils.run_command_for_success(cmd_parts)
        return result.stdout

    async def run_command_docker_compose(self, filepath: Path, service_name: str, command: list[str]) -> str:
        """Run command in docker compose service."""
        docker_compose_cmd = self.docker_compose_cmd
        cmd_parts = [*docker_compose_cmd.split(), "-f", str(filepath), "exec", service_name, *command]
        result = await Utils.run_command_for_success(cmd_parts)
        return result.stdout

    async def is_docker_compose_running(self, docker_compose_file_path: Path, service_name: str) -> bool:
        """Check whether the service from given docker compose is running."""
        docker_compose_cmd = self.docker_compose_cmd
        if not docker_compose_file_path.exists():
            return False
        try:
            cmd_parts = [*docker_compose_cmd.split(), "-f", str(docker_compose_file_path), "ps", "--services", "--filter", "status=running"]
            result = await Utils.run_command(cmd_parts)
            return service_name in result.stdout  # noqa: TRY300
        except Exception:
            return False

    async def is_docker_image_pulled(self, full_image_name: str) -> bool:
        """Check whether given image is pulled."""
        try:
            async with Docker() as docker:
                await docker.images.get(full_image_name)
                return True
        except DockerError as e:
            # DockerError is raised for various API issues. A 404 status code
            # specifically means the resource (image) was not found.
            if e.status == 404:
                logger.info(f"Image '{full_image_name}' not found locally.")

        return False

    async def docker_pull(self, full_image_name: str, image_size: float) -> AsyncGenerator[Progress]:
        """Pull given docker image, yielding the pull's byte progress after each downloaded chunk.

        The same `Progress` instance is yielded every time and updated in place — read it immediately, don't store it.
        """
        progress = Progress(image_size)
        bytes_per_id: dict[str, float] = {}
        additional_params = {}

        image_name_info = DockerImageNameInfo.parse(full_image_name)
        if image_name_info.registry in self.auths:
            additional_params = {"auth": self.auths[image_name_info.registry]}

        try:
            async with Docker() as docker:
                async for chunk in docker.images.pull(full_image_name, stream=True, timeout=24 * 60 * 60, **additional_params):
                    if (
                        (id := chunk.get("id"))
                        and (chunk.get("status") == "Downloading")
                        and (value := chunk.get("progressDetail", {}).get("current"))
                    ):
                        bytes_per_id[id] = value
                        image_bytes = sum(bytes_per_id.values())
                        progress.set_actual_value(image_bytes)
                        yield progress
        except Exception as exc:
            is_missing_or_denied = isinstance(exc, DockerError) and exc.status in (401, 403, 404)
            if not (is_expected_error(exc) or is_missing_or_denied or await self._platform_mismatch(full_image_name)):
                capture_exception(exc, error_id=str(uuid.uuid4()), tags={"operation": "docker_pull", "image": full_image_name})
                mark_reported(exc)
            raise

    async def remove_image(self, image_name: str) -> None:
        """Remove docker image."""
        try:
            async with Docker() as docker:
                await docker.images.delete(image_name, force=True)
        except DockerError as err:
            if err.status != 404:
                raise

    @property
    def _docker_bin(self) -> str:
        """Return the docker binary derived from docker_compose_cmd.

        "docker compose" → "docker"; "docker-compose" → "docker"
        (create_docker_service guarantees the docker binary is in PATH when docker-compose is used).
        """
        first = self.docker_compose_cmd.split()[0]
        return "docker" if first == "docker-compose" else first

    async def build_image(self, build_context_dir: Path, tag: str, stream: Stream[StreamChunk]) -> None:
        """Build a Docker image from a Dockerfile in build_context_dir, streaming build log lines as progress."""
        proc = await asyncio.create_subprocess_exec(
            self._docker_bin,
            "build",
            "-t",
            tag,
            str(build_context_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        if proc.stdout is None:
            raise RuntimeError("docker build process has no stdout")
        try:
            async for raw_line in proc.stdout:
                line = raw_line.decode(errors="replace").rstrip()
                stream.emit(StreamChunkProgress(type="progress", stage="install", value=0, data={"log": line}))
        except BaseException:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            raise
        try:
            await asyncio.wait_for(proc.wait(), timeout=self.build_timeout)
        except TimeoutError:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            msg = f"docker build timed out after {self.build_timeout}s"
            raise RuntimeError(msg) from None
        if proc.returncode != 0:
            msg = f"docker build failed with exit code {proc.returncode}"
            raise RuntimeError(msg)

    async def is_docker_compose_healthy(self, docker_compose_file_path: Path, service_name: str) -> bool:
        """Check whether the service from given docker compose is healthy."""
        docker_compose_cmd = self.docker_compose_cmd
        if not docker_compose_file_path.exists():
            msg = f"{docker_compose_file_path} not found"
            logger.debug(msg)
            return False

        try:
            cmd_parts = [*docker_compose_cmd.split(), "-f", str(docker_compose_file_path), "ps", service_name, "--format", "json"]
            result = await Utils.run_command(cmd_parts)

            if result.exit_code != 0:
                msg = f"{docker_compose_file_path} {cmd_parts} exit code is not 0. Exit code is {result.exit_code}"
                logger.debug(msg)
                return False

            container = json.loads(result.stdout)

            health = container.get("Health", "").lower()
            if "unhealthy" in health:
                logger.warning(f"Docker container {service_name} is unhealthy")
                return False
            if "healthy" in health:
                return True

            state = container.get("State", "").lower()
            if state == "running":
                return True

            logger.info(f"Docker container {service_name} is in state {state}")
            return False  # noqa: TRY300
        except Exception as exc:
            logger.warning(f"Error while checking health of docker container {service_name}. Error: {exc}")
            return False

    async def _inspect_container(self, container_name: str) -> dict[str, Any]:
        """Return the raw docker inspect data for container_name.

        Raises DockerError (404 if the container doesn't exist) or TypeError on a malformed
        (non-dict) response. Callers decide how to interpret failures.
        """
        async with Docker() as docker:
            data = await docker.containers.container(container_name).show()
        if not isinstance(data, dict):  # pyright: ignore[reportUnnecessaryIsInstance]  # aiodocker's type hint isn't runtime-enforced
            msg = f"Unexpected inspect response type {type(data)} for container {container_name!r}"
            raise TypeError(msg)
        return data

    async def _stop_and_remove_container(self, container_name: str) -> None:
        """Stop and remove container_name directly via the Docker API, tolerating it already being gone.

        Fallback for stop_docker/uninstall_docker when no compose file exists for the service (e.g. an
        adopted container, see DFINFRA-281).
        """
        logger.info("No compose file for this service; stopping and removing container %r directly", container_name)
        async with Docker() as docker:
            container = docker.containers.container(container_name)
            try:
                await container.stop()
            except DockerError as e:
                if e.status != 404:
                    raise
                logger.info("Container %r already gone; nothing to stop/remove", container_name)
                return
            try:
                await container.delete(force=True)
            except DockerError as e:
                if e.status != 404:
                    raise
                logger.info("Container %r already removed", container_name)

    async def _restart_container(self, container_name: str) -> None:
        """Restart container_name directly via the Docker API.

        Fallback for restart_docker_compose when no compose file exists for the service (e.g. an
        adopted container, see DFINFRA-281). Unlike _stop_and_remove_container, does not tolerate the
        container being missing — raises HTTPException(400) on a 404.
        """
        logger.info("No compose file for this service; restarting container %r directly", container_name)
        try:
            async with Docker() as docker:
                await docker.containers.container(container_name).restart()
        except DockerError as e:
            if e.status == 404:
                msg = f"Cannot restart {container_name!r}: container not found"
                raise HTTPException(400, msg) from e
            raise

    async def get_container_status(self, container_name: str) -> ContainerStatus:
        """Return a container's real state for reconciliation checks after install."""
        try:
            info = await self._inspect_container(container_name)
        except DockerError as e:
            if e.status == 404:
                return ContainerStatus(exists=False, state="", health="", restart_count=0)
            raise

        state = info.get("State", {})
        health = state.get("Health", {})
        return ContainerStatus(
            exists=True,
            state=state.get("Status", ""),
            health=health.get("Status", ""),
            restart_count=info.get("RestartCount", 0),
            exit_code=state.get("ExitCode", 0),
            oom_killed=state.get("OOMKilled", False),
        )

    async def generate_docker_compose_content(self, options: DockerOptions, port: int | None) -> DockerComposeContent:  # noqa: C901
        """Generate docker compose content.

        Environment values, command, entrypoint and healthcheck get every "$" doubled, as Compose would otherwise
        interpolate them (and cut or reject the value). Compose turns "$$" back into "$", so the container sees the
        configured value unchanged.
        """
        service: DockerComposeService = {
            "image": options.image,
            "environment": {key: _escape_compose_dollars(value) for key, value in options.env_vars.items()},
        }
        if options.container_name:
            service["container_name"] = options.container_name
        if not options.subnet:
            if not port:
                raise AppError("Port is required when not in subnet mode")
            service["ports"] = [f"127.0.0.1:{port}:{options.image_port}"]
        if options.healthcheck:
            service["healthcheck"] = {key: _escape_compose_dollars(value) for key, value in options.healthcheck.items()}
        if options.command:
            service["command"] = (
                _escape_compose_dollars(options.command)
                if isinstance(options.command, str)
                else [_escape_compose_dollars(arg) for arg in options.command]
            )
        if options.volumes:
            service["volumes"] = options.volumes
        if options.restart:
            service["restart"] = options.restart
        if options.shm_size:
            service["shm_size"] = options.shm_size
        if options.entrypoint:
            service["entrypoint"] = _escape_compose_dollars(options.entrypoint)
        if options.user:
            service["user"] = options.user
        if options.hardware:
            nvidia_gpus = [gpu for gpu in options.hardware if isinstance(gpu, NvidiaGpuInfo)]
            if nvidia_gpus:
                if not self.has_gpu_support:
                    raise AppError("GPU is not available on this machine")
                service["deploy"] = {
                    "resources": {
                        "reservations": {
                            "devices": [{"driver": "nvidia", "device_ids": [f"{gpu.id!s}" for gpu in nvidia_gpus], "capabilities": ["gpu"]}]
                        }
                    }
                }
            intel_gpus = [gpu for gpu in options.hardware if isinstance(gpu, IntelGpuInfo)]
            if intel_gpus:
                service["devices"] = ["/dev/dri:/dev/dri"]
                gids: set[str] = set()
                for dev in Path("/dev/dri").iterdir():
                    with suppress(OSError):
                        gids.add(str(Path.stat(dev).st_gid))
                gids.discard("0")
                if gids:
                    service["group_add"] = sorted(gids)
        network = self.get_container_network(options)
        if network:
            service["networks"] = [network]
        services = {options.service_name: service}
        project_name = self.get_compose_project_name(options)
        docker_compose_content: DockerComposeContent = (
            {"name": project_name, "services": services} if project_name else {"services": services}
        )
        if network:
            docker_compose_content["networks"] = {network: {"external": True}}
        return docker_compose_content

    async def has_docker_compose_difference(self, docker_compose_file_path: Path, options: DockerOptions) -> tuple[bool, int | None]:
        """Check whether there is any differences between given file and the one generated from options.

        Returns flag and port gathered from given file.
        """
        if not docker_compose_file_path.exists():
            return True, None

        try:
            # Read current docker compose file
            current_content = docker_compose_file_path.read_text()
            current_config = yaml.safe_load(current_content)

            # # Generate desired configuration
            current_service = current_config.get("services", {}).get(options.service_name, {})
            current_ports = current_service.get("ports", [])
            current_port = (
                int(
                    current_port_segments[0] if len(current_port_segments := current_ports[0].split(":")) == 2 else current_port_segments[1]
                )
                if len(current_ports) > 0
                else None
            )

            desired_config = await self.generate_docker_compose_content(options, current_port)
            desired_content = yaml.dump(desired_config, default_flow_style=False, sort_keys=False)
            # Check image, command, environment
            return (current_content != desired_content, current_port)  # noqa: TRY300
        except Exception:
            logger.exception("Error during checking docker compose differences")
            return True, None

    def _compose_project_changed(self, docker_compose_file_path: Path, options: DockerOptions) -> bool:
        """Whether the existing compose file belongs to a different compose project or service than options would now get.

        The project name and service key both follow the (suffixed) container name - see get_compose_project_name
        and DockerOptions.service_name - so a container re-derived under a new name lands in a new project, or a
        new service, that Compose never reconciles with the old one. For any file this version writes, both change
        together; the service-key check on its own only catches files from pre-release builds of the suffix change.
        """
        if not docker_compose_file_path.is_file():
            return False
        try:
            current_config = yaml.safe_load(docker_compose_file_path.read_text())
        except (OSError, yaml.YAMLError):
            # Unreadable - has_docker_compose_difference already treats it as changed, so it just gets rewritten
            return False
        if not isinstance(current_config, dict):
            return False
        services = current_config.get("services")
        service_changed = isinstance(services, dict) and bool(services) and options.service_name not in services
        return service_changed or current_config.get("name") != self.get_compose_project_name(options)

    async def get_existing_or_free_port_docker(
        self,
        docker_compose_file_path: Path,
        options: DockerOptions,
    ) -> int:
        """Return existing or free port."""
        port = None
        # Check if old port is occupied and get a new one if needed
        if docker_compose_file_path.exists():
            try:
                current_content = docker_compose_file_path.read_text()
                current_config = yaml.safe_load(current_content)
                current_service = current_config.get("services", {}).get(options.service_name, {})
                current_ports = current_service.get("ports", [])

                if current_ports:
                    current_port = int(current_ports[0].split(":")[0])
                    # Check if port is still available
                    if self.port_service.is_port_available(current_port):
                        port = current_port
            except Exception:
                pass
        # Get new port
        if port is None:
            port = self.port_service.get_free_port()

        return port

    async def create_compose_file(self, docker_compose_file_path: Path, options: DockerOptions) -> int:
        """Generate docker compose content and save it under given path, it also retrieve free port and returns it."""
        port = await self.get_existing_or_free_port_docker(docker_compose_file_path, options)
        docker_compose_file_content = await self.generate_docker_compose_content(options, port)
        docker_compose_yaml = yaml.dump(docker_compose_file_content, default_flow_style=False, sort_keys=False)
        Utils.save_file(docker_compose_file_path, docker_compose_yaml)

        return port

    async def _inspect_container_for_adoption(self, container_name: str) -> dict[str, Any] | None:
        """Return the raw docker inspect data for container_name, or None if it can't be inspected for any reason.

        Any failure means adoption can't proceed, so this never raises — the caller falls back to the
        normal conflict behavior. A missing container (404) is the expected, common case and stays
        quiet; anything else (daemon unreachable, permission error, an unexpected DockerError status,
        or a malformed non-dict response) is unusual enough to warrant an operator's attention, so
        it's logged at warning instead.
        """
        try:
            return await self._inspect_container(container_name)
        except DockerError as e:
            if e.status == 404:
                return None
            logger.warning(
                "Could not inspect container %r for adoption (docker API error, status=%s)", container_name, e.status, exc_info=True
            )
            return None
        except Exception:
            logger.warning("Could not inspect container %r for adoption", container_name, exc_info=True)
            return None

    async def _resolve_image_id_for_adoption(self, image: str) -> str | None:
        """Return the local image ID (sha256 digest) that *image* currently resolves to, or None if unresolvable.

        A container's own Config.Image is just the name:tag string it was created with, which stays
        stable even if a mutable tag like ":latest" is later repointed at a newer pull — so it can't be
        used to prove an orphaned container is still running the same software. Resolving *image*'s
        current ID here, to compare against the live container's fixed image ID, is what actually
        detects that drift. Any failure (image not pulled locally, daemon unreachable, malformed
        response) means it can't be proven safe to adopt, so the caller treats None as "no match".
        """
        try:
            async with Docker() as docker:
                data = await docker.images.inspect(image)
        except DockerError as e:
            if e.status != 404:
                logger.warning("Could not resolve image %r for adoption (docker API error, status=%s)", image, e.status, exc_info=True)
            return None
        except Exception:
            logger.warning("Could not resolve image %r for adoption", image, exc_info=True)
            return None
        if not isinstance(data, dict):  # pyright: ignore[reportUnnecessaryIsInstance]  # aiodocker's type hint isn't runtime-enforced
            logger.warning("Could not resolve image %r for adoption (unexpected response type %s)", image, type(data))
            return None
        image_id = data.get("Id")
        return image_id if isinstance(image_id, str) else None

    async def _try_adopt_orphaned_container(self, options: DockerOptions) -> int | None:
        """Return the port to adopt at if the pre-existing container for *options* is a confident match, else None.

        Without an explicit container_name there's no reliable way to know what name Docker Compose
        actually assigned the conflicting container — guessing options.name (the service name) risks
        inspecting an unrelated container that happens to share it, so adoption is skipped entirely.
        """
        if options.container_name is None:
            return None
        inspect_data = await self._inspect_container_for_adoption(options.container_name)
        if inspect_data is None:
            return None
        expected_image_id = await self._resolve_image_id_for_adoption(options.image)
        if expected_image_id is None:
            return None
        port = _matches_for_adoption(inspect_data, options, expected_image_id, self.get_container_network(options))
        if port is not None:
            logger.info("Adopting pre-existing container %r for service %r (image=%r)", options.container_name, options.name, options.image)
        else:
            logger.info(
                "Container %r exists but isn't a confident match for service %r — not adopting it",
                options.container_name,
                options.name,
            )
        return port

    async def _assert_adopted_container_still_healthy(self, container_name: str, options: DockerOptions) -> None:
        """Raise AppError unless a fresh inspect of *container_name* still looks adoptable.

        `_try_adopt_orphaned_container`'s match decision is based on a single inspect snapshot taken
        before this call; re-inspecting here, right before adoption is committed to and the caller
        registers the endpoint as live, narrows (but can't eliminate) the window in which the container
        could have crashed or flipped unhealthy — catching that here means it surfaces as a normal
        failed-install error with logs, like any other failed start, instead of a live endpoint quietly
        pointing at a dead container.
        """
        try:
            info = await self._inspect_container(container_name)
        except Exception as exc:
            msg = f"Adopted container {container_name!r} for {options.name} could not be re-confirmed healthy: {exc}"
            raise AppError(msg) from exc
        state = info.get("State", {}) or {}
        is_running = state.get("Status") == "running"
        is_healthy = not options.healthcheck or (state.get("Health", {}) or {}).get("Status") == "healthy"
        if is_running and is_healthy:
            return
        logs = ""
        with suppress(Exception):
            result = await Utils.run_command(["docker", "logs", "--tail", "200", container_name])
            logs = result.stdout
        short = _extract_error_excerpt(logs) if logs else ""
        msg = (
            f"Adopted container {container_name!r} for {options.name} is no longer healthy "
            f"(status={state.get('Status')!r}): {short or 'unknown error, see server logs for details'}"
        )
        raise AppError(msg)

    async def _adopt_on_name_conflict_or_raise(
        self, compose_path: Path, options: DockerOptions, wrote_compose_file: bool, reserved_port: int | None
    ) -> int:
        """Adopt the conflicting container if it's a confident match, else raise the existing 409.

        On adoption, deletes *compose_path* if this install attempt wrote it (see _ensure_compose_running).
        Adoption is already a success at that point (the container itself is fine), so a failure to
        remove the stale file is logged rather than allowed to turn a successful install into a crash.

        *reserved_port* is the port this install attempt had reserved (or was about to reuse) before the
        conflict; when adoption ends up using a different port, the reserved one is released back to the
        pool instead of leaking for the lifetime of the process.
        """
        adopted_port = await self._try_adopt_orphaned_container(options)
        if adopted_port is None:
            name = options.container_name or options.name
            raise HTTPException(409, f"A container named '{name}' already exists — remove it or choose a different name.") from None
        # adopted_port is only ever non-None when options.container_name was set (see _try_adopt_orphaned_container).
        await self._assert_adopted_container_still_healthy(cast("str", options.container_name), options)
        if wrote_compose_file:
            try:
                compose_path.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Adopted container for %r but failed to remove stale compose file %s", options.name, compose_path, exc_info=True
                )
        if reserved_port is not None and reserved_port != adopted_port:
            self.port_service.release_port(reserved_port)
        return adopted_port

    async def _ensure_compose_running(
        self,
        compose_path: Path,
        options: DockerOptions,
        is_running: bool,
        has_difference: bool,
        port: int | None,
    ) -> tuple[CommandResult2 | None, int | None, bool]:
        """Start, stop, or recreate the compose stack as needed. Returns (start_output, port, adopted).

        When adopted is True, start_output is always None. Any compose file written during this call —
        newly created, or an existing one overwritten before the restart — is deleted on adoption; a
        compose file left untouched by this call (not written at all) stays that way — see
        _adopt_on_name_conflict_or_raise. If adoption returns a different port than the one this call
        was about to start with, that unused port is released back to the pool.
        """
        start_output: CommandResult2 | None = None
        wrote_compose_file = False
        try:
            if not is_running and not has_difference:
                if port is not None and self.port_service.is_port_available(port):
                    start_output = await self._start_compose(compose_path, options)
                else:
                    port = await self.create_compose_file(compose_path, options)
                    wrote_compose_file = True
                    start_output = await self._start_compose(compose_path, options)
            elif not is_running and has_difference:
                port = await self.create_compose_file(compose_path, options)
                wrote_compose_file = True
                start_output = await self._start_compose(compose_path, options)
            elif is_running and has_difference:
                logger.debug("%s config changed, restarting", options.service_name)
                await self.stop_docker_compose(compose_path)
                port = await self.create_compose_file(compose_path, options)
                wrote_compose_file = True
                start_output = await self._start_compose(compose_path, options)
        except DockerComposeStartError as exc:
            exc_output = "\n".join(filter(None, [exc.stdout, exc.stderr]))
            if _is_container_name_conflict(exc_output):
                adopted_port = await self._adopt_on_name_conflict_or_raise(compose_path, options, wrote_compose_file, port)
                return None, adopted_port, True
            await self._raise_compose_start_failure(compose_path, options, exc_output)
        return start_output, port, False

    async def _raise_compose_start_failure(self, compose_path: Path, options: DockerOptions, exc_output: str) -> NoReturn:
        """Raise the error for a failed `docker compose up` that is not a container name conflict."""
        logs = ""
        with suppress(Exception):
            logs = await self.get_docker_compose_logs(compose_path)
        mismatch = await self._platform_mismatch(options.image)
        combined = "\n".join(filter(None, [exc_output, logs]))
        if options.hardware:
            gpu_msg = _diagnose_gpu_error(combined)
            if gpu_msg:
                raise AppError(gpu_msg) from None
        platform_error = _platform_start_error(options, self.host_platform, mismatch, combined, "failed to start")
        if logs or platform_error:
            log = logger.error if platform_error else logger.exception
            log("Failed to start %s — full compose logs:\n%s", options.name, _bounded_for_logging(combined))
        if platform_error:
            raise platform_error from None
        short = "\n".join(filter(None, [exc_output, _extract_error_excerpt(logs)]))
        msg = f"Failed to start {options.name}: {short or 'unknown error, see server logs for details'}"
        raise AppError(msg) from None

    async def _start_compose(self, compose_path: Path, options: DockerOptions) -> CommandResult2:
        """Start the compose stack, leaving the wait for readiness to `_watch_container_start` when options ask for it."""
        if _watches_start(options):
            return await self.start_docker_compose(compose_path, wait=False)
        return await self.start_docker_compose(compose_path)

    async def _assert_compose_healthy(self, compose_path: Path, options: DockerOptions, start_output: CommandResult2 | None) -> None:
        """Raise AppError if the container is not healthy after starting."""
        is_healthy = await self.is_docker_compose_healthy(compose_path, options.service_name)
        if is_healthy:
            return
        await self._raise_start_failure(compose_path, options, start_output, f"Container {options.name} failed to become healthy")

    async def _raise_start_failure(
        self, compose_path: Path, options: DockerOptions, start_output: CommandResult2 | None, reason: str
    ) -> NoReturn:
        """Raise the error for a container that did not start: GPU diagnosis, else *reason* with the error lines of its logs."""
        logs = ""
        with suppress(Exception):
            logs = await self.get_docker_compose_logs(compose_path)
        combined = "\n".join(
            filter(
                None,
                [
                    start_output.stdout if start_output else "",
                    start_output.stderr if start_output else "",
                    logs,
                ],
            )
        )
        if bool(options.hardware):
            gpu_msg = _diagnose_gpu_error(combined)
            if gpu_msg:
                raise AppError(gpu_msg)
        mismatch = await self._platform_mismatch(options.image)
        platform_error = _platform_start_error(options, self.host_platform, mismatch, combined, "failed to become healthy")
        if logs or platform_error:
            logger.error("Container %s failed to become healthy — full compose logs:\n%s", options.name, _bounded_for_logging(combined))
        if platform_error:
            raise platform_error
        short = "\n".join(
            filter(
                None,
                [
                    start_output.stdout if start_output else "",
                    start_output.stderr if start_output else "",
                    _extract_error_excerpt(logs),
                ],
            )
        )
        msg = f"{reason}:\n{short}" if short else reason
        raise AppError(msg)

    async def _watch_container_start(self, compose_path: Path, options: DockerOptions, start_output: CommandResult2 | None) -> None:
        """Wait until the container's healthcheck command succeeds, failing early on exit, restart or stalled logs.

        See StartWatch for the rules. Times are measured from the container's own start, so a container that was
        already starting before this call (e.g. restarted by Docker after a host reboot) gets no extra time.
        """
        watch = options.start_watch
        container_name = options.container_name
        if watch is None or not container_name:
            msg = "_watch_container_start needs options.start_watch and options.container_name"
            raise ValueError(msg)

        baseline = await self._inspect_starting_container(compose_path, options, start_output, watch, container_name)
        state = baseline.get("State", {}) or {}
        restart_count0 = int(baseline.get("RestartCount", 0) or 0)
        started_at = str(state.get("StartedAt") or "")
        started = _parse_docker_timestamp(started_at)
        already_running_s = max(0.0, (datetime.now(UTC) - started).total_seconds()) if started else 0.0
        watch_started = _monotonic()
        last_activity = watch_started
        last_progress = float("-inf")
        since = started_at or None
        last_log: str | None = None
        health_args = (
            _healthcheck_exec_args(options.healthcheck["test"]) if options.healthcheck and options.healthcheck.get("test") else None
        )

        while True:
            elapsed = already_running_s + (_monotonic() - watch_started)
            if await self._check_starting_container(
                compose_path, options, start_output, watch, container_name, restart_count0, health_args
            ):
                return

            new_lines = await self._read_new_log_lines(container_name, since, watch)
            now = _monotonic()
            if new_lines:
                since = new_lines[-1][0]
                last_log = new_lines[-1][1]
                last_activity = now
            if watch.on_progress and (new_lines or now - last_progress >= watch.progress_heartbeat_s):
                last_progress = now
                watch.on_progress(StartProgress(elapsed_s=int(elapsed), last_log=last_log, new_lines=[text for _, text in new_lines]))

            if now - last_activity > watch.stall_s:
                await self._raise_start_timeout(container_name, options, watch, f"stalled: no log line for {_fmt_seconds(watch.stall_s)}")
            if elapsed > watch.deadline_s:
                await self._raise_start_timeout(container_name, options, watch, f"was not ready within {_fmt_seconds(watch.deadline_s)}")
            await _sleep(watch.poll_interval_s)

    async def _inspect_starting_container(
        self, compose_path: Path, options: DockerOptions, start_output: CommandResult2 | None, watch: StartWatch, container_name: str
    ) -> dict[str, Any]:
        """Inspect the container the watch starts from, retrying transient Docker API failures a few times."""
        attempts_left = 3
        while True:
            attempts_left -= 1
            try:
                return await asyncio.wait_for(self._inspect_container(container_name), watch.command_timeout_s)
            except DockerError as e:
                if e.status == 404:
                    await self._raise_start_failure(
                        compose_path, options, start_output, f"Container {options.name} disappeared while starting"
                    )
                error: Exception = e
            except (TimeoutError, OSError, TypeError, ClientError) as e:
                error = e
            if not attempts_left:
                msg = f"Could not inspect container {options.name} after starting it: {error}"
                raise AppError(msg) from error
            await _sleep(watch.poll_interval_s)

    async def _check_starting_container(
        self,
        compose_path: Path,
        options: DockerOptions,
        start_output: CommandResult2 | None,
        watch: StartWatch,
        container_name: str,
        restart_count0: int,
        health_args: list[str] | None,
    ) -> bool:
        """Return whether the starting container is ready; raise if it exited, restarted or is gone.

        A failed or timed-out inspect is treated as "not ready yet" - the next poll tries again.
        """
        try:
            info = await asyncio.wait_for(self._inspect_container(container_name), watch.command_timeout_s)
        except DockerError as e:
            if e.status == 404:
                await self._raise_start_failure(compose_path, options, start_output, f"Container {options.name} disappeared while starting")
            return False
        except (TimeoutError, OSError, TypeError, ClientError):
            return False
        state = info.get("State", {}) or {}
        if state.get("Status") in ("exited", "dead"):
            reason = f"Container {options.name} exited while starting (exit code {state.get('ExitCode')})"
            await self._raise_start_failure(compose_path, options, start_output, reason)
        if state.get("Restarting") or int(info.get("RestartCount", 0) or 0) > restart_count0:
            reason = f"Container {options.name} crashed and was restarted while starting"
            await self._raise_start_failure(compose_path, options, start_output, reason)
        if state.get("Status") != "running":
            return False
        # Docker's own healthcheck passing is enough: a single slow probe of an already healthy container (e.g. one
        # that kept running while DF Infra restarted) must not fail it.
        if (state.get("Health", {}) or {}).get("Status") == "healthy":
            return True
        return await self._probe_container_health(container_name, health_args, watch)

    async def _probe_container_health(self, container_name: str, health_args: list[str] | None, watch: StartWatch) -> bool:
        """Run the container's healthcheck command now; a container without one counts as ready once running."""
        if health_args is None:
            return True
        try:
            result = await asyncio.wait_for(Utils.run_command(["docker", "exec", container_name, *health_args]), watch.command_timeout_s)
        except (TimeoutError, OSError):
            return False
        return result.exit_code == 0

    async def _read_new_log_lines(self, container_name: str, since: str | None, watch: StartWatch) -> list[tuple[str, str]]:
        """Return the container's log lines written after *since*, as (timestamp, text); empty on any failure."""
        cmd = ["docker", "logs", "--timestamps", *(["--since", since] if since else []), container_name]
        try:
            result = await asyncio.wait_for(Utils.run_command(cmd), watch.command_timeout_s)
        except (TimeoutError, OSError):
            return []
        if result.exit_code != 0:
            return []
        lines = _split_timestamped_lines("\n".join(filter(None, [result.stdout, result.stderr])))
        since_ns = _timestamp_ns(since) if since else None
        # `--since` is inclusive, so the line at *since* comes back again. Compared as times, not text: `StartedAt` has
        # its trailing zeros trimmed and a log driver may write a local offset instead of `Z`.
        return [line for line in lines if since_ns is None or (_timestamp_ns(line[0]) or 0) > since_ns]

    async def _raise_start_timeout(self, container_name: str, options: DockerOptions, watch: StartWatch, what: str) -> NoReturn:
        """Raise the error for a container that is running but never became ready, with the tail of its log."""
        tail_lines = watch.tail_lines
        tail = ""
        with suppress(Exception):
            result = await asyncio.wait_for(
                Utils.run_command(["docker", "logs", "--tail", str(tail_lines), container_name]), watch.command_timeout_s
            )
            tail = "\n".join(filter(None, [result.stdout, result.stderr]))
        logger.error("Container %s %s — last log lines:\n%s", options.name, what, _bounded_for_logging(tail))
        parts = [f"Container {options.name} {what}."]
        if watch.timeout_hint:
            parts.append(watch.timeout_hint)
        if tail:
            parts.append(f"Last {tail_lines} log lines:\n{tail}")
        raise AppError("\n".join(parts))

    async def install_and_run_docker(self, options: DockerOptions) -> tuple[int, bool, bool]:
        """Run docker compose and return (port, whether the container was (re)started, whether it was adopted).

        An adopted container (see `_try_adopt_orphaned_container`) pre-dates this call — it wasn't created by
        it — which callers doing rollback-on-later-failure need to know so they don't tear down a container
        this install attempt never created (see DFINFRA-297 follow-up).
        """
        if options.subnet and len(host := self.get_container_host(options.subnet, options)) > _MAX_HOSTNAME_LENGTH:
            # Refused upfront: the container itself would start fine, but every request DF Infra proxies to it
            # would then fail on name resolution ("label too long").
            shorten = (
                "container_name_suffix, instance name or model id" if _suffixed_container_name(options) else "instance name or model id"
            )
            msg = (
                f"Hostname {host!r} is {len(host)} characters, but with DF_DOCKER_SUBNET set DF Infra connects to the "
                f"container by it, and a DNS label is limited to {_MAX_HOSTNAME_LENGTH} characters. Use a shorter {shorten} "
                "and try again (an already-installed container keeps its pinned name until it is updated or reinstalled)."
            )
            raise HTTPException(400, msg)
        tags = {"service": options.service_name, "operation": "docker_install", "image": options.image}
        with sentry_tags(**tags):
            try:
                return await self._install_and_run_docker(options)
            except Exception as exc:
                attach_tags(exc, tags)
                raise

    async def _install_and_run_docker(self, options: DockerOptions) -> tuple[int, bool, bool]:
        compose_path = self.get_docker_compose_file_path(options.name)
        await self._prepare_container_network(options)
        is_running = await self.is_docker_compose_running(compose_path, options.service_name)
        has_difference, port = await self.has_docker_compose_difference(compose_path, options)
        if has_difference and self._compose_project_changed(compose_path, options):
            # Tear the old project down first, running or not - `up` in the new project never touches the old one's
            # container, so e.g. a failed update's restart-looping container would otherwise be left orphaned by a
            # rollback to the previous name, with no compose file left pointing at it.
            logger.warning(
                "Removing the previous compose stack of %r defined in %s before recreating it as %r",
                options.name,
                compose_path,
                options.container_name,
            )
            try:
                await self.stop_docker_compose(compose_path)
            except RuntimeError as e:
                # Manual-cleanup advice goes to the log only: by the time a user reads the error, a rollback may
                # already have reused this very compose file for the restored, running container.
                logger.error(
                    "Could not remove the previous compose stack of %r; if this persists, check the container defined "
                    "in %s (e.g. `%s -f %s down`) before retrying",
                    options.name,
                    compose_path,
                    self.docker_compose_cmd,
                    compose_path,
                )
                msg = (
                    f"Could not remove the previous compose stack of {options.name!r} before recreating it as "
                    f"{options.container_name!r}: {e}"
                )
                raise AppError(msg) from e
            is_running = False

        logger.debug("docker_compose_start: %s is_running=%s has_difference=%s", options.service_name, is_running, has_difference)

        start_output, port, adopted = await self._ensure_compose_running(compose_path, options, is_running, has_difference, port)
        if not adopted and _watches_start(options):
            await self._watch_container_start(compose_path, options, start_output)
        elif not adopted:
            await self._assert_compose_healthy(compose_path, options, start_output)

        if not port and options.subnet:
            # in subnet mode the port is not used so it could be anything, for example -1
            port = -1
        if port is None:
            raise AppError("Engine not available: cannot allocate service port")
        return port, start_output is not None, adopted

    async def uninstall_docker(self, options: DockerOptions) -> None:
        """Stop the service and remove its compose file, or remove the container directly if it has no compose file.

        Falls back to stopping/removing the container directly (and removes nothing on disk) when no compose file
        exists for the service — e.g. an adopted container, see DFINFRA-281. If `down` fails, the compose file is
        kept (and a warning logged) so a later install can clean it up; uninstall itself still doesn't fail.
        """
        docker_compose_cmd = self.docker_compose_cmd
        docker_compose_file = self.get_docker_compose_file_path(options.name)
        keep_compose_file = False
        if docker_compose_file.is_file():
            result = await Utils.run_command([*docker_compose_cmd.split(), "-f", str(docker_compose_file), "down"])
            if result.exit_code != 0:
                # Still best-effort, but the compose file is kept: a container that survived would otherwise have
                # nothing left pointing at it, and a reinstall under a new (re-derived) name wouldn't even hit a
                # name conflict with it - with the file kept, that reinstall retries removing it first.
                keep_compose_file = True
                logger.warning(
                    "Failed to stop %r while uninstalling (exit code %s), container %r may still be running - keeping "
                    "its compose file %s so a later install can clean it up: %s",
                    options.name,
                    result.exit_code,
                    options.container_name,
                    docker_compose_file,
                    result.stderr.strip(),
                )
        elif options.container_name:
            # Uninstall is best-effort by design (the compose branch above doesn't abort on a failed `down` either): a
            # Docker daemon hiccup here must not abort uninstall and leave the service stuck as still-installed.
            try:
                await self._stop_and_remove_container(options.container_name)
            except DockerError:
                logger.warning(
                    "Failed to remove container %r while uninstalling %r; continuing uninstall anyway",
                    options.container_name,
                    options.name,
                    exc_info=True,
                )
        else:
            logger.warning("Cannot uninstall %r: no compose file and no container name to fall back to", options.name)
        if docker_compose_file.is_file() and not keep_compose_file:
            docker_compose_file.unlink()
        if self.config.compose_prefix:
            with suppress(Exception):
                docker_compose_file.parent.rmdir()

    def get_docker_compose_dir(self) -> Path:
        """Get docker compose dir."""
        dir = self.config.get_storage_dir() / "./config"
        if not dir.is_dir():
            dir.mkdir(parents=True)
        return dir

    def get_docker_compose_file_path(self, name: str) -> Path:
        """Get docker compose dir."""
        dir = self.get_docker_compose_dir()
        if not self.config.compose_prefix:
            return dir / (name + ".yaml")
        dir = dir / (self.config.compose_prefix + name)
        if not dir.is_dir():
            dir.mkdir(parents=True)
        return dir / "compose.yaml"

    def get_docker_container_name(self, name: str, *, apply_legacy_prefix: bool = True) -> str:
        """Return the docker container name for `name`.

        The legacy container_name_prefix is prepended if set (the suffix is then ignored), otherwise
        container_name_suffix is appended. apply_legacy_prefix=False is for containers that always had a fixed
        name the legacy prefix never applied to - prefixing them now would rename them on upgrade.
        """
        if self.config.container_name_prefix:
            return self.config.container_name_prefix + name if apply_legacy_prefix else name
        return name + self.config.container_name_suffix if self.config.container_name_suffix else name

    def get_compose_project_name(self, options: DockerOptions) -> str | None:
        """Return an explicit compose project name for a suffixed container, None to keep Compose's default.

        Compose tells stacks apart by project name, not container_name, and defaults it to the compose dir's
        name - identical for every DF Infra instance on the host, so one instance's `up`/`down` would recreate
        or remove another's container. Derived from the (pinned) container name rather than the live suffix so
        it can't drift from the running stack; unsuffixed containers keep the default so existing installs
        aren't orphaned from their current project.
        """
        container_name = _suffixed_container_name(options)
        if container_name is None:
            return None
        return re.sub(r"[^a-z0-9_-]", "_", (self.config.compose_prefix + container_name).lower())

    def get_isolated_network_name(self, subnet: str) -> str:
        """Return the name of the internal (no-egress) network paired with *subnet*.

        Deliberately independent of container_name_suffix: container names are pinned, so a live suffix change must
        not move installed containers to a differently named network (which would recreate them).
        """
        return f"{subnet}-isolated"

    def get_container_network(self, options: DockerOptions) -> str | None:
        """Return the docker network a container is attached to: None without docker_subnet, else the subnet or its isolated twin."""
        if not options.subnet:
            return None
        return options.subnet if options.internet_access else self.get_isolated_network_name(options.subnet)

    async def _prepare_container_network(self, options: DockerOptions) -> None:
        """Make sure the network of a container without internet access exists and DF Infra is attached to it.

        Raises AppError without a subnet: published ports are not forwarded for containers on an internal network.
        """
        if options.internet_access:
            return
        if not options.subnet:
            msg = (
                f"Container {options.name!r} cannot be installed without internet access: it requires DF_DOCKER_SUBNET "
                "(DeepFellow Infra running in a docker container)"
            )
            raise AppError(msg)
        await self.ensure_isolated_network(options.subnet)

    async def get_server_version(self) -> tuple[int, ...] | None:
        """Return the docker daemon's version as a tuple (e.g. (28, 0, 1)), or None when it cannot be determined."""
        try:
            async with Docker() as docker:
                raw = str((await docker.version()).get("Version", ""))
        except Exception:
            logger.warning("Could not read the docker daemon version", exc_info=True)
            return None
        match = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", raw)
        return tuple(int(part or 0) for part in match.groups()) if match else None

    async def get_isolation_warnings(self) -> list[str]:
        """Return warnings about running containers without internet access on this docker daemon.

        An existing isolated network is judged by its own gateway mode (it is only set when the network is created,
        so a network made on an older daemon stays reachable from the host after a docker upgrade). Without one, the
        network will be created by the next install, so the daemon version decides.
        """
        existing = await self._get_existing_isolated_network_details()
        if existing is not None:
            if existing.get("Options", {}).get(_GATEWAY_MODE_IPV4_OPTION) == "isolated":
                return []
            return [
                f"The docker network {existing.get('Name')!r} was created without gateway isolation (e.g. on a docker version older than "
                f"{_format_version(_MIN_GATEWAY_ISOLATION_VERSION)}), so a container on it can still reach services listening on all "
                "addresses of the host (e.g. SSH, a proxy or DNS server) through the network gateway. Once no container uses it, "
                "disconnect DeepFellow Infra from the network and remove it (`docker network disconnect` then `docker network rm`), "
                "so it is recreated isolated, or don't leave such services open on the host."
            ]
        version = await self.get_server_version()
        if version is not None and version >= _MIN_GATEWAY_ISOLATION_VERSION:
            return []
        found = _format_version(version) if version else "unknown"
        warnings = [
            f"Docker {_format_version(_MIN_GATEWAY_ISOLATION_VERSION)}+ is required to fully isolate a container (detected: {found}). "
            "On this version the container has no route to the internet, but it can still reach services listening on all addresses "
            "of the host (e.g. SSH, a proxy or DNS server) through the network gateway. Don't leave such services open on the host, "
            "or upgrade Docker."
        ]
        if version is not None and _is_vulnerable_to_internal_dns_leak(version):
            warnings.append(_DNS_LEAK_WARNING.format(found=found))
        return warnings

    async def _get_existing_isolated_network_details(self) -> dict[str, Any] | None:
        """Return the inspect data of the isolated network, or None if there is none (or it can't be read)."""
        subnet = self.get_docker_subnet()
        if not subnet:
            return None
        name = self.get_isolated_network_name(subnet)
        try:
            async with Docker() as docker:
                network = await docker.networks.get(name)
                return await network.show()
        except DockerError as e:
            if e.status != 404:
                logger.warning(f"Could not inspect docker network {name!r}", exc_info=True)
            return None
        except Exception:
            logger.warning(f"Could not inspect docker network {name!r}", exc_info=True)
            return None

    async def _create_gateway_isolated_network(self, docker: Docker, config: dict[str, Any]) -> DockerNetwork:
        """Create the network without a gateway address on the host side, so the container cannot reach the host's own services.

        The daemon version check is only a hint, so a daemon that rejects the IPv6 option (e.g. IPv6 disabled) is retried
        with the IPv4 option alone. Only a 400 whose message is about the gateway mode counts as a rejected isolation; any
        other 400 (e.g. no free address pool) fails the install with Docker's own message. Never silently creates the network
        without the isolation: when the daemon rejects it too, or fails for another reason, the install fails, instead of
        exposing the host to every container on the network.
        """
        ipv4 = {_GATEWAY_MODE_IPV4_OPTION: "isolated"}
        rejection = ""
        for options in ({**ipv4, _GATEWAY_MODE_IPV6_OPTION: "isolated"}, ipv4):
            try:
                return await docker.networks.create({**config, "Options": options})
            except DockerError as e:
                if e.status != 400:
                    raise
                if not _GATEWAY_MODE_ERROR_RE.search(e.message):
                    msg = f"Docker could not create the network {config['Name']!r}: {e.message}"
                    raise AppError(msg) from e
                rejection = e.message
                logger.warning(f"Docker rejected gateway isolation options {sorted(options)} for network {config['Name']!r}: {e.message}")
        msg = (
            f"Docker rejected the gateway isolation of the network {config['Name']!r}, so it was not created: a container on it would "
            "reach services listening on all addresses of the host (e.g. SSH, a proxy or DNS server). Upgrade Docker, or create "
            f"the internal network {config['Name']!r} manually (the installation then warns about the missing isolation). "
            f"Docker: {rejection}"
        )
        raise AppError(msg)

    async def ensure_isolated_network(self, subnet: str) -> str:
        """Create the internal network paired with *subnet* if missing and attach DF Infra to it. Idempotent."""
        name = self.get_isolated_network_name(subnet)
        # Serialized per name, so concurrent installs don't race to create the same network.
        async with self._isolated_network_locks.setdefault(name, asyncio.Lock()), Docker() as docker:
            network = await self._get_isolated_network(docker, name)
            if network is None:
                try:
                    config: dict[str, Any] = {"Name": name, "Driver": "bridge", "Internal": True, "CheckDuplicate": True}
                    version = await self.get_server_version()
                    if version is not None and version >= _MIN_GATEWAY_ISOLATION_VERSION:
                        network = await self._create_gateway_isolated_network(docker, config)
                    else:
                        network = await docker.networks.create(config)
                except DockerError as e:
                    # Another DF Infra process (or an older daemon without strict duplicate checks) created it first.
                    if e.status != 409:
                        raise
                    network = await self._get_isolated_network(docker, name)
                    if network is None:
                        raise
            await self._connect_infra_to_network(docker, network, subnet)
        return name

    @staticmethod
    async def _get_isolated_network(docker: Docker, name: str) -> DockerNetwork | None:
        """Return the existing isolated network *name* (checked to be internal), or None if there is none."""
        try:
            network = await docker.networks.get(name)
            details = await network.show()
        except DockerError as e:
            if e.status == 404:
                return None
            raise
        if not details.get("Internal"):
            msg = f"Docker network {name!r} exists but is not internal, so it cannot isolate containers from the internet"
            raise AppError(msg)
        return network

    async def reconnect_to_isolated_network(self) -> None:
        """Re-attach DF Infra to its isolated network, if there is one (raises AppError if it is not internal).

        The attachment is lost whenever the DF Infra container is recreated (update, restart by the CLI), and the
        containers on that network would be unreachable until it is restored.
        """
        subnet = self.get_docker_subnet()
        if not subnet:
            return
        name = self.get_isolated_network_name(subnet)
        async with Docker() as docker:
            network = await self._get_isolated_network(docker, name)
            if network is None:
                return
            await self._connect_infra_to_network(docker, network, subnet)

    @staticmethod
    async def _get_infra_aliases(docker: Docker, hostname: str, subnet: str) -> list[str]:
        """Return the DNS aliases DF Infra has on *subnet* (e.g. the compose service name `infra`), without its own ID.

        Aliases belong to one network endpoint, so they must be repeated when attaching Infra to another network,
        or containers there cannot resolve Infra by the name they are configured with.
        """
        try:
            details = await docker.containers.container(hostname).show()
        except DockerError as e:
            logger.warning("Could not read DF Infra's network aliases on %r (%s); attaching it without them", subnet, e)
            return []
        endpoint = (details.get("NetworkSettings", {}).get("Networks") or {}).get(subnet) or {}
        return [alias for alias in endpoint.get("Aliases") or [] if alias != hostname and not hostname.startswith(alias)]

    @staticmethod
    async def _connect_infra_to_network(docker: Docker, network: DockerNetwork, subnet: str) -> None:
        """Attach this (containerized) DF Infra to *network*, keeping its aliases from *subnet*; already being attached is fine."""
        hostname = socket.gethostname()
        config: dict[str, Any] = {"Container": hostname}
        if aliases := await DockerService._get_infra_aliases(docker, hostname, subnet):
            config["EndpointConfig"] = {"Aliases": aliases}
        try:
            await network.connect(config)
        except DockerError as e:
            if e.status == 403 and "already exists" in str(e.message):
                return
            if e.status == 404:
                msg = (
                    f"Cannot attach DeepFellow Infra to the isolated network: no container {hostname!r} found. "
                    "DF Infra must run in a docker container that keeps its default hostname (the container ID)"
                )
                raise AppError(msg) from e
            raise

    def get_docker_subnet(self) -> str | None:
        """Return docker subnet name or None if it is not set."""
        return self.config.docker_subnet if self.config.docker_subnet else None

    def get_container_host(self, subnet: str | None, options: DockerOptions) -> str:
        """Return the container's hostname on the docker_subnet, or localhost when there is none.

        A suffixed container is reached by its container name, which its compose service key follows too (see
        DockerOptions.service_name) - neither is shared with other DF Infra instances on the subnet, unlike the
        unsuffixed name, which Docker's DNS would resolve to every instance's container using it. Any other
        container (unsuffixed, legacy-prefixed) keeps the name it has always been reached by, so upgrading doesn't
        change its hostname.
        """
        if not subnet:
            return "localhost"
        return _suffixed_container_name(options) or options.name

    def get_container_port(self, subnet: str | None, exposed_port: int, original_port: int) -> int:
        """Return container_name if there is docker_subnet in config otherwise return localhost."""
        return original_port if subnet else exposed_port


async def create_docker_service(port_service: PortService, config: AppSettings) -> DockerService:
    """Create docker service."""

    async def get_docker_compose_cmd() -> str:
        """Return docker compose command."""
        if shutil.which("docker"):
            result = await Utils.run_command(["docker", "compose", "version"])
            if result.exit_code == 0:
                return "docker compose"
            if shutil.which("docker-compose"):
                return "docker-compose"

        raise DockerNotInstalledError("Docker is not installed.")

    async def has_gpu_support() -> bool:
        """Return whether there is GPU support."""
        result = await Utils.run_command(["docker", "run", "--gpus", "all", "--rm", "busybox", "echo"])
        return result.exit_code == 0

    async def is_rootless() -> bool:
        """Return whether docker is running in rootless mode."""
        result = await Utils.run_command(["docker", "info"])
        return result.exit_code == 0 and "rootless" in result.stdout

    def get_host_platform() -> str:
        """Get the current host platform normalized for docker."""
        arch = platform.machine().lower()
        return normalize_docker_platform(f"linux/{arch}")

    return DockerService(
        config,
        port_service,
        await get_docker_compose_cmd(),
        await has_gpu_support(),
        get_os(),
        get_cpu_architecture(),
        await is_rootless(),
        get_host_platform(),
    )
