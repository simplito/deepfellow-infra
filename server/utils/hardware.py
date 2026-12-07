# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Hardware module."""

import asyncio
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cpuinfo  # type: ignore
import psutil

from server.models.services import GpuCardStats, GpuStats, SystemStats
from server.utils.core import Utils

INTEL_VENDOR_ID = "0x8086"
DRM_PATH = Path("/sys/class/drm")

# Debug-only overrides to simulate hardware without a supported GPU or AVX-512, e.g. to exercise
# the "hardware doesn't support this service" gating for sglang/vllm without matching real hardware.
# Not part of AppSettings/config.json: read once at process start, not meant to be toggled at runtime.
DEBUG_FORCE_NO_GPU_ENV = "DF_DEBUG_FORCE_NO_GPU"
DEBUG_FORCE_NO_AVX512_ENV = "DF_DEBUG_FORCE_NO_AVX512"


def _debug_flag_enabled(env_var: str) -> bool:
    return os.environ.get(env_var, "").strip().lower() in ("1", "true", "yes")


@dataclass
class HardwarePartInfo:
    pass


@dataclass
class CpuInfo(HardwarePartInfo):
    model: str
    avx512: bool
    # Every AVX-512 CPU has AVX2. The default makes a CPU built by hand a modern x86 one; `get_cpu_info` reads the flags.
    avx2: bool = True


@dataclass
class GpuInfo(HardwarePartInfo):
    name: str
    vram: str | None

    @property
    def long_name(self) -> str:
        """Return long_name."""
        return f"{self.name}{f' | {self.vram}' if self.vram else ''}"


@dataclass
class NvidiaGpuInfo(GpuInfo):
    id: int

    @property
    def long_name(self) -> str:
        """Return long_name."""
        return f"{self.name}{f' | {self.vram}' if self.vram else ''} | {self.id}"


@dataclass
class AmdGpuInfo(GpuInfo):
    pass


@dataclass
class IntelGpuInfo(GpuInfo):
    id: int

    @property
    def long_name(self) -> str:
        """Return long_name."""
        return f"{self.name}{f' | {self.vram}' if self.vram else ''} | {self.id}"


def runs_on_nvidia_gpus(parts: Sequence[HardwarePartInfo]) -> bool | None:
    """Return whether hardware parts are NVIDIA GPUs only: `False` for no GPU at all, `None` for a GPU of another make or a mix.

    The memory estimates were measured under CUDA, so an instance on another make of GPU gets no figure.
    """
    gpus = [part for part in parts if isinstance(part, GpuInfo)]
    if not gpus:
        return False
    return True if all(isinstance(gpu, NvidiaGpuInfo) for gpu in gpus) else None


def is_cpu_has_avx512() -> bool:
    """Chech if CPU supports avx512 instructions."""
    info = cpuinfo.get_cpu_info()
    flags = info.get("flags", [])

    return any(flag.startswith("avx512") for flag in flags)


async def get_cpu_info() -> CpuInfo:
    """Get CPU info."""
    info = cpuinfo.get_cpu_info()
    model: str = info.get("brand_raw", "Unknown CPU")
    flags: list[str] = info.get("flags", [])
    avx512 = any(flag.startswith("avx512") for flag in flags)
    avx2 = avx512 or "avx2" in flags
    if _debug_flag_enabled(DEBUG_FORCE_NO_AVX512_ENV):
        avx512 = False
    return CpuInfo(model=model, avx512=avx512, avx2=avx2)


def convert_mib_to_gb(mib: str) -> str:
    """Convert MiB to GB, with specialized rounding for values < 1GB.

    Eg: "16303 MiB" -> "16 GB"
    Eg: "400 MiB" -> "512 MB"
    """
    mib_int = int(float(mib.split()[0]))

    # Handle values less than 1 GB (1024 MiB)
    if mib_int < 800:
        # Define the allowed thresholds
        thresholds = [512, 256, 128, 64]

        # Find the threshold with the minimum absolute difference
        # This rounds to the nearest step (e.g., 400 becomes 512)
        best_fit = min(thresholds, key=lambda x: abs(x - mib_int))
        return f"{best_fit} MB"

    # Standard rounding for values >= 1 GB
    gb_int = round(mib_int / 1024)
    return f"{gb_int} GB"


def get_vram_gb(vram_str: str | None) -> float:
    """Parse VRAM string."""
    if not vram_str:
        return 0.0

    vram_str = vram_str.strip().upper()
    match = re.match(r"([\d.]+)\s*([MGT]I?B)", vram_str)

    if not match:
        return 0.0

    value = float(match.group(1))
    unit = match.group(2)

    # Multipliers to normalize everything to GB (GiB/MiB treated as binary equivalents)
    multipliers = {"MB": 1 / 1024, "GB": 1, "TB": 1024, "MIB": 1 / 1024, "GIB": 1, "TIB": 1024}

    return value * multipliers.get(unit, 0)


async def get_nvidia_gpu_info_raw() -> str:
    """Get Nvidia GPU info."""
    cmd = [
        "docker",
        "run",
        "--gpus",
        "all",
        "--rm",
        "gcr.io/distroless/base",
        "nvidia-smi",
        "--query-gpu=index,name,memory.total",
        "--format=csv",
    ]
    try:
        result = await Utils.run_command_for_success(cmd)
    except (RuntimeError, OSError):
        return ""

    return result.stdout


_CUDA_VERSION_TTL = 600.0
_cuda_version_cache: tuple[tuple[int, int] | None, float] | None = None


def parse_nvidia_smi_cuda_version(output: str) -> tuple[int, int] | None:
    """Parse the highest CUDA version the driver supports from the `nvidia-smi` header ("CUDA Version: 12.9")."""
    match = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", output)
    return (int(match[1]), int(match[2])) if match else None


async def get_nvidia_max_cuda_version() -> tuple[int, int] | None:
    """Highest CUDA version supported by the host's NVIDIA driver, or None without a usable NVIDIA GPU. Cached for a while."""
    global _cuda_version_cache  # process-wide cache, the driver does not change at runtime
    if _cuda_version_cache and time.monotonic() - _cuda_version_cache[1] < _CUDA_VERSION_TTL:
        return _cuda_version_cache[0]
    cmd = ["docker", "run", "--gpus", "all", "--rm", "gcr.io/distroless/base", "nvidia-smi"]
    try:
        result = await Utils.run_command_for_success(cmd)
        version = parse_nvidia_smi_cuda_version(result.stdout)
    except (RuntimeError, OSError):
        version = None
    _cuda_version_cache = (version, time.monotonic())
    return version


def create_nvidia_gpu_info_list(raw_info: str) -> list[NvidiaGpuInfo]:
    """From raw info create list of Nvidia GPU Info."""
    gpus_info: list[NvidiaGpuInfo] = []
    for i, line in enumerate(raw_info.split("\n")):
        if i == 0:
            # skip headers line
            continue

        if not line:
            continue

        parts = line.split(",")
        id = int(parts[0])
        name = parts[1].strip()
        raw_vram = parts[2].strip()
        vram = None if raw_vram == "[N/A]" else convert_mib_to_gb(parts[2])
        gpu_info = NvidiaGpuInfo(name, vram, id)
        gpus_info.append(gpu_info)

    return gpus_info


async def get_nvidia_gpus_info() -> list[NvidiaGpuInfo]:
    """Get NVIDIA gpu info."""
    raw_info = await get_nvidia_gpu_info_raw()
    return create_nvidia_gpu_info_list(raw_info) if raw_info else []


def _read_text_file(path: Path) -> str | None:
    """Read a sysfs file, returning None on any error."""
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _get_intel_gpu_name(card_path: Path) -> str:
    """Get GPU name from sysfs PCI device ID."""
    device_id = _read_text_file(card_path / "device" / "device")
    if device_id:
        return f"Intel GPU ({device_id})"
    return "Intel GPU"


async def get_intel_gpus_info() -> list[IntelGpuInfo]:
    """Get Intel discrete GPU info by scanning sysfs."""
    gpus_info: list[IntelGpuInfo] = []

    if not DRM_PATH.exists():
        return gpus_info

    for card in sorted(DRM_PATH.iterdir()):
        if not re.fullmatch(r"card\d+", card.name):
            continue

        device_path = card / "device"
        if _read_text_file(device_path / "vendor") != INTEL_VENDOR_ID:
            continue

        if _read_text_file(device_path / "boot_vga") != "0":
            continue

        card_num = card.name.removeprefix("card")
        name = _get_intel_gpu_name(card)
        gpus_info.append(IntelGpuInfo(name, None, int(card_num)))

    return gpus_info


_REALTIME_STATS_TTL = 5.0


class Hardware:
    is_info_collected: bool
    _total_vram_gb: float
    _parts: list[HardwarePartInfo]
    _cpu: CpuInfo
    _gpus: list[GpuInfo]
    _nvidia_gpus: list[NvidiaGpuInfo]
    _amd_gpus: list[AmdGpuInfo]
    _intel_gpus: list[IntelGpuInfo]
    _realtime_stats_cache: GpuStats | None
    _realtime_stats_cache_ts: float
    gpu_load_lock: asyncio.Lock

    def __init__(self) -> None:
        self.is_info_collected = False
        self._parts = []
        self._gpus = []
        self._nvidia_gpus = []
        self._amd_gpus = []
        self._intel_gpus = []
        self._total_vram_gb = 0
        self._realtime_stats_cache = None
        self._realtime_stats_cache_ts = 0.0
        self.gpu_load_lock = asyncio.Lock()

    async def init_async(self) -> None:
        """Init async."""
        self._cpu = await get_cpu_info()
        if _debug_flag_enabled(DEBUG_FORCE_NO_GPU_ENV):
            self._nvidia_gpus = []
            self._intel_gpus = []
        else:
            self._nvidia_gpus = await get_nvidia_gpus_info()
            self._intel_gpus = await get_intel_gpus_info()
        # Ensure these are assigned (even if empty) before calling set_gpus
        self._amd_gpus = []

        self._gpus = self._set_gpus()
        self._parts = self._set_info()
        self.is_info_collected = True

        self._total_vram_gb = self._get_total_vram()

    @property
    def parts(self) -> list[HardwarePartInfo]:
        """Returns a combined list of all hardware parts (CPU and all GPUs)."""
        self._ensure_collected()
        return self._parts

    @property
    def cpu(self) -> CpuInfo:
        """Returns the CPU information. Raises RuntimeError if info is not yet collected."""
        self._ensure_collected()
        return self._cpu

    @property
    def gpus(self) -> list[GpuInfo]:
        """Returns a list of all detected GPUs regardless of manufacturer."""
        self._ensure_collected()
        return self._gpus

    @property
    def nvidia_gpus(self) -> list[NvidiaGpuInfo]:
        """Returns a list specifically containing NVIDIA GPU information."""
        self._ensure_collected()
        return self._nvidia_gpus

    @property
    def intel_gpus(self) -> list[IntelGpuInfo]:
        """Returns a list specifically containing Intel GPU information."""
        self._ensure_collected()
        return self._intel_gpus

    @property
    def has_gpu_support(self) -> bool:
        """Return whether current machine supports GPU."""
        self._ensure_collected()
        return bool(self.gpus)

    @property
    def total_vram_gb(self) -> float:
        """Return total vram value in GB."""
        self._ensure_collected()
        return self._total_vram_gb

    # --- Helpers ---

    def _ensure_collected(self) -> None:
        """Ensure data is ready before access."""
        if not self.is_info_collected:
            raise RuntimeError("Hardware info has not been collected. Call await init_async() first.")

    def _set_gpus(self) -> list[GpuInfo]:
        """Combine all manufacturer-specific GPU lists into a single list."""
        return [*self._nvidia_gpus, *self._amd_gpus, *self._intel_gpus]

    def _set_info(self) -> list[HardwarePartInfo]:
        """Combine CPU and GPU data into the master parts list."""
        return [self._cpu, *self._gpus]

    def _get_total_vram(self) -> float:
        """Get total vram value in GB."""
        return sum(get_vram_gb(gpu.vram) for gpu in self.gpus)

    async def _get_nvidia_stats(self) -> list[GpuCardStats] | None:
        """Return per-card stats from nvidia-smi, or None if unavailable."""
        cmd = ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"]
        try:
            result = await Utils.run_command_for_success(cmd)
        except (RuntimeError, OSError):
            return None

        cards: list[GpuCardStats] = []
        for line in result.stdout.strip().split("\n"):
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 3:
                continue
            try:
                name = parts[0].strip()
                total_gb = round(float(parts[1].strip()) / 1024, 2)
                used_gb = round(float(parts[2].strip()) / 1024, 2)
                cards.append(GpuCardStats(name=name, total_vram_gb=total_gb, used_vram_gb=used_gb))
            except ValueError:
                continue

        return cards or None

    async def _get_amd_stats(self) -> list[GpuCardStats] | None:
        """Return per-card stats from rocm-smi, or None if unavailable."""
        cmd = ["rocm-smi", "--showmeminfo", "vram", "--csv", "--noheader"]
        try:
            result = await Utils.run_command_for_success(cmd)
        except (RuntimeError, OSError):
            return None

        cards: list[GpuCardStats] = []
        for line in result.stdout.strip().split("\n"):
            if not line:
                continue
            parts = line.split(",")
            # rocm-smi --showmeminfo vram --csv format: GPU_ID,VRAM Total Memory (B),VRAM Total Used Memory (B)
            if len(parts) < 3:
                continue
            try:
                name = f"AMD GPU {parts[0].strip()}"
                total_gb = round(int(parts[1].strip()) / 1024**3, 2)
                used_gb = round(int(parts[2].strip()) / 1024**3, 2)
                cards.append(GpuCardStats(name=name, total_vram_gb=total_gb, used_vram_gb=used_gb))
            except (ValueError, IndexError):
                continue

        return cards or None

    async def get_system_stats(self) -> SystemStats:
        """Return current CPU and RAM usage via psutil."""
        self._ensure_collected()
        mem = psutil.virtual_memory()
        cpu_percent = await asyncio.to_thread(psutil.cpu_percent, interval=0.1)
        return SystemStats(
            cpu_percent=cpu_percent,
            cpu_model=self._cpu.model,
            ram_total_gb=round(mem.total / 1024**3, 2),
            ram_used_gb=round(mem.used / 1024**3, 2),
        )

    async def get_realtime_stats(self, force_refresh: bool = False) -> GpuStats | None:
        """Return live GPU stats (NVIDIA or AMD), cached for up to _REALTIME_STATS_TTL seconds."""
        if not force_refresh and time.monotonic() - self._realtime_stats_cache_ts < _REALTIME_STATS_TTL:
            return self._realtime_stats_cache

        cards = await self._get_nvidia_stats() or await self._get_amd_stats()

        stats = (
            GpuStats(
                total_vram_gb=round(sum(c.total_vram_gb for c in cards), 2),
                used_vram_gb=round(sum(c.used_vram_gb for c in cards), 2),
                gpus=cards,
            )
            if cards
            else None
        )
        self._realtime_stats_cache = stats
        self._realtime_stats_cache_ts = time.monotonic()
        return stats
