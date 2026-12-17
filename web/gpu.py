"""GPU status via nvidia-smi (CUDA) with native Apple Silicon Metal fallback."""

import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from proteaflow import metal_backend as _metal

_cache: list = []
_cache_time: float = 0.0
_CACHE_TTL = 5.0


@dataclass
class GPUStatus:
    index: int
    name: str
    memory_used_mb: int
    memory_total_mb: int
    utilization_pct: int
    temperature: int
    busy: bool = False
    job_id: str | None = None
    job_name: str | None = None


def _is_metal_binary_running() -> bool:
    """Return True if any colabfold-metal compute binary is actively executing."""
    if sys.platform != "darwin":
        return False
    try:
        r = subprocess.run(
            ["pgrep", "-f", "cf-af3|cf-rfd4p|cf-ef2"],
            capture_output=True, text=True, timeout=2, check=False,
        )
        return r.returncode == 0 and bool(r.stdout.strip())
    except Exception:
        return False


def query_gpus() -> list[GPUStatus]:
    """Parse nvidia-smi output on Linux/CUDA, or Apple Silicon Metal unified memory on macOS."""
    global _cache, _cache_time
    now = time.time()
    if _cache and (now - _cache_time) < _CACHE_TTL:
        return [replace(g) for g in _cache]

    gpus: list[GPUStatus] = []
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=5,
        )
        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            gpu = GPUStatus(
                index=int(parts[0]),
                name=parts[1],
                memory_used_mb=int(parts[2]),
                memory_total_mb=int(parts[3]),
                utilization_pct=int(parts[4]),
                temperature=int(parts[5]),
                busy=int(parts[2]) > 500,
            )
            gpus.append(gpu)
    except Exception:
        pass

    if not gpus and sys.platform == "darwin":
        mgpus = _metal.query_apple_metal_gpu()
        metal_busy = _is_metal_binary_running()
        for mg in mgpus:
            gpus.append(
                GPUStatus(
                    index=int(mg["index"]),
                    name=str(mg["name"]),
                    memory_used_mb=int(mg["memory_used_mb"]),
                    memory_total_mb=int(mg["memory_total_mb"]),
                    utilization_pct=100 if metal_busy else 0,
                    temperature=0,
                    busy=metal_busy,
                )
            )

    if gpus:
        _cache = gpus
        _cache_time = now
        return [replace(g) for g in gpus]
    return [replace(g) for g in _cache] if _cache else []


def invalidate_cache():
    global _cache_time
    _cache_time = 0.0
