"""Hardware telemetry for the orchestrator.

NVML does not create a CUDA context, so the backend stays at 0 MB of VRAM.
Caveat (Windows/WDDM): NVML cannot report per-process VRAM, so we only read
device-wide usage. The manager compensates with a "VRAM fence" between stages.
"""

from __future__ import annotations

import psutil

MB = 1024 * 1024


class GpuProbe:
    def __init__(self, index: int = 0) -> None:
        self.ok = False
        self._nvml = None
        self._h = None
        try:
            import pynvml  # provided by nvidia-ml-py

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(index)
            self.name = pynvml.nvmlDeviceGetName(self._h)
            if isinstance(self.name, bytes):
                self.name = self.name.decode()
            self.ok = True
        except Exception:
            self.name = "unavailable"

    def used_mb(self) -> float | None:
        if not self.ok:
            return None
        try:
            return self._nvml.nvmlDeviceGetMemoryInfo(self._h).used / MB
        except Exception:
            return None

    def snapshot(self) -> dict:
        if not self.ok:
            return {"gpu": None}
        n, h = self._nvml, self._h
        out: dict = {"gpu": self.name}
        try:
            mem = n.nvmlDeviceGetMemoryInfo(h)
            out["vram_used_mb"] = round(mem.used / MB)
            out["vram_total_mb"] = round(mem.total / MB)
        except Exception:
            pass
        try:
            out["gpu_temp_c"] = n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU)
        except Exception:
            pass
        try:
            out["gpu_util_pct"] = n.nvmlDeviceGetUtilizationRates(h).gpu
        except Exception:
            pass
        return out


def system_snapshot() -> dict:
    vm = psutil.virtual_memory()
    return {
        "ram_used_mb": round((vm.total - vm.available) / MB),
        "ram_total_mb": round(vm.total / MB),
        "ram_available_mb": round(vm.available / MB),
        "cpu_pct": psutil.cpu_percent(interval=None),
    }
