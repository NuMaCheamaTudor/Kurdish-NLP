"""CPU, memory and GPU use of a process on macOS, without administrator rights."""

from __future__ import annotations

import ctypes
import os
import platform
import re
import subprocess
import threading
import time
from typing import Self


class _Usage(ctypes.Structure):
    """``rusage_info_v4`` from sys/resource.h."""

    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins",
            "wired_size", "resident_size", "phys_footprint", "start", "exit",
            "child_user", "child_system", "child_pkg_idle", "child_interrupt",
            "child_pageins", "child_elapsed", "bytes_read", "bytes_written",
            "qos_default", "qos_maintenance", "qos_background", "qos_utility",
            "qos_legacy", "qos_user_initiated", "qos_user_interactive", "billed_system",
            "serviced_system", "logical_writes", "lifetime_max_phys_footprint",
            "instructions", "cycles", "billed_energy", "serviced_energy",
            "interval_max_phys_footprint", "runnable_time",
        )
    ]  # fmt: skip


def footprint(pid: int | None = None) -> dict[str, float]:
    """Megabytes that macOS charges to a process, GPU buffers included.

    This is the *Memory* column of Activity Monitor. The resident size leaves out
    most memory that Metal uses.
    """
    if platform.system() != "Darwin":
        raise OSError("Only macOS reports the physical footprint")
    usage = _Usage()
    library = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    if library.proc_pid_rusage(pid or os.getpid(), 4, ctypes.byref(usage)):
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    return {
        "megabytes": usage.phys_footprint / 1e6,
        "peak_megabytes": usage.lifetime_max_phys_footprint / 1e6,
    }


def gpu_percent() -> float | None:
    """Load of the whole GPU, by all programs together, since the call before.

    The first value after a while is out of date. Use ``gpu_percent_now`` for one value.
    """
    found = subprocess.run(
        ["/usr/sbin/ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
        capture_output=True, text=True, check=False,
    ).stdout  # fmt: skip
    match = re.search(r'"Device Utilization %"=(\d+)', found)
    return float(match.group(1)) if match else None


def gpu_percent_now(seconds: float = 2.0) -> float | None:
    gpu_percent()
    time.sleep(seconds)
    return gpu_percent()


class Sampler:
    """Watches a process in the background: ``with Sampler(pid) as s: ...``"""

    def __init__(self, pid: int, every: float = 0.5) -> None:
        import psutil

        self.process, self.every = psutil.Process(pid), every
        self.rows: list[dict[str, float]] = []
        self._stop = threading.Event()

    def __enter__(self) -> Self:
        self.process.cpu_percent()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def _watch(self) -> None:
        import psutil

        psutil.cpu_percent()
        gpu_percent()
        while not self._stop.wait(self.every):
            self.rows.append(
                {
                    "cpu": self.process.cpu_percent(),
                    "system_cpu": psutil.cpu_percent() * (psutil.cpu_count() or 1),
                    "memory": footprint(self.process.pid)["megabytes"],
                    "gpu": gpu_percent() or 0.0,
                }
            )

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def summary(self) -> dict[str, float]:
        """Percent of one CPU core, percent of the GPU, and megabytes."""
        mean = lambda k: round(sum(r[k] for r in self.rows) / max(1, len(self.rows)), 1)
        peak = lambda k: round(max((r[k] for r in self.rows), default=0.0), 1)
        return {
            "samples": len(self.rows),
            "cpu_mean": mean("cpu"),
            "cpu_max": peak("cpu"),
            "other_programs_cpu_mean": round(mean("system_cpu") - mean("cpu"), 1),
            "gpu_mean": mean("gpu"),
            "gpu_max": peak("gpu"),
            "memory_mean_mb": mean("memory"),
            "memory_max_mb": peak("memory"),
        }


def machine() -> dict[str, object]:
    def ask(name: str) -> str:
        return subprocess.run(
            ["/usr/sbin/sysctl", "-n", name],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()

    return {
        "chip": ask("machdep.cpu.brand_string"),
        "cores": f"{ask('hw.perflevel0.physicalcpu')} performance, "
        f"{ask('hw.perflevel1.physicalcpu')} efficiency",
        "memory_gb": round(int(ask("hw.memsize") or 0) / 2**30),
        "macos": platform.mac_ver()[0],
        "date": time.strftime("%Y-%m-%d"),
    }
