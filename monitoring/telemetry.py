"""Lightweight CPU and GPU telemetry sampler for Linux and Windows NVIDIA environments."""

import csv
import ctypes
import os
import subprocess
import threading
import time
from typing import Optional

if os.name == "nt":
    from ctypes import wintypes

    class _FILETIME(ctypes.Structure):
        _fields_ = [
            ("dwLowDateTime", wintypes.DWORD),
            ("dwHighDateTime", wintypes.DWORD),
        ]

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    def _ft_to_int(ft: _FILETIME) -> int:
        return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

    class _PROCESSENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_char * 260),
        ]

    def _resolve_target_pid(pid: int) -> int:
        """Follow venv launcher stub processes on Windows to the actual child Python PID."""
        TH32CS_SNAPPROCESS = 0x00000002
        kernel32 = ctypes.windll.kernel32
        snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if snap == wintypes.HANDLE(-1).value:
            return pid

        children = {}
        try:
            entry = _PROCESSENTRY32()
            entry.dwSize = ctypes.sizeof(entry)
            if kernel32.Process32First(snap, ctypes.byref(entry)):
                while True:
                    children.setdefault(entry.th32ParentProcessID, []).append(entry.th32ProcessID)
                    if not kernel32.Process32Next(snap, ctypes.byref(entry)):
                        break
        finally:
            kernel32.CloseHandle(snap)

        cur = pid
        seen = {cur}
        while cur in children:
            next_pid = children[cur][0]
            if next_pid in seen:
                break
            seen.add(next_pid)
            cur = next_pid
        return cur

    class _WindowsStatsReader:
        """Reads system-wide CPU % and target-PID CPU % / RSS MB via Win32 APIs."""

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        PROCESS_VM_READ = 0x0010

        def __init__(self, pid: Optional[int] = None):
            self._pid = _resolve_target_pid(pid) if pid is not None else None
            self._kernel32 = ctypes.windll.kernel32
            self._psapi = ctypes.windll.psapi
            self._proc_handle = None
            if self._pid is not None:
                self._proc_handle = self._kernel32.OpenProcess(
                    self.PROCESS_QUERY_LIMITED_INFORMATION | self.PROCESS_VM_READ,
                    False,
                    self._pid,
                )
            self._prev_sys = self._read_sys_times()
            self._prev_proc = self._read_proc_times()
            self._prev_wall = time.perf_counter()
            self._cpu_count = os.cpu_count() or 1

        def _read_sys_times(self):
            idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
            if not self._kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
            ):
                return None
            return _ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user)

        def _read_proc_times(self):
            if not self._proc_handle:
                return None
            c, e, k, u = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
            if not self._kernel32.GetProcessTimes(
                self._proc_handle,
                ctypes.byref(c),
                ctypes.byref(e),
                ctypes.byref(k),
                ctypes.byref(u),
            ):
                return None
            return _ft_to_int(k) + _ft_to_int(u)

        def _read_proc_rss_mb(self) -> Optional[float]:
            if not self._proc_handle:
                return None
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            if not self._psapi.GetProcessMemoryInfo(
                self._proc_handle, ctypes.byref(pmc), pmc.cb
            ):
                return None
            return pmc.WorkingSetSize / (1024 * 1024)

        def sample(self):
            now_wall = time.perf_counter()
            dt_wall = max(now_wall - self._prev_wall, 1e-6)
            self._prev_wall = now_wall

            sys_cpu_pct = None
            cur_sys = self._read_sys_times()
            if cur_sys and self._prev_sys:
                d_idle = cur_sys[0] - self._prev_sys[0]
                d_total = (cur_sys[1] - self._prev_sys[1]) + (cur_sys[2] - self._prev_sys[2])
                if d_total > 0:
                    sys_cpu_pct = max(0.0, min(100.0, (1.0 - d_idle / d_total) * 100.0))
            self._prev_sys = cur_sys

            proc_cpu_pct = None
            cur_proc = self._read_proc_times()
            if cur_proc is not None and self._prev_proc is not None:
                # Windows FILETIME is in 100-nanosecond ticks.
                d_proc_sec = (cur_proc - self._prev_proc) * 1e-7
                proc_cpu_pct = max(0.0, (d_proc_sec / (dt_wall * self._cpu_count)) * 100.0)
            self._prev_proc = cur_proc

            proc_rss_mb = self._read_proc_rss_mb()
            return sys_cpu_pct, proc_cpu_pct, proc_rss_mb

        def close(self):
            if self._proc_handle:
                self._kernel32.CloseHandle(self._proc_handle)
                self._proc_handle = None


class _LinuxStatsReader:
    """Reads system-wide CPU % and target-PID CPU % / RSS MB via Linux /proc."""

    def __init__(self, pid: Optional[int] = None):
        self._pid = pid
        self._clk_tck = float(os.sysconf("SC_CLK_TCK"))
        self._cpu_count = os.cpu_count() or 1
        self._prev_sys = self._read_sys_times()
        self._prev_proc = self._read_proc_times()
        self._prev_wall = time.perf_counter()

    def _target_pids(self) -> list[int]:
        if self._pid is None:
            return []
        pids = [self._pid]
        try:
            children_path = f"/proc/{self._pid}/task/{self._pid}/children"
            if os.path.isfile(children_path):
                with open(children_path, "r") as f:
                    for tok in f.read().split():
                        if tok.isdigit():
                            pids.append(int(tok))
        except OSError:
            pass
        return pids

    def _read_sys_times(self):
        try:
            with open("/proc/stat", "r") as f:
                line = f.readline()
            parts = line.split()
            if not parts or parts[0] != "cpu":
                return None
            vals = [int(v) for v in parts[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            return idle, total
        except OSError:
            return None

    def _read_proc_times(self):
        pids = self._target_pids()
        if not pids:
            return None
        total_ticks = 0
        found = False
        for p in pids:
            try:
                with open(f"/proc/{p}/stat", "r") as f:
                    raw = f.read()
                rparen = raw.rfind(")")
                if rparen == -1:
                    continue
                fields = raw[rparen + 2 :].split()
                if len(fields) > 12:
                    total_ticks += int(fields[11]) + int(fields[12])
                    found = True
            except OSError:
                continue
        return total_ticks if found else None

    def _read_proc_rss_mb(self) -> Optional[float]:
        pids = self._target_pids()
        if not pids:
            return None
        total_kb = 0
        found = False
        for p in pids:
            try:
                with open(f"/proc/{p}/status", "r") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            parts = line.split()
                            if len(parts) >= 2:
                                total_kb += int(parts[1])
                                found = True
                            break
            except OSError:
                continue
        return (total_kb / 1024.0) if found else None

    def sample(self):
        now_wall = time.perf_counter()
        dt_wall = max(now_wall - self._prev_wall, 1e-6)
        self._prev_wall = now_wall

        sys_cpu_pct = None
        cur_sys = self._read_sys_times()
        if cur_sys and self._prev_sys:
            d_idle = cur_sys[0] - self._prev_sys[0]
            d_total = cur_sys[1] - self._prev_sys[1]
            if d_total > 0:
                sys_cpu_pct = max(0.0, min(100.0, (1.0 - d_idle / d_total) * 100.0))
        self._prev_sys = cur_sys

        proc_cpu_pct = None
        cur_proc = self._read_proc_times()
        if cur_proc is not None and self._prev_proc is not None:
            d_proc_sec = (cur_proc - self._prev_proc) / self._clk_tck
            proc_cpu_pct = max(0.0, (d_proc_sec / (dt_wall * self._cpu_count)) * 100.0)
        self._prev_proc = cur_proc

        proc_rss_mb = self._read_proc_rss_mb()
        return sys_cpu_pct, proc_cpu_pct, proc_rss_mb

    def close(self):
        pass


class TelemetryCollector:
    """Streams nvidia-smi GPU metrics and pairs them with CPU/memory snapshots."""

    GPU_FIELDS = (
        "utilization.gpu,"
        "utilization.memory,"
        "memory.used,"
        "memory.total,"
        "clocks.current.graphics,"
        "power.draw,"
        "pstate,"
        "temperature.gpu"
    )

    def __init__(self, output_csv: str, interval_ms: int = 250, pid: Optional[int] = None):
        self.output_csv = output_csv
        self.interval_ms = interval_ms
        self.pid = pid
        self.rows = []
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        if os.name == "nt":
            self._cpu_reader = _WindowsStatsReader(pid=pid)
        elif os.path.isdir("/proc"):
            self._cpu_reader = _LinuxStatsReader(pid=pid)
        else:
            self._cpu_reader = None

    def start(self):
        os.makedirs(os.path.dirname(self.output_csv) or ".", exist_ok=True)
        cmd = [
            "nvidia-smi",
            f"--query-gpu={self.GPU_FIELDS}",
            "--format=csv,noheader,nounits",
            "-lms",
            str(self.interval_ms),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self):
        assert self._proc and self._proc.stdout
        t_start = time.perf_counter()
        for line in self._proc.stdout:
            if self._stop_event.is_set():
                break
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 8:
                continue

            sys_cpu, proc_cpu, proc_rss = (
                self._cpu_reader.sample() if self._cpu_reader else (None, None, None)
            )
            self.rows.append({
                "elapsed_s": round(time.perf_counter() - t_start, 3),
                "gpu_util_pct": _to_float(parts[0]),
                "gpu_mem_util_pct": _to_float(parts[1]),
                "gpu_mem_used_mb": _to_float(parts[2]),
                "gpu_mem_total_mb": _to_float(parts[3]),
                "gpu_clock_mhz": _to_float(parts[4]),
                "gpu_power_w": _to_float(parts[5]),
                "gpu_pstate": parts[6],
                "gpu_temp_c": _to_float(parts[7]),
                "sys_cpu_pct": round(sys_cpu, 2) if sys_cpu is not None else "",
                "proc_cpu_pct": round(proc_cpu, 2) if proc_cpu is not None else "",
                "proc_rss_mb": round(proc_rss, 2) if proc_rss is not None else "",
            })

    def stop(self):
        self._stop_event.set()
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=3)
        if self._cpu_reader:
            self._cpu_reader.close()
        self._write_csv()

    def _write_csv(self):
        fieldnames = [
            "elapsed_s",
            "gpu_util_pct",
            "gpu_mem_util_pct",
            "gpu_mem_used_mb",
            "gpu_mem_total_mb",
            "gpu_clock_mhz",
            "gpu_power_w",
            "gpu_pstate",
            "gpu_temp_c",
            "sys_cpu_pct",
            "proc_cpu_pct",
            "proc_rss_mb",
        ]
        with open(self.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)


def _to_float(value: str):
    try:
        return float(value)
    except ValueError:
        return ""
