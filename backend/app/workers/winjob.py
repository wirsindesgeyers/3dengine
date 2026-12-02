"""Windows Job Objects: OS-enforced RAM ceiling + atomic process-tree kill.

Why a Job Object instead of just psutil:
- The memory limit is enforced by the kernel on *committed* memory. An allocation over
  the ceiling fails (Python raises MemoryError) instead of pushing the machine into swap.
- Every descendant the worker spawns (Blender, compilers, dataloader procs) is in the
  same job automatically, and TerminateJobObject kills them all at once.
- KILL_ON_JOB_CLOSE guarantees nothing survives once the orchestrator drops the handle,
  even if the orchestrator itself crashes.

On non-Windows platforms this module is a no-op and the manager falls back to psutil.
"""

from __future__ import annotations

import ctypes
import sys

IS_WINDOWS = sys.platform == "win32"

_JobObjectExtendedLimitInformation = 9
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100

if IS_WINDOWS:
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            (n, ctypes.c_ulonglong)
            for n in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )
        ]

    class _BASIC_LIMIT(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _EXTENDED_LIMIT(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BASIC_LIMIT),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    _k32.SetInformationJobObject.restype = wintypes.BOOL
    _k32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _k32.QueryInformationJobObject.restype = wintypes.BOOL
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _k32.AssignProcessToJobObject.restype = wintypes.BOOL
    _k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _k32.TerminateJobObject.restype = wintypes.BOOL
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.CloseHandle.restype = wintypes.BOOL


def _check(ok: object, what: str) -> None:
    if not ok:
        raise OSError(ctypes.get_last_error(), f"{what} failed (WinError {ctypes.get_last_error()})")


class WorkerJob:
    """One Job Object per worker run. Use as a context manager or call close()."""

    def __init__(self, memory_limit_mb: int | None) -> None:
        self.memory_limit_mb = memory_limit_mb
        self._handle = None
        if not IS_WINDOWS:
            return
        handle = _k32.CreateJobObjectW(None, None)
        _check(handle, "CreateJobObjectW")
        self._handle = handle

        info = _EXTENDED_LIMIT()
        flags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | _JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
        if memory_limit_mb:
            flags |= _JOB_OBJECT_LIMIT_JOB_MEMORY
            info.JobMemoryLimit = memory_limit_mb * 1024 * 1024
        info.BasicLimitInformation.LimitFlags = flags
        _check(
            _k32.SetInformationJobObject(
                handle, _JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
            ),
            "SetInformationJobObject",
        )

    @property
    def active(self) -> bool:
        return self._handle is not None

    def assign(self, pid: int) -> None:
        if not self._handle:
            return
        proc = _k32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
        _check(proc, "OpenProcess")
        try:
            _check(_k32.AssignProcessToJobObject(self._handle, proc), "AssignProcessToJobObject")
        finally:
            _k32.CloseHandle(proc)

    def terminate(self, exit_code: int) -> None:
        """Kill every process in the job, atomically."""
        if self._handle:
            _k32.TerminateJobObject(self._handle, exit_code)

    def peak_memory_mb(self) -> float | None:
        if not self._handle:
            return None
        info = _EXTENDED_LIMIT()
        ok = _k32.QueryInformationJobObject(
            self._handle, _JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info), None
        )
        return info.PeakJobMemoryUsed / (1024 * 1024) if ok else None

    def close(self) -> None:
        """Closing the last handle kills any survivor (KILL_ON_JOB_CLOSE)."""
        if self._handle:
            _k32.CloseHandle(self._handle)
            self._handle = None

    def __enter__(self) -> "WorkerJob":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
