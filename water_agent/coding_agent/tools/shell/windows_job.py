"""Windows 子进程组，仅在 Windows 上导入。"""
import ctypes
from ctypes import wintypes

CREATE_SUSPENDED = 0x00000004
_TH32CS_SNAPTHREAD = 0x00000004
_THREAD_SUSPEND_RESUME = 0x0002


class _ThreadEntry(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ThreadID", wintypes.DWORD),
        ("th32OwnerProcessID", wintypes.DWORD),
        ("tpBasePri", wintypes.LONG),
        ("tpDeltaPri", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
    ]


_kernel = ctypes.WinDLL("kernel32", use_last_error=True)
_create = _kernel.CreateJobObjectW
_create.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
_create.restype = wintypes.HANDLE
_open = _kernel.OpenProcess
_open.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
_open.restype = wintypes.HANDLE
_assign = _kernel.AssignProcessToJobObject
_assign.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
_assign.restype = wintypes.BOOL
_terminate = _kernel.TerminateJobObject
_terminate.argtypes = (wintypes.HANDLE, wintypes.UINT)
_terminate.restype = wintypes.BOOL
_close = _kernel.CloseHandle
_close.argtypes = (wintypes.HANDLE,)
_close.restype = wintypes.BOOL
_snapshot = _kernel.CreateToolhelp32Snapshot
_snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
_snapshot.restype = wintypes.HANDLE
_first = _kernel.Thread32First
_next = _kernel.Thread32Next
for _enumerate in (_first, _next):
    _enumerate.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ThreadEntry))
    _enumerate.restype = wintypes.BOOL
_open_thread = _kernel.OpenThread
_open_thread.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
_open_thread.restype = wintypes.HANDLE
_resume = _kernel.ResumeThread
_resume.argtypes = (wintypes.HANDLE,)
_resume.restype = wintypes.DWORD


def resume_shell(pid: int) -> None:
    """仅恢复刚以 CREATE_SUSPENDED 创建的 Shell 主线程。"""
    # asyncio 只提供 PID，需重新取得新进程的主线程句柄。
    snapshot = _snapshot(_TH32CS_SNAPTHREAD, 0)
    if snapshot == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = _ThreadEntry()
        entry.dwSize = ctypes.sizeof(entry)
        found = _first(snapshot, ctypes.byref(entry))
        while found and entry.th32OwnerProcessID != pid:
            found = _next(snapshot, ctypes.byref(entry))
        if not found:
            raise ProcessLookupError(f"Shell thread not found for PID {pid}")
        thread = _open_thread(_THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
        if not thread:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if _resume(thread) == 0xFFFFFFFF:
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            _close(thread)
    finally:
        _close(snapshot)


class WindowsJob:
    def __init__(self, pid: int):
        # AssignProcessToJobObject 需要 PROCESS_SET_QUOTA 和 PROCESS_TERMINATE。
        process = _open(0x0100 | 0x0001, False, pid)
        if not process:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            self.handle = _create(None, None)
            if not self.handle:
                raise ctypes.WinError(ctypes.get_last_error())
            if not _assign(self.handle, process):
                error = ctypes.WinError(ctypes.get_last_error())
                self.close()
                raise error
        finally:
            _close(process)

    def terminate(self) -> None:
        if not _terminate(self.handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if self.handle:
            _close(self.handle)
            self.handle = None
