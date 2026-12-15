"""Timing hygiene for wall-clock comparisons on hybrid CPUs (Windows).

Windows 11 applies power throttling (EcoQoS) to background processes on hybrid
CPUs and moves their threads to efficiency cores after a few seconds, which
roughly halves the measured throughput. `high_performance_process` opts the
calling process out of execution-speed throttling and raises its priority
class; it changes no system setting and is a no-op on other platforms.
"""
from __future__ import annotations

import ctypes
import sys


def high_performance_process() -> bool:
    if sys.platform != "win32":
        return False
    import ctypes.wintypes as wt

    class _State(ctypes.Structure):
        _fields_ = [("Version", wt.ULONG), ("ControlMask", wt.ULONG),
                    ("StateMask", wt.ULONG)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wt.HANDLE
    k32.SetProcessInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k32.SetProcessInformation.restype = wt.BOOL
    k32.SetPriorityClass.argtypes = [wt.HANDLE, wt.DWORD]
    k32.SetPriorityClass.restype = wt.BOOL
    process_power_throttling = 4            # PROCESS_INFORMATION_CLASS
    execution_speed = 0x1                   # PROCESS_POWER_THROTTLING_EXECUTION_SPEED
    state = _State(1, execution_speed, 0)   # control the bit, state = off
    handle = k32.GetCurrentProcess()
    ok_throttle = k32.SetProcessInformation(handle, process_power_throttling,
                                            ctypes.byref(state), ctypes.sizeof(state))
    ok_priority = k32.SetPriorityClass(handle, 0x00000080)   # HIGH_PRIORITY_CLASS
    return bool(ok_throttle) and bool(ok_priority)
