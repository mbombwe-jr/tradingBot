"""Work-around for MetaTrader5.initialize() failing with (-10005, 'IPC timeout') under Wine.

Under Wine the terminal keeps answering the package's status poll (opcode 0x6d) with
state 1 ("initializing") forever, so initialize() never returns. This hooks ReadFile in
the import table of the package's native extension and rewrites that one 12-byte reply
to state 2 ("ready"). Nothing on disk is modified.

Import this module BEFORE using MetaTrader5. Import-table slots are located by parsing
the loaded extension's PE headers, so no build-specific offsets are hardcoded.
Based on the approach in https://github.com/blueTheEnigma/wine-mt5-ipc-patch
"""
import ctypes
import os
import sys
from ctypes import wintypes

STATUS_OPCODE = 0x6D
STATE_INITIALIZING = 0x01
STATE_READY = 0x02

_keepalive = []


def _find_iat_slot(base, func_name):
    u16, u32, u64 = ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint64
    nt = base + u32.from_address(base + 0x3C).value
    opt = nt + 24
    if u16.from_address(opt).value != 0x20B:
        raise RuntimeError("only PE32+ (64-bit) extensions are supported")
    import_rva = u32.from_address(opt + 112 + 8).value
    desc = base + import_rva
    while u32.from_address(desc + 12).value:
        first_thunk = u32.from_address(desc + 16).value
        lookup = u32.from_address(desc).value or first_thunk
        i = 0
        while True:
            entry = u64.from_address(base + lookup + i * 8).value
            if entry == 0:
                break
            if not entry >> 63 and ctypes.string_at(base + (entry & 0x7FFFFFFF) + 2) == func_name:
                return base + first_thunk + i * 8
            i += 1
        desc += 20
    raise RuntimeError(f"{func_name!r} not found in import table")


def apply():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    kernel32.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    kernel32.VirtualProtect.restype = wintypes.BOOL

    import MetaTrader5._core as core

    base = kernel32.GetModuleHandleW(os.path.basename(core.__file__))
    if not base:
        raise RuntimeError("MetaTrader5 native module is not loaded")

    slot = _find_iat_slot(base, b"ReadFile")
    proto = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
    )
    real_read = proto(ctypes.c_uint64.from_address(slot).value)

    def read_file(handle, buf, count, nread, overlapped):
        ok = real_read(handle, buf, count, nread, overlapped)
        if ok and nread and nread.contents.value == 12:
            data = (ctypes.c_uint8 * 12).from_address(buf)
            if data[0] == STATUS_OPCODE and data[8] == STATE_INITIALIZING:
                data[8] = STATE_READY
        return ok

    hook = proto(read_file)
    _keepalive.append(hook)

    old = wintypes.DWORD()
    kernel32.VirtualProtect(slot, 8, 0x40, ctypes.byref(old))
    ctypes.c_uint64.from_address(slot).value = ctypes.cast(hook, ctypes.c_void_p).value
    kernel32.VirtualProtect(slot, 8, old.value, ctypes.byref(old))


try:
    apply()
except Exception as exc:
    sys.stderr.write(f"wine_ipc_patch: not applied: {exc}\n")
