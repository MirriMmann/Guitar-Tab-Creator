"""Per-user AppContainer identity for Windows media decoder processes."""

import ctypes
from contextlib import contextmanager
from ctypes import wintypes

APP_CONTAINER_NAME = "MirriMmann.GuitarTabRefiner.Media"
PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES = 0x00020009
HRESULT_ALREADY_EXISTS = 0x800700B7


class _SecurityCapabilities(ctypes.Structure):
    _fields_ = [
        ("app_container_sid", ctypes.c_void_p),
        ("capabilities", ctypes.c_void_p),
        ("capability_count", wintypes.DWORD),
        ("reserved", wintypes.DWORD),
    ]


_userenv = ctypes.WinDLL("userenv")
_advapi32 = ctypes.WinDLL("advapi32")

_create_profile = _userenv.CreateAppContainerProfile
_create_profile.argtypes = (
    wintypes.LPCWSTR,
    wintypes.LPCWSTR,
    wintypes.LPCWSTR,
    ctypes.c_void_p,
    wintypes.DWORD,
    ctypes.POINTER(ctypes.c_void_p),
)
_create_profile.restype = ctypes.c_long

_derive_sid = _userenv.DeriveAppContainerSidFromAppContainerName
_derive_sid.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p))
_derive_sid.restype = ctypes.c_long

_free_sid = _advapi32.FreeSid
_free_sid.argtypes = (ctypes.c_void_p,)
_free_sid.restype = ctypes.c_void_p


@contextmanager
def appcontainer_attribute():
    """Keep a capability-free SECURITY_CAPABILITIES and the owning SID alive through launch."""
    sid = ctypes.c_void_p()
    status = _create_profile(
        APP_CONTAINER_NAME,
        "Guitar Tab Refiner media",
        "Local media decoder isolation",
        None,
        0,
        ctypes.byref(sid),
    )
    if status & 0xFFFFFFFF == HRESULT_ALREADY_EXISTS:
        status = _derive_sid(APP_CONTAINER_NAME, ctypes.byref(sid))
    if status != 0 or not sid.value:
        raise OSError(f"Windows AppContainer profile creation failed (HRESULT 0x{status & 0xFFFFFFFF:08X})")
    try:
        capabilities = _SecurityCapabilities(app_container_sid=sid.value)
        yield PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, capabilities
    finally:
        _free_sid(sid)
