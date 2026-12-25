"""Start Windows decoders with an OS resource limit applied at process creation."""

import _winapi
import ctypes
import msvcrt
import os
import subprocess
from contextlib import ExitStack, contextmanager
from ctypes import wintypes
from math import ceil
from pathlib import Path

SIZE_T = ctypes.c_size_t
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x0008
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x0200
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
PROC_THREAD_ATTRIBUTE_JOB_LIST = 0x0002000D
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
CREATE_UNICODE_ENVIRONMENT = 0x00000400
STARTF_USESTDHANDLES = 0x0100


class _BasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", SIZE_T),
        ("MaximumWorkingSetSize", SIZE_T),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", SIZE_T),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimitInformation),
        ("IoInfo", ctypes.c_ulonglong * 6),  # IO_COUNTERS contains six ULONGLONG fields.
        ("ProcessMemoryLimit", SIZE_T),
        ("JobMemoryLimit", SIZE_T),
        ("PeakProcessMemoryUsed", SIZE_T),
        ("PeakJobMemoryUsed", SIZE_T),
    ]


class _StartupInfo(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        ("dwX", wintypes.DWORD),
        ("dwY", wintypes.DWORD),
        ("dwXSize", wintypes.DWORD),
        ("dwYSize", wintypes.DWORD),
        ("dwXCountChars", wintypes.DWORD),
        ("dwYCountChars", wintypes.DWORD),
        ("dwFillAttribute", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", wintypes.LPBYTE),
        ("hStdInput", wintypes.HANDLE),
        ("hStdOutput", wintypes.HANDLE),
        ("hStdError", wintypes.HANDLE),
    ]


class _StartupInfoEx(ctypes.Structure):
    _fields_ = [("StartupInfo", _StartupInfo), ("lpAttributeList", ctypes.c_void_p)]


class _ProcessInformation(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE),
        ("hThread", wintypes.HANDLE),
        ("dwProcessId", wintypes.DWORD),
        ("dwThreadId", wintypes.DWORD),
    ]


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


def _bind(name, result_type, *parameter_types):
    function = getattr(_kernel32, name)
    function.restype = result_type
    function.argtypes = parameter_types
    return function


_create_job = _bind("CreateJobObjectW", wintypes.HANDLE, ctypes.c_void_p, wintypes.LPCWSTR)
_set_job_information = _bind(
    "SetInformationJobObject", wintypes.BOOL, wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
)
_init_attributes = _bind(
    "InitializeProcThreadAttributeList",
    wintypes.BOOL,
    ctypes.c_void_p,
    wintypes.DWORD,
    wintypes.DWORD,
    ctypes.POINTER(SIZE_T),
)
_update_attribute = _bind(
    "UpdateProcThreadAttribute",
    wintypes.BOOL,
    ctypes.c_void_p,
    wintypes.DWORD,
    SIZE_T,
    ctypes.c_void_p,
    SIZE_T,
    ctypes.c_void_p,
    ctypes.POINTER(SIZE_T),
)
_delete_attributes = _bind("DeleteProcThreadAttributeList", None, ctypes.c_void_p)
_create_process = _bind(
    "CreateProcessW",
    wintypes.BOOL,
    wintypes.LPCWSTR,
    wintypes.LPWSTR,
    ctypes.c_void_p,
    ctypes.c_void_p,
    wintypes.BOOL,
    wintypes.DWORD,
    ctypes.c_void_p,
    wintypes.LPCWSTR,
    ctypes.POINTER(_StartupInfoEx),
    ctypes.POINTER(_ProcessInformation),
)


def _checked(result):
    if not result:
        raise ctypes.WinError(ctypes.get_last_error())
    return result


def _set_limits(job, commit_limit):
    limits = _ExtendedLimitInformation(JobMemoryLimit=commit_limit)
    limits.BasicLimitInformation.LimitFlags = (
        JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    )
    limits.BasicLimitInformation.ActiveProcessLimit = 1
    _checked(
        _set_job_information(
            job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)
        )
    )


def _output_pipe(streams, launch):
    read_fd, write_fd = os.pipe()
    streams.callback(os.close, read_fd)
    launch.callback(os.close, write_fd)
    return streams.enter_context(os.fdopen(read_fd, "rb", closefd=False)), msvcrt.get_osfhandle(write_fd)


def _launch(args, cwd, handles, job, sandbox=None):
    inherited = (wintypes.HANDLE * len(handles))(*handles)
    jobs = (wintypes.HANDLE * 1)(job)
    values = [(PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited), (PROC_THREAD_ATTRIBUTE_JOB_LIST, jobs)]
    executable, environment = None, None
    flags = EXTENDED_STARTUPINFO_PRESENT | subprocess.CREATE_NO_WINDOW
    if sandbox is not None:
        values.append(sandbox)
        executable = str(Path(args[0]).resolve(strict=True))
        cwd = Path(executable).parent
        windows = os.environ["SystemRoot"]
        # Windows uses these standard paths to initialize and redirect its per-profile folders.
        allowed = ("APPDATA", "LOCALAPPDATA", "SystemDrive", "TEMP", "TMP", "USERPROFILE")
        paths = {name: os.environ[name] for name in allowed if name in os.environ}
        paths.update(PATH=str(Path(windows) / "System32"), SystemRoot=windows, WINDIR=windows)
        environment = ctypes.create_unicode_buffer(
            "".join(f"{key}={paths[key]}\0" for key in sorted(paths, key=str.casefold))
        )
        flags |= CREATE_UNICODE_ENVIRONMENT
    attributes_size = SIZE_T()
    # The first call reports the buffer size.
    _init_attributes(None, len(values), 0, ctypes.byref(attributes_size))
    _checked(attributes_size.value)
    attributes = ctypes.create_string_buffer(attributes_size.value)
    _checked(_init_attributes(attributes, len(values), 0, ctypes.byref(attributes_size)))
    try:
        for attribute, value in values:
            _checked(
                _update_attribute(
                    attributes, 0, attribute, ctypes.byref(value), ctypes.sizeof(value), None, None
                )
            )
        info = _StartupInfoEx()
        info.StartupInfo.cb = ctypes.sizeof(info)
        info.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        info.StartupInfo.hStdInput, info.StartupInfo.hStdOutput, info.StartupInfo.hStdError = handles[:3]
        info.lpAttributeList = ctypes.cast(attributes, ctypes.c_void_p)
        command = ctypes.create_unicode_buffer(subprocess.list2cmdline(args))
        child = _ProcessInformation()
        _checked(
            _create_process(
                executable,
                command,
                None,
                None,
                True,
                flags,
                environment,
                os.fsdecode(cwd) if cwd is not None else None,
                ctypes.byref(info),
                ctypes.byref(child),
            )
        )
    finally:
        _delete_attributes(attributes)
    _winapi.CloseHandle(child.hThread)
    return child.hProcess


class _RunningProcess:
    def __init__(self, handle, args, stdout, stderr, job_lifetime):
        self.handle = handle
        self.args = args
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = None
        self._job_lifetime = job_lifetime

    def poll(self):
        if self.returncode is None and _winapi.WaitForSingleObject(self.handle, 0) == _winapi.WAIT_OBJECT_0:
            self.returncode = _winapi.GetExitCodeProcess(self.handle)
        return self.returncode

    def wait(self, timeout=None):
        delay = _winapi.INFINITE if timeout is None else ceil(timeout * 1000)
        if _winapi.WaitForSingleObject(self.handle, delay) == _winapi.WAIT_TIMEOUT:
            raise subprocess.TimeoutExpired(self.args, timeout)
        self.returncode = _winapi.GetExitCodeProcess(self.handle)
        return self.returncode

    def terminate(self):
        self._job_lifetime.close()

    kill = terminate

    def close(self):
        try:
            self.wait()
        finally:
            _winapi.CloseHandle(self.handle)


@contextmanager
def start_in_job(args, *, input_file, cwd, commit_limit, output_file=None, extra_files=()):
    """Inherit standard handles and declared inputs. The parent owns the job handle."""
    # Close the job before waiting on the child and closing the pipe readers.
    with ExitStack() as streams, ExitStack() as job_lifetime:
        try:
            job = _checked(_create_job(None, None))
            job_lifetime.callback(_winapi.CloseHandle, job)
            _set_limits(job, commit_limit)
            with ExitStack() as launch:
                if output_file is None:
                    stdout, child_stdout = _output_pipe(streams, launch)
                else:
                    stdout, child_stdout = None, msvcrt.get_osfhandle(output_file.fileno())
                stderr, child_stderr = _output_pipe(streams, launch)
                current = _winapi.GetCurrentProcess()
                inherited = []
                handles = (msvcrt.get_osfhandle(input_file.fileno()), child_stdout, child_stderr)
                for handle in (*handles, *(msvcrt.get_osfhandle(file.fileno()) for file in extra_files)):
                    duplicate = _winapi.DuplicateHandle(
                        current, handle, current, 0, True, _winapi.DUPLICATE_SAME_ACCESS
                    )
                    launch.callback(_winapi.CloseHandle, duplicate)
                    inherited.append(duplicate)
                child_args = [*args, *(str(handle) for handle in inherited[3:])]
                sandbox = None
                if os.environ.get("TAB_REFINER_DECODER_APPCONTAINER") == "1":
                    from .windows_sandbox import appcontainer_attribute

                    sandbox = launch.enter_context(appcontainer_attribute())
                process = _RunningProcess(
                    _launch(child_args, cwd, inherited, job, sandbox), args, stdout, stderr, job_lifetime
                )
                streams.callback(process.close)
        except OSError as exc:
            raise ValueError(f"Не удалось запустить медиадекодер с ограничениями Windows ({exc})") from exc
        yield process
