import ctypes
import os

import pytest

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows AppContainer")


@pytest.mark.parametrize("existing", [False, True])
def test_profile_attribute_grants_no_capabilities_and_frees_sid(monkeypatch, existing):
    from tab_refiner import windows_sandbox as sandbox

    pointer = 42
    released = []

    def set_sid(output):
        ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = pointer

    def create(name, _display, _description, capabilities, count, output):
        assert name == sandbox.APP_CONTAINER_NAME
        assert capabilities is None and count == 0
        if existing:
            return sandbox.HRESULT_ALREADY_EXISTS
        set_sid(output)
        return 0

    def derive(name, output):
        assert existing and name == sandbox.APP_CONTAINER_NAME
        set_sid(output)
        return 0

    monkeypatch.setattr(sandbox, "_create_profile", create)
    monkeypatch.setattr(sandbox, "_derive_sid", derive)
    monkeypatch.setattr(sandbox, "_free_sid", lambda sid: released.append(sid.value))
    with (
        pytest.raises(RuntimeError, match="launch interrupted"),
        sandbox.appcontainer_attribute() as (number, value),
    ):
        assert number == sandbox.PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES
        assert value.app_container_sid == pointer
        assert value.capabilities is None and value.capability_count == value.reserved == 0
        assert not released
        raise RuntimeError("launch interrupted")
    assert released == [pointer]


def test_unavailable_profile_prevents_launch(monkeypatch):
    from tab_refiner import windows_sandbox as sandbox

    monkeypatch.setattr(sandbox, "_create_profile", lambda *_: 0x80070005)
    monkeypatch.setattr(sandbox, "_derive_sid", lambda *_: pytest.fail("Unexpected SID derivation"))
    with pytest.raises(OSError, match="0x80070005"), sandbox.appcontainer_attribute():
        pytest.fail("Decoder would be launched without an AppContainer")
