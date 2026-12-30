import base64
from ctypes import (
    POINTER,
    c_char,
    c_char_p,
    c_int32,
    c_long,
    c_uint32,
    c_ulong,
    c_void_p,
    cast,
    create_string_buffer,
    addressof,
)
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from bot_core.security import license_keyring, license_macos, ui_bridge
from bot_core.security.license_service import LicenseStateTamperedError
from tests.security.test_license_diagnostic_keyring import signed_history as signed_history


@pytest.fixture
def security_api(monkeypatch):
    constants = {
        name: index
        for index, name in enumerate(
            (
                "kSecClass",
                "kSecMatchLimit",
                "kSecAttrService",
                "kSecAttrAccount",
                "kSecReturnData",
                "kSecUseAuthenticationUI",
                "kSecClassGenericPassword",
                "kSecMatchLimitOne",
                "kSecUseAuthenticationUIFail",
                "kSecUseDataProtectionKeychain",
            ),
            start=1,
        )
    }
    state = SimpleNamespace(
        status=0,
        result=27,
        data=b"synthetic-credential",
        missing=None,
        result_type=8,
        dictionary=26,
        strings=[16, 17],
    )

    def constant(name):
        if name == state.missing:
            raise ValueError("synthetic absent Security Framework constant")
        return c_void_p(constants[name])

    def dictionary(_, keys, values, count, key_callbacks, value_callbacks):
        query = dict(zip(keys, values, strict=True))
        assert query.get(constants["kSecUseDataProtectionKeychain"]) == 15, (
            "query does not exclude the file-based keychain"
        )
        assert len(keys) == len(values) == count == 7
        assert (
            query[constants["kSecUseAuthenticationUI"]] == constants["kSecUseAuthenticationUIFail"]
        )
        assert query[constants["kSecReturnData"]] == 15
        assert query[constants["kSecAttrService"]] == 16
        assert query[constants["kSecAttrAccount"]] == 17
        return state.dictionary

    def copy(query, result):
        assert query == 26
        cast(result, POINTER(c_void_p))[0] = c_void_p(state.result)
        return state.status

    def bytes_ref(result):
        state.buffer = create_string_buffer(state.data)
        return addressof(state.buffer)

    api = SimpleNamespace(
        constant=constant,
        true=c_void_p(15),
        string=Mock(side_effect=lambda *_: state.strings.pop(0)),
        key_callbacks=31,
        value_callbacks=32,
        dictionary=Mock(side_effect=dictionary),
        copy_matching=Mock(side_effect=copy),
        release=Mock(),
        type_id=Mock(side_effect=lambda _: state.result_type),
        data_type_id=lambda: 8,
        data_length=lambda _: len(state.data),
        data_bytes=Mock(side_effect=bytes_ref),
    )
    if hasattr(license_macos, "_native_api"):
        monkeypatch.setattr(license_macos, "_native_api", lambda: api)
        read = license_macos.read_macos_password
    else:
        # Drive the VIII implementation with the same Core Foundation contract.
        api.k_ = constant
        api.create_cf = api.string
        api.CFDictionaryCreate = api.dictionary
        api.SecItemCopyMatching = api.copy_matching
        api._found = SimpleNamespace(
            CFRelease=api.release,
            kCFTypeDictionaryKeyCallBacks=31,
            kCFTypeDictionaryValueCallBacks=32,
        )
        monkeypatch.setattr(license_macos, "_true_value", lambda _: api.true)

        def read(service, account):
            return license_macos.read_macos_password(api, service, account)

    return api, state, read


def test_read_mac_credential_uses_noninteractive_native_option(security_api):
    api, _, read = security_api
    assert read("service", "account") == "synthetic-credential"
    assert [call.args[1] for call in api.string.call_args_list] == [b"service", b"account"]
    assert api.data_bytes.call_args.args[0].value == 27
    releases = [call.args[0] for call in api.release.call_args_list]
    assert [releases[0].value, *releases[1:]] == [27, 26, 17, 16]


@pytest.mark.parametrize("status", [-25308, -25300, -128])
def test_mac_interaction_or_absence_is_an_unavailable_read(security_api, status):
    api, state, read = security_api
    state.status = status
    state.result = None
    assert read("service", "account") is None
    api.copy_matching.assert_called_once()
    api.data_bytes.assert_not_called()
    assert [call.args[0] for call in api.release.call_args_list] == [26, 17, 16]


def test_mac_without_noninteractive_policy_never_submits_query(security_api):
    api, state, read = security_api
    state.missing = "kSecUseAuthenticationUIFail"
    assert read("service", "account") is None
    api.dictionary.assert_not_called()
    api.copy_matching.assert_not_called()
    api.release.assert_not_called()


def test_mac_success_without_data_reports_an_invalid_record(security_api):
    api, state, read = security_api
    state.result = None
    assert read("service", "account") == b""
    api.data_bytes.assert_not_called()


def test_mac_without_data_protection_never_queries_file_keychain(security_api):
    api, state, read = security_api
    state.missing = "kSecUseDataProtectionKeychain"
    assert read("service", "account") is None
    api.copy_matching.assert_not_called()
    api.release.assert_not_called()


@pytest.mark.parametrize("stage", ["account", "dictionary", "decode", "wrong-cf-type"])
def test_mac_releases_only_owned_resources_on_error(security_api, stage):
    api, state, read = security_api
    if stage == "account":
        state.strings = [16, None]
        assert read("service", "account") is None
        expected = [16]
    elif stage == "dictionary":
        state.dictionary = None
        assert read("service", "account") is None
        expected = [17, 16]
    elif stage == "decode":
        state.data = bytes([255])
        with pytest.raises(UnicodeDecodeError):
            read("service", "account")
        expected = [27, 26, 17, 16]
    else:
        state.result_type = 12
        assert read("service", "account") == b""
        api.data_bytes.assert_not_called()
        expected = [27, 26, 17, 16]
    releases = [call.args[0] for call in api.release.call_args_list]
    assert [value.value if isinstance(value, c_void_p) else value for value in releases] == expected


def test_mac_native_declarations_use_darwin_types_without_modifying_shared_bindings(monkeypatch):
    class Library:
        def __init__(self):
            self.bound = {}
            self.shared = Mock()

        def __getitem__(self, name):
            self.bound[name] = Mock()
            return self.bound[name]

    security, core = Library(), Library()
    monkeypatch.setattr(c_void_p, "in_dll", lambda *_: c_void_p(15))
    monkeypatch.setattr(c_char, "in_dll", lambda *_: c_char())
    license_macos._KeychainAPI(security, core)
    expected = {
        "CFStringCreateWithCString": (c_void_p, (c_void_p, c_char_p, c_uint32)),
        "CFDictionaryCreate": (
            c_void_p,
            (c_void_p, POINTER(c_void_p), POINTER(c_void_p), c_long, c_void_p, c_void_p),
        ),
        "CFGetTypeID": (c_ulong, (c_void_p,)),
        "CFDataGetTypeID": (c_ulong, ()),
        "CFDataGetLength": (c_long, (c_void_p,)),
        "CFDataGetBytePtr": (c_void_p, (c_void_p,)),
        "CFRelease": (None, (c_void_p,)),
    }
    assert {name: (f.restype, f.argtypes) for name, f in core.bound.items()} == expected
    function = security.bound["SecItemCopyMatching"]
    assert (function.restype, function.argtypes) == (c_int32, (c_void_p, POINTER(c_void_p)))
    assert "argtypes" not in vars(core.shared) and "restype" not in vars(security.shared)


@pytest.mark.parametrize("state_name", ["unavailable", "valid", "invalid"])
def test_mac_selected_backend_preserves_history_contract(
    monkeypatch, tmp_path, security_api, signed_history, state_name
):
    core = pytest.importorskip("keyring.core")
    backend = pytest.importorskip("keyring.backends.macOS")
    _, state, _ = security_api
    forbidden = Mock(side_effect=AssertionError("interactive backend lookup"))
    monkeypatch.setattr(license_keyring, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(core, "_keyring_backend", backend.Keyring())
    monkeypatch.setattr(backend.Keyring, "get_password", forbidden)
    service, bundle, expected = signed_history
    monkeypatch.setattr(ui_bridge, "LicenseService", lambda: service)
    if state_name == "valid":
        state.data = base64.b64encode(bytes(range(48)))
        (tmp_path / "binding.key").unlink()
    elif state_name == "unavailable":
        state.missing = "kSecUseDataProtectionKeychain"
    else:
        state.data = b"[]"
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    if state_name == "invalid":
        with pytest.raises(LicenseStateTamperedError):
            service.load_from_file(bundle, persist=False)
    else:
        assert service.load_from_file(bundle, persist=False).payload_sha256 == expected
    forbidden.assert_not_called()
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
