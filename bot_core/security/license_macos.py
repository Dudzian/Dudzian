"""Read only the Data Protection Keychain without authentication UI."""

from contextlib import ExitStack
from ctypes import (
    CDLL,
    POINTER,
    addressof,
    byref,
    c_char,
    c_char_p,
    c_int32,
    c_long,
    c_uint32,
    c_ulong,
    c_void_p,
    string_at,
)
from typing import Any


_UTF8 = 0x08000100


def _function(library: CDLL, name: str, result: Any, *arguments: Any) -> Any:
    # CDLL indexing creates a fresh callable. Leave the writer's bindings alone.
    function = library[name]
    function.argtypes = arguments
    function.restype = result
    return function


class _KeychainAPI:
    def __init__(self, security: CDLL, core: CDLL) -> None:
        self._security = security
        self.true = c_void_p.in_dll(core, "kCFBooleanTrue")
        self.key_callbacks = addressof(c_char.in_dll(core, "kCFTypeDictionaryKeyCallBacks"))
        self.value_callbacks = addressof(c_char.in_dll(core, "kCFTypeDictionaryValueCallBacks"))
        self.string = _function(
            core, "CFStringCreateWithCString", c_void_p, c_void_p, c_char_p, c_uint32
        )
        self.dictionary = _function(
            core,
            "CFDictionaryCreate",
            c_void_p,
            c_void_p,
            POINTER(c_void_p),
            POINTER(c_void_p),
            c_long,
            c_void_p,
            c_void_p,
        )
        self.copy_matching = _function(
            security, "SecItemCopyMatching", c_int32, c_void_p, POINTER(c_void_p)
        )
        self.type_id = _function(core, "CFGetTypeID", c_ulong, c_void_p)
        self.data_type_id = _function(core, "CFDataGetTypeID", c_ulong)
        self.data_length = _function(core, "CFDataGetLength", c_long, c_void_p)
        self.data_bytes = _function(core, "CFDataGetBytePtr", c_void_p, c_void_p)
        self.release = _function(core, "CFRelease", None, c_void_p)

    def constant(self, name: str) -> c_void_p:
        return c_void_p.in_dll(self._security, name)


def _native_api() -> _KeychainAPI:
    return _KeychainAPI(
        CDLL("/System/Library/Frameworks/Security.framework/Security"),
        CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"),
    )


def read_macos_password(service: str, username: str) -> object:
    # The file-based SecItem route can ignore the authentication-UI policy.
    # Require explicit Data Protection selection before submitting any query.
    try:
        api = _native_api()
        keys = tuple(
            api.constant(name)
            for name in (
                "kSecClass",
                "kSecMatchLimit",
                "kSecAttrService",
                "kSecAttrAccount",
                "kSecReturnData",
                "kSecUseAuthenticationUI",
                "kSecUseDataProtectionKeychain",
            )
        )
        item_class = api.constant("kSecClassGenericPassword")
        one = api.constant("kSecMatchLimitOne")
        fail_ui = api.constant("kSecUseAuthenticationUIFail")
    except (AttributeError, ValueError, OSError):
        return None
    if not all((*keys, item_class, one, fail_ui, api.true)):
        return None

    with ExitStack() as resources:
        service_ref = api.string(None, service.encode("utf-8"), _UTF8)
        if not service_ref:
            return None
        resources.callback(api.release, service_ref)
        account_ref = api.string(None, username.encode("utf-8"), _UTF8)
        if not account_ref:
            return None
        resources.callback(api.release, account_ref)

        refs = c_void_p * len(keys)
        query = api.dictionary(
            None,
            refs(*keys),
            refs(item_class, one, service_ref, account_ref, api.true, fail_ui, api.true),
            len(keys),
            api.key_callbacks,
            api.value_callbacks,
        )
        if not query:
            return None
        resources.callback(api.release, query)

        result = c_void_p()
        status = api.copy_matching(query, byref(result))
        if result:
            resources.callback(api.release, result)
        if status != 0:
            return None
        if not result or api.type_id(result) != api.data_type_id():
            return b""
        length = api.data_length(result)
        data = api.data_bytes(result)
        if length <= 0 or not data:
            return b""
        return string_at(data, length).decode("utf-8")
    return None
