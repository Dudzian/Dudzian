from datetime import date
import sys
from unittest.mock import Mock

from nacl.signing import SigningKey
import pytest

from bot_core.security import fingerprint, license_keyring, ui_bridge
from bot_core.security.license_service import LicenseStateTamperedError
from tests.test_security_3280_iteration4_history import service_for
from tests.test_security_license import _sample_payload, _write_license_bundle


@pytest.mark.parametrize("malformation", ["integer-limit", "nesting-limit"])
@pytest.mark.parametrize("entry", ["service", "qt"])
def test_parser_error_refuses_available_credential(tmp_path, monkeypatch, malformation, entry):
    secret = bytes(range(48))
    monkeypatch.setattr(fingerprint, "get_local_fingerprint", lambda: "synthetic-parser-device")
    monkeypatch.setattr(fingerprint, "_load_secret_from_keyring", lambda: secret)
    monkeypatch.setattr(fingerprint, "_store_secret_in_keyring", Mock(return_value=False))
    key = SigningKey.generate()
    service = service_for(tmp_path, key.verify_key.encode().hex(), date(2025, 7, 4))
    bundle = tmp_path / "diagnostic.lic"
    _write_license_bundle(bundle, _sample_payload(1, "2025-07-01"), key)
    service.load_from_file(bundle)
    assert (tmp_path / "binding.key").is_file()

    if malformation == "integer-limit":
        limit = sys.int_info.str_digits_check_threshold
        record = '{"extra":' + "7" * (limit + 1) + "}"
        cause = ValueError
    else:
        depth = 12_000
        record = "[" * depth + "0" + "]" * depth
        cause = RecursionError
    lookup = Mock(return_value=record)
    disk = Mock(side_effect=AssertionError("invalid keyring record reached fallback"))
    writer = Mock(side_effect=AssertionError("diagnostic attempted to write a secret"))
    monkeypatch.setattr(license_keyring, "read_existing_password", lookup)
    monkeypatch.setattr(fingerprint, "_decrypt_license_secret", disk)
    monkeypatch.setattr(fingerprint, "_write_encrypted_secret", writer)
    monkeypatch.setattr(ui_bridge, "LicenseService", lambda: service)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    original_limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(sys.int_info.str_digits_check_threshold)
    try:
        if entry == "service":
            with pytest.raises(LicenseStateTamperedError) as refusal:
                service.load_from_file(bundle, persist=False)
            error = refusal.value.__cause__
            assert isinstance(error, fingerprint.FingerprintError)
            assert type(error.__cause__) is cause
        else:
            assert ui_bridge._read_license_summary(bundle)["status"] == "invalid"
    finally:
        sys.set_int_max_str_digits(original_limit)
    lookup.assert_called_once()
    disk.assert_not_called()
    writer.assert_not_called()
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
