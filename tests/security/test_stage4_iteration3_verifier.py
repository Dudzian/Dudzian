"""Verify the offline JSON contract with synthetic manifests and local fixture files."""

import hashlib
import json

import pytest

from bot_core.security.signing import build_hmac_signature
from scripts import check_update_integrity, local_orchestrator


@pytest.mark.parametrize("verifier", ["integrity", "orchestrator"])
@pytest.mark.parametrize("changed", ["key", "artifact"])
def test_failed_report_distinguishes_integrity_from_authenticity(
    tmp_path, monkeypatch, capsys, verifier, changed
):
    artifact = b"fixture payload"
    key = b"synthetic verifier fixture"
    manifest = {
        "version": "1",
        "platform": "linux",
        "runtime": "desktop",
        "artifacts": [
            {
                "path": "payload",
                "size": len(artifact),
                "sha384": hashlib.sha384(artifact).hexdigest(),
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({**manifest, "signature": build_hmac_signature(manifest, key=key)}),
        encoding="utf-8",
    )
    (tmp_path / "payload").write_bytes(b"fixture change!" if changed == "artifact" else artifact)
    key_file = tmp_path / "fixture.key"
    key_file.write_bytes(b"other synthetic fixture" if changed == "key" else key)
    if verifier == "integrity":
        assert check_update_integrity.main([str(tmp_path), "--hmac-key-file", str(key_file)]) == 1
    else:
        monkeypatch.setattr(local_orchestrator, "_resolve_license_result", lambda _config: None)
        with pytest.raises(SystemExit, match="nie przeszła weryfikacji"):
            local_orchestrator.main(
                [
                    "verify-update",
                    "demo",
                    "--manifest",
                    str(manifest_path),
                    "--bundle-dir",
                    str(tmp_path),
                    "--signing-key-file",
                    str(key_file),
                ]
            )
    report = capsys.readouterr()
    status = json.loads(report.out)
    assert status["signature_checked"] is True
    assert status["authenticity_verified"] is (changed == "artifact")
    assert status["errors"]
    assert key.decode() not in report.out + report.err
    assert key_file.read_text(encoding="utf-8") not in report.out + report.err
