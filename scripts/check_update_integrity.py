"""Weryfikuje pakiet aktualizacji offline i raportuje wynik w formacie JSON."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from bot_core.security.fingerprint import decode_secret
from bot_core.security.update import UpdateVerificationError, verify_update_bundle
from scripts._offline_update_cli import OfflineUpdateParser, SingleKeyFile, read_package_key_file


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser: argparse.ArgumentParser = OfflineUpdateParser(
        description="Sprawdza integralność pakietu aktualizacji"
    )
    parser.add_argument("package", help="Ścieżka do katalogu pakietu aktualizacji")
    parser.add_argument(
        "--manifest",
        dest="manifest",
        default="manifest.json",
        help="Nazwa pliku manifestu w katalogu pakietu (domyślnie manifest.json)",
    )
    parser.add_argument(
        "--signature",
        dest="signature",
        default=None,
        help="Opcjonalna ścieżka do pliku z podpisem manifestu",
    )
    parser.add_argument(
        "--hmac-key-file",
        type=Path,
        action=SingleKeyFile,
        help="Chroniony plik z kluczem HMAC w formacie tekstowym",
    )
    return parser.parse_args(argv)


def _resolve_key(path: Path | None) -> bytes | None:
    if path is None:
        return None
    raw = read_package_key_file(path)
    try:
        text = raw.decode("utf-8").strip()
        if "\x00" in text:
            raise ValueError
        if text.startswith("base64:"):
            key = base64.b64decode("".join(text[7:].split()), validate=True)
        else:
            key = decode_secret(text)
        if not key:
            raise ValueError
    except ValueError:
        raise SystemExit("Niepoprawne kodowanie lub pusty klucz HMAC") from None
    return key


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    package_dir = Path(args.package).expanduser()
    manifest_path = package_dir / args.manifest
    signature_path = Path(args.signature).expanduser() if args.signature else None
    key_bytes = _resolve_key(args.hmac_key_file)

    try:
        result = verify_update_bundle(
            manifest_path=manifest_path,
            base_dir=package_dir,
            signature_path=signature_path,
            hmac_key=key_bytes,
        )
    except UpdateVerificationError as exc:
        payload = {"status": "error", "message": str(exc), "authenticity_verified": False}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 2

    output = {
        "status": "ok" if result.is_successful else "failed",
        "signature_valid": result.signature_valid,
        "signature_checked": result.signature_checked,
        "authenticity_verified": result.signature_checked and result.signature_valid,
        "license_ok": result.license_ok,
        "audit": result.artifact_checks,
        "errors": result.errors,
        "warnings": result.warnings,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if result.is_successful else 1


if __name__ == "__main__":
    raise SystemExit(main())
