"""Tworzenie podpisanych pakietów aktualizacji `.dudzianpkg`."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping

from core.update.offline_updater import OFFLINE_PACKAGE_EXTENSION
from deploy.packaging.offline_package import build_offline_package
from scripts._desktop_update_cli import read_hmac_key_stdin
from scripts._offline_update_cli import OfflineUpdateParser, read_package_key_file


def _parse_metadata(values: list[str]) -> Mapping[str, object]:
    metadata: dict[str, object] = {}
    for item in values:
        if "=" not in item:
            raise argparse.ArgumentTypeError(
                f"Metadane muszą mieć format klucz=wartość (otrzymano: {item!r})"
            )
        key, value = item.split("=", 1)
        metadata[key.strip()] = value.strip()
    return metadata


def _load_signing_key(args: argparse.Namespace) -> tuple[bytes | None, str | None]:
    if args.signing_key_file is not None:
        return read_package_key_file(args.signing_key_file), args.signing_key_id
    if args.signing_key_stdin:
        key = read_hmac_key_stdin()
        if not key.strip():
            raise SystemExit("Klucz HMAC nie może być pusty")
        return key, args.signing_key_id
    if args.signing_key_id is not None:
        raise SystemExit("--signing-key-id wymaga źródła klucza")
    return None, None


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = OfflineUpdateParser(description=__doc__)
    parser.add_argument("payload", type=Path, help="Katalog z plikami aktualizacji")
    parser.add_argument(
        "output",
        type=Path,
        help=f"Ścieżka do wynikowej paczki {OFFLINE_PACKAGE_EXTENSION}",
    )
    parser.add_argument("--package-id", required=True, help="Identyfikator pakietu")
    parser.add_argument("--version", required=True, help="Wersja pakietu")
    parser.add_argument("--fingerprint", help="Opcjonalny fingerprint urządzenia")
    parser.add_argument(
        "--metadata", nargs="*", default=[], help="Dodatkowe metadane w formacie klucz=wartość"
    )
    keys = parser.add_mutually_exclusive_group()
    keys.add_argument("--signing-key-stdin", action="store_true", help="Klucz HMAC ze stdin")
    keys.add_argument("--signing-key-file", type=Path, help="Plik zawierający klucz HMAC")
    parser.add_argument("--signing-key-id", help="Identyfikator klucza HMAC")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    metadata = _parse_metadata(args.metadata) if args.metadata else {}
    signing_key, signing_key_id = _load_signing_key(args)
    try:
        build_offline_package(
            package_id=args.package_id,
            version=args.version,
            payload_dir=args.payload,
            output_path=args.output,
            fingerprint=args.fingerprint,
            metadata=metadata,
            signing_key=signing_key,
            signing_key_id=signing_key_id,
        )
    except Exception as exc:  # pragma: no cover - logika CLI
        raise SystemExit(f"Nie udało się zbudować paczki: {exc}") from exc
    return 0


if __name__ == "__main__":  # pragma: no cover - punkt wejścia CLI
    raise SystemExit(main())


__all__ = ["build_offline_package", "main", "parse_arguments"]
