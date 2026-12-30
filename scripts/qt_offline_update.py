"""Command-line backend used by the native Qt offline update manager."""

from __future__ import annotations

import sys
from pathlib import Path

from core.update.publication import PublicationError
from core.update.qt_installer import install_qt_update, remove_qt_update_record
from core.update.trusted_key import TrustedUpdateKeyError
from scripts._offline_update_cli import OfflineUpdateParser


def main(argv: list[str] | None = None) -> int:
    parser = OfflineUpdateParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    install = operations.add_parser("install", help="Uwierzytelnij i zainstaluj pakiet Qt")
    remove = operations.add_parser("remove-record", help="Usuń wpis ze stanu instalacji Qt")
    for operation in (install, remove):
        operation.add_argument("--key-file", required=True, type=Path)
        operation.add_argument("--install-dir", required=True, type=Path)
        operation.add_argument("--legacy-state", type=Path)
        operation.add_argument("--package-id", required=True)
    install.add_argument("--packages-root", required=True, type=Path)
    install.add_argument("--package-dir", required=True, type=Path)
    install.add_argument("--package-version")
    install.add_argument("--base-dir", type=Path)
    install.add_argument("--base-id")
    install.add_argument("--base-version")
    install.add_argument("--fingerprint", required=True)
    install.add_argument("--tpm-evidence", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.operation == "install":
            install_qt_update(
                args.package_dir,
                packages_root=args.packages_root,
                install_dir=args.install_dir,
                key_file=args.key_file,
                expected_id=args.package_id,
                expected_version=args.package_version,
                fingerprint=args.fingerprint,
                tpm_evidence=args.tpm_evidence,
                base_directory=args.base_dir,
                expected_base_id=args.base_id,
                expected_base_version=args.base_version,
                legacy_state_file=args.legacy_state,
            )
        else:
            remove_qt_update_record(
                args.package_id,
                install_dir=args.install_dir,
                key_file=args.key_file,
                legacy_state_file=args.legacy_state,
            )
    except (PublicationError, TrustedUpdateKeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception:
        # Input-controlled exceptions can embed raw manifest bytes or paths.
        print(
            "Aktualizacja Qt została odrzucona. Sprawdź pakiet i dostęp do katalogów.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
