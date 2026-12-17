#!/usr/bin/env python3
"""Narzędzie CLI do budowy oraz walidacji pakietów aktualizacji offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from bot_core.security.signing import build_hmac_signature
from bot_core.security.update import verify_update_bundle
from bot_core.security.update_bundle_utils import (
    UpdateDescriptionError,
    describe_update_directory,
    hash_file,
)
from core.update.archive_boundary import (
    MAX_METADATA_READ,
    differential_base_reference,
    portable_path,
)
from core.update.publication import require_disjoint, stage_directories, staged_member
from core.update.trusted_key import read_trusted_hmac_key
from scripts._offline_update_cli import OfflineUpdateParser


def build_package(args: argparse.Namespace, *, signing_key: bytes | None = None) -> int:
    output_dir = Path(args.output_dir).expanduser()
    key = signing_key
    if args.key_file is not None:
        if signing_key is not None:
            raise ValueError("Podano więcej niż jedno źródło klucza HMAC")
        for path in (output_dir, args.payload, args.diff, args.integrity_manifest):
            if path:
                require_disjoint([Path(path), args.key_file])
        key = read_trusted_hmac_key(args.key_file)
    if key is not None and args.diff:
        differential_base_reference(args.base_id or "")
    # Use the same byte budget as verify and the offline Qt installer.
    inventory: tuple[str, bytes] | None = None
    if args.integrity_manifest:
        source = Path(args.integrity_manifest).expanduser()
        name = portable_path(source.name).name
        reserved = {"manifest.json", "manifest.sig", Path(args.payload).name.casefold()}
        if args.diff:
            reserved.add(Path(args.diff).name.casefold())
        if name.casefold() in reserved:
            raise ValueError("Niejednoznaczna nazwa manifestu integralności")
        if not source.is_file():
            raise ValueError("Wymagany plik manifestu integralności")
        with source.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            content = stream.read(MAX_METADATA_READ + 1)
            if (
                len(content) > MAX_METADATA_READ
                or len(content) != size
                or os.fstat(stream.fileno()).st_size != size
            ):
                raise ValueError("Nieprawidłowy rozmiar manifestu integralności")
        inventory = name, content
    sources = [
        Path(path).expanduser()
        for path in (args.payload, args.diff, args.integrity_manifest)
        if path
    ]
    names = [portable_path(path.name).name.casefold() for path in sources]
    if len(set(names)) != len(names) or set(names) & {"manifest.json", "manifest.sig"}:
        raise ValueError("Niejednoznaczne nazwy plików pakietu")
    # The publication lock covers staging, rollback and cleanup. Never replace
    # a directory containing unrelated files or a different package layout.
    with stage_directories(
        [output_dir], protected=sources, prefix=".offline-release-"
    ) as publication:
        (change,) = publication.directories
        if change.target.exists():
            allowed = {path.name for path in sources} | {"manifest.json"}
            if any(
                path.name not in allowed or path.is_symlink() or not path.is_file()
                for path in change.target.iterdir()
            ):
                raise ValueError("Nieznana zawartość katalogu pakietu")
        change.prepared.mkdir(mode=0o700)
        _prepare_package(args, change.prepared, key, inventory)
        publication.publish()
    print(json.dumps({"status": "ok", "manifest": str(output_dir / "manifest.json")}))
    return 0


def _prepare_package(
    args: argparse.Namespace,
    output_dir: Path,
    key: bytes | None,
    inventory: tuple[str, bytes] | None,
) -> None:
    manifest: dict[str, Any] = {
        "id": args.package_id,
        "version": args.version,
        "platform": args.platform,
        "runtime": args.runtime,
        "artifacts": [],
        "metadata": {},
    }

    payload_source = Path(args.payload).expanduser()
    if not payload_source.exists():
        raise FileNotFoundError(payload_source)
    payload_target = output_dir / payload_source.name
    shutil.copy2(payload_source, payload_target)
    if hash_file(payload_target, "sha256") != hash_file(payload_source, "sha256"):
        raise OSError("Niepełny artefakt")
    manifest["artifacts"].append(
        {
            "path": payload_target.name,
            "sha384": hash_file(payload_target, "sha384"),
            "sha256": hash_file(payload_target, "sha256"),
            "size": payload_target.stat().st_size,
            "type": "full",
        }
    )

    if args.diff:
        diff_source = Path(args.diff).expanduser()
        if not diff_source.exists():
            raise FileNotFoundError(diff_source)
        diff_target = output_dir / diff_source.name
        shutil.copy2(diff_source, diff_target)
        if hash_file(diff_target, "sha256") != hash_file(diff_source, "sha256"):
            raise OSError("Niepełny artefakt")
        entry: dict[str, Any] = {
            "path": diff_target.name,
            "sha384": hash_file(diff_target, "sha384"),
            "sha256": hash_file(diff_target, "sha256"),
            "size": diff_target.stat().st_size,
            "type": "diff",
        }
        if args.base_id:
            entry["base_id"] = args.base_id
        manifest["artifacts"].append(entry)

    if inventory is not None:
        name, content = inventory
        target = staged_member(output_dir, portable_path(name))
        with tempfile.TemporaryDirectory(dir=output_dir) as staging:
            snapshot = Path(staging) / name
            if snapshot.write_bytes(content) != len(content):
                raise OSError("Niepełny zapis manifestu integralności")
            snapshot.replace(target)
        if target.read_bytes() != content:
            raise OSError("Niespójny manifest integralności")
        manifest["integrity_manifest"] = {
            "path": name,
            "sha256": hashlib.sha256(content).hexdigest(),
        }

    if args.metadata:
        manifest["metadata"] = json.loads(args.metadata)

    if key is not None:
        manifest["signature"] = build_hmac_signature(manifest, key=key, key_id=args.key_id)

    manifest_path = output_dir / "manifest.json"
    encoded = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    if len(encoded) > MAX_METADATA_READ or manifest_path.write_bytes(encoded) != len(encoded):
        raise OSError("Niepełny lub nadmierny manifest")
    if manifest_path.read_bytes() != encoded:
        raise OSError("Niespójny manifest")


def verify_package(args: argparse.Namespace) -> int:
    package_dir = Path(args.package_dir).expanduser()
    key = None
    if args.key_file is not None:
        require_disjoint([package_dir, args.key_file])
        key = read_trusted_hmac_key(args.key_file)
    manifest_path = package_dir / "manifest.json"
    if not manifest_path.exists():
        print(json.dumps({"status": "error", "error": f"Brak manifestu {manifest_path}"}))
        return 1

    signature_path: Path | None = None
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        signature_data = manifest_data.get("signature")
        if signature_data:
            signature_path = tmpdir_path / "signature.json"
            signature_path.write_text(
                json.dumps(signature_data, ensure_ascii=False), encoding="utf-8"
            )

        result = verify_update_bundle(
            manifest_path=manifest_path,
            base_dir=package_dir,
            signature_path=signature_path,
            hmac_key=key,
            license_result=None,
        )
        if not result.is_successful:
            payload = {
                "status": "error",
                "errors": result.errors,
                "warnings": result.warnings,
            }
            print(json.dumps(payload, ensure_ascii=False))
            return 2

        # Bind the companion inventory to the descriptor in the verified manifest.
        if "integrity_manifest" in (result.manifest.raw_payload or {}):
            integrity = result.manifest.integrity_manifest or {}
            name = integrity.get("path")
            expected = integrity.get("sha256")
            if not isinstance(name, str) or not isinstance(expected, str):
                raise ValueError("Nieprawidłowy opis manifestu integralności")
            member = staged_member(package_dir, portable_path(name))
            with member.open("rb") as stream:
                content = stream.read(MAX_METADATA_READ + 1)
            if (
                len(content) > MAX_METADATA_READ
                or hashlib.sha256(content).hexdigest() != expected.lower()
            ):
                raise ValueError("Nieprawidłowy manifest integralności")

    payload = {
        "status": "ok",
        "signature_verified": key is not None and result.signature_valid,
        "artifacts": [artifact.path for artifact in result.manifest.artifacts],
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def scan_packages(args: argparse.Namespace) -> int:
    packages_dir = Path(args.packages_dir).expanduser()
    if not packages_dir.exists():
        print(
            json.dumps(
                {
                    "status": "error",
                    "error": f"Katalog pakietów {packages_dir} nie istnieje",
                },
                ensure_ascii=False,
            )
        )
        return 1

    results: list[dict[str, Any]] = []
    for entry in sorted(packages_dir.iterdir()):
        if not entry.is_dir():
            continue
        try:
            description = describe_update_directory(entry)
        except UpdateDescriptionError as exc:
            results.append(
                {
                    "status": "error",
                    "path": str(entry),
                    "error": str(exc),
                }
            )
            continue

        results.append(
            {
                "status": "ok",
                "path": str(entry),
                **description,
            }
        )

    payload = {"status": "ok", "packages": results}
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = OfflineUpdateParser(description="Buduje i weryfikuje pakiety aktualizacji offline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser(
        "build", help="Buduje manifest aktualizacji i podpisuje artefakty"
    )
    build_parser.add_argument("--output-dir", required=True, help="Katalog docelowy pakietu")
    build_parser.add_argument("--package-id", required=True)
    build_parser.add_argument("--version", required=True)
    build_parser.add_argument("--platform", required=True)
    build_parser.add_argument("--runtime", required=True)
    build_parser.add_argument("--payload", required=True, help="Pełny pakiet TAR")
    build_parser.add_argument("--diff", help="Łatka różnicowa")
    build_parser.add_argument("--base-id", help="Tożsamość bazy łatki w formacie ID@wersja")
    build_parser.add_argument("--integrity-manifest", dest="integrity_manifest")
    build_parser.add_argument("--metadata", help="Dodatkowe metadane JSON")
    build_parser.add_argument("--key-file", type=Path, help="Chroniony plik klucza HMAC")
    build_parser.add_argument("--key-id", help="Identyfikator klucza podpisującego")

    verify_parser = subparsers.add_parser("verify", help="Weryfikuje pakiet aktualizacji")
    verify_parser.add_argument("--package-dir", required=True)
    verify_parser.add_argument("--key-file", type=Path, help="Chroniony plik klucza HMAC")

    scan_parser = subparsers.add_parser("scan", help="Generuje opis wszystkich pakietów w katalogu")
    scan_parser.add_argument("--packages-dir", required=True)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "build":
            return build_package(args)
        if args.command == "verify":
            return verify_package(args)
        if args.command == "scan":
            return scan_packages(args)
    except Exception as exc:  # pragma: no cover - błędy raportowane do stderr
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 1
    raise ValueError(f"Nieznane polecenie {args.command}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
