"""Content-bound signature contract for OEM desktop updates."""

from __future__ import annotations

import hashlib
from typing import IO


def desktop_update_payload(archive: IO[bytes], manifest: bytes) -> dict[str, object]:
    """Hash the exact archive and external manifest, independently of their paths."""

    archive.seek(0)
    digest = hashlib.sha256()
    size = 0
    while chunk := archive.read(1024 * 1024):
        digest.update(chunk)
        size += len(chunk)
    archive.seek(0)
    return {
        "schema": "cryptohunter.desktop-update.v2",
        "archive_sha256": digest.hexdigest(),
        "archive_size": size,
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
    }
