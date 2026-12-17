"""Read and validate credentials for the Cloud gRPC transport."""

from __future__ import annotations

import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

from cryptography import x509
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization


_MAX_CERTIFICATE_BYTES = 1024 * 1024
_MAX_PRIVATE_KEY_BYTES = 64 * 1024


def read_cloud_ca(path: Path) -> bytes:
    data = _read_pem(path, private=False)
    for certificate in _parse_certificates(data):
        try:
            constraints = certificate.extensions.get_extension_for_class(x509.BasicConstraints)
        except x509.ExtensionNotFound as exc:
            raise ValueError("Cloud TLS trust bundle requires CA certificates.") from exc
        if not constraints.value.ca:
            raise ValueError("Cloud TLS trust bundle requires CA certificates.")
    return data


def read_cloud_identity(
    certificate_path: Path, key_path: Path, password_env: str | None
) -> tuple[bytes, bytes]:
    chain = _read_pem(certificate_path, private=False)
    leaf, *_ = _parse_certificates(chain)
    password = None
    if password_env is not None:
        raw_password = os.environ.get(password_env)
        if not raw_password:
            raise ValueError("Cloud TLS private key password is unavailable.")
        password = raw_password.encode()

    key = _read_pem(key_path, private=True)
    try:
        private_key = serialization.load_pem_private_key(key, password=password)
        encoding = serialization.Encoding.DER
        key_format = serialization.PublicFormat.SubjectPublicKeyInfo
        if private_key.public_key().public_bytes(
            encoding, key_format
        ) != leaf.public_key().public_bytes(encoding, key_format):
            raise ValueError("Cloud TLS certificate does not match its private key.")
    except (TypeError, UnsupportedAlgorithm) as exc:
        raise ValueError("Cloud TLS private key could not be loaded.") from exc

    # gRPC consumes an unencrypted PEM in memory. Never write a decrypted key to disk.
    pem: bytes = private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return chain, pem


def _parse_certificates(data: bytes) -> list[x509.Certificate]:
    try:
        certificates: list[x509.Certificate] = x509.load_pem_x509_certificates(data)
    except ValueError as exc:
        raise ValueError("Cloud TLS certificate file does not contain a valid PEM chain.") from exc
    now = datetime.now(timezone.utc)
    if any(
        not cert.not_valid_before_utc <= now < cert.not_valid_after_utc for cert in certificates
    ):
        raise ValueError("Cloud TLS certificate is outside its validity period.")
    return certificates


def _read_pem(path: Path, *, private: bool) -> bytes:
    if (
        sys.platform == "win32"
        or os.name != "posix"
        or not hasattr(os, "O_NOFOLLOW")
        or not hasattr(os, "O_NONBLOCK")
    ):
        raise ValueError("Cloud TLS credential files require POSIX permission checks.")
    limit = _MAX_PRIVATE_KEY_BYTES if private else _MAX_CERTIFICATE_BYTES
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Cloud TLS credentials require a regular file.")
            if private and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
                raise ValueError("Cloud TLS private key requires an owner-only file.")
            if not private and (info.st_uid not in {0, os.geteuid()} or info.st_mode & 0o022):
                raise ValueError("Cloud TLS certificates require a protected owner and mode.")
            data = handle.read(limit + 1)
    except OSError as exc:
        raise ValueError("Cloud TLS credential file could not be read safely.") from exc
    if not data or len(data) > limit:
        raise ValueError("Cloud TLS credential file is empty or exceeds the size limit.")
    return data
