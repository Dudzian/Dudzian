"""Sign an OEM update archive and its external manifest before distribution."""

from __future__ import annotations

from pathlib import Path

from bot_core.security.signing import build_hmac_signature
from core.update.desktop_signature import desktop_update_payload
from scripts._desktop_update_cli import DesktopUpdateParser, read_hmac_key


def run(argv: list[str] | None = None) -> int:
    parser = DesktopUpdateParser(description="Sign an OEM desktop update (v2)", allow_abbrev=False)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--signature", required=True)
    parser.add_argument("--key-file", required=True, help="File containing the UTF-8 HMAC secret")
    args = parser.parse_args(argv)
    try:
        with Path(args.key_file).expanduser().open("rb") as source:
            key = read_hmac_key(source)
    except (OSError, ValueError):
        raise SystemExit("Cannot read OEM signing key file") from None
    manifest = Path(args.manifest).expanduser().read_bytes()
    with Path(args.archive).expanduser().open("rb") as archive:
        signature = build_hmac_signature(desktop_update_payload(archive, manifest), key=key)
    Path(args.signature).expanduser().write_text(signature["value"] + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
