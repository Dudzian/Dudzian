"""Local Linux CPython 3.11 contract. Run as a module from the candidate root."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml

from tests.update import winvault_gate as gate
from tests.update.verify_cha_payload import verify

# No harness or checkout on the isolated child's sys.path.
COLLECT = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from tests.update import winvault_gate as gate
sys.path.pop(0)
gate.cha_paths()
sys.addaudithook(gate.deny_network)
if sys.argv[1:]:
    sys.path.append(sys.argv[1])
gate.cha_origins()
import pytest
reports = gate.CHAReports()
status = pytest.main(["--noconftest", "-p", "no:cacheprovider", "--collect-only", "-q",
                      gate.CHA], plugins=[reports])
gate.require(status == 0 and reports.nodes == [gate.CHA] and not reports.results)
from bot_core import windows_custody_filesystem
from keyring.backends import Windows
inventory = gate.cha_origins()
gate.require({p for p in inventory.values() if p.startswith("source/deployment/")} ==
             {"source/" + p for p in Path("tests/update/cha.sources").read_text().splitlines()})
for name, path in sorted(inventory.items()):
    print(name, path)
print("CHA_COLLECTION_ONLY", gate.CHA)
"""


def check(stage: Path, cache: Path | None) -> None:
    root = Path.cwd().resolve()
    gate.require(not stage.is_relative_to(root))
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    workflow = subprocess.check_output(["git", "show", f"{sha}:.github/workflows/ci.yml"])
    steps = yaml.safe_load(workflow)["jobs"]["winvault-cha"]["steps"]
    native = steps[3]["run"]
    script = native.split("# Begin CHA payload\n")[1].split("# End CHA payload")[0]
    source = stage / "source"
    source.mkdir()
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        env=dict(PATH=os.environ["PATH"], stage=str(stage), tool=sys.executable, E2_VERIFIED=sha),
        check=True,
        timeout=90,
    )
    # The real workflow already authenticated this inventory. Keep it fixed for mutations.
    inventory_digest = hashlib.sha256((stage / "tree").read_bytes()).hexdigest()
    print("GIT_PAYLOAD", sha, len((stage / "tree").read_bytes().split(b"\0")) - 1)
    lock = (source / "tests/update/winvault.lock").read_bytes()
    if cache:
        gate.download = lambda url: (cache / url.rsplit("/", 1)[1]).read_bytes()
    gate.install("winvault-cha", lock, stage / "windows")
    # Keep the 25 other locked wheels. Replace only the five ABI-specific
    # dependencies needed by Linux with pinned builds of those same versions.
    selected = gate.pins("winvault-cha", lock)
    overrides = (source / "tests/update/cha-linux.lock").read_text().splitlines()
    gate.require(len(overrides) == 5)
    for line in overrides:
        group, url, digest = line.split()
        name = url.rsplit("/", 1)[1]
        prefix = name.split("manylinux")[0]
        old = prefix + "win_amd64.whl"
        gate.require(group == "cha" and old in selected and name != old)
        gate.require(url.startswith("https://files.pythonhosted.org/packages/"))
        del selected[old]
        selected[name] = url, digest
    gate.unpack(selected, stage / "lib")

    def collect(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", COLLECT, *args],
            cwd=source,
            env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=90,
        )

    result = collect()
    print(result.stdout)
    gate.require(result.returncode == 0 and not result.stderr)
    gate.require(result.stdout.splitlines()[-1] == "CHA_COLLECTION_ONLY " + gate.CHA)
    fallback = collect(str(root))
    gate.require(fallback.returncode != 0 and "WinVault gate denied" in fallback.stderr)
    print("REJECT checkout fallback")

    for name in ("canonical_json", "windows_production_cha_account_reservation"):
        path = source / "deployment" / (name + ".py")
        data = path.read_bytes()
        path.unlink()
        try:
            verify(stage, "winvault-cha", inventory_digest)
        except ValueError as exc:
            gate.require(str(exc) == "missing path")
        else:
            raise RuntimeError("missing source accepted")
        failed = collect()
        print(
            "IMPORT_REFUSAL",
            name,
            [s for s in failed.stdout.splitlines() if s.startswith("E   ")][:2],
        )
        gate.require(
            failed.returncode != 0 and name in failed.stdout and "ImportError" in failed.stdout
        )
        print("REJECT missing", name, "integrity and collection")
        path.write_bytes(data)
    for name, reason in [
        ("deployment/canonical_json.py", "Git blob mismatch disk 'deployment/canonical_json.py'"),
        ("unexpected.py", "unexpected path"),
    ]:
        path = source / name
        original = path.read_bytes() if path.exists() else None
        path.write_bytes(b"# changed\n")
        try:
            verify(stage, "winvault-cha", inventory_digest)
        except ValueError as exc:
            gate.require(str(exc) == reason)
            print("REJECT", reason)
        else:
            raise RuntimeError("unexpected payload accepted")
        if original is None:
            path.unlink()
        else:
            path.write_bytes(original)
    verify(stage, "winvault-cha", inventory_digest)


if __name__ == "__main__":
    gate.require(sys.platform == "linux" and sys.version_info[:2] == (3, 11))
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp).resolve(), Path(sys.argv[1]).resolve() if sys.argv[1:] else None)
