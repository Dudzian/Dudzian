"""Audit the entire installed Windows inventory and retain bounded, public evidence."""

import importlib.metadata as md
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib
from typing import Any


def require(ok: object) -> None:
    if not ok:
        raise RuntimeError("Incomplete or vulnerable installation")


def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    require(len(pairs) == len(dict(pairs)))
    return dict(pairs)


def normalize(name: str) -> str:
    require(re.fullmatch(r"[a-zA-Z0-9]+(?:[._-]+[a-zA-Z0-9]+)*", name))
    return re.sub(r"[-_.]+", "-", name.lower())


def inventory(rows: list[dict[str, Any]]) -> dict[str, str]:
    require(isinstance(rows, list) and rows)
    result: dict[str, str] = {}
    for row in rows:
        key, version = normalize(row["name"]), row["version"]
        require(key not in result and re.fullmatch(r"[a-zA-Z0-9._+!-]+", version))
        result[key] = version
    return result


def validate(expected: dict[str, str], report: bytes, code: int) -> list[dict[str, Any]]:
    require(code == 0)
    rows: list[dict[str, Any]] = json.loads(report, object_pairs_hook=unique)["dependencies"]
    require(inventory(rows) == expected)
    require(all("skip_reason" not in row and row["vulns"] == [] for row in rows))
    return rows


def summary(report: bytes, expected: dict[str, str]) -> list[dict[str, Any]]:
    rows = json.loads(report, object_pairs_hook=unique)["dependencies"]
    result = []
    for row in rows:
        name = normalize(row["name"])
        require(name in expected and row["version"] == expected[name])
        advisories = []
        for item in row.get("vulns", []):
            require(
                re.fullmatch(
                    r"(?:(?:CVE|PYSEC)-[0-9]{4}-[0-9]+|GHSA-[a-z0-9]{4}(?:-[a-z0-9]{4}){2})",
                    item["id"],
                )
            )
            fixes = item["fix_versions"]
            require(
                isinstance(fixes, list)
                and all(re.fullmatch(r"[0-9][a-zA-Z0-9._+!-]*", v) for v in fixes)
            )
            advisories.append({"id": item["id"], "fix_versions": fixes})
        result.append(
            dict(name=name, version=expected[name], skipped="skip_reason" in row, vulns=advisories)
        )
    return result


def audit(profile: str, destination: Path) -> None:
    require(profile in {"native", "postgresql", "build"})
    py = sys.executable
    temp = Path(os.environ["RUNNER_TEMP"])
    head, tree = subprocess.check_output(
        ["git", "rev-parse", "HEAD", "HEAD^{tree}"], text=True
    ).split()
    proof: dict[str, Any] = dict(
        head=head,
        tree=tree,
        profile=profile,
        python=sys.version.split()[0],
        pip_check=None,
        pip_audit=None,
        validated=False,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        destination.write_text(json.dumps(proof, sort_keys=True) + "\n", encoding="utf-8")

    save()
    listing = subprocess.check_output([py, "-I", "-m", "pip", "list", "--format=json"], cwd=temp)
    actual = inventory(json.loads(listing, object_pairs_hook=unique))
    proof["inventory"] = actual.copy()
    proof["pip_check"] = subprocess.run(
        [py, "-I", "-m", "pip", "check"], cwd=temp, capture_output=True
    ).returncode
    save()
    installed = list(
        md.distributions(path=[p for p in sys.path if Path(p).resolve() != Path.cwd().resolve()])
    )
    require(actual == inventory([dict(name=d.name, version=d.version) for d in installed]))
    if profile == "build":
        # The editable checkout has no public advisory coordinate. Bind it to HEAD
        # and verify its origin separately, retaining the pair in the inventory.
        project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
        local = [d for d in installed if normalize(d.name) == "dudzian-bot"]
        require(len(local) == 1 and local[0].name == project["name"] == "dudzian-bot")
        require(local[0].version == project["version"])
        origin = json.loads(local[0].read_text("direct_url.json") or "", object_pairs_hook=unique)
        require(origin == {"url": Path.cwd().resolve().as_uri(), "dir_info": {"editable": True}})
        proof["verified_editable"] = actual.pop("dudzian-bot")
    else:
        require("dudzian-bot" not in actual)
    with tempfile.TemporaryDirectory(dir=temp) as folder:
        root = Path(folder)
        pins = root / "external.txt"
        pins.write_text("".join(f"{n}=={v}\n" for n, v in sorted(actual.items())), encoding="ascii")
        subprocess.run(
            [py, "-I", "-m", "venv", str(root / "audit")], check=True, capture_output=True
        )
        auditor = root / "audit" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run(
            [auditor, "-I", "-m", "pip", "install", "pip-audit==2.10.1"],
            check=True,
            capture_output=True,
        )
        proc = subprocess.run(
            [
                auditor,
                "-I",
                "-m",
                "pip_audit",
                "--strict",
                "--disable-pip",
                "--no-deps",
                "-r",
                str(pins),
                "--format",
                "json",
            ],
            capture_output=True,
        )
        proof["pip_audit"] = proc.returncode
        save()
        proof["dependencies"] = summary(proc.stdout, actual)
        save()
        validate(actual, proc.stdout, proc.returncode)
    require(proof["pip_check"] == 0)
    if profile != "build":
        require(actual["pytest"] == "9.0.3")
        require(actual["pip"] == "26.3.1" and actual["setuptools"] == "84.2.1")
    proof["validated"] = True
    save()


if __name__ == "__main__":
    try:
        audit(sys.argv[1], Path(sys.argv[2]))
    except Exception:
        raise SystemExit("Windows installation audit refused") from None
