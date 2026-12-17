"""Run the configured mypy gates and explicitly cover changed Python modules."""

import argparse
from pathlib import Path
import subprocess
import sys


def changed_python_modules(base: str) -> list[str]:
    # Require the selected public baseline to be an ancestor of this checkout.
    subprocess.run(["git", "merge-base", "--is-ancestor", base, "HEAD"], check=True)
    result = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=ACMRT", "-z", base, "HEAD"],
        check=True,
        stdout=subprocess.PIPE,
    )
    return sorted(
        "./" + path
        for path in result.stdout.decode("utf-8").split("\0")
        if Path(path).suffix in {".py", ".pyi"}
    )


def mypy_targets(changed: list[str]) -> tuple[list[str], list[str]]:
    canonical: set[str] = set()
    paired_runtime: list[str] = []
    for module in changed:
        path = Path(module)
        stub = path.with_suffix(".pyi")
        if path.suffix == ".py" and stub.is_file():
            canonical.add("./" + stub.as_posix())
            paired_runtime.append(module)
        else:
            canonical.add(module)
    return sorted(canonical), sorted(paired_runtime)


def tree_modules(revision: str) -> dict[str, bytes]:
    entries = subprocess.check_output(["git", "ls-tree", "-rz", revision])
    files = {}
    for entry in entries.split(b"\0"):
        if entry:
            info, raw = entry.split(b"\t", 1)
            if raw.endswith((b".py", b".pyi")):
                files["./" + raw.decode()] = info
    return files


def verify_inventory(
    base: str, modules: list[str], canonical: list[str], paired: list[str]
) -> None:
    before, after = tree_modules(base), tree_modules("HEAD")
    expected = {path for path, info in after.items() if before.get(path) != info}
    runtimes = {m for m in expected if m.endswith(".py") and m + "i" in after}
    targets = (expected - runtimes) | {m + "i" for m in runtimes}
    for actual, required in ((modules, expected), (canonical, targets), (paired, runtimes)):
        if len(actual) != len(required) or set(actual) != required:
            raise ValueError("Incomplete mypy inventory")
    if not targets or not all(Path(m).is_file() for m in expected | targets):
        raise ValueError("Missing mypy inputs")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Full commit SHA for the selected public baseline")
    args = parser.parse_args()
    try:
        base = bytes.fromhex(args.base).hex()
    except ValueError:
        parser.error("baseline must be a full Git SHA-1")
    if len(base) != 40 or len(args.base) != 40:
        parser.error("baseline must be a full Git SHA-1")

    modules = changed_python_modules(base)
    print(f"Changed Python modules remaining in HEAD: {len(modules)}", flush=True)
    for module in modules:
        print(repr(module), flush=True)
    canonical, paired_runtime = mypy_targets(modules)

    verify_inventory(base, modules, canonical, paired_runtime)
    failed = False
    for platform in ("linux", "win32"):
        print(f"Configured mypy scope, platform={platform}", flush=True)
        command = [sys.executable, "-m", "mypy", "--platform", platform]
        if subprocess.run(command, check=False).returncode:
            failed = True
        if canonical:
            print(f"Explicit changed-module mypy scope, platform={platform}", flush=True)
            if subprocess.run([*command, *canonical], check=False).returncode:
                failed = True
        if paired_runtime:
            print(f"Explicit paired-runtime mypy scope, platform={platform}", flush=True)
            if subprocess.run([*command, *paired_runtime], check=False).returncode:
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
