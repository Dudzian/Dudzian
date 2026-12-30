"""Portable refusal tests. No native keyring client is created here."""

import os
from pathlib import Path
import re
import shutil
import subprocess
from unittest.mock import Mock, patch

import pytest
import yaml

from tests.update import windows_contracts, winvault_gate as gate, winvault_probe as probe

ROOT = Path(__file__).resolve().parents[2]
LOCK = (ROOT / "tests/update/winvault.lock").read_bytes().replace(b"\r\n", b"\n")
SHA = "a" * 40


def workflow(name):
    return yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_bytes())["jobs"]


def steps(job):
    return workflow("ci" if job == "winvault-cha" else "security-3280")[job]["steps"]


@pytest.mark.parametrize("job", gate.JOBS)
def test_independent_machine_and_closed_steps(job):
    spec = workflow("ci" if job == "winvault-cha" else "security-3280")[job]
    assert "github.event_name == 'pull_request'" in spec["if"]
    assert "github.event_name == 'push'" not in spec["if"]
    if job == "winvault-cha":
        assert spec["if"].startswith("false &&")
        assert "vars.SECURITY_3280_R17_PROFILE == 'native-only-v4'" in spec["if"]
    else:
        assert "vars.SECURITY_3280_R23P2_PROFILE == 'winvault-only-v2'" in spec["if"]
    assert spec["runs-on"] == "windows-2025" and spec["permissions"] == {"contents": "read"}
    assert not set(spec) & {"needs", "services", "container", "environment", "continue-on-error"}
    boundary, checkout, revision, native, terminal = spec["steps"]
    assert boundary["id"] == "boundary" and "uses" not in boundary
    for name, context in [("HOSTING", "environment"), ("SYSTEM", "os"), ("ARCH", "arch")]:
        assert boundary["env"][name] == "${{ runner." + context + " }}"
    assert boundary["env"]["TARGET_REPO_ID"] == "${{ github.event.pull_request.base.repo.id }}"
    assert boundary["env"]["TARGET_REPO"] == "${{ github.event.pull_request.base.repo.full_name }}"
    assert (
        'test "$(git show -s --format=%P "$GITHUB_SHA")" = "$AUTHORIZED_MAIN $SOURCE"'
        in revision["run"]
    )
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["ref"] == "${{ steps.boundary.outputs.source }}"
    assert re.fullmatch("actions/checkout@[a-f0-9]{40}", checkout["uses"])
    assert "cache" not in checkout["with"]
    assert "RUNNER_TOOL_CACHE" in native["run"] and "/Python/3.11.9/x64/python.exe" in native["run"]
    assert 'test -x "$tool"' in native["run"]
    assert "git ls-tree -z HEAD -- bot_core tests" in revision["run"]
    assert '"$tool" -I -S -B source/tests/update/winvault_gate.py' in native["run"]
    assert "secrets." not in str(spec).lower()
    assert "pip install" not in str(spec)
    assert all("if" not in s and "continue-on-error" not in s for s in spec["steps"][:-1])
    assert terminal["if"] == "always()"
    assert "success/success/success" in terminal["run"]


def test_native_node_moved_once():
    command = str(workflow("ci")["licensing-security-durability"]["steps"])
    assert command.count("--deselect=" + gate.CHA) == 1
    assert "winvault" not in str(workflow("security-3280")["regression"]["steps"]).lower()
    assert not hasattr(windows_contracts, "_vault")


def _git_bash(search_path: list[str]) -> Path:
    """Require one Git for Windows root on the trusted runner PATH."""
    roots: set[Path] = set()
    for entry in search_path:
        directory = Path(entry.strip('"'))
        if not directory.is_absolute():
            continue
        git = directory / "git.exe"
        if not git.is_file():
            continue
        git = git.resolve(strict=True)
        parent = git.parent
        if parent.name.lower() == "bin" and parent.parent.name.lower() in {
            "mingw64",
            "mingw32",
            "usr",
        }:
            root = parent.parent.parent
        elif parent.name.lower() in {"cmd", "bin"}:
            root = parent.parent
        else:
            raise ValueError("Unsupported Git layout")
        roots.add(root)
    if len(roots) != 1:
        raise ValueError("Missing or ambiguous Git installation")
    root = roots.pop()
    shell = root / "bin/bash.exe"
    for component in (shell, root / "usr/bin/msys-2.0.dll"):
        if not component.is_file() or component.resolve(strict=True) != component:
            raise ValueError("Incomplete or redirected Git installation")
    return shell


@pytest.mark.parametrize("folder", ["cmd", "bin", "mingw64/bin", "usr/bin", "Portable Git/cmd"])
def test_git_bash_layout(tmp_path, folder):
    root = tmp_path.resolve() / "Git"
    git = root / folder / "git.exe"
    if folder.startswith("Portable"):
        root = root / "Portable Git"
    for path in (git, root / "bin/bash.exe", root / "usr/bin/msys-2.0.dll", root / "cmd/git.exe"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert _git_bash([str(git.parent), str(root / "cmd")]) == root / "bin/bash.exe"


def test_git_bash_refuses_missing_incomplete_or_ambiguous_installation(tmp_path):
    (tmp_path / "bash.exe").touch()
    paths = [str(tmp_path)]
    with pytest.raises(ValueError):
        _git_bash(paths)
    for folder in ("Git", "Portable"):
        root = tmp_path / folder
        (root / "cmd").mkdir(parents=True)
        (root / "cmd/git.exe").touch()
        paths.append(str(root / "cmd"))
        with pytest.raises(ValueError):
            _git_bash(paths)
        for path in (root / "bin/bash.exe", root / "usr/bin/msys-2.0.dll"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    with pytest.raises(ValueError):
        _git_bash(paths)


def test_revision_pins():
    revisions = [
        step
        for flow in ("ci", "security-3280")
        for job in workflow(flow).values()
        for step in job.get("steps", [])
        if step.get("name") == "Verify the source revision and base"
    ]
    assert len(revisions) == 6
    assert (
        sum(
            step["env"]["BASE"] == "${{ github.event.pull_request.base.sha }}" for step in revisions
        )
        == 4
    )
    for step in revisions:
        assert "HISTORICAL_BASE=1bf0da2bf74c0b8fbde7e5af2c751667ae924683" in step["run"]
        assert "AUTHORIZED_MAIN=a6b623077cab2f6fa37c03f7b3f2afb37b6032db" in step["run"]
        assert "R12=acde84a6035b9b806cb4ddc5b8881f2114f339cd" in step["run"]
        assert "R13=20eca377c4ae72dc6f5ee43c553ae6a62f9bd725" in step["run"]
        assert "R14=229051af6f6208f5d68324fb6220c2a75775359c" in step["run"]
        assert "R15=bf95249bdd73c138cac3b66ffea596ea6c567861" in step["run"]
        if "R17=62c73616e9646640e40c3117402a6fa1d50fd9bd" in step["run"]:
            assert 'test "$(git show -s --format=%P "$R17")" = "$R15"' in step["run"]
            assert 'test "$(git show -s --format=%P HEAD)" = "$R17"' in step["run"]
            assert step["env"]["PIN_HEAD"] == "${{ vars.SECURITY_3280_R23P2_HEAD }}"
            assert step["env"]["PIN_TREE"] == "${{ vars.SECURITY_3280_R23P2_TREE }}"
        else:
            assert 'test "$(git show -s --format=%P HEAD)" = "$R15"' in step["run"]
            assert step["env"]["PIN_HEAD"] == "${{ vars.SECURITY_3280_R17_HEAD }}"
            assert step["env"]["PIN_TREE"] == "${{ vars.SECURITY_3280_R17_TREE }}"


def test_revision_status_requires_success_and_empty_output(tmp_path):
    bash = str(_git_bash(os.get_exec_path())) if os.name == "nt" else shutil.which("bash")
    assert bash
    blocks = [
        step["run"]
        for flow in ("ci", "security-3280")
        for job in workflow(flow).values()
        for step in job.get("steps", [])
        if step.get("name") == "Verify the source revision and base"
    ]
    assert len(blocks) == 6
    for block in blocks:
        lines = block.splitlines()
        (index,) = (i for i, line in enumerate(lines) if "git status --porcelain" in line)
        # Exercise the actual guard without errexit. A failed read must stop the shell.
        guard = "\n".join(lines[index : index + 2])
        for rc, text in [(0, ""), (0, "?? new"), (0, "\n"), (1, ""), (128, ""), (1, "partial")]:
            result = subprocess.run(
                [
                    bash,
                    "--noprofile",
                    "--norc",
                    "-c",
                    'git() { printf "%s" "$SAMPLE"; return "$RC"; }\n' + guard + "\necho accepted",
                ],
                env={**os.environ, "SAMPLE": text, "RC": str(rc)},
                cwd=tmp_path,
                capture_output=True,
                timeout=15,
            )
            clean = rc == 0 and not text
            assert (result.returncode == 0) == clean
            assert (b"accepted" in result.stdout) == clean


@pytest.mark.parametrize("job", gate.JOBS)
def test_actual_first_and_last_steps(job, tmp_path):
    output = tmp_path / "output"
    # A relative output avoids passing a Windows drive path to a POSIX shell.
    # Select Git Bash explicitly on Windows (System32/bash may be WSL).
    bash = str(_git_bash(os.get_exec_path())) if os.name == "nt" else shutil.which("bash")
    assert bash and Path(bash).is_file()
    env = dict(
        {
            k: v
            for k, v in os.environ.items()
            if k.upper() in {"SYSTEMROOT", "PATH", "TEMP", "TMP", "WINDIR"}
        },
        LC_ALL="C",
        GITHUB_OUTPUT=output.name,
        GITHUB_RUN_ATTEMPT="1",
        HOSTING="github-hosted",
        SYSTEM="Windows",
        ARCH="X64",
        JOB=job,
        REPO="Dudzian/Dudzian",
        GITHUB_REPOSITORY_ID="1062027034",
        PR_REPO_ID="1062027034",
        TARGET_REPO="Dudzian/Dudzian",
        TARGET_REPO_ID="1062027034",
        ACTION="synchronize",
        BEFORE="62c73616e9646640e40c3117402a6fa1d50fd9bd"
        if job == "winvault"
        else "bf95249bdd73c138cac3b66ffea596ea6c567861",
        AFTER=SHA,
        GITHUB_SHA="c" * 40,
        EVENT_SHA="c" * 40,
        EVENT="pull_request",
        PR="3306",
        DRAFT="true",
        PR_REPO="Dudzian/Dudzian",
        PR_HEAD=SHA,
        PR_BRANCH="security-3280-final-integration",
        PR_BASE="a6b623077cab2f6fa37c03f7b3f2afb37b6032db",
        PR_TARGET="main",
        GITHUB_REF="refs/pull/3306/merge",
        PIN_HEAD=SHA,
        PIN_TREE=SHA,
        PIN_INTEGRATION=SHA,
        PROFILE="winvault-only-v2" if job == "winvault" else "native-only-v4",
        PR_STATE="open",
    )
    first, *_, last = steps(job)

    def shell(step, **changes):
        return subprocess.run(
            [bash, "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
            cwd=tmp_path,
            env={**env, **changes},
            capture_output=True,
            timeout=15,
        ).returncode

    for base in (env["PR_BASE"], "1bf0da2bf74c0b8fbde7e5af2c751667ae924683"):
        assert shell(first, PR_BASE=base) == 0
        assert output.read_text().strip() == "source=" + SHA
        output.unlink()
    for key, value in (
        ("HOSTING", "self-hosted"),
        ("HOSTING", ""),
        ("HOSTING", "unknown"),
        ("SYSTEM", "Linux"),
        ("ARCH", "ARM64"),
        ("JOB", "regression"),
        ("GITHUB_REPOSITORY_ID", "0"),
        ("PR_REPO_ID", "0"),
        ("ACTION", "opened"),
        ("ACTION", "reopened"),
        ("ACTION", "ready_for_review"),
        ("ACTION", ""),
        ("BEFORE", ""),
        ("BEFORE", SHA),
        ("AFTER", ""),
        ("AFTER", "d" * 40),
        ("GITHUB_SHA", ""),
        ("GITHUB_SHA", SHA),
        ("EVENT_SHA", "e" * 40),
        ("PROFILE", "native-only-v1"),
        ("PR_HEAD", ""),
        ("PR_HEAD", SHA[:-1]),
        ("PR_HEAD", SHA + "a"),
        ("PR_HEAD", SHA.upper()),
        ("PR_HEAD", SHA[:-1] + "\n"),
        ("PR_REPO", "fork/repo"),
        ("PR_BASE", SHA),
        ("PR_BASE", ""),
        ("PR_BASE", env["PR_BASE"].upper()),
        ("PR_BASE", env["PR_BASE"] + "\n"),
        ("PR_BASE", "0c8f6375e9ebd1115b32b1b7e92b2ef1b2143781"),
        ("TARGET_REPO_ID", "0"),
        ("TARGET_REPO", "other/repo"),
        ("PR", "3307"),
        ("PROFILE", "native-only-v2"),
        ("PROFILE", "native-only-v3"),
        ("PR_TARGET", "other"),
        ("GITHUB_REF", "refs/pull/3306/head"),
        ("PIN_HEAD", ""),
        ("PIN_TREE", ""),
        ("PIN_INTEGRATION", "b" * 40),
        ("PROFILE", "full"),
        ("PROFILE", ""),
        ("PIN_HEAD", "b" * 40),
        ("DRAFT", "false"),
        ("GITHUB_RUN_ATTEMPT", "2"),
    ):
        assert shell(first, **{key: value}) != 0
        assert not output.exists()
    push = dict(
        EVENT="push",
        EVENT_SHA=SHA,
        FORCED="false",
        DELETED="false",
        GITHUB_REF="refs/heads/security-3280-final-integration",
        BEFORE="62c73616e9646640e40c3117402a6fa1d50fd9bd"
        if job == "winvault"
        else "bf95249bdd73c138cac3b66ffea596ea6c567861",
        GITHUB_SHA=SHA,
        PR_HEAD="",
    )
    assert shell(first, **push) != 0 and not output.exists()
    for change in (
        {"FORCED": "true"},
        {"FORCED": ""},
        {"DELETED": "true"},
        {"DELETED": ""},
        {"AFTER": ""},
        {"AFTER": "d" * 40},
        {"BEFORE": SHA},
        {"BEFORE": "acde84a6035b9b806cb4ddc5b8881f2114f339cd"},
        {"GITHUB_REF": "refs/heads/main"},
        {"GITHUB_SHA": ""},
        {"GITHUB_SHA": SHA.upper()},
        {"GITHUB_SHA": SHA[:-1]},
        {"GITHUB_RUN_ATTEMPT": "2"},
    ):
        assert shell(first, **{**push, **change}) != 0 and not output.exists()
    del env["HOSTING"]
    assert shell(first) != 0 and not output.exists()
    env.update(BOUNDARY="success", REVISION="success", NATIVE="success")
    assert shell(last) == 0
    for phase in ("BOUNDARY", "REVISION", "NATIVE"):
        for result in ("skipped", "failure", "cancelled", ""):
            assert shell(last, **{phase: result}) != 0


@pytest.mark.parametrize("job", gate.JOBS)
def test_runtime_bindings(job):
    env = dict(
        gate.BOUNDARY,
        GITHUB_JOB=job,
        GITHUB_RUN_ID="1",
        E2_SOURCE=SHA,
        E2_PREFLIGHT=SHA,
        E2_VERIFIED=SHA,
    )
    with patch.dict(os.environ, env):
        assert SHA in gate.identity(job)
        for key in env:
            with patch.dict(os.environ, {key: "mismatch"}), pytest.raises(RuntimeError):
                gate.identity(job)
        with patch.dict(os.environ, {"GITHUB_JOB": "regression"}), pytest.raises(RuntimeError):
            gate.authorize(job)


def test_no_native_entry_from_ordinary_job():
    with patch.dict(os.environ, GITHUB_JOB="regression"), patch.object(probe, "_batch") as batch:
        with pytest.raises(RuntimeError):
            probe._vault()
        with pytest.raises(RuntimeError):
            probe._worker("synthetic", "write", b"", Mock(), bytes(32))
        native = Mock()
        with pytest.raises(RuntimeError):
            probe._owned_cleanup(native, "synthetic", b"", bytes(32))
        assert not native.mock_calls
        batch.assert_not_called()


@pytest.mark.parametrize("mode", ["preflight", "hash", "missing", "extra", "install"])
def test_failed_preparation_cannot_launch(mode, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lock = tmp_path / "source/tests/update/winvault.lock"
    lock.parent.mkdir(parents=True)
    lock.write_bytes({"missing": LOCK.split(b"\n", 1)[1], "extra": LOCK + LOCK}.get(mode, LOCK))
    if mode == "install":
        (tmp_path / "lib").mkdir()
    with (
        patch.object(
            gate,
            "runtime",
            return_value="fixture",
            side_effect=RuntimeError if mode == "preflight" else None,
        ),
        patch.object(gate, "download", return_value=b"untrusted") as download,
        patch.object(gate.subprocess, "run") as child,
    ):
        with pytest.raises((RuntimeError, FileExistsError)):
            gate.run("winvault")
        assert download.call_count == int(mode == "hash")
        child.assert_not_called()
        assert not (tmp_path / "ready").exists()


@pytest.mark.parametrize("job", gate.JOBS)
def test_evidence_requires_complete_sequence(job, capsys):
    lines = gate.expected_lines(job)
    assert len(lines) == (28 if job == "winvault" else 1)

    def check(values, code=0, err=b""):
        gate.evidence(job, subprocess.CompletedProcess([], code, "\n".join(values).encode(), err))

    check(lines)
    for i in range(len(lines)):
        with pytest.raises(RuntimeError):
            check(lines[:i] + lines[i + 1 :])
    for args in [(lines, 1), (lines, 0, b"private"), (lines + ["private"],), (lines * 2,)]:
        with pytest.raises(RuntimeError):
            check(*args)
    assert "private" not in capsys.readouterr().out


def test_implicit_license_sync_and_explicit_promotion_cannot_touch_windows(monkeypatch):
    from tests import conftest
    from types import SimpleNamespace

    class Backend:
        _read_credential = Mock()
        _set_password = Mock()
        _delete_password = Mock()

    native = Backend()
    original = [native._read_credential, native._set_password, native._delete_password]
    default = Mock()
    fail = object()
    modules = {
        "keyring": default,
        "keyring.backends.fail": SimpleNamespace(Keyring=lambda: fail),
        "keyring.backends.Windows": SimpleNamespace(WinVaultKeyring=Backend),
    }
    monkeypatch.setattr(conftest, "import_module", modules.__getitem__)
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "untrusted")
    conftest._protect_windows_test_session()
    default.set_keyring.assert_called_once_with(fail)
    assert os.environ["PYTHON_KEYRING_BACKEND"] == "keyring.backends.fail.Keyring"
    for operation in (native._read_credential, native._set_password, native._delete_password):
        with pytest.raises(pytest.fail.Exception, match="dedicated WinVault"):
            operation("synthetic")
    for call in original:
        call.assert_not_called()


def test_cha_collection_and_execution_are_distinct():
    reports = gate.CHAReports()
    item = Mock(nodeid=gate.CHA)
    for nodes in ([], [item, item], [Mock(nodeid="other")]):
        with pytest.raises(RuntimeError):
            reports.pytest_collection_finish(Mock(items=nodes, testsfailed=0))
    reports.pytest_collection_finish(Mock(items=[item], testsfailed=0))
    phases = [(gate.CHA, p, "passed") for p in ("setup", "call", "teardown")]
    for partial in ([], phases[1:], phases[:2], phases * 2, phases[::-1]):
        reports.results = partial
        with pytest.raises(RuntimeError):
            reports.validate(0)
    reports.results = phases
    with pytest.raises(RuntimeError):
        reports.validate(1)
    reports.validate(0)


def test_native_cha_ordinary_entry_and_spawn_denied(monkeypatch):
    from tests.licensing import test_cha_root_proof_signed_attempt as target

    monkeypatch.setenv("GITHUB_JOB", "regression")
    with pytest.raises(RuntimeError, match="WinVault gate denied"):
        target._session_vault()
    ready = Mock()
    with pytest.raises(RuntimeError, match="WinVault gate denied"):
        target._process_checkpoint_flow("", None, None, (), ready, None, None, ("a", "b"))
    ready.put.assert_not_called()


def test_cha_cleanup_must_prove_absence():
    from tests.licensing import test_cha_root_proof_signed_attempt as target

    backend = Mock()
    with patch.object(gate, "authorize") as authorize:
        for index in range(3):
            values = [None] * 3
            values[index] = object()
            backend._read_credential.side_effect = values
            with pytest.raises(RuntimeError, match="namespace not empty"):
                target._check_vault_empty(backend, "test", ["master", "key"])
        backend._read_credential.side_effect = [None] * 3
        target._check_vault_empty(backend, "test", ["master", "key"])
        authorize.assert_called_with("winvault-cha")


def test_cha_only_in_dedicated_job_even_on_unrelated_branches():
    assert gate.CHA == (
        "tests/licensing/test_cha_root_proof_signed_attempt.py"
        "::test_windows_credential_manager_custody_lifecycle_and_spawned_finalization"
    )
    jobs = workflow("ci")
    (shard,) = [
        s["run"].split("cha-signed-attempt)")[1].split(";;")[0]
        for s in jobs["licensing-security-durability"]["steps"]
        if "cha-signed-attempt)" in s.get("run", "")
    ]
    assert "--deselect=" + gate.CHA in shard
    assert "if " not in shard and "GITHUB_" not in shard
    revision, native = steps("winvault-cha")[2:4]
    assert "bot_core tests deployment .gitattributes" in revision["run"]
    assert native["run"].index("verify_cha_payload.py") < native["run"].index("winvault_gate.py")


@pytest.mark.parametrize("job", gate.JOBS)
def test_git_verifier_precedes_payload_execution(job):
    script = steps(job)[3]["run"]
    assert script.startswith("set -euo pipefail\n")
    verifier = (
        'git --no-replace-objects cat-file blob "$E2_VERIFIED:tests/update/verify_cha_payload.py" | '
        '"$tool" -I -S -B - "$stage" ' + job + " "
    )
    before, creation, after = script.split(verifier)
    assert 'git ls-tree -rz "$E2_VERIFIED"' in before
    assert '> "$stage/tree"' in before and "archive" not in script and "tar -xf" not in script
    assert creation == after.splitlines()[0] + " materialize\n"
    assert '"$tool" -I' not in before
    assert re.fullmatch("[a-f0-9]{64}", after.splitlines()[0])
    assert after.replace("# End CHA payload\n", "").splitlines()[1:] == [
        'cd "$stage"',
        '"$tool" -I -S -B source/tests/update/winvault_gate.py',
    ]


def test_win_vault_exact_inventory(tmp_path):
    import hashlib

    from tests.update.verify_cha_payload import WINVAULT, verify

    source = tmp_path / "source"
    inventory = tmp_path / "tree"
    records = []
    for name in sorted(WINVAULT):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        oid = hashlib.sha1(b"blob 0\0").hexdigest()
        records.append(f"100644 blob {oid}\t{name}\0".encode())
    assert len(records) == 7
    tree = b"".join(records)
    inventory.write_bytes(tree)
    digest = hashlib.sha256(tree).hexdigest()
    verify(tmp_path, "winvault", digest)
    for invalid in (
        tree[:-1],
        tree + records[0],
        tree.replace(b"100644", b"120000"),
        tree.replace(b"tests/", b"../"),
        b"".join(records[:-1]),
    ):
        inventory.write_bytes(invalid)
        with pytest.raises(ValueError):
            verify(tmp_path, "winvault", hashlib.sha256(invalid).hexdigest())
    inventory.write_bytes(tree)
    with pytest.raises(ValueError, match="Git inventory mismatch"):
        verify(tmp_path, "winvault", "0" * 64)
    gate_file = source / "tests/update/winvault_gate.py"
    gate_file.write_bytes(b"# changed")
    with pytest.raises(ValueError, match="Git blob mismatch"):
        verify(tmp_path, "winvault", digest)
    gate_file.unlink()
    with pytest.raises(ValueError, match="missing path"):
        verify(tmp_path, "winvault", digest)
    gate_file.touch()
    (source / "unused").mkdir()
    with pytest.raises(ValueError, match="unexpected directory"):
        verify(tmp_path, "winvault", digest)


def test_raw_blobs_ignore_filters_and_eol(tmp_path, monkeypatch):
    from tests.update.verify_cha_payload import materialize

    monkeypatch.chdir(tmp_path)
    for args in (
        ["init", "-q"],
        ["config", "core.autocrlf", "true"],
        ["config", "core.eol", "crlf"],
        ["config", "filter.poison.smudge", "exit 1"],
        ["config", "filter.poison.required", "true"],
    ):
        subprocess.run(["git", *args], check=True)
    (tmp_path / ".gitattributes").write_bytes(b"* text eol=crlf filter=poison\n")
    data = {"lf": b"a\nb\n", "crlf": b"a\r\nb\r\n", "binary": b"\x00\xff\r\n\x1a", "empty": b""}
    expected = {
        name: subprocess.check_output(
            ["git", "hash-object", "--no-filters", "-w", "--stdin"], input=raw
        )
        .strip()
        .decode()
        for name, raw in data.items()
    }
    root = tmp_path / "source"
    root.mkdir()
    materialize(root, expected)
    assert {f.name: f.read_bytes() for f in root.iterdir()} == data
    with pytest.raises(ValueError, match="nonempty"):
        materialize(root, expected)


@pytest.mark.parametrize("defect", ["size", "type", "oid", "truncate", "extra", "content", "exit"])
def test_raw_batch_refuses_corruption(tmp_path, defect):
    import hashlib
    from tests.update.verify_cha_payload import materialize

    raw = b"private-marker\n"
    oid = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    packet = f"{oid} blob {len(raw)}\n".encode() + raw + b"\n"
    altered = {
        "size": packet.replace(b" 15", b" -1"),
        "type": packet.replace(b"blob", b"tree"),
        "oid": b"0" * 40 + packet[40:],
        "truncate": packet[:-1],
        "extra": packet + b"x",
        "content": packet.replace(b"marker", b"xxxxxx"),
        "exit": packet,
    }
    with (
        patch(
            "tests.update.verify_cha_payload.subprocess.run",
            return_value=Mock(stdout=altered[defect]),
            side_effect=subprocess.CalledProcessError(1, "git") if defect == "exit" else None,
        ),
        pytest.raises((ValueError, subprocess.CalledProcessError)) as caught,
    ):
        materialize(tmp_path, {"file": oid})
    assert "private-marker" not in str(caught.value)


@pytest.mark.parametrize(
    "reason",
    [
        "REPARSE",
        "KIND",
        "DEVICE",
        "LINKS",
        "ID_DIFF",
        "VOLUME_DIFF",
        "ID_MATCH",
        "UNRESOLVED",
        "QUERY",
    ],
)
def test_windows_identity_diagnostics_never_authorize(reason):
    from types import SimpleNamespace

    from tests.update import windows_contracts as w

    path = Path("private-marker")
    files = Mock()
    files.GetFileInformationByHandle.return_value = (
        {"REPARSE": 0x400, "KIND": 16}.get(reason, 0),
        None,
        None,
        None,
        0x80000001,
        0,
        0,
        2 if reason == "LINKS" else 1,
        0x80000002,
        0x80000003,
    )
    if reason == "QUERY":
        files.GetFileInformationByHandle.side_effect = ValueError("private-marker")
    files.GetFileType.return_value = 2 if reason == "DEVICE" else 1
    files.GetFinalPathNameByHandle.return_value = "other-marker"
    previous = SimpleNamespace(
        st_dev=1 if reason == "VOLUME_DIFF" else 0x80000001,
        st_ino=2 if reason == "ID_DIFF" else 0x8000000280000003,
        st_file_attributes=0,
    )
    with pytest.raises((w.fs.LocalSigningCustodyError, ValueError)) as caught:
        w.fs._qualify(
            object(), path, (files, None, None), frozenset(), directory=False, custody=True
        )
    observed = w._failure(caught.value, {} if reason == "UNRESOLVED" else {path: previous})
    prefix = "OBJECT_FILE_"
    if reason in ("ID_DIFF", "VOLUME_DIFF", "ID_MATCH"):
        prefix += "FINAL_PATH_"
    elif reason in ("UNRESOLVED", "QUERY"):
        prefix = "OBJECT_"
    assert observed == prefix + reason
    assert "marker" not in observed


def test_native_forbids_ml_before_import_and_denies_wheel_redirects():
    with patch.dict(gate.sys.modules, {"lightgbm": Mock()}), pytest.raises(RuntimeError):
        gate.require_no_ml()
    with (
        patch.object(gate.importlib.util, "find_spec", return_value=object()),
        pytest.raises(RuntimeError),
    ):
        gate.require_no_ml()
    with (
        patch.object(gate.importlib.util, "find_spec", return_value=None),
        patch.object(gate.sys, "modules", {}),
    ):
        gate.require_no_ml()
    with pytest.raises(PermissionError):
        gate.deny_network("import", ("lightgbm.basic",))
    with pytest.raises(PermissionError):
        gate.NoRedirect().redirect_request()
