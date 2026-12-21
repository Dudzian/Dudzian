"""Portable refusal tests. No native keyring client is created here."""

import os
from pathlib import Path
import re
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
    assert spec["runs-on"] == "windows-2025" and spec["permissions"] == {"contents": "read"}
    assert not set(spec) & {"needs", "services", "container", "environment", "continue-on-error"}
    boundary, checkout, revision, native, terminal = spec["steps"]
    assert boundary["id"] == "boundary" and "uses" not in boundary
    for name, context in [("HOSTING", "environment"), ("SYSTEM", "os"), ("ARCH", "arch")]:
        assert boundary["env"][name] == "${{ runner." + context + " }}"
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


@pytest.mark.parametrize("job", gate.JOBS)
def test_actual_first_and_last_steps(job, tmp_path):
    output = tmp_path / "output"
    env = dict(
        os.environ,
        GITHUB_OUTPUT=str(output),
        GITHUB_RUN_ATTEMPT="1",
        HOSTING="github-hosted",
        SYSTEM="Windows",
        ARCH="X64",
        JOB=job,
        REPO="Dudzian/Dudzian",
        EVENT="pull_request",
        PR="3306",
        DRAFT="true",
        PR_REPO="Dudzian/Dudzian",
        PR_HEAD=SHA,
        PR_BRANCH="security-3280-final-integration",
        PR_BASE="1bf0da2bf74c0b8fbde7e5af2c751667ae924683",
    )
    first, *_, last = steps(job)

    def shell(step, **changes):
        return subprocess.run(
            ["bash", "-ec", step["run"]], env={**env, **changes}, capture_output=True, timeout=15
        ).returncode

    assert shell(first) == 0
    assert output.read_text().strip() == "source=" + SHA
    output.unlink()
    for key, value in (
        ("HOSTING", "self-hosted"),
        ("HOSTING", ""),
        ("HOSTING", "unknown"),
        ("SYSTEM", "Linux"),
        ("ARCH", "ARM64"),
        ("JOB", "regression"),
        ("PR_HEAD", ""),
        ("PR_REPO", "fork/repo"),
        ("PR_BASE", SHA),
        ("DRAFT", "false"),
        ("GITHUB_RUN_ATTEMPT", "2"),
    ):
        assert shell(first, **{key: value}) != 0
        assert not output.exists()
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
        'git show "$E2_VERIFIED:tests/update/verify_cha_payload.py" | '
        '"$tool" -I -S -B - "$stage" ' + job + " "
    )
    before, after = script.split(verifier)
    assert 'git ls-tree -rz "$E2_VERIFIED"' in before
    assert before.index('> "$stage/tree"') < before.index('tar -xf - -C "$stage/source"')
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
    assert len(records) == 6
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
