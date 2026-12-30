"""Portable checks of the evidence logic. No access to native credential stores."""

from contextlib import nullcontext
import hmac
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from bot_core.security import license_keyring
from tests.update import windows_contracts as w, winvault_probe as vault


@pytest.mark.parametrize(
    "runner", ["UNKNOWN", "DIAGNOSTIC_INCOMPLETE", "UNEXPECTED_DENIAL", "READ_OK"]
)
def test_compare_requires_both_observations(tmp_path, monkeypatch, runner):
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    monkeypatch.setenv("RUNNER_TEMP", str(left))
    with (
        patch.object(w.tempfile, "gettempdir", return_value=str(right)),
        patch.object(w, "_probe", side_effect=[runner, "READ_OK"]) as probe,
    ):
        assert w._compare() is (runner == "READ_OK")
        assert probe.call_count == 2


def test_comparison_rejects_alias_nested_missing_and_unknown(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    assert w._relation(tmp_path, tmp_path) == "SAME_ROOT"
    assert w._relation(tmp_path, sub) == "ROOT_IDENTITY_UNRESOLVED"
    assert w._relation(sub, tmp_path / "missing") == "ROOT_UNAVAILABLE"
    with patch.object(w, "_identity", return_value=((3, 1), tmp_path)):
        assert w._relation(sub, tmp_path) == "SAME_ROOT"
    with patch.object(w, "_identity", side_effect=RuntimeError):
        assert w._relation(tmp_path, sub) == "ROOT_IDENTITY_UNRESOLVED"


@pytest.mark.parametrize(
    "kind", ["file", "parent", "ancestor", "owner", "read", "hardlink", "junction", "missing"]
)
def test_earlier_error_never_proves_denial(monkeypatch, kind):
    def unrelated(path):
        raise w.TrustedUpdateKeyError("earlier check")

    monkeypatch.setattr(w, "read_trusted_hmac_key", unrelated)
    with pytest.raises(ValueError):
        w._require_denial(Path("fixture"), kind)


def _model(path, kind):
    files, security = Mock(), Mock()
    directory = kind in ("parent", "ancestor", "junction")
    handle = files.CreateFile.return_value
    files.GetFileType.return_value = 1
    files.GetFinalPathNameByHandle.return_value = str(path)
    attrs = (16 if directory else 0) | (1024 if kind == "junction" else 0)
    files.GetFileInformationByHandle.return_value = [
        attrs,
        0,
        0,
        0,
        1,
        0,
        0,
        2 if kind == "hardlink" else 1,
    ]
    descriptor = security.GetSecurityInfo.return_value
    descriptor.GetSecurityDescriptorOwner.return_value = "other" if kind == "owner" else "user"
    acl = descriptor.GetSecurityDescriptorDacl.return_value
    if kind == "null":
        descriptor.GetSecurityDescriptorDacl.return_value = None
    if kind == "query":
        security.GetSecurityInfo.side_effect = OSError
    security.ConvertSidToStringSid.side_effect = str
    ace = ((9 if kind == "unsupported" else 0, 0), 1 if kind == "read" else 2, "S-1-0-0")
    acl.GetAceCount.return_value = 1
    acl.GetAce.return_value = ace
    if kind == "stale":
        acl.GetAceCount.return_value = 2
        acl.GetAce.side_effect = [((0, 0), 2, "user"), OSError()]
    native = (files, security, None)
    trusted = frozenset({"user"})
    with (
        patch.object(w.fs, "_qualify_volume"),
        patch.object(w.fs, "pinned_directory", return_value=nullcontext((native, trusted))),
    ):
        if kind == "read":
            with w.trusted_key._windows_key_descriptor(path):
                pytest.fail("unexpected read")
        else:
            w.fs._qualify(
                handle, path, native, trusted, directory=directory, custody=kind != "ancestor"
            )


@pytest.mark.parametrize(
    "kind", ["file", "parent", "ancestor", "owner", "read", "hardlink", "junction"]
)
def test_specific_production_rejection(monkeypatch, kind):
    def reader(path):
        target = {
            "parent": path.parent,
            "ancestor": path.parent.parent,
            "junction": path.parent,
        }.get(kind, path)
        try:
            _model(target, kind)
        except w.TrustedUpdateKeyError:
            raise
        except w.fs.LocalSigningCustodyError:
            raise w.TrustedUpdateKeyError("reader") from None

    monkeypatch.setattr(w, "read_trusted_hmac_key", reader)
    assert w._require_denial(Path("outer/private/key"), kind) == "EXPECTED_DENIAL_CONFIRMED"


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("null", "FILE_NULL_DACL"),
        ("unsupported", "FILE_EXPLICIT_UNSUPPORTED"),
        ("stale", "UNKNOWN_QUERY"),
        ("query", "UNKNOWN_QUERY"),
    ],
)
def test_acl_evidence(kind, reason):
    with pytest.raises((w.fs.LocalSigningCustodyError, OSError)) as caught:
        _model(Path("private/key"), kind)
    assert w.acl_code(caught.value) == "NTFS_ACL_" + reason
    assert w.acl_code(ValueError()) == "NTFS_ACL_UNKNOWN_QUERY"


@pytest.mark.parametrize(
    "mode",
    [
        "ok",
        "different_64",
        "short",
        "missing",
        "write_error",
        "read_error",
        "disabled",
        "log_error",
        "log_success",
        "backend_error",
    ],
)
def test_write_and_first_read(monkeypatch, mode, capsys):
    monkeypatch.setattr(vault, "_authorize", lambda: None)  # memory-only backend
    record = []
    native = Mock()
    backend = [native]
    keyring = SimpleNamespace(set_keyring=lambda store: backend.__setitem__(0, store))

    def write(service, user, value):
        record.append(value)
        if mode in ("log_error", "log_success"):
            print(value)
        if mode in ("write_error", "log_error"):
            raise OSError()

    def read(service, user):
        if not record or user == "other":
            return None
        if backend[0] is not native:
            return record[0] if mode == "disabled" else None
        if mode == "read_error":
            raise RuntimeError()
        return {"different_64": "z" * 64, "short": "a", "missing": None}.get(mode, record[0])

    native._read_credential.return_value = None
    native.set_password.side_effect = write
    modules = {
        "keyring": keyring,
        "keyring.backends.Windows": SimpleNamespace(WinVaultKeyring=lambda: native),
        "keyring.backends.fail": SimpleNamespace(Keyring=object),
    }
    if mode == "backend_error":
        del modules["keyring.backends.Windows"]
    monkeypatch.setattr(vault, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    monkeypatch.setattr(license_keyring, "read_existing_password", read)
    pipe = Mock()
    with (
        patch.object(vault.logging, "basicConfig"),
        nullcontext() if mode == "ok" else pytest.raises(SystemExit),
    ):
        vault._worker("synthetic", "write", b"", pipe, bytes(32))
    if record:
        pipe.send_bytes.assert_called_once_with(
            hmac.digest(bytes(32), b"vault-probe-v1\0" + record[0].encode(), "sha256")
        )
        output = capsys.readouterr()
        assert record[0] not in output.out + output.err
    pipe.close.assert_called_once()


@pytest.mark.parametrize(
    "mode", ["ok", "short", "extra", "wrong", "timeout", "stuck", "exit", "no_packet"]
)
def test_bounded_ipc_and_reaping(mode):
    ctx, reader, writer, proc = Mock(), Mock(), Mock(), Mock()
    ctx.Pipe.return_value = reader, writer
    ctx.Process.return_value = proc
    expected = b"x" * 32
    proc.exitcode = {"exit": 1, "timeout": None, "stuck": None}.get(mode, 0)
    proc.is_alive.side_effect = [proc.exitcode is None, mode == "stuck", False]
    reader.poll.return_value = mode != "no_packet"
    first = {"short": b"x", "wrong": b"y" * 32}.get(mode, expected)
    reader.recv_bytes.side_effect = [first, expected if mode == "extra" else EOFError()]
    with nullcontext() if mode == "ok" else pytest.raises(ValueError):
        vault._batch(ctx, "synthetic", "read", [expected, bytes(32)])
    if proc.exitcode is None:
        proc.terminate.assert_called_once()
    if mode == "stuck":
        proc.kill.assert_called_once()
    reader.close.assert_called_once()
    writer.close.assert_called_once()
    proc.close.assert_called_once()


@pytest.mark.parametrize(
    "mode", ["own", "absent", "foreign", "replaced", "delete_error", "retained"]
)
def test_cleanup_only_own_record(mode, monkeypatch):
    monkeypatch.setattr(vault, "_authorize", lambda: None)  # memory-only backend

    class Record(dict):
        value = "a" * 64

    record = Record(UserName="other" if mode == "foreign" else "owner")
    native = Mock()
    native._read_credential.side_effect = [
        None if mode == "absent" else record,
        record if mode == "retained" else None,
        None,
        None,
    ]
    if mode == "delete_error":
        native._delete_password.side_effect = OSError
    expected = vault._witness("b" * 64 if mode == "replaced" else record.value, bytes(32))
    with nullcontext() if mode in ("own", "absent") else pytest.raises((ValueError, OSError)):
        vault._owned_cleanup(native, "synthetic", expected, bytes(32))
    if mode in ("absent", "foreign", "replaced"):
        native._delete_password.assert_not_called()
    else:
        native._delete_password.assert_called_once_with("synthetic")


@pytest.mark.parametrize("failure", ["write", "read", "restart", "cleanup"])
def test_vault_always_attempts_cleanup(failure, monkeypatch):
    monkeypatch.setattr(vault, "_authorize", lambda: None)  # memory-only backend
    actions = []

    def batch(ctx, service, action, witness, count=1):
        actions.append(action)
        if action == failure:
            raise TimeoutError()

    monkeypatch.setattr(vault, "_batch", batch)
    with pytest.raises(TimeoutError):
        vault._vault()
    assert actions[-1] == "cleanup"


def test_sarif_summary_requires_local_run_and_checkout(tmp_path):
    import copy
    from itertools import product
    import json
    import os
    import subprocess
    import sys

    import yaml

    workflow = Path(__file__).resolve().parents[2] / ".github/workflows/codeql.yml"
    shell = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["analyze"]["steps"][3][
        "run"
    ]
    code = shell.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args],
            cwd=checkout,
            text=True,
            timeout=10,
        ).strip()

    git("init", "-q")
    git("commit", "--allow-empty", "--no-gpg-sign", "-qm", "fixture")
    head = git("rev-parse", "HEAD")
    event = tmp_path / "event.json"
    payload = {
        "repository": {"full_name": "Dudzian/Dudzian"},
        "ref": "refs/heads/main",
        "after": head,
    }
    event.write_text(json.dumps(payload))
    env = dict(
        os.environ,
        GITHUB_EVENT_NAME="push",
        GITHUB_SHA=head,
        GITHUB_REF=payload["ref"],
        GITHUB_SERVER_URL="https://github.com",
        GITHUB_REPOSITORY="Dudzian/Dudzian",
        GITHUB_EVENT_PATH=str(event),
        ANALYSIS_REVISION=head,
        SOURCE_HEAD=head,
        SARIF_DIRECTORY=str(tmp_path),
        RUNNER_TEMP=str(tmp_path),
    )
    rule = "py/clear-text-logging-sensitive-data"
    location = {
        "physicalLocation": {
            "artifactLocation": {"uri": "scripts/diagnose_stage9_stage41b_coexistence.py"}
        }
    }
    valid = {
        "tool": {"driver": {"name": "CodeQL", "rules": [{"id": rule}, {"id": "other"}]}},
        "automationDetails": {"id": "/language:python/"},
        "invocations": [{"executionSuccessful": True}],
        "versionControlProvenance": [
            {"revisionId": head, "repositoryUri": "https://github.com/Dudzian/Dudzian"}
        ],
        "results": [{"ruleIndex": 0, "message": {"text": "fixture"}, "locations": [location]}],
    }

    def check(runs, count=None):
        (tmp_path / "case.sarif").write_text(json.dumps({"version": "2.1.0", "runs": runs}))
        subprocess.run(
            [sys.executable, "-I", "-"],
            input=code,
            cwd=checkout,
            env=env,
            text=True,
            timeout=15,
            check=True,
        )
        report = json.loads((tmp_path / "codeql-alert-54-summary.json").read_text())
        assert report["schema_version"] == 4 and report["qualification"] == "UNQUALIFIED"
        assert report["status"] == "INCONCLUSIVE"
        assert report["target_location_count"] is report["counts"] is None
        assert report["unresolved_locations"] is True
        assert report.get("document_location_count") == count
        if report["reason"] != "CHECKOUT":
            assert report["analysis_revision"] == head
        if count is None:
            assert report["reason"] not in ("NONE", "MISSING_TARGET_COVERAGE_PROOF")
            assert "document_counts" not in report
            return None
        assert report["reason"] == "MISSING_TARGET_COVERAGE_PROOF"
        assert report["checkout_stage"] == "VERIFIED"
        return report["document_counts"]

    partial = copy.deepcopy(valid)
    partial["artifacts"] = [{"location": {"uri": "other.py"}, "roles": ["analysisTarget"]}]
    partial["invocations"][0]["arguments"] = ["--include=other.py"]
    partial["results"] = []
    check([partial], 0)
    unexpected = checkout / "extra.py"
    unexpected.touch()
    check([valid])
    unexpected.unlink()
    event.write_text(json.dumps({**payload, "repository": {"full_name": "other/repo"}}))
    check([valid])
    event.write_text(json.dumps(payload))

    assert check([valid], 1)["locations"]["reported_violation"] == 1
    for kind, group in (
        ("pass", "non_violation"),
        ("notApplicable", "non_violation"),
        ("informational", "non_violation"),
        ("open", "review"),
        ("review", "review"),
    ):
        case = copy.deepcopy(valid)
        case["results"][0].update(kind=kind, level="none", locations=[location, location])
        counts = check([case], 2)
        assert counts["locations"][group] == 2 and counts["results"][group] == 1
    for attrs, group in [
        ({"baselineState": "absent"}, "absent"),
        ({"suppressions": [{"kind": "external"}]}, "review"),
        ({"suppressions": [{"kind": "inSource", "status": "accepted"}]}, "review"),
        ({"suppressions": [{"kind": "external", "status": "rejected"}]}, "reported_violation"),
    ]:
        case = copy.deepcopy(valid)
        case["results"][0].update(attrs)
        assert check([case], 1)["results"][group] == 1
    for attrs in [
        {"kind": "unknown"},
        {"kind": "pass", "level": "error"},
        {"baselineState": None},
        {"suppressions": [{"kind": "unknown"}]},
        {"suppressions": [{"kind": "external", "status": "other"}]},
    ]:
        case = copy.deepcopy(valid)
        case["results"][0].update(attrs)
        check([case])
    check([{**valid, "results": []}], 0)
    check([valid, valid], 2)
    check([])
    check([{k: v for k, v in valid.items() if k != "results"}])
    check([valid, {**valid, "versionControlProvenance": [{"revisionId": "a" * 40}]}])
    check([valid, {**valid, "invocations": [{"executionSuccessful": False}]}])
    check([{**valid, "results": [{"ruleIndex": 0, "rule": {"index": 1}}]}])
    other = copy.deepcopy(valid)
    other["tool"]["driver"]["rules"] = []
    other["results"] = [{"ruleId": rule, "locations": [location]}]
    check([valid, other])
    other["tool"]["extensions"] = [{"name": "Q", "rules": [{"id": rule}]}]
    check([other])
    other["results"] = [
        {
            "rule": {"toolComponent": {"name": "Q"}, "index": 0},
            "message": {"text": "fixture"},
            "locations": [location],
        }
    ]
    check([other], 1)
    other["tool"]["extensions"][0]["rules"].append({"id": rule})
    check([other])
    for enabled, external, artifact in product(
        (True, False), (True, False), ("index", "consistent", "conflict", "empty")
    ):
        _check_sarif_invocation(check, copy.deepcopy(valid), enabled, external, artifact)
    _check_sarif_extension(check, copy.deepcopy(valid))
    check([{**valid, "versionControlProvenance": [{"revisionId": head}], "results": []}])
    for message in (None, {}, {"text": " "}):
        check(
            [{**valid, "results": [{"ruleIndex": 1, "locations": [location], "message": message}]}]
        )
    env["ANALYSIS_REVISION"] = "b" * 40
    check([valid])
    report = json.loads((tmp_path / "codeql-alert-54-summary.json").read_text())
    assert report["checkout_stage"] == "ANALYSIS_REVISION"


def _check_sarif_invocation(check, run, enabled, external, artifact):
    rule = run["tool"]["driver"]["rules"][0]
    override = {"descriptor": {"id": rule["id"], "index": 0}, "configuration": {"enabled": enabled}}
    run["invocations"].append(
        {"executionSuccessful": True, "ruleConfigurationOverrides": [override]}
    )
    location = run["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]
    run["artifacts"] = [{"location": dict(location)}]
    location["index"] = 0
    if artifact == "conflict":
        location["uri"] = "other.py"
    if artifact == "index":
        del location["uri"]
    if artifact == "empty":
        run["results"] = []
    if external:
        run["externalPropertyFileReferences"] = {
            "results": [{"location": {"uri": "missing"}, "itemCount": 1}]
        }
    expected = (
        int(artifact != "empty") if enabled and not external and artifact != "conflict" else None
    )
    check([run], expected)


def _check_sarif_extension(check, run):
    run["results"] = []
    tool = run["tool"]
    rule = tool["driver"]["rules"].pop(0)
    tool["extensions"] = [{"name": "Pack", "rules": [rule]}]
    descriptor = {"index": 0, "toolComponent": {"index": 0, "name": "Pack"}}
    override = {"descriptor": descriptor, "configuration": {"enabled": False}}
    run["invocations"][0]["ruleConfigurationOverrides"] = [override]
    check([run])
    override["configuration"] = {"enabled": True}
    check([run], 0)
    run["invocations"][0]["ruleConfigurationOverrides"].append(
        {**override, "configuration": {"enabled": False}}
    )
    check([run])
