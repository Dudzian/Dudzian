from pathlib import Path

import pytest

from core.update import publication
from core.update.publication import PublicationError, stage_directories


_PREFIX = ".offline-release-"


def _targets(tmp_path, second_exists):
    targets = [tmp_path / "first" / "active", tmp_path / "second" / "active"]
    for target in targets[: 2 if second_exists else 1]:
        target.mkdir(parents=True)
        (target / "asset").write_bytes(b"old")
    return targets


def _prepare(operation):
    for entry in operation.directories:
        entry.prepared.mkdir()
        (entry.prepared / "asset").write_bytes(b"new")


def _contents(targets):
    return tuple((target / "asset").read_bytes() if target.exists() else None for target in targets)


@pytest.mark.parametrize("second_exists", [False, True])
@pytest.mark.parametrize(
    "failure_at", ["prepare", "first-marker", "second-marker", "first", "second"]
)
def test_failed_operation_before_settlement_keeps_active_bytes(
    tmp_path, monkeypatch, second_exists, failure_at
):
    targets = _targets(tmp_path, second_exists)
    before = _contents(targets)
    write_marker = publication._write_marker
    rename = Path.rename
    with pytest.raises(OSError, match="controlled storage failure"):
        with stage_directories(targets, prefix=_PREFIX) as operation:
            if failure_at == "prepare":
                raise OSError("controlled storage failure")
            _prepare(operation)

            def fail_marker(path, value):
                affected = operation.directories[0 if failure_at == "first-marker" else 1]
                if failure_at.endswith("-marker") and path == affected.workspace / "publishing":
                    raise OSError("controlled storage failure")
                write_marker(path, value)

            def fail_rename(source, destination):
                affected = operation.directories[0 if failure_at == "first" else 1]
                if failure_at in {"first", "second"} and source == affected.prepared:
                    raise OSError("controlled storage failure")
                return rename(source, destination)

            monkeypatch.setattr(publication, "_write_marker", fail_marker)
            monkeypatch.setattr(Path, "rename", fail_rename)
            operation.publish()
    assert _contents(targets) == before
    assert all(not list(target.parent.glob(f"{_PREFIX}*")) for target in targets)
    with stage_directories(targets, prefix=_PREFIX):
        pass


@pytest.mark.parametrize("failure", ["commit-record", "restore-record", "rollback"])
def test_uncertain_outcome_blocks_each_target_and_keeps_recovery_data(
    tmp_path, monkeypatch, failure
):
    targets = _targets(tmp_path, True)
    rename = Path.rename
    write_marker = publication._write_marker
    with pytest.raises(PublicationError, match="odzyskanie|przywrócić"):
        with stage_directories(targets, prefix=_PREFIX) as operation:
            _prepare(operation)
            first, second = operation.directories

            def fail_rename(source, destination):
                if failure != "commit-record" and source == second.prepared:
                    raise OSError("controlled rename failure")
                if failure == "rollback" and source == first.previous:
                    raise OSError("controlled rollback failure")
                return rename(source, destination)

            def fail_marker(path, value):
                if (failure, value) in {
                    ("commit-record", publication._PublicationState.COMMITTED),
                    ("restore-record", publication._PublicationState.RESTORED),
                }:
                    raise OSError("controlled final state failure")
                write_marker(path, value)

            monkeypatch.setattr(Path, "rename", fail_rename)
            monkeypatch.setattr(publication, "_write_marker", fail_marker)
            operation.publish()
    expected = {
        "commit-record": (b"new", b"new"),
        "restore-record": (b"old", b"old"),
        "rollback": (None, b"old"),
    }
    assert _contents(targets) == expected[failure]
    for entry in operation.directories:
        assert (entry.workspace / "publishing").is_file()
        contents = [path.read_bytes() for path in entry.workspace.glob("*/asset")]
        assert contents
        with pytest.raises(PublicationError, match="Wymagane odzyskanie"):
            with stage_directories([entry.target], prefix=_PREFIX):
                pytest.fail("Started an update in an unresolved directory")


@pytest.mark.parametrize("cleanup", ["marker", "workspace"])
@pytest.mark.parametrize("rollback", [False, True])
def test_cleanup_residue_does_not_block_settled_targets(
    tmp_path, monkeypatch, caplog, cleanup, rollback
):
    targets = _targets(tmp_path, True)
    unlink, rename, rmtree = Path.unlink, Path.rename, publication.shutil.rmtree
    with monkeypatch.context() as changes:

        def execute():
            with stage_directories(targets, prefix=_PREFIX) as operation:
                _prepare(operation)
                first, second = operation.directories

                def fail_unlink(path, *args, **kwargs):
                    if cleanup == "marker" and path == second.workspace / "publishing":
                        raise OSError("controlled cleanup failure")
                    return unlink(path, *args, **kwargs)

                def fail_rmtree(path, *args, **kwargs):
                    if cleanup == "workspace" and path == first.workspace:
                        raise OSError("controlled cleanup failure")
                    return rmtree(path, *args, **kwargs)

                def fail_rename(source, destination):
                    if rollback and source == second.prepared:
                        raise OSError("controlled rename failure")
                    return rename(source, destination)

                changes.setattr(Path, "rename", fail_rename)
                changes.setattr(Path, "unlink", fail_unlink)
                changes.setattr(publication.shutil, "rmtree", fail_rmtree)
                operation.publish()

        if rollback:
            with pytest.raises(OSError, match="controlled rename failure"):
                execute()
        else:
            execute()
    assert _contents(targets) == ((b"old", b"old") if rollback else (b"new", b"new"))
    assert ("poprzedni stan przywrócony" if rollback else "publikacja zatwierdzona") in caplog.text
    for target in targets:
        with stage_directories([target], prefix=_PREFIX):
            pass
