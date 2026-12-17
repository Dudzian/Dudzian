"""Validate publication metadata with disposable directories and simulated I/O failures."""

import json
from uuid import uuid4

import pytest

from core.update import publication


@pytest.fixture
def settled_operation(tmp_path):
    targets = [tmp_path / name / "active" for name in ("left", "right")]
    with publication.stage_directories(targets, prefix=".offline-release-") as operation:
        for directory in operation.directories:
            directory.prepared.mkdir()
        operation.publish()
        yield tuple(change.workspace for change in operation.directories)


def test_current_participant_and_coordinator_are_recognized(settled_operation):
    coordinator, participant = settled_operation
    assert not publication._needs_recovery(coordinator)
    assert not publication._needs_recovery(participant)


@pytest.mark.parametrize(
    "invalid",
    [
        "operation-id",
        "participant-absent",
        "participant-identity",
        "coordinator-identity",
        "coordinator-disagreement",
        "incomplete",
        "duplicate-field",
        "oversized",
        "old-format",
    ],
)
def test_inconsistent_metadata_requires_recovery(settled_operation, invalid):
    coordinator, participant = settled_operation
    membership_path = participant / publication._MEMBERSHIP
    operation_path = coordinator / publication._OPERATION
    membership = json.loads(membership_path.read_bytes())
    operation = json.loads(operation_path.read_bytes())
    if invalid == "operation-id":
        membership["operation_id"] = uuid4().hex
    elif invalid == "participant-absent":
        del operation["participants"][str(participant)]
    elif invalid == "participant-identity":
        operation["participants"][str(participant)][1] += 1
    elif invalid == "coordinator-identity":
        operation["participants"][str(coordinator)][1] += 1
    elif invalid == "coordinator-disagreement":
        membership["coordinator"] = str(participant)
    elif invalid == "incomplete":
        del operation["coordinator"]

    membership_path.write_text(json.dumps(membership), encoding="utf-8")
    operation_path.write_text(json.dumps(operation), encoding="utf-8")
    if invalid == "old-format":
        membership_path.unlink()
        operation_path.unlink()
    elif invalid == "duplicate-field":
        operation_path.write_text(json.dumps(operation)[:-1] + ', "participants": {}}')
    elif invalid == "oversized":
        operation_path.write_text(json.dumps(operation) + " " * publication._METADATA_LIMIT)
    assert publication._needs_recovery(participant)


@pytest.mark.parametrize(
    "problem", ["unreadable-state", "unreadable-marker", "marker-stat", "missing-state"]
)
def test_metadata_io_errors_require_recovery(settled_operation, problem, monkeypatch):
    coordinator, participant = settled_operation
    marker = participant / publication._MARKER
    state = coordinator / publication._STATE
    if problem == "missing-state":
        state.unlink()
    else:
        path_type = type(marker)
        if problem == "marker-stat":
            lstat = path_type.lstat

            def refuse_lstat(path, *args, **kwargs):
                if path == marker:
                    raise PermissionError("fixture stat failure")
                return lstat(path, *args, **kwargs)

            monkeypatch.setattr(path_type, "lstat", refuse_lstat)
        else:
            affected = state if problem == "unreadable-state" else marker
            open_path = path_type.open

            def refuse_open(path, *args, **kwargs):
                if path == affected:
                    raise PermissionError("fixture read failure")
                return open_path(path, *args, **kwargs)

            monkeypatch.setattr(path_type, "open", refuse_open)
    assert publication._needs_recovery(participant)


@pytest.mark.parametrize("state", [*publication._PublicationState, "unrecognized"])
def test_decision_is_read_only_after_qualifying_membership(settled_operation, state):
    coordinator, participant = settled_operation
    (coordinator / publication._STATE).write_text(state, encoding="utf-8")
    assert publication._needs_recovery(participant) == (
        state
        not in {
            publication._PublicationState.PREPARING,
            publication._PublicationState.COMMITTED,
            publication._PublicationState.RESTORED,
        }
    )
