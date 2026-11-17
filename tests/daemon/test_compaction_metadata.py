"""Compaction must preserve user-authored durable metadata (task/refs/notes)."""

import pytest
from tsugite_daemon.session_store import Session, SessionSource, SessionStore


@pytest.fixture
def store(tmp_path):
    return SessionStore(tmp_path / "session_store.json")


def _compacted(store, metadata):
    s = Session(id="s-1", source=SessionSource.INTERACTIVE.value, user_id="u1", metadata=metadata)
    store.create_session(s)
    return store.compact_session(s.id)


def test_compaction_preserves_task_refs_notes(store):
    refs = [{"forge": "home", "repo": "octo-org/demo", "pr": 7, "source": "pinned"}]
    new = _compacted(
        store,
        {
            "task": "https://tracker/task/42",
            "refs": refs,
            "notes": "long-lived pinned session notes",
        },
    )
    assert new.metadata.get("task") == "https://tracker/task/42"
    assert new.metadata.get("refs") == refs
    assert new.metadata.get("notes") == "long-lived pinned session notes"


@pytest.mark.parametrize(
    "key",
    [
        "status_text",
        "delegation_files",
        "tsugite_token",
        "tsugite_url",
        "scheduled_for",
        "uploaded_attachments",
        "job_id",
        "verifier_for",
        "completion_callback",
        "background_task",
        "schedule_id",
        "uncapped",
        "skip_hooks",
        "kind",
        "branched_from",
        "from_session",
    ],
)
def test_compaction_drops_transient_keys(store, key):
    new = _compacted(store, {key: "x", "notes": "keep me"})
    assert key not in new.metadata
    assert new.metadata.get("notes") == "keep me"


def test_compaction_preserves_agent_invented_key(store):
    new = _compacted(store, {"design_doc": "https://example.test/doc/1"})
    assert new.metadata == {"design_doc": "https://example.test/doc/1"}
