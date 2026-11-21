"""Daemon UI events should write to the same per-session JSONL as conversation
history — there shouldn't be a separate `daemon/sessions/` log."""

from pathlib import Path

import pytest
from tsugite_daemon.session_store import SessionStore

from tests.history_helpers import load_history_session, seed_history_session
from tsugite.history import Session, get_history_backend


@pytest.fixture
def store(tmp_path: Path, history_dir):
    return SessionStore(tmp_path / "session_store.json")


def _make_history_session(history_dir: Path, session_id: str) -> Session:
    """Pre-create a history file so append_event has a target."""
    return seed_history_session(session_id, agent="test", model="m")


def test_append_event_writes_to_history_file(store, history_dir):
    sid = "test-session"
    _make_history_session(history_dir, sid)
    store.append_event(sid, {"type": "reaction", "emoji": "👍", "timestamp": "2026-01-01T00:00:00+00:00"})

    storage = load_history_session(sid)
    types = [e.type for e in storage.iter_events()]
    assert "reaction" in types
    reaction = next(e for e in storage.iter_events() if e.type == "reaction")
    assert reaction.data["emoji"] == "👍"


def test_no_separate_daemon_sessions_dir(store, history_dir, tmp_path):
    """The legacy daemon/sessions/ directory should not be created any more."""
    sid = "another-session"
    _make_history_session(history_dir, sid)
    store.append_event(sid, {"type": "prompt_snapshot", "token_breakdown": {"total": 100}})
    assert not (tmp_path / "sessions").exists()


def test_read_events_returns_flat_dict_shape(store, history_dir):
    """Consumers iterate `e.get('type')`, `e.get('emoji')` etc. — preserve that shape."""
    sid = "shape-test"
    _make_history_session(history_dir, sid)
    store.append_event(sid, {"type": "reaction", "emoji": "🎉"})

    events = store.read_events(sid)
    assert any(e.get("type") == "reaction" and e.get("emoji") == "🎉" for e in events)


def test_event_count_matches_appends(store, history_dir):
    sid = "count-test"
    _make_history_session(history_dir, sid)
    for _ in range(3):
        store.append_event(sid, {"type": "prompt_snapshot", "token_breakdown": {"total": 1}})
    # session_start + 3 appends
    assert store.event_count(sid) == 4


def test_append_event_handles_missing_session_gracefully(store, history_dir):
    """If the session doesn't exist yet, append_event should create it."""

    sid = "fresh-session"
    store.append_event(sid, {"type": "reaction", "emoji": "✨"})

    assert get_history_backend().exists(sid)
    assert [e.type for e in get_history_backend().load(sid).load_events()] == ["reaction"]

