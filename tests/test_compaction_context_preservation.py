"""Tests for post-compaction context_window display.

Compaction uses a smaller model (e.g. claude-3-haiku, 200k) than the agent's
main model (e.g. sonnet 1m, 1M). Two regression tests:

1. `_llm_complete` must not leak the compact-model's context_window into a
   shared provider instance's internal state (root cause).
2. `_compact_session` must end with the agent's `context_limit` unchanged,
   even if some path mutates it during summarization (display defense).
"""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from tsugite_daemon.adapters.base import BaseAdapter
from tsugite_daemon.config import RuntimeDefaults
from tsugite_daemon.memory import _llm_complete
from tsugite_daemon.session_store import SessionStore

from tests.history_helpers import seed_history_session
from tsugite.history.models import Event


@pytest.fixture(autouse=True)
def _use_jsonl_backend():
    # These tests assert on JSONL file structure; drive the gateway with jsonl.
    from tsugite.history import set_history_backend
    from tsugite.history.sqlite_backend import SqliteHistoryBackend

    set_history_backend(SqliteHistoryBackend())
    yield


class _StubAdapter(BaseAdapter):
    async def start(self):
        pass

    async def stop(self):
        pass


class _FakeProvider:
    """Mimics Claude Code provider's `_context_window` mutation pattern."""

    def __init__(self, mutate_to: int | None = None):
        self._context_window: int | None = None
        self._mutate_to = mutate_to

    async def acompletion(self, messages, model):
        # Simulate Claude Code: response stream sets _context_window mid-call.
        if self._mutate_to is not None:
            self._context_window = self._mutate_to
        return SimpleNamespace(content="summary text")

    def count_tokens(self, text, model):
        return max(1, len(text) // 4)


@pytest.mark.asyncio
async def test_llm_complete_does_not_pollute_provider_context_window():
    """Provider's `_context_window` must be unchanged after `_llm_complete`.

    Without the fix, summarization with a smaller model leaks its context window
    into the shared provider instance, so the next agent turn reads stale state
    and reports the wrong context limit.
    """
    provider = _FakeProvider(mutate_to=200_000)
    provider._context_window = 1_000_000  # Agent's main model already set this.

    with patch(
        "tsugite.models.get_provider_and_model",
        return_value=("anthropic", provider, "claude-3-haiku-20240307"),
    ):
        await _llm_complete("system", "user content", "anthropic:claude-3-haiku-20240307")

    assert provider._context_window == 1_000_000, (
        "summarization call leaked compact-model context_window into provider state"
    )


@pytest.mark.asyncio
async def test_llm_complete_preserves_unset_context_window():
    """Providers without a prior `_context_window` value must still come out clean."""
    provider = _FakeProvider(mutate_to=128_000)
    # _context_window starts as None.

    with patch(
        "tsugite.models.get_provider_and_model",
        return_value=("openai", provider, "gpt-4o-mini"),
    ):
        await _llm_complete("system", "user content", "openai:gpt-4o-mini")

    assert provider._context_window is None


@pytest.mark.asyncio
async def test_llm_complete_no_op_when_provider_lacks_context_window():
    """Providers without a `_context_window` attribute (most non-Claude-Code) work fine."""

    class _PlainProvider:
        async def acompletion(self, messages, model):
            return SimpleNamespace(content="ok")

        def count_tokens(self, text, model):
            return max(1, len(text) // 4)

    provider = _PlainProvider()
    with patch(
        "tsugite.models.get_provider_and_model",
        return_value=("openai", provider, "gpt-4o-mini"),
    ):
        result = await _llm_complete("system", "user content", "openai:gpt-4o-mini")

    assert result == "ok"
    assert not hasattr(provider, "_context_window")


@pytest.fixture
def workspace_dir(tmp_path):
    return tmp_path / "workspace"


@pytest.mark.asyncio
async def test_compact_session_preserves_context_limit(workspace_dir, tmp_path):
    """After `_compact_session`, both `session_store` and `agent_config`
    context limits should equal their pre-compaction values, even if
    summarization's path mutates them mid-call.
    """

    history_dir = tmp_path / "history"
    history_dir.mkdir()

    initial_limit = 1_000_000  # sonnet 1m

    store = SessionStore(tmp_path / "session_store.json", default_context_limit=initial_limit)
    session = store.get_or_create_interactive("test-user")
    conv_id = session.id

    storage = seed_history_session(conv_id, agent="test-agent", model="anthropic:claude-sonnet-4-5")
    for i in range(6):
        storage.record("user_input", text=f"message {i}")
        storage.record("model_response", raw_content=f"reply {i}")

    agent_config = RuntimeDefaults(workspace_dir=workspace_dir, agent_file="default")
    agent_config.context_limit = initial_limit
    adapter = _StubAdapter(agent_config, store)

    old_events = [Event(type="user_input", ts=datetime.now(timezone.utc), data={"text": f"old {i}"}) for i in range(4)]
    recent_events = [
        Event(type="user_input", ts=datetime.now(timezone.utc), data={"text": f"recent {i}"}) for i in range(2)
    ]

    async def fake_summarize_with_pollution(messages, model=None, max_context_tokens=None, progress_callback=None):
        # Simulate the bug: something during summarization writes the smaller
        # compact-model context_window onto the agent's tracked limits.
        store.update_context_limit(200_000)
        agent_config.context_limit = 200_000
        return "Summary"

    with (
        patch("tsugite_daemon.memory.get_context_limit", return_value=200_000),
        patch("tsugite_daemon.memory.infer_compaction_model", return_value="anthropic:claude-3-haiku-20240307"),
        patch(
            "tsugite_daemon.memory.split_events_for_compaction",
            return_value=(old_events, recent_events),
        ),
        patch("tsugite_daemon.memory.summarize_session", new=fake_summarize_with_pollution),
        patch("tsugite.history.sqlite_backend.get_history_dir", return_value=history_dir),
        patch("tsugite.hooks.fire_compact_hooks", new_callable=AsyncMock, return_value=[]),
    ):
        await adapter._compact_session(conv_id)

    assert store.get_context_limit() == initial_limit, "session_store context_limit was polluted by compaction"
    assert agent_config.context_limit == initial_limit, "agent_config context_limit was polluted by compaction"


@pytest.mark.asyncio
async def test_compact_session_restores_when_mutation_happens_after_summarize(workspace_dir, tmp_path):
    """Pollution outside the inner summarize_session call must also be rolled back.

    Issue #315: the existing snapshot/restore only wraps `summarize_session`, but
    the agent-wide context_limit drops to the compaction model's limit even when
    the leak happens later in the compaction flow (post-summarize hooks, the
    post-create token estimate, etc.). The snapshot must cover the whole
    `_compact_session` body so any path that mutates context_limit is restored.
    """

    history_dir = tmp_path / "history"
    history_dir.mkdir()

    initial_limit = 1_000_000

    store = SessionStore(tmp_path / "session_store.json", default_context_limit=initial_limit)
    session = store.get_or_create_interactive("test-user")
    conv_id = session.id

    storage = seed_history_session(conv_id, agent="test-agent", model="anthropic:claude-sonnet-4-5")
    for i in range(6):
        storage.record("user_input", text=f"message {i}")
        storage.record("model_response", raw_content=f"reply {i}")

    agent_config = RuntimeDefaults(workspace_dir=workspace_dir, agent_file="default")
    agent_config.context_limit = initial_limit
    adapter = _StubAdapter(agent_config, store)

    old_events = [Event(type="user_input", ts=datetime.now(timezone.utc), data={"text": f"old {i}"}) for i in range(4)]
    recent_events = [
        Event(type="user_input", ts=datetime.now(timezone.utc), data={"text": f"recent {i}"}) for i in range(2)
    ]

    async def clean_summarize(messages, model=None, max_context_tokens=None, progress_callback=None):
        return "Summary"

    async def post_summarize_pollution(*args, **kwargs):
        # Simulate the issue: something between summarize_session's restore and
        # _compact_session's return clobbers the agent-wide limit. Post-compact
        # hooks, _count_tokens, or any future bookkeeping call could trigger it.
        store.update_context_limit(200_000)
        agent_config.context_limit = 200_000
        return []

    with (
        patch("tsugite_daemon.memory.get_context_limit", return_value=200_000),
        patch("tsugite_daemon.memory.infer_compaction_model", return_value="anthropic:claude-3-haiku-20240307"),
        patch(
            "tsugite_daemon.memory.split_events_for_compaction",
            return_value=(old_events, recent_events),
        ),
        patch("tsugite_daemon.memory.summarize_session", new=clean_summarize),
        patch("tsugite.history.sqlite_backend.get_history_dir", return_value=history_dir),
        patch("tsugite.hooks.fire_compact_hooks", new=post_summarize_pollution),
    ):
        await adapter._compact_session(conv_id)

    assert store.get_context_limit() == initial_limit, (
        "session_store context_limit was polluted by a post-summarize compaction step"
    )
    assert agent_config.context_limit == initial_limit, (
        "agent_config context_limit was polluted by a post-summarize compaction step"
    )


@pytest.mark.asyncio
async def test_compact_session_restores_even_on_summarize_failure(workspace_dir, tmp_path):
    """If summarization raises, context_limit must still be restored."""

    history_dir = tmp_path / "history"
    history_dir.mkdir()

    initial_limit = 1_000_000

    store = SessionStore(tmp_path / "session_store.json", default_context_limit=initial_limit)
    session = store.get_or_create_interactive("test-user")
    conv_id = session.id

    storage = seed_history_session(conv_id, agent="test-agent", model="anthropic:claude-sonnet-4-5")
    for i in range(4):
        storage.record("user_input", text=f"message {i}")
        storage.record("model_response", raw_content=f"reply {i}")

    agent_config = RuntimeDefaults(workspace_dir=workspace_dir, agent_file="default")
    agent_config.context_limit = initial_limit
    adapter = _StubAdapter(agent_config, store)

    old_events = [Event(type="user_input", ts=datetime.now(timezone.utc), data={"text": f"old {i}"}) for i in range(2)]
    recent_events = [
        Event(type="user_input", ts=datetime.now(timezone.utc), data={"text": f"recent {i}"}) for i in range(2)
    ]

    async def failing_summarize(messages, model=None, max_context_tokens=None, progress_callback=None):
        store.update_context_limit(200_000)
        agent_config.context_limit = 200_000
        raise RuntimeError("simulated summarization failure")

    with (
        patch("tsugite_daemon.memory.get_context_limit", return_value=200_000),
        patch("tsugite_daemon.memory.infer_compaction_model", return_value="anthropic:claude-3-haiku-20240307"),
        patch(
            "tsugite_daemon.memory.split_events_for_compaction",
            return_value=(old_events, recent_events),
        ),
        patch("tsugite_daemon.memory.summarize_session", new=failing_summarize),
        patch("tsugite.history.sqlite_backend.get_history_dir", return_value=history_dir),
        patch("tsugite.hooks.fire_compact_hooks", new_callable=AsyncMock, return_value=[]),
    ):
        with pytest.raises(RuntimeError, match="simulated summarization failure"):
            await adapter._compact_session(conv_id)

    assert store.get_context_limit() == initial_limit
    assert agent_config.context_limit == initial_limit


class _OneShotProvider:
    cacheable = False

    def __init__(self, fail=False):
        self.fail = fail
        self.stopped = False

    async def acompletion(self, messages, model):
        if self.fail:
            raise ValueError("boom")
        return SimpleNamespace(content="ok", usage=None, cost=None)

    async def stop(self):
        self.stopped = True


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_llm_complete_stops_non_cacheable_provider(fail):
    provider = _OneShotProvider(fail=fail)
    with patch("tsugite.models.get_provider_and_model", return_value=("claude_code", provider, "haiku")):
        if fail:
            with pytest.raises(RuntimeError):
                await _llm_complete("system", "user", "claude_code:haiku")
        else:
            assert await _llm_complete("system", "user", "claude_code:haiku") == "ok"

    assert provider.stopped


@pytest.mark.asyncio
async def test_llm_complete_keeps_cacheable_provider_running():
    provider = _OneShotProvider()
    provider.cacheable = True
    with patch("tsugite.models.get_provider_and_model", return_value=("codex", provider, "m")):
        await _llm_complete("system", "user", "codex:m")

    assert not provider.stopped
