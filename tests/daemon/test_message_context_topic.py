"""Per-session topic injection into agent context.

Topic is rendered as a dedicated <session_topic> block in both the live
per-message context (BaseAdapter._build_message_context) and the compaction
prompt preamble. It is carved out of the generic <session_metadata> block so
the LLM treats it as info, not instructions.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest
from tsugite_daemon.adapters.base import BaseAdapter, ChannelContext
from tsugite_daemon.config import RuntimeDefaults
from tsugite_daemon.session_store import SessionStore

from tests.history_helpers import seed_history_session
from tsugite.history.models import Event


class _StubAdapter(BaseAdapter):
    def get_platform_name(self) -> str:
        return "test"

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass


@pytest.fixture
def adapter(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "agent.md").write_text("---\nname: test-agent\n---\n\nHi.\n")

    store = SessionStore(tmp_path / "store.json")
    config = RuntimeDefaults(workspace_dir=ws, agent_file=str(ws / "agent.md"))
    return _StubAdapter(config, store)


@pytest.fixture
def channel_context():
    return ChannelContext(source="http", channel_id=None, user_id="alice", reply_to="http:alice")


def _seed_session(adapter, **metadata) -> str:
    session = adapter.session_store.get_or_create_interactive("alice")
    if metadata:
        adapter.session_store.set_metadata_bulk(session.id, metadata)
    return session.id


class TestMessageContextTopic:
    def test_topic_emits_dedicated_block(self, adapter, channel_context):
        _seed_session(adapter, topic="focus is plugin sandboxing")
        rendered = adapter._build_message_context("hello", channel_context, "alice")
        assert "<session_topic" in rendered
        assert "focus is plugin sandboxing" in rendered
        assert "</session_topic>" in rendered

    def test_topic_not_in_generic_metadata_block(self, adapter, channel_context):
        _seed_session(adapter, topic="focus is plugin sandboxing", task="https://x/1")
        rendered = adapter._build_message_context("hello", channel_context, "alice")

        topic_block_start = rendered.index("<session_topic")
        topic_block_end = rendered.index("</session_topic>") + len("</session_topic>")
        outside_topic = rendered[:topic_block_start] + rendered[topic_block_end:]

        assert "topic=" not in outside_topic
        assert "focus is plugin sandboxing" not in outside_topic
        assert "<session_metadata>" in outside_topic
        assert "task=https://x/1" in outside_topic

    def test_no_topic_no_block(self, adapter, channel_context):
        _seed_session(adapter, task="https://x/1")
        rendered = adapter._build_message_context("hello", channel_context, "alice")
        assert "<session_topic" not in rendered
        assert "<session_metadata>" in rendered

    def test_only_topic_no_generic_metadata_block(self, adapter, channel_context):
        _seed_session(adapter, topic="reading mode: summarize don't act")
        rendered = adapter._build_message_context("hello", channel_context, "alice")
        assert "<session_topic" in rendered
        assert "<session_metadata>" not in rendered

    def test_empty_metadata_no_blocks(self, adapter, channel_context):
        _seed_session(adapter)
        rendered = adapter._build_message_context("hello", channel_context, "alice")
        assert "<session_topic" not in rendered
        assert "<session_metadata>" not in rendered

    def test_topic_block_includes_editable_hint(self, adapter, channel_context):
        _seed_session(adapter, topic="testing")
        rendered = adapter._build_message_context("hello", channel_context, "alice")
        assert "session_metadata(key='topic'" in rendered

    def test_topic_block_inside_message_context(self, adapter, channel_context):
        _seed_session(adapter, topic="testing")
        rendered = adapter._build_message_context("hello", channel_context, "alice")
        mc_start = rendered.index("<message_context>")
        mc_end = rendered.index("</message_context>")
        topic_pos = rendered.index("<session_topic")
        assert mc_start < topic_pos < mc_end


class TestCompactionTopic:
    """Topic must survive compaction so the post-compaction agent still knows it."""

    @pytest.fixture(autouse=True)
    def _jsonl(self):
        from tsugite.history import set_history_backend
        from tsugite.history.sqlite_backend import SqliteHistoryBackend

        set_history_backend(SqliteHistoryBackend())
        yield

    @pytest.mark.asyncio
    async def test_topic_appears_in_compaction_prompt(self, adapter, tmp_path):

        history_dir = tmp_path / "history"
        history_dir.mkdir()

        session = adapter.session_store.get_or_create_interactive("alice")
        adapter.session_store.set_metadata_bulk(session.id, {"topic": "focus this week is plugin sandboxing"})

        storage = seed_history_session(session.id, agent="test-agent", model="anthropic:claude-sonnet-4-5")
        for i in range(4):
            storage.record("user_input", text=f"message {i}")
            storage.record("model_response", raw_content=f"reply {i}")

        old_events = [
            Event(type="user_input", ts=datetime.now(timezone.utc), data={"text": f"old {i}"}) for i in range(2)
        ]
        recent_events = [
            Event(type="user_input", ts=datetime.now(timezone.utc), data={"text": f"recent {i}"}) for i in range(2)
        ]

        captured = {}

        async def fake_summarize(messages, model=None, max_context_tokens=None, progress_callback=None):
            captured["messages"] = messages
            return "Summary"

        with (
            patch("tsugite_daemon.memory.get_context_limit", return_value=200_000),
            patch("tsugite_daemon.memory.infer_compaction_model", return_value="anthropic:claude-3-haiku-20240307"),
            patch(
                "tsugite_daemon.memory.split_events_for_compaction",
                return_value=(old_events, recent_events),
            ),
            patch("tsugite_daemon.memory.summarize_session", new=fake_summarize),
            patch("tsugite.history.sqlite_backend.get_history_dir", return_value=history_dir),
            patch("tsugite.hooks.fire_compact_hooks", new_callable=AsyncMock, return_value=[]),
        ):
            await adapter._compact_session(session.id)

        prompt_text = "\n".join(m.get("content", "") for m in captured["messages"] if isinstance(m, dict))
        assert "<session_topic>" in prompt_text
        assert "focus this week is plugin sandboxing" in prompt_text

    @pytest.mark.asyncio
    async def test_no_topic_no_block_in_compaction(self, adapter, tmp_path):

        history_dir = tmp_path / "history"
        history_dir.mkdir()

        session = adapter.session_store.get_or_create_interactive("alice")
        # No topic set.

        storage = seed_history_session(session.id, agent="test-agent", model="anthropic:claude-sonnet-4-5")
        for i in range(2):
            storage.record("user_input", text=f"m {i}")
            storage.record("model_response", raw_content=f"r {i}")

        old_events = [Event(type="user_input", ts=datetime.now(timezone.utc), data={"text": "old"})]
        recent_events = [Event(type="user_input", ts=datetime.now(timezone.utc), data={"text": "recent"})]

        captured = {}

        async def fake_summarize(messages, model=None, max_context_tokens=None, progress_callback=None):
            captured["messages"] = messages
            return "Summary"

        with (
            patch("tsugite_daemon.memory.get_context_limit", return_value=200_000),
            patch("tsugite_daemon.memory.infer_compaction_model", return_value="anthropic:claude-3-haiku-20240307"),
            patch(
                "tsugite_daemon.memory.split_events_for_compaction",
                return_value=(old_events, recent_events),
            ),
            patch("tsugite_daemon.memory.summarize_session", new=fake_summarize),
            patch("tsugite.history.sqlite_backend.get_history_dir", return_value=history_dir),
            patch("tsugite.hooks.fire_compact_hooks", new_callable=AsyncMock, return_value=[]),
        ):
            await adapter._compact_session(session.id)

        prompt_text = "\n".join(m.get("content", "") for m in captured["messages"] if isinstance(m, dict))
        assert "<session_topic" not in prompt_text


class TestMessageContextAlias:
    """A session that can be addressed as `name:<alias>` has to be able to see its
    own alias, and its holder is the one that knows it."""

    def test_alias_emits_dedicated_block(self, adapter, channel_context):
        session_id = _seed_session(adapter)
        adapter.session_store.set_alias(session_id, "lead")

        rendered = adapter._build_message_context("hello", channel_context, "alice")

        assert "<session_alias>lead</session_alias>" in rendered

    def test_alias_is_not_in_the_generic_metadata_block(self, adapter, channel_context):
        session_id = _seed_session(adapter, task="https://x/1")
        adapter.session_store.set_alias(session_id, "lead")

        rendered = adapter._build_message_context("hello", channel_context, "alice")

        assert "session_name=" not in rendered

    def test_no_alias_no_block(self, adapter, channel_context):
        _seed_session(adapter)
        rendered = adapter._build_message_context("hello", channel_context, "alice")
        assert "<session_alias>" not in rendered


class TestTopicStaleNudge:
    def _age(self, adapter, session_id, turns):
        for _ in range(turns):
            adapter.session_store.update_token_count(session_id, 0)

    def test_topic_write_resets_age(self, adapter):
        sid = _seed_session(adapter, topic="a")
        self._age(adapter, sid, 5)
        assert adapter.session_store.get_session(sid).metadata["topic_age"] == 5
        adapter.session_store.set_metadata_bulk(sid, {"topic": "b"})
        assert adapter.session_store.get_session(sid).metadata["topic_age"] == 0

    def test_age_survives_compaction(self, adapter):
        sid = _seed_session(adapter, topic="a")
        self._age(adapter, sid, 4)
        new = adapter.session_store.compact_session(sid)
        assert new.metadata["topic_age"] == 4

    def test_age_is_not_agent_writable(self, adapter):
        sid = _seed_session(adapter, topic="a")
        with pytest.raises(ValueError, match="read-only"):
            adapter.session_store.set_metadata_bulk(sid, {"topic_age": 0})

    @pytest.mark.parametrize("turns, stale", [(0, False), (3, False), (4, True)])
    def test_stale_only_past_threshold(self, adapter, channel_context, turns, stale):
        sid = _seed_session(adapter, topic="a")
        self._age(adapter, sid, turns)
        rendered = adapter._build_message_context("hello", channel_context, "alice")
        assert f'<session_topic updated_turns_ago="{turns}">' in rendered
        assert "topic_age" not in rendered.replace("updated_turns_ago", "")
        ctx = adapter._build_agent_context(channel_context, sid)
        assert ctx["topic_stale"] is stale
        assert ctx["topic_turns_ago"] == turns

    def test_topic_without_counter_starts_counting(self, adapter, channel_context):
        sid = _seed_session(adapter, topic="a")
        del adapter.session_store.get_session(sid).metadata["topic_age"]
        rendered = adapter._build_message_context("hello", channel_context, "alice")
        assert '<session_topic updated_turns_ago="0">' in rendered
        self._age(adapter, sid, 4)
        ctx = adapter._build_agent_context(channel_context, sid)
        assert ctx["topic_turns_ago"] == 4
        assert ctx["topic_stale"] is True

    @pytest.mark.parametrize("turns, nudged", [(0, False), (3, False), (4, True)])
    def test_default_agent_prompt_nudges_only_when_stale(self, adapter, channel_context, turns, nudged):
        from pathlib import Path

        from tsugite.md_agents import parse_agent_file
        from tsugite.renderer import AgentRenderer

        sid = _seed_session(adapter, topic="a")
        self._age(adapter, sid, turns)
        ctx = adapter._build_agent_context(channel_context, sid)
        agent = parse_agent_file(Path(__file__).parents[2] / "tsugite" / "builtin_agents" / "default.md")
        prompt = AgentRenderer().render(agent.content, {**ctx, "is_daemon": True, "tools": [], "user_prompt": ""})
        assert (f"The topic has not been updated in {turns} turns" in prompt) is nudged

    def test_threshold_is_configurable(self, adapter, channel_context):
        adapter.runtime.topic_nudge_after_turns = 1
        sid = _seed_session(adapter, topic="a")
        self._age(adapter, sid, 2)
        assert adapter._build_agent_context(channel_context, sid)["topic_stale"] is True

    def test_no_topic_is_never_stale(self, adapter, channel_context):
        sid = _seed_session(adapter)
        self._age(adapter, sid, 5)
        assert adapter._build_agent_context(channel_context, sid)["topic_stale"] is False

    def test_daemon_config_threshold_reaches_runtime(self):
        from tsugite_daemon.config import DaemonConfig

        config = DaemonConfig(default_workspace_dir="/tmp", topic_nudge_after_turns=7)
        assert config.runtime.topic_nudge_after_turns == 7
