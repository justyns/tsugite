"""`_build_message_context` should render the SESSION's tracked context_limit
in `<context_limit>...</context_limit>` so the LLM sees the same value the UI
shows. Pre-fix it read `self.runtime.context_limit` (agent-wide), which
drifts from the session's actual window once `update_session_context_limit`
fires for that session.
"""

import pytest
from tsugite_daemon.adapters.base import BaseAdapter, ChannelContext
from tsugite_daemon.config import RuntimeDefaults
from tsugite_daemon.session_store import SessionStore


class _StubAdapter(BaseAdapter):
    async def start(self):
        pass

    async def stop(self):
        pass


@pytest.fixture
def store(tmp_path):
    return SessionStore(tmp_path / "store.json", default_context_limit=128_000)


@pytest.fixture
def adapter(tmp_path, store):
    agent_config = RuntimeDefaults(workspace_dir=tmp_path / "ws", agent_file="default")
    agent_config.context_limit = 128_000
    return _StubAdapter(agent_config, store)


def test_message_context_uses_session_specific_limit(store, adapter):
    """A session with a 1M-window opus turn under its belt has
    `session.context_limit = 1_000_000`. The next turn's <context_limit> tag
    must reflect 1M, not the 128k agent default.
    """
    session = store.get_or_create_interactive("u1")
    store.update_session_context_limit(session.id, 1_000_000)

    ctx = adapter._build_message_context(
        "hello", ChannelContext(source="web", channel_id="c1", user_id="u1", reply_to="web:c1"), user_id="u1"
    )

    assert "<context_limit>1000000</context_limit>" in ctx, (
        f"expected session's 1M limit in <context_limit>, got: {ctx!r}"
    )


def test_message_context_falls_back_to_agent_default_when_session_has_no_limit(store, adapter):
    """A fresh session that hasn't reported a window yet still gets a meaningful
    value — the agent-wide default — instead of `None`.
    """
    store.get_or_create_interactive("u1")

    ctx = adapter._build_message_context(
        "hello", ChannelContext(source="web", channel_id="c2", user_id="u1", reply_to="web:c2"), user_id="u1"
    )

    assert "<context_limit>128000</context_limit>" in ctx, (
        f"expected agent-default 128k fallback in <context_limit>, got: {ctx!r}"
    )
    assert "None" not in ctx.split("<context_limit>")[1].split("</context_limit>")[0], (
        "fallback must not render the literal string 'None'"
    )


def test_tsugite_host_reaches_message_and_template_context(store, adapter, monkeypatch):
    monkeypatch.setenv("TSUGITE_HOST", "desktop")
    channel = ChannelContext(source="desktop", channel_id=None, user_id="u1", reply_to="http:u1")

    rendered = adapter._build_message_context("hello", channel, user_id="u1")

    assert "<source>desktop</source>\n  <host>desktop</host>" in rendered
    assert adapter._build_agent_context(channel)["tsugite_host"] == "desktop"
