"""Tests for the HTTP API adapter."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import tsugite_daemon
from starlette.testclient import TestClient
from tsugite_daemon.adapters.http import HTTPAgentAdapter, HTTPServer, SSEProgressHandler
from tsugite_daemon.config import HTTPConfig, RuntimeDefaults
from tsugite_daemon.scheduler import RunResult, ScheduleEntry, Scheduler
from tsugite_daemon.webhook_store import WebhookStore

from tests.history_helpers import seed_history_session


@pytest.fixture
def tmp_workspace(tmp_path):
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    return workspace_dir


@pytest.fixture
def agent_config(tmp_workspace):
    return RuntimeDefaults(workspace_dir=tmp_workspace, agent_file="default")


@pytest.fixture
def http_config():
    return HTTPConfig(enabled=True, host="127.0.0.1", port=8374)


@pytest.fixture
def mock_adapter(agent_config, tmp_path):
    from tsugite_daemon.session_store import SessionStore

    from tsugite.workspace import WorkspaceNotFoundError

    session_store = SessionStore(tmp_path / "session_store.json")

    with patch("tsugite.workspace.Workspace") as mock_ws_cls:
        mock_ws_cls.load.side_effect = WorkspaceNotFoundError("not found")
        adapter = HTTPAgentAdapter(
            runtime=agent_config,
            session_store=session_store,
        )
        return adapter


@pytest.fixture
def webhook_store(tmp_path):
    store = WebhookStore(tmp_path / "webhooks.json")
    store.add(source="forgejo", token="whk_test")
    return store


@pytest.fixture
def token_store(tmp_path):
    from tsugite_daemon.auth import TokenStore

    store = TokenStore(tmp_path / "tokens.json")
    store.create_admin_token(name="test-token")
    return store


@pytest.fixture
def test_token(token_store):
    """Return a valid raw admin token for use in test requests."""
    _st, raw = token_store.create_admin_token(name="test-request-token")
    return raw


@pytest.fixture
def server(http_config, mock_adapter, webhook_store, agent_config, token_store):
    return HTTPServer(
        config=http_config,
        adapter=mock_adapter,
        webhook_store=webhook_store,
        token_store=token_store,
    )


@pytest.fixture
def client(server):
    return TestClient(server.app)


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"


class TestExecutorsEndpoint:
    def test_lists_agent_by_default(self, client, test_token):
        resp = client.get("/api/executors", headers={"Authorization": f"Bearer {test_token}"})
        assert resp.status_code == 200
        assert resp.json()["executors"] == ["agent"]

    def test_reflects_registered_executor(self, server, client, test_token):
        from types import SimpleNamespace

        server.jobs_orchestrator = SimpleNamespace(executor_names=["cc"])
        resp = client.get("/api/executors", headers={"Authorization": f"Bearer {test_token}"})
        assert resp.json()["executors"] == ["agent", "cc"]

    def test_requires_auth(self, client):
        resp = client.get("/api/executors")
        assert resp.status_code == 401


class TestRuntimeEndpoint:
    def test_runtime_with_auth(self, client, test_token):
        resp = client.get("/api/runtime", headers={"Authorization": f"Bearer {test_token}"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["agent_file"] == "default"
        assert "workspace_dir" in data

    def test_runtime_unauthorized(self, client):
        resp = client.get("/api/runtime")
        assert resp.status_code == 401

    def test_runtime_wrong_token(self, client):
        resp = client.get("/api/runtime", headers={"Authorization": "Bearer wrong"})
        assert resp.status_code == 401


class TestChatEndpoint:
    def test_chat_no_auth(self, client):
        resp = client.post("/api/chat", json={"message": "hello"})
        assert resp.status_code == 401

    def test_chat_empty_message(self, client, test_token):
        resp = client.post(
            "/api/chat",
            json={"message": ""},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 400

    def test_chat_invalid_json(self, client, test_token):
        resp = client.post(
            "/api/chat",
            content=b"not json",
            headers={"Authorization": f"Bearer {test_token}", "Content-Type": "application/json"},
        )
        assert resp.status_code == 400

    def test_chat_with_compacted_session_id_routes_to_successor(self, client, server, mock_adapter, test_token):
        """POST with a compacted predecessor's session_id must transparently route to its successor, not 409."""
        from tsugite_daemon.session_store import Session, SessionSource, SessionStatus

        store = mock_adapter.session_store
        successor = store.create_session(
            Session(
                id="successor-1",
                source=SessionSource.INTERACTIVE.value,
                status=SessionStatus.ACTIVE.value,
                user_id="web-anonymous",
            )
        )
        old = store.create_session(
            Session(
                id="old-compacted",
                source=SessionSource.INTERACTIVE.value,
                status=SessionStatus.COMPLETED.value,
                superseded_by=successor.id,
                user_id="web-anonymous",
            )
        )

        recorded: list[dict] = []
        original_emit = server.event_bus.emit

        def capture(event_type, data=None):
            if event_type == "session_event":
                recorded.append(dict(data or {}))
            return original_emit(event_type, data)

        with (
            patch.object(
                type(mock_adapter),
                "handle_message",
                new=AsyncMock(return_value="ok"),
            ),
            patch.object(server.event_bus, "emit", side_effect=capture),
        ):
            resp = client.post(
                "/api/chat",
                json={"message": "hello", "session_id": old.id},
                headers={"Authorization": f"Bearer {test_token}"},
            )
            list(resp.iter_lines())

        assert resp.status_code == 200, f"expected 200, got {resp.status_code}: {resp.text!r}"
        assert recorded, "expected progress broadcasts"
        for payload in recorded:
            assert payload.get("session_id") == successor.id, (
                f"broadcast routed to {payload.get('session_id')!r}, expected successor {successor.id!r}"
            )

    def test_chat_with_explicit_session_id_routes_progress_to_that_session(
        self, client, server, mock_adapter, test_token
    ):
        """When body has session_id, broadcasts must carry that id even if a newer interactive session has since become the user's default."""
        from tsugite_daemon.session_store import Session, SessionSource, SessionStatus

        store = mock_adapter.session_store
        # User's older interactive session, still visible in sidebar.
        target = store.get_or_create_interactive("web-anonymous")
        target_id = target.id
        # User clicked "New Session" - a fresh interactive becomes the primary default,
        # displacing `target` as where chats with no explicit session_id land.
        newer = store.create_session(
            Session(
                id="newer-default-session",
                source=SessionSource.INTERACTIVE.value,
                status=SessionStatus.ACTIVE.value,
                user_id="web-anonymous",
                title="Newer session",
            )
        )
        store.set_primary_session(newer.id)
        assert store.get_or_create_interactive("web-anonymous").id == newer.id
        assert target_id != newer.id

        recorded: list[dict] = []
        original_emit = server.event_bus.emit

        def capture(event_type, data=None):
            if event_type == "session_event":
                recorded.append(dict(data or {}))
            return original_emit(event_type, data)

        with (
            patch.object(
                type(mock_adapter),
                "handle_message",
                new=AsyncMock(return_value="ok"),
            ),
            patch.object(server.event_bus, "emit", side_effect=capture),
        ):
            resp = client.post(
                "/api/chat",
                json={"message": "hello", "session_id": target_id},
                headers={"Authorization": f"Bearer {test_token}"},
            )
            # Drain the SSE stream so the run_agent task has a chance to finish.
            list(resp.iter_lines())

        assert resp.status_code == 200
        assert recorded, "expected at least one session_event broadcast"
        for payload in recorded:
            assert payload.get("session_id") == target_id, (
                f"broadcast routed to {payload.get('session_id')!r}, expected {target_id!r}"
            )


class TestAgentSessionsEndpoint:
    """GET /api/chat/sessions exposes progress for running sessions."""

    def test_running_session_includes_progress(self, client, mock_adapter, test_token):
        from tsugite_daemon.session_store import Session, SessionSource, SessionStatus

        store = mock_adapter.session_store
        session = store.create_session(
            Session(
                id="sched_test_1",
                source=SessionSource.SCHEDULE.value,
                status=SessionStatus.RUNNING.value,
                prompt="do the thing",
            )
        )
        store.append_event(session.id, {"type": "turn_start", "turn": 2})
        store.append_event(session.id, {"type": "tool_result", "tool": "bash", "success": True})

        resp = client.get(
            "/api/chat/sessions",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        sessions = resp.json()["sessions"]
        row = next(s for s in sessions if s["id"] == session.id)
        assert "progress" in row
        assert row["progress"]["turn_count"] == 2
        assert row["progress"]["tool_count"] == 1
        assert row["progress"]["status_text"] == "Tool: bash"

    def _sessions_row(self, client, test_token, session_id):
        resp = client.get(
            "/api/chat/sessions",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        return next(s for s in resp.json()["sessions"] if s["id"] == session_id)

    def _idle_session_ending_mid_turn(self, store):
        """A compacted successor: retained turns keep their events but not their
        `session_end` markers, so the log ends on an un-terminated model_request."""
        from tsugite_daemon.session_store import Session, SessionSource, SessionStatus

        session = store.create_session(
            Session(
                id="compacted_successor",
                source=SessionSource.INTERACTIVE.value,
                status=SessionStatus.ACTIVE.value,
                user_id="u",
            )
        )
        store.append_event(session.id, {"type": "final_result", "result": "done"})
        store.append_event(session.id, {"type": "model_response", "content": "ok"})
        store.append_event(session.id, {"type": "model_request", "model": "m"})
        store.append_event(session.id, {"type": "model_response", "content": "ok"})
        return session

    def test_idle_session_reports_no_in_flight_status_label(self, client, mock_adapter, test_token):
        """A session whose log ends mid-turn with nothing running showed a stale
        'Waiting on LLM...' in the sidebar until the next user turn."""
        session = self._idle_session_ending_mid_turn(mock_adapter.session_store)

        row = self._sessions_row(client, test_token, session.id)

        assert row["busy"] is False
        assert row["progress"]["status_text"] == ""

    def test_in_flight_turn_still_reports_its_status_label(self, client, mock_adapter, test_token):
        """The suppression keys off busy, not off the shape of the event tail."""
        store = mock_adapter.session_store
        session = self._idle_session_ending_mid_turn(store)
        store.begin_turn(session.id)

        row = self._sessions_row(client, test_token, session.id)

        assert row["busy"] is True
        assert row["progress"]["status_text"] == "Waiting on LLM..."

    def test_completed_session_omits_progress(self, client, mock_adapter, test_token):
        from tsugite_daemon.session_store import Session, SessionSource, SessionStatus

        store = mock_adapter.session_store
        session = store.create_session(
            Session(
                id="sched_done",
                source=SessionSource.SCHEDULE.value,
                status=SessionStatus.COMPLETED.value,
                prompt="done already",
            )
        )

        resp = client.get(
            "/api/chat/sessions",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        row = next(s for s in resp.json()["sessions"] if s["id"] == session.id)
        assert "progress" not in row


class TestEffortLevelsEndpoint:
    """GET /api/chat/effort-levels returns the resolved model's effort list."""

    def test_returns_levels_for_claude_code_model(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "claude_code:opus"
        resp = client.get(
            "/api/chat/effort-levels",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["supported_effort_levels"] == ["low", "medium", "high", "xhigh", "max"]

    def test_returns_null_for_non_reasoning_model(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "anthropic:claude-3-opus-20240229"
        resp = client.get(
            "/api/chat/effort-levels",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        assert resp.json()["supported_effort_levels"] is None

    def test_resolves_against_session_model_override(self, client, mock_adapter, test_token):
        # Agent default supports xhigh; the session overrides to a model that does not.
        mock_adapter.runtime.model = "claude_code:opus"
        session = mock_adapter.session_store.get_or_create_interactive("user-eff")
        mock_adapter.session_store.set_model_override(session.id, "openai:gpt-5.1")

        resp = client.get(
            f"/api/chat/effort-levels?session_id={session.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model"] == "openai:gpt-5.1"
        assert data["supported_effort_levels"] == ["none", "low", "medium", "high"]

    def test_without_override_falls_back_to_agent_default(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "claude_code:opus"
        session = mock_adapter.session_store.get_or_create_interactive("user-eff-fallback")

        resp = client.get(
            f"/api/chat/effort-levels?session_id={session.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model"] == "claude_code:opus"
        assert data["supported_effort_levels"] == ["low", "medium", "high", "xhigh", "max"]

    def test_unknown_session_id_falls_back_to_agent_default(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "claude_code:opus"

        resp = client.get(
            "/api/chat/effort-levels?session_id=does-not-exist",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model"] == "claude_code:opus"
        assert data["supported_effort_levels"] == ["low", "medium", "high", "xhigh", "max"]

    def test_reports_the_model_provider(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "claude_code:opus"
        resp = client.get("/api/chat/effort-levels", headers={"Authorization": f"Bearer {test_token}"})
        assert resp.json().get("provider") == "claude_code"

    def test_reports_the_provider_behind_a_model_alias(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "fast"
        with patch("tsugite.config.get_model_alias", return_value="openai:gpt-4o-mini"):
            resp = client.get("/api/chat/effort-levels", headers={"Authorization": f"Bearer {test_token}"})
        data = resp.json()
        assert data["model"] == "fast"
        assert data.get("provider") == "openai"

    def test_provider_is_null_for_an_unresolvable_model(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "fast"
        with patch("tsugite.config.get_model_alias", return_value=None):
            resp = client.get("/api/chat/effort-levels", headers={"Authorization": f"Bearer {test_token}"})
        data = resp.json()
        assert "provider" in data
        assert data["provider"] is None


class TestSessionSettingsEndpoint:
    """GET/PATCH /api/sessions/{session_id}/settings round-trips reasoning_effort."""

    def test_get_unknown_session(self, client, test_token):
        resp = client.get(
            "/api/sessions/does-not-exist/settings",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 404

    def test_requires_auth(self, client, mock_adapter):
        """Both verbs sit behind the bearer check. They were briefly reachable
        unauthenticated, which let anyone repoint a session's runtime settings."""
        session = mock_adapter.session_store.get_or_create_interactive("user-a")

        assert client.get(f"/api/sessions/{session.id}/settings").status_code == 401
        assert (
            client.patch(f"/api/sessions/{session.id}/settings", json={"reasoning_effort": "high"}).status_code == 401
        )

    def test_patch_then_get(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "claude_code:opus"
        session = mock_adapter.session_store.get_or_create_interactive("user-a")

        resp = client.patch(
            f"/api/sessions/{session.id}/settings",
            json={"reasoning_effort": "high"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        assert resp.json()["reasoning_effort"] == "high"

        resp = client.get(
            f"/api/sessions/{session.id}/settings",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        assert resp.json()["reasoning_effort"] == "high"

    def test_patch_invalid_value_returns_400(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "claude_code:opus"
        session = mock_adapter.session_store.get_or_create_interactive("user-b")

        resp = client.patch(
            f"/api/sessions/{session.id}/settings",
            json={"reasoning_effort": "bogus"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 400
        body = resp.json()
        assert "supported" in body
        assert "xhigh" in body["supported"]

    def test_patch_null_clears_value(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "claude_code:opus"
        session = mock_adapter.session_store.get_or_create_interactive("user-c")
        mock_adapter.session_store.set_reasoning_effort(session.id, "max")

        resp = client.patch(
            f"/api/sessions/{session.id}/settings",
            json={"reasoning_effort": None},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        assert resp.json()["reasoning_effort"] is None

    def test_patch_effort_validates_against_model_override(self, client, mock_adapter, test_token):
        # Agent default lacks xhigh; the session overrides to a model that has it.
        # The effort PATCH must validate against the override, not the agent default.
        mock_adapter.runtime.model = "openai:gpt-5.1"
        session = mock_adapter.session_store.get_or_create_interactive("user-eff-patch")
        mock_adapter.session_store.set_model_override(session.id, "claude_code:opus")

        resp = client.patch(
            f"/api/sessions/{session.id}/settings",
            json={"reasoning_effort": "xhigh"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        assert resp.json()["reasoning_effort"] == "xhigh"

    def test_patch_broadcasts_settings_update(self, client, server, mock_adapter, test_token):
        # A model/effort change must broadcast a session_update so the same chat
        # open in other tabs refreshes its model/effort chips live.
        mock_adapter.runtime.model = "claude_code:opus"
        session = mock_adapter.session_store.get_or_create_interactive("user-bcast")

        recorded: list[dict] = []
        original_emit = server.event_bus.emit

        def capture(event_type, data=None):
            if event_type == "session_update":
                recorded.append(dict(data or {}))
            return original_emit(event_type, data)

        with patch.object(server.event_bus, "emit", side_effect=capture):
            resp = client.patch(
                f"/api/sessions/{session.id}/settings",
                json={"reasoning_effort": "high"},
                headers={"Authorization": f"Bearer {test_token}"},
            )
        assert resp.status_code == 200
        settings = [r for r in recorded if r.get("action") == "settings"]
        assert settings, "expected a settings broadcast"
        assert settings[-1]["id"] == session.id
        assert settings[-1]["reasoning_effort"] == "high"


def _write_agent(directory: Path, name: str, extra: str = "") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.md"
    path.write_text(f"---\nname: {name}\n{extra}---\nbody\n")
    return path


class TestSessionAgentSetting:
    """`agent_file` is a per-session setting next to `model`."""

    @pytest.fixture(autouse=True)
    def _real_workspace_lookup(self, mock_adapter):
        # The fixture builds the adapter under a patched Workspace, leaving a MagicMock behind.
        mock_adapter._workspace = None

    def _auth(self, test_token):
        return {"Authorization": f"Bearer {test_token}"}

    def test_patch_sets_and_clears_chat_agent(self, client, mock_adapter, tmp_workspace, test_token):
        agent = _write_agent(tmp_workspace / "agents", "chatty", "chat: true\n")
        session = mock_adapter.session_store.get_or_create_interactive("user-agent-set")
        url = f"/api/sessions/{session.id}/settings"

        resp = client.patch(url, json={"agent_file": str(agent)}, headers=self._auth(test_token))
        assert resp.status_code == 200
        assert resp.json()["agent_file"] == str(agent)
        assert mock_adapter.session_store.get_agent_file(session.id) == str(agent)

        resp = client.patch(url, json={"agent_file": None}, headers=self._auth(test_token))
        assert resp.json()["agent_file"] is None

    def test_patch_accepts_the_daemon_default_agent(self, client, mock_adapter, test_token):
        session = mock_adapter.session_store.get_or_create_interactive("user-agent-default")
        resp = client.patch(
            f"/api/sessions/{session.id}/settings", json={"agent_file": "default"}, headers=self._auth(test_token)
        )
        assert resp.status_code == 200

    def test_patch_rejects_unknown_file(self, client, mock_adapter, test_token):
        session = mock_adapter.session_store.get_or_create_interactive("user-agent-unknown")
        resp = client.patch(
            f"/api/sessions/{session.id}/settings",
            json={"agent_file": "no-such-agent"},
            headers=self._auth(test_token),
        )
        assert resp.status_code == 400
        assert mock_adapter.session_store.get_agent_file(session.id) is None

    def test_patch_rejects_non_chat_agent(self, client, mock_adapter, tmp_workspace, test_token):
        agent = _write_agent(tmp_workspace / "agents", "batchy")
        session = mock_adapter.session_store.get_or_create_interactive("user-agent-nonchat")
        resp = client.patch(
            f"/api/sessions/{session.id}/settings", json={"agent_file": str(agent)}, headers=self._auth(test_token)
        )
        assert resp.status_code == 400
        assert "chat-capable" in resp.json()["error"]
        assert mock_adapter.session_store.get_agent_file(session.id) is None

    def test_patch_rejects_unparsable_agent(self, client, mock_adapter, tmp_workspace, test_token):
        broken = _write_agent(tmp_workspace / "agents", "broken", "chat: true\n")
        broken.write_text("---\nname: [unclosed\n---\nbody\n")
        session = mock_adapter.session_store.get_or_create_interactive("user-agent-broken")
        resp = client.patch(
            f"/api/sessions/{session.id}/settings", json={"agent_file": str(broken)}, headers=self._auth(test_token)
        )
        assert resp.status_code == 400
        assert "broken.md" in resp.json()["error"]
        assert mock_adapter.session_store.get_agent_file(session.id) is None

    def test_patch_rejects_unreadable_agent(self, client, mock_adapter, tmp_workspace, test_token):
        unreadable = tmp_workspace / "agents" / "dir.md"
        unreadable.mkdir(parents=True)
        session = mock_adapter.session_store.get_or_create_interactive("user-agent-unreadable")
        resp = client.patch(
            f"/api/sessions/{session.id}/settings", json={"agent_file": str(unreadable)}, headers=self._auth(test_token)
        )
        assert resp.status_code == 400
        assert "dir.md" in resp.json()["error"]
        assert mock_adapter.session_store.get_agent_file(session.id) is None

    def test_patch_broadcasts_agent_change(self, client, server, mock_adapter, tmp_workspace, test_token):
        agent = _write_agent(tmp_workspace / "agents", "chatty", "chat: true\n")
        session = mock_adapter.session_store.get_or_create_interactive("user-agent-bcast")
        recorded: list[dict] = []
        original_emit = server.event_bus.emit

        def capture(event_type, data=None):
            if event_type == "session_update":
                recorded.append(dict(data or {}))
            return original_emit(event_type, data)

        with patch.object(server.event_bus, "emit", side_effect=capture):
            client.patch(
                f"/api/sessions/{session.id}/settings",
                json={"agent_file": str(agent)},
                headers=self._auth(test_token),
            )
        settings = [r for r in recorded if r.get("action") == "settings"]
        assert settings[-1]["agent_file"] == str(agent)

    def test_agent_files_list_flags_chat_capable(self, client, tmp_workspace, test_token):
        _write_agent(tmp_workspace / "agents", "chatty", "chat: true\n")
        _write_agent(tmp_workspace / "agents", "batchy")
        files = client.get("/api/agent-files", headers=self._auth(test_token)).json()["files"]
        by_name = {f["name"]: f for f in files}
        assert by_name["chatty"]["chat"] is True
        assert by_name["batchy"]["chat"] is False

    def test_agent_files_list_flags_the_default_by_path(self, client, mock_adapter, tmp_workspace, test_token):
        default = _write_agent(tmp_workspace / "agents", "defname", "name: other-name\n")
        _write_agent(tmp_workspace / "agents", "twin")
        mock_adapter.runtime.agent_file = str(default)
        files = client.get("/api/agent-files", headers=self._auth(test_token)).json()["files"]
        assert [f["path"] for f in files if f["default"]] == [str(default)]

    def test_agent_files_list_includes_a_default_outside_agent_dirs(
        self, client, mock_adapter, tmp_workspace, test_token
    ):
        default = _write_agent(tmp_workspace, "rootagent")
        mock_adapter.runtime.agent_file = "rootagent"
        files = client.get("/api/agent-files", headers=self._auth(test_token)).json()["files"]
        assert [(f["path"], f["chat"]) for f in files if f["default"]] == [(str(default.resolve()), True)]

    def test_agent_files_list_survives_an_unparsable_agent(self, client, tmp_workspace, test_token):
        broken = tmp_workspace / "agents" / "broken.md"
        broken.parent.mkdir(exist_ok=True)
        broken.write_text("---\nchat: [unclosed\n---\n")
        files = client.get("/api/agent-files", headers=self._auth(test_token)).json()["files"]
        assert [f["chat"] for f in files if f["path"] == str(broken)] == [False]

    def test_chat_flag_is_inherited_through_extends(self, mock_adapter, tmp_workspace):
        _write_agent(tmp_workspace / "agents", "chatbase", "extends: none\nchat: true\n")
        child = _write_agent(tmp_workspace / "agents", "chatchild", "extends: chatbase\n")
        assert mock_adapter.is_chat_capable(child)

    def test_daemon_agent_reached_through_symlink_is_chat_capable(self, mock_adapter, tmp_workspace):
        real = _write_agent(tmp_workspace / "agents", "real")
        link = tmp_workspace / "link.md"
        link.symlink_to(real)
        with patch.object(mock_adapter, "_resolve_agent_path", return_value=link):
            assert mock_adapter.is_chat_capable(real)

    def test_patch_rejects_agent_outside_agent_dirs(self, client, mock_adapter, tmp_path, test_token):
        agent = _write_agent(tmp_path / "elsewhere", "stray", "chat: true\n")
        session = mock_adapter.session_store.get_or_create_interactive("user-agent-stray")
        resp = client.patch(
            f"/api/sessions/{session.id}/settings", json={"agent_file": str(agent)}, headers=self._auth(test_token)
        )
        assert resp.status_code == 400
        assert mock_adapter.session_store.get_agent_file(session.id) is None

    def test_session_model_follows_session_agent(self, client, mock_adapter, tmp_workspace, test_token):
        mock_adapter.runtime.model = None
        agent = _write_agent(tmp_workspace / "agents", "chatty", "chat: true\nmodel: openai:gpt-4o-mini\n")
        session = mock_adapter.session_store.get_or_create_interactive("user-agent-model")
        client.patch(
            f"/api/sessions/{session.id}/settings", json={"agent_file": str(agent)}, headers=self._auth(test_token)
        )
        assert mock_adapter.resolve_session_model(session.id) == "openai:gpt-4o-mini"

    def test_patch_validates_effort_against_the_new_agent(self, client, mock_adapter, tmp_workspace, test_token):
        mock_adapter.runtime.model = None
        default = _write_agent(tmp_workspace / "agents", "plain", "extends: none\nmodel: openai:o3-mini\n")
        mock_adapter.runtime.agent_file = str(default)
        agent = _write_agent(tmp_workspace / "agents", "opus", "extends: none\nchat: true\nmodel: claude_code:opus\n")
        session = mock_adapter.session_store.get_or_create_interactive("user-agent-effort")
        resp = client.patch(
            f"/api/sessions/{session.id}/settings",
            json={"agent_file": str(agent), "reasoning_effort": "xhigh"},
            headers=self._auth(test_token),
        )
        assert resp.status_code == 200
        assert resp.json()["reasoning_effort"] == "xhigh"

    def test_patch_clears_stored_effort_the_new_model_rejects(self, client, mock_adapter, test_token):
        session = mock_adapter.session_store.get_or_create_interactive("user-effort-clear")
        mock_adapter.session_store.set_model_override(session.id, "claude_code:opus")
        mock_adapter.session_store.set_reasoning_effort(session.id, "xhigh")
        resp = client.patch(
            f"/api/sessions/{session.id}/settings",
            json={"model": "openai:o3-mini"},
            headers=self._auth(test_token),
        )
        assert resp.status_code == 200
        assert resp.json()["reasoning_effort"] is None

    def test_rejected_patch_changes_nothing(self, client, mock_adapter, tmp_workspace, test_token):
        agent = _write_agent(tmp_workspace / "agents", "chatty", "chat: true\n")
        session = mock_adapter.session_store.get_or_create_interactive("user-agent-atomic")
        resp = client.patch(
            f"/api/sessions/{session.id}/settings",
            json={"agent_file": str(agent), "model": "claude_code:opus", "reasoning_effort": "nope"},
            headers=self._auth(test_token),
        )
        assert resp.status_code == 400
        assert mock_adapter.session_store.get_agent_file(session.id) is None
        assert mock_adapter.session_store.get_model_override(session.id) is None

    def test_attachments_follow_session_agent(self, mock_adapter, tmp_workspace):
        notes = tmp_workspace / "NOTES.md"
        notes.write_text("notes")
        agent = _write_agent(
            tmp_workspace / "agents", "withnotes", f"extends: none\nchat: true\nattachments:\n  - {notes}\n"
        )
        session = mock_adapter.session_store.get_or_create_interactive("user-agent-attach")
        mock_adapter.session_store.set_agent_file(session.id, str(agent))
        assert [a.name for a in mock_adapter._get_all_attachments(session.id)] == ["NOTES.md"]


class TestNewChatSessionSettings:
    def _new(self, client, test_token, body):
        return client.post("/api/chat/sessions/new", json=body, headers={"Authorization": f"Bearer {test_token}"})

    def test_settings_apply_to_the_new_session(self, client, mock_adapter, tmp_workspace, test_token):
        agent = _write_agent(tmp_workspace / "agents", "chatty", "chat: true\n")
        resp = self._new(
            client,
            test_token,
            {"agent_file": str(agent), "model": "claude_code:opus", "reasoning_effort": "high"},
        )
        assert resp.status_code == 201
        sid = resp.json()["id"]
        assert mock_adapter.session_store.get_agent_file(sid) == str(agent)
        assert mock_adapter.session_store.get_model_override(sid) == "claude_code:opus"
        assert mock_adapter.session_store.get_reasoning_effort(sid) == "high"

    def test_invalid_settings_create_no_session(self, client, mock_adapter, test_token):
        before = len(mock_adapter.session_store.list_sessions())
        resp = self._new(client, test_token, {"model": "claude_code:opus", "reasoning_effort": "nope"})
        assert resp.status_code == 400
        assert len(mock_adapter.session_store.list_sessions()) == before

    def test_unparsable_agent_is_400(self, client, mock_adapter, tmp_workspace, test_token):
        broken = tmp_workspace / "agents" / "broken.md"
        broken.parent.mkdir(exist_ok=True)
        broken.write_text("---\nname: [unclosed\n---\nbody\n")
        before = len(mock_adapter.session_store.list_sessions())
        resp = self._new(client, test_token, {"agent_file": str(broken)})
        assert resp.status_code == 400
        assert "broken.md" in resp.json()["error"]
        assert len(mock_adapter.session_store.list_sessions()) == before


class TestStartSessionReasoningEffort:
    @pytest.fixture(autouse=True)
    def _stub_runner(self, server, mock_adapter):
        from types import SimpleNamespace

        server.session_runner = SimpleNamespace(start_session=lambda session: session, store=mock_adapter.session_store)

    def test_effort_is_stored_on_the_new_session(self, client, server, mock_adapter, test_token):
        captured = {}

        def fake_start(session):
            captured["session"] = session
            session.status = "running"
            return session

        with patch.object(server.session_runner, "start_session", side_effect=fake_start):
            resp = client.post(
                "/api/sessions/",
                json={"prompt": "go", "model": "claude_code:opus", "reasoning_effort": "high"},
                headers={"Authorization": f"Bearer {test_token}"},
            )
        assert resp.status_code == 201
        assert captured["session"].reasoning_effort == "high"

    def test_unsupported_effort_is_400(self, client, server, test_token):
        with patch.object(server.session_runner, "start_session") as start:
            resp = client.post(
                "/api/sessions/",
                json={"prompt": "go", "model": "claude_code:opus", "reasoning_effort": "nope"},
                headers={"Authorization": f"Bearer {test_token}"},
            )
        assert resp.status_code == 400
        start.assert_not_called()


def _capture_chat_channel_context(client, test_token, body):
    handle = AsyncMock(return_value="ok")
    with patch.object(HTTPAgentAdapter, "handle_message", new=handle):
        resp = client.post(
            "/api/chat",
            json=body,
            headers={"Authorization": f"Bearer {test_token}"},
        )
        list(resp.iter_lines())
    assert resp.status_code == 200
    return handle.call_args.kwargs["channel_context"]


class TestChatReasoningEffortOverride:
    """POST /api/chat accepts and validates reasoning_effort."""

    def test_invalid_value_returns_400(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "claude_code:opus"
        resp = client.post(
            "/api/chat",
            json={"message": "hi", "reasoning_effort": "ultra"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 400
        assert "supported" in resp.json()

    def test_effort_without_session_id_validates_against_daemon_default(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "claude_code:opus"
        cc = _capture_chat_channel_context(client, test_token, {"message": "hi", "reasoning_effort": "xhigh"})
        assert cc.metadata["reasoning_effort_override"] == "xhigh"

    def test_effort_validates_against_session_model_override(self, client, mock_adapter, test_token):
        # openai:gpt-5.1 has no xhigh level, claude_code:opus does.
        mock_adapter.runtime.model = "openai:gpt-5.1"
        session = mock_adapter.session_store.get_or_create_interactive("user-eff-chat")
        mock_adapter.session_store.set_model_override(session.id, "claude_code:opus")

        cc = _capture_chat_channel_context(
            client, test_token, {"message": "hi", "session_id": session.id, "reasoning_effort": "xhigh"}
        )
        assert cc.metadata["reasoning_effort_override"] == "xhigh"

    def test_effort_unsupported_by_session_model_returns_400(self, client, mock_adapter, test_token):
        mock_adapter.runtime.model = "claude_code:opus"
        session = mock_adapter.session_store.get_or_create_interactive("user-eff-chat-rev")
        mock_adapter.session_store.set_model_override(session.id, "openai:gpt-5.1")

        resp = client.post(
            "/api/chat",
            json={"message": "hi", "session_id": session.id, "reasoning_effort": "xhigh"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 400
        assert "xhigh" not in resp.json()["supported"]


class TestChatContextMetadata:
    """POST /api/chat threads context_metadata onto the ChannelContext."""

    def test_context_metadata_rides_channel_context_metadata(self, client, test_token):
        items = [{"key": "url", "label": "URL", "value": "https://x"}]
        cc = _capture_chat_channel_context(client, test_token, {"message": "hi", "context_metadata": items})
        assert cc.metadata["context_metadata"] == items

    def test_absent_context_metadata_leaves_key_unset(self, client, test_token):
        cc = _capture_chat_channel_context(client, test_token, {"message": "hi"})
        assert "context_metadata" not in cc.metadata

    def test_quoted_from_rides_channel_metadata_not_the_message(self, client, test_token):
        cc = _capture_chat_channel_context(client, test_token, {"message": "> hi\n\nok", "quoted_from": [3, 5]})
        assert cc.metadata["quoted_from"] == [3, 5]
        assert cc.metadata.get("context_metadata") is None


class TestChatClientSource:
    """X-Tsugite-Client picks the ChannelContext source."""

    @pytest.mark.parametrize(
        "header,source",
        [("desktop/1.2.3", "desktop"), ("browser/1", "http"), (None, "http")],
    )
    def test_client_header_sets_source(self, client, test_token, header, source):
        handle = AsyncMock(return_value="ok")
        headers = {"Authorization": f"Bearer {test_token}", **({"X-Tsugite-Client": header} if header else {})}
        with patch.object(HTTPAgentAdapter, "handle_message", new=handle):
            list(client.post("/api/chat", json={"message": "hi"}, headers=headers).iter_lines())
        assert handle.call_args.kwargs["channel_context"].source == source


@pytest.mark.parametrize("source,expected", [("http", True), ("desktop", True), ("scheduler", False)])
def test_run_is_interactive_by_session_source(source, expected):
    from tsugite.agent_runner.runner import _run_is_interactive

    assert _run_is_interactive({"source": source}) is expected


class TestUnloadSkillEndpoint:
    """POST /api/chat/unload-skill suppresses a skill for the session."""

    def _headers(self, token):
        return {"Authorization": f"Bearer {token}"}

    def test_unload_skill_happy_path(self, client, test_token, mock_adapter):
        session = mock_adapter.session_store.create_default_session("alice")
        resp = client.post(
            "/api/chat/unload-skill",
            json={"user_id": "alice", "name": "skill-a"},
            headers=self._headers(test_token),
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["name"] == "skill-a"
        assert data["session_id"] == session.id
        assert mock_adapter.session_store.get_suppressed_skills(session.id) == {"skill-a"}

    def test_unload_skill_is_idempotent(self, client, test_token, mock_adapter):
        session = mock_adapter.session_store.create_default_session("alice")
        for _ in range(3):
            resp = client.post(
                "/api/chat/unload-skill",
                json={"user_id": "alice", "name": "skill-a"},
                headers=self._headers(test_token),
            )
            assert resp.status_code == 200
        assert mock_adapter.session_store.get_suppressed_skills(session.id) == {"skill-a"}

    def test_unload_multiple_skills(self, client, test_token, mock_adapter):
        session = mock_adapter.session_store.create_default_session("alice")
        for name in ("skill-a", "skill-b", "skill-c"):
            resp = client.post(
                "/api/chat/unload-skill",
                json={"user_id": "alice", "name": name},
                headers=self._headers(test_token),
            )
            assert resp.status_code == 200
        assert mock_adapter.session_store.get_suppressed_skills(session.id) == {"skill-a", "skill-b", "skill-c"}

    def test_unload_skill_isolated_per_user(self, client, test_token, mock_adapter):
        alice_session = mock_adapter.session_store.create_default_session("alice")
        bob_session = mock_adapter.session_store.create_default_session("bob")
        client.post(
            "/api/chat/unload-skill",
            json={"user_id": "alice", "name": "skill-a"},
            headers=self._headers(test_token),
        )
        assert alice_session.id != bob_session.id
        assert mock_adapter.session_store.get_suppressed_skills(bob_session.id) == set()

    def test_unload_skill_missing_name(self, client, test_token):
        resp = client.post(
            "/api/chat/unload-skill",
            json={"user_id": "alice"},
            headers=self._headers(test_token),
        )
        assert resp.status_code == 400
        assert "name" in resp.json()["error"]

    def test_unload_skill_empty_name(self, client, test_token):
        resp = client.post(
            "/api/chat/unload-skill",
            json={"user_id": "alice", "name": ""},
            headers=self._headers(test_token),
        )
        assert resp.status_code == 400

    def test_unload_skill_non_string_name(self, client, test_token):
        resp = client.post(
            "/api/chat/unload-skill",
            json={"user_id": "alice", "name": 42},
            headers=self._headers(test_token),
        )
        assert resp.status_code == 400

    def test_unload_skill_invalid_json(self, client, test_token):
        resp = client.post(
            "/api/chat/unload-skill",
            content=b"not json",
            headers={**self._headers(test_token), "Content-Type": "application/json"},
        )
        assert resp.status_code == 400

    def test_unload_skill_unknown_agent(self, client, test_token):
        resp = client.post(
            "/api/chat/unload-skill",
            json={"user_id": "alice", "name": "skill-a"},
            headers=self._headers(test_token),
        )
        assert resp.status_code == 404

    def test_unload_skill_no_auth(self, client):
        resp = client.post(
            "/api/chat/unload-skill",
            json={"user_id": "alice", "name": "skill-a"},
        )
        assert resp.status_code == 401


class TestWebhookEndpoint:
    def test_webhook_valid_token(self, client, tmp_workspace):
        resp = client.post(
            "/webhook/whk_test",
            json={"event": "push", "repo": "test/repo"},
        )
        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "accepted"

        files = list((tmp_workspace / "inbox" / "webhooks" / "forgejo").glob("*.json"))
        assert len(files) == 1
        assert files[0].name == data["file"]

        stored = json.loads(files[0].read_text())
        assert stored["source"] == "forgejo"
        assert stored["payload"]["event"] == "push"

    @pytest.mark.parametrize("source", ["..", "."])
    def test_webhook_dot_only_source_stays_in_webhooks_dir(self, client, webhook_store, tmp_workspace, source):
        webhook_store.add(source=source, token="whk_dots")
        resp = client.post("/webhook/whk_dots", json={"event": "push"})
        assert resp.status_code == 202

        files = list((tmp_workspace / "inbox" / "webhooks" / "webhook").glob("*.json"))
        assert [f.name for f in files] == [resp.json()["file"]]

    def test_webhook_invalid_token(self, client):
        resp = client.post("/webhook/bad-token", json={"data": 1})
        assert resp.status_code == 404

    def test_webhook_raw_body(self, client, tmp_workspace):
        resp = client.post(
            "/webhook/whk_test",
            content=b"raw payload data",
            headers={"Content-Type": "text/plain"},
        )
        assert resp.status_code == 202

    def test_webhook_logs_invalid_token(self, client, caplog):
        import logging

        with caplog.at_level(logging.WARNING, logger="tsugite_daemon.adapters.http"):
            client.post("/webhook/bad-token", json={"data": 1})

        assert any("invalid token" in r.message for r in caplog.records)


class TestHistoryEndpoint:
    @pytest.fixture(autouse=True)
    def _jsonl(self):
        from tsugite.history import set_history_backend
        from tsugite.history.sqlite_backend import SqliteHistoryBackend

        set_history_backend(SqliteHistoryBackend())
        yield

    def test_history_empty_for_new_user(self, client, test_token):
        resp = client.get(
            "/api/chat/history?user_id=brand-new-user",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["events"] == []
        assert "conversation_id" in data

    def test_history_unauthorized(self, client):
        resp = client.get("/api/chat/history?user_id=someone")
        assert resp.status_code == 401

    def test_history_returns_event_stream(self, client, test_token, mock_adapter, tmp_path):
        """The history endpoint returns the raw event log (session_start, user_input, model_response, ...)."""
        session = mock_adapter.session_store.get_or_create_interactive("web-anonymous")
        storage = seed_history_session(session.id, agent="test-agent", model="test")
        storage.record("user_input", text="hello")
        storage.record("model_response", raw_content="hi", usage={"total_tokens": 5})
        storage.record("session_end", status="success")

        resp = client.get(
            "/api/chat/history?user_id=web-anonymous",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        types = [e["type"] for e in data["events"]]
        assert types == ["session_start", "user_input", "model_response", "session_end"]
        responses = [e for e in data["events"] if e["type"] == "model_response"]
        assert responses[0]["data"]["raw_content"] == "hi"

    def test_history_includes_ui_events(self, client, test_token, mock_adapter, tmp_path):
        """UI events from the live session event log appear as their own events in history."""
        session = mock_adapter.session_store.get_or_create_interactive("web-anonymous")
        storage = seed_history_session(session.id, agent="test-agent", model="test")
        storage.record("user_input", text="hello")
        storage.record("model_response", raw_content="hi")

        mock_adapter.session_store.append_event(
            session.id,
            {"type": "info", "message": "working on it", "timestamp": "2026-01-01T00:00:00+00:00"},
        )

        resp = client.get(
            "/api/chat/history?user_id=web-anonymous",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 200
        events = resp.json()["events"]
        infos = [e for e in events if e["type"] == "info"]
        assert len(infos) == 1
        assert infos[0]["data"]["message"] == "working on it"

    def test_history_preserves_execution_result(self, client, test_token, mock_adapter, tmp_path):
        """Code execution events round-trip through the endpoint with output, error, duration."""
        session = mock_adapter.session_store.get_or_create_interactive("web-anonymous")
        storage = seed_history_session(session.id, agent="test-agent", model="test")
        storage.record("user_input", text="go")
        storage.record("model_response", raw_content="```python-exec\nprint('hi')\n```")
        storage.record("code_execution", code="print('hi')", output="hi\n", duration_ms=12)
        storage.record("model_response", raw_content="Done.")

        resp = client.get(
            "/api/chat/history?user_id=web-anonymous",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 200
        events = resp.json()["events"]
        code_events = [e for e in events if e["type"] == "code_execution"]
        assert len(code_events) == 1
        assert code_events[0]["data"]["output"] == "hi\n"
        assert code_events[0]["data"]["duration_ms"] == 12


class TestBranchEndpoint:
    """POST /sessions/{id}/branch forks a conversation at a point (#400). Needs sqlite."""

    def test_branch_creates_independent_session(self, client, test_token, mock_adapter):
        from tsugite.history import get_history_backend

        session = mock_adapter.session_store.get_or_create_interactive("web-anonymous")
        backend = get_history_backend()
        hist = backend.create("test-agent", "test", session_id=session.id)
        hist.record("user_input", text="original question")
        hist.record("model_response", raw_content="answer", state_delta={"session_id": "PROVIDER-1"})
        cut_id = next(e.id for e in backend.load(session.id).load_events() if e.type == "model_response")

        resp = client.post(
            f"/api/chat/sessions/{session.id}/branch",
            json={"at_event_id": cut_id, "label": "alt path"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 200, resp.text
        new_id = resp.json()["session_id"]
        assert new_id != session.id

        branch = mock_adapter.session_store.get_session(new_id)
        assert branch.metadata.get("branched_from") == session.id
        assert mock_adapter.session_store.get_session(session.id).superseded_by is None  # source untouched

        btypes = [e.type for e in backend.load(new_id).load_events()]
        assert btypes == ["session_start", "user_input", "model_response", "session_end"]

    def test_branch_requires_at_event_id(self, client, test_token, mock_adapter):
        session = mock_adapter.session_store.get_or_create_interactive("web-anonymous")
        resp = client.post(
            f"/api/chat/sessions/{session.id}/branch",
            json={},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 400


_WEB_INDEX = Path(tsugite_daemon.__file__).parent / "web" / "index.html"


class TestWebUI:
    @pytest.mark.skipif(not _WEB_INDEX.exists(), reason="no built web UI on this checkout")
    def test_serve_ui(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "tsugite" in resp.text.lower()


class TestSSEProgressHandler:
    def test_emit_queues_event(self):
        handler = SSEProgressHandler()
        handler._emit("test", {"key": "value"})
        assert not handler.queue.empty()
        item = handler.queue.get_nowait()
        assert item == {"type": "test", "key": "value"}

    def test_cross_thread_emit_then_signal_done_preserves_event(self):
        """H2: `_emit` from a worker thread schedules `queue.put_nowait` via
        `call_soon_threadsafe`. If `signal_done()` runs on the loop before the
        scheduled callback fires, the final event may never reach the drain
        loop.  Reproduce this by emitting from a thread and *immediately*
        signalling done on the loop, repeated many times.
        """
        import asyncio
        import threading

        async def _run() -> list[dict]:
            loop = asyncio.get_running_loop()
            missed: list[int] = []

            for i in range(200):
                handler = SSEProgressHandler()
                handler.set_loop(loop)

                emit_scheduled = threading.Event()

                def worker(idx: int = i):
                    handler._emit("final_result", {"result": f"answer-{idx}"})
                    emit_scheduled.set()

                thread = threading.Thread(target=worker)
                thread.start()
                # Wait for the thread to finish calling _emit — the
                # call_soon_threadsafe callback may still be pending on the
                # loop at this point.
                emit_scheduled.wait()
                thread.join()
                handler.signal_done()

                seen: list[dict] = []
                async for chunk in handler.event_generator():
                    if chunk.startswith("data: ") and "final_result" in chunk:
                        seen.append(chunk)

                if not seen:
                    missed.append(i)

            return missed

        missed = asyncio.run(_run())
        assert not missed, (
            f"SSE race dropped {len(missed)}/200 final_result events under cross-thread emit + signal_done contention"
        )

    def test_emit_broadcasts_session_event_when_wired(self):
        """Interactive chat must broadcast session_event so the sidebar progress cache updates."""
        recorded: list[tuple[str, dict]] = []

        class _FakeBroadcaster:
            def emit(self, event_type, data):
                recorded.append((event_type, data))

        handler = SSEProgressHandler()
        handler.set_broadcaster(_FakeBroadcaster())
        handler.set_session_id("sess-123")
        handler._emit("turn_start", {"turn": 1})
        handler._emit("tool_result", {"tool": "bash", "success": True})

        assert recorded == [
            ("session_event", {"session_id": "sess-123", "event_type": "turn_start", "turn": 1}),
            ("session_event", {"session_id": "sess-123", "event_type": "tool_result", "tool": "bash", "success": True}),
        ]

    def test_emit_skips_broadcast_when_not_wired(self):
        """Without a broadcaster, existing behaviour is unchanged (events still queued locally)."""
        handler = SSEProgressHandler()
        handler._emit("turn_start", {"turn": 1})
        assert handler.queue.qsize() == 1


class TestSkillIssuesEndpoint:
    """GET /api/skills/issues surfaces skill validation problems for the web UI."""

    def test_unauthorized_without_token(self, client):
        resp = client.get("/api/skills/issues")
        assert resp.status_code == 401

    def test_clean_workspace_returns_no_issues(self, client, test_token, tmp_path, monkeypatch):
        empty_skills = tmp_path / "empty"
        empty_skills.mkdir()
        monkeypatch.chdir(empty_skills)
        monkeypatch.setenv("HOME", str(empty_skills))

        resp = client.get(
            "/api/skills/issues",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        assert resp.json() == {"issues": []}

    def test_warning_issue_surfaced(self, client, test_token, tmp_path, monkeypatch):
        skills_root = tmp_path / ".tsugite" / "skills"
        skills_root.mkdir(parents=True)
        bad = skills_root / "bad-trig"
        bad.mkdir()
        (bad / "SKILL.md").write_text("---\nname: bad-trig\ndescription: x\ntriggers:\n  - 403\n---\nBody.\n")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOME", str(tmp_path))

        resp = client.get(
            "/api/skills/issues",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        names = [i["name"] for i in data["issues"]]
        assert "bad-trig" in names
        bad_trig = next(i for i in data["issues"] if i["name"] == "bad-trig")
        assert bad_trig["severity"] == "warning"
        assert bad_trig["source"] == "scan"
        assert "trigger" in bad_trig["message"].lower()


class TestSkillFilesEndpoint:
    """GET /api/skill-files lists skills from every catalog root, including the
    read-only shared roots configured via config.skill_paths."""

    def test_shared_skill_paths_listed_readonly(self, client, test_token, tmp_path, monkeypatch):
        shared_root = tmp_path / "shared-skills"
        skill_md = shared_root / "my-shared-skill" / "SKILL.md"
        skill_md.parent.mkdir(parents=True)
        skill_md.write_text("---\nname: my-shared-skill\ndescription: from a shared repo\n---\nBody.\n")

        xdg = tmp_path / "xdg"
        (xdg / "tsugite").mkdir(parents=True)
        (xdg / "tsugite" / "config.json").write_text(json.dumps({"skill_paths": [str(shared_root)]}))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
        monkeypatch.setenv("HOME", str(tmp_path))

        resp = client.get("/api/skill-files", headers={"Authorization": f"Bearer {test_token}"})
        assert resp.status_code == 200
        files = resp.json()["files"]
        match = next((f for f in files if f["path"] == str(skill_md.resolve())), None)
        assert match is not None, "skill from config.skill_paths should appear in the catalog"
        assert match["readonly"] is True
        assert match["source"] == "shared"
        assert match["name"] == "my-shared-skill"


class TestSchedulesEndpoint:
    """Regression coverage for the `/api/schedules` JSON serialization paths.

    ScheduleEntry carries a non-persisted `asyncio.Lock` field (metadata={"persist": False}).
    All four endpoints must skip it — otherwise responses 500 with
    "Object of type Lock is not JSON serializable".
    """

    @pytest.fixture
    def scheduler_client(self, server, tmp_path):
        run_cb = AsyncMock(return_value=RunResult(output="ok"))
        sched = Scheduler(tmp_path / "schedules.json", run_cb)
        sched.add(
            ScheduleEntry(
                id="job1",
                prompt="hi",
                schedule_type="cron",
                cron_expr="0 9 * * *",
            )
        )
        server.scheduler = sched
        return TestClient(server.app)

    @pytest.mark.parametrize(
        "method, url, payload, expected_status, body_key",
        [
            ("GET", "/api/schedules", None, 200, "schedules"),
            ("GET", "/api/schedules/job1", None, 200, None),
            (
                "POST",
                "/api/schedules",
                {
                    "id": "job2",
                    "prompt": "hello",
                    "schedule_type": "cron",
                    "cron_expr": "0 10 * * *",
                },
                201,
                None,
            ),
            ("PATCH", "/api/schedules/job1", {"prompt": "updated"}, 200, None),
        ],
        ids=["list", "get", "create", "update"],
    )
    def test_serializes_without_lock(
        self, scheduler_client, test_token, method, url, payload, expected_status, body_key
    ):
        resp = scheduler_client.request(method, url, json=payload, headers={"Authorization": f"Bearer {test_token}"})
        assert resp.status_code == expected_status, f"got {resp.status_code}: {resp.text!r}"
        body = resp.json()
        entry = body[body_key][0] if body_key else body
        assert "lock" not in entry

    def test_update_accepts_delivery_fields(self, scheduler_client, test_token):
        resp = scheduler_client.patch(
            "/api/schedules/job1",
            json={"delivery_mode": "new_session", "delivery_kind": "needs_ack", "incident_key": "disk-2"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["delivery_mode"] == "new_session"
        assert body["delivery_kind"] == "needs_ack"
        assert body["incident_key"] == "disk-2"

    def test_update_accepts_on_error_delivery_fields(self, scheduler_client, test_token):
        resp = scheduler_client.patch(
            "/api/schedules/job1",
            json={"target_session_on_error": "primary", "delivery_mode_on_error": "new_session"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["target_session_on_error"] == "primary"
        assert body["delivery_mode_on_error"] == "new_session"

    def test_update_clears_on_error_fields_with_an_empty_string(self, scheduler_client, test_token):
        headers = {"Authorization": f"Bearer {test_token}"}
        scheduler_client.patch(
            "/api/schedules/job1",
            json={"target_session_on_error": "primary", "delivery_mode_on_error": "new_session"},
            headers=headers,
        )
        resp = scheduler_client.patch(
            "/api/schedules/job1",
            json={"target_session_on_error": "", "delivery_mode_on_error": ""},
            headers=headers,
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["target_session_on_error"] is None
        assert body["delivery_mode_on_error"] is None

    def test_create_does_not_require_a_daemon_agent(self, scheduler_client, test_token):
        """ScheduleEntry has no `agent` field, so demanding one only blocks the caller."""
        resp = scheduler_client.post(
            "/api/schedules",
            json={"id": "job3", "prompt": "hello", "schedule_type": "cron", "cron_expr": "0 10 * * *"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 201, resp.text

    def test_create_still_names_the_fields_it_needs(self, scheduler_client, test_token):
        resp = scheduler_client.post(
            "/api/schedules",
            json={"id": "job4"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 400
        assert "prompt" in resp.json()["error"]

    def test_update_maps_the_editor_agent_field_onto_agent_file(self, scheduler_client, test_token):
        """The schedule editor sends the picked agent as `agent`; it selects the agent file."""
        resp = scheduler_client.patch(
            "/api/schedules/job1",
            json={"prompt": "updated prompt", "agent": "researcher"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["agent_file"] == "researcher"
        assert body["prompt"] == "updated prompt"

    def test_create_keeps_the_editor_agent_field_as_the_agent_file(self, scheduler_client, test_token):
        resp = scheduler_client.post(
            "/api/schedules",
            json={
                "id": "job5",
                "prompt": "hello",
                "schedule_type": "cron",
                "cron_expr": "0 10 * * *",
                "agent": "researcher",
            },
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 201, resp.text
        assert resp.json()["agent_file"] == "researcher"

    def test_read_echoes_the_agent_file_back_as_agent(self, scheduler_client, test_token):
        headers = {"Authorization": f"Bearer {test_token}"}
        scheduler_client.patch("/api/schedules/job1", json={"agent": "researcher"}, headers=headers)

        assert scheduler_client.get("/api/schedules/job1", headers=headers).json()["agent"] == "researcher"
        listed = scheduler_client.get("/api/schedules", headers=headers).json()["schedules"]
        assert [e["agent"] for e in listed if e["id"] == "job1"] == ["researcher"]

    def test_update_rejects_a_bad_delivery_mode(self, scheduler_client, test_token):
        resp = scheduler_client.patch(
            "/api/schedules/job1",
            json={"delivery_mode": "telepathy"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 400
        assert "delivery_mode" in resp.json()["error"]


class TestWorkspaceContentTextGate:
    def test_a_diff_reads_as_text_whatever_its_extension_says(self, client, test_token, tmp_workspace):
        """open_artifact advertises diffs, and a .patch has no text/ mime type."""
        (tmp_workspace / "changes.patch").write_text("--- a\n+++ b\n-x\n+y\n")
        resp = client.get(
            "/api/workspace/content",
            params={"path": "changes.patch"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["is_text"] is True
        assert resp.json()["content"].startswith("--- a")

    def test_a_binary_still_reads_as_not_text(self, client, test_token, tmp_workspace):
        (tmp_workspace / "blob.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff")
        resp = client.get(
            "/api/workspace/content",
            params={"path": "blob.bin"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["is_text"] is False
        assert resp.json()["content"] is None

    def test_a_binary_over_the_text_cap_reads_as_not_text(self, client, test_token, tmp_workspace):
        (tmp_workspace / "report.docx").write_bytes(b"PK" + b"\0" * (2 * 1024 * 1024))
        resp = client.get(
            "/api/workspace/content",
            params={"path": "report.docx"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["is_text"] is False
        assert resp.json()["size"] == 2 * 1024 * 1024 + 2


class TestWorkspaceSaveEndpoint:
    def _put(self, client, test_token, path, content):
        return client.put(
            "/api/workspace/content",
            json={"path": path, "content": content},
            headers={"Authorization": f"Bearer {test_token}"},
        )

    def test_creates_missing_file(self, client, test_token, tmp_workspace):
        resp = self._put(client, test_token, "notes.md", "# Notes\n\nhello\n")
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"status": "saved"}
        assert (tmp_workspace / "notes.md").read_text() == "# Notes\n\nhello\n"

    @pytest.mark.parametrize(
        "body",
        [
            [1],
            {"path": "a.md", "content": 5},
            {"path": 5, "content": "a"},
            {"path": "x" * 300 + ".md", "content": "a"},
        ],
    )
    def test_rejects_bad_input_with_400(self, client, test_token, body):
        resp = client.put("/api/workspace/content", json=body, headers={"Authorization": f"Bearer {test_token}"})
        assert resp.status_code == 400, resp.text
        assert resp.json()["error"]

    def test_creates_missing_file_in_new_subdir(self, client, test_token, tmp_workspace):
        resp = self._put(client, test_token, "kb/ops/runbook.md", "# Runbook\n")
        assert resp.status_code == 200, resp.text
        assert (tmp_workspace / "kb" / "ops" / "runbook.md").read_text() == "# Runbook\n"

    def test_updates_existing_file(self, client, test_token, tmp_workspace):
        (tmp_workspace / "existing.md").write_text("old\n")
        resp = self._put(client, test_token, "existing.md", "new\n")
        assert resp.status_code == 200, resp.text
        assert (tmp_workspace / "existing.md").read_text() == "new\n"

    @pytest.mark.parametrize("char,count,status", [("a", 1024 * 1024, 200), ("é", 600000, 413)])
    def test_size_cap_counts_bytes(self, client, test_token, tmp_workspace, char, count, status):
        resp = self._put(client, test_token, "big.md", char * count)
        assert resp.status_code == status
        assert (tmp_workspace / "big.md").exists() == (status == 200)

    def test_rejects_non_text_extension(self, client, test_token, tmp_workspace):
        resp = self._put(client, test_token, "image.png", "not really an image")
        assert resp.status_code == 400
        assert not (tmp_workspace / "image.png").exists()

    def test_rejects_path_outside_workspace(self, client, test_token, tmp_workspace):
        resp = self._put(client, test_token, "../escape.md", "nope")
        assert resp.status_code == 403
        assert not (tmp_workspace.parent / "escape.md").exists()

    def test_rejects_directory_target(self, client, test_token, tmp_workspace):
        (tmp_workspace / "adir").mkdir()
        resp = self._put(client, test_token, "adir", "content")
        assert resp.status_code == 400


class TestWorkspaceRawEndpoint:
    # Arbitrary binary (PNG magic + every byte value); the endpoint reads bytes
    # and guesses the type from the extension, so it need not be a decodable image.
    IMG_BYTES = b"\x89PNG\r\n\x1a\n" + bytes(range(256))

    def _get(self, client, test_token, path):
        return client.get(
            "/api/workspace/raw",
            params={"path": path},
            headers={"Authorization": f"Bearer {test_token}"},
        )

    def test_serves_raw_bytes_with_guessed_content_type(self, client, test_token, tmp_workspace):
        uploads = tmp_workspace / "uploads"
        uploads.mkdir()
        (uploads / "photo.png").write_bytes(self.IMG_BYTES)
        resp = self._get(client, test_token, "uploads/photo.png")
        assert resp.status_code == 200, resp.text
        assert resp.content == self.IMG_BYTES
        assert resp.headers["content-type"] == "image/png"

    def test_unknown_extension_falls_back_to_octet_stream(self, client, test_token, tmp_workspace):
        (tmp_workspace / "data.xyzzy").write_bytes(b"\x00\x01\x02")
        resp = self._get(client, test_token, "data.xyzzy")
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"] == "application/octet-stream"

    def test_refuses_path_traversal(self, client, test_token, tmp_workspace, tmp_path):
        (tmp_path / "secret.png").write_bytes(self.IMG_BYTES)
        resp = self._get(client, test_token, "../secret.png")
        assert resp.status_code == 403

    def test_missing_file_is_404(self, client, test_token, tmp_workspace):
        resp = self._get(client, test_token, "uploads/nope.png")
        assert resp.status_code == 404

    def test_directory_is_404(self, client, test_token, tmp_workspace):
        (tmp_workspace / "uploads").mkdir()
        resp = self._get(client, test_token, "uploads")
        assert resp.status_code == 404

    def test_requires_auth(self, client, tmp_workspace):
        (tmp_workspace / "x.png").write_bytes(self.IMG_BYTES)
        resp = client.get("/api/workspace/raw", params={"path": "x.png"})
        assert resp.status_code == 401

    def test_oversize_is_413(self, client, test_token, tmp_workspace, monkeypatch):
        import tsugite_daemon.adapters.http.workspace_files as ws_mod

        monkeypatch.setattr(ws_mod, "MAX_WORKSPACE_RAW_SIZE", 4)
        (tmp_workspace / "big.png").write_bytes(self.IMG_BYTES)
        resp = self._get(client, test_token, "big.png")
        assert resp.status_code == 413

    def _download(self, client, test_token, path):
        return client.get(
            "/api/workspace/raw",
            params={"path": path, "download": "1"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

    def test_download_sends_an_attachment_with_the_original_name(self, client, test_token, tmp_workspace):
        (tmp_workspace / "sub").mkdir()
        (tmp_workspace / "sub" / "my report é.png").write_bytes(self.IMG_BYTES)
        resp = self._download(client, test_token, "sub/my report é.png")
        assert resp.status_code == 200, resp.text
        assert resp.content == self.IMG_BYTES
        assert resp.headers["content-disposition"] == "attachment; filename*=UTF-8''my%20report%20%C3%A9.png"
        assert resp.headers["content-type"] == "image/png"

    def test_download_skips_the_preview_size_cap(self, client, test_token, tmp_workspace, monkeypatch):
        import tsugite_daemon.adapters.http.workspace_files as ws_mod

        monkeypatch.setattr(ws_mod, "MAX_WORKSPACE_RAW_SIZE", 4)
        (tmp_workspace / "big.png").write_bytes(self.IMG_BYTES)
        assert self._get(client, test_token, "big.png").status_code == 413
        resp = self._download(client, test_token, "big.png")
        assert resp.status_code == 200
        assert resp.content == self.IMG_BYTES

    def test_download_refuses_path_traversal(self, client, test_token, tmp_workspace, tmp_path):
        (tmp_path / "secret.png").write_bytes(self.IMG_BYTES)
        assert self._download(client, test_token, "../secret.png").status_code == 403

    def test_raw_and_download_refuse_git_paths(self, client, test_token, tmp_workspace):
        (tmp_workspace / ".git").mkdir()
        (tmp_workspace / ".git" / "config").write_text("[remote]\n")
        for path in (".git/config", "sub/../.git/config"):
            assert self._get(client, test_token, path).status_code == 403
            assert self._download(client, test_token, path).status_code == 403

    def test_download_of_a_directory_is_404(self, client, test_token, tmp_workspace):
        (tmp_workspace / "uploads").mkdir()
        assert self._download(client, test_token, "uploads").status_code == 404

    def test_download_requires_auth(self, client, tmp_workspace):
        (tmp_workspace / "x.png").write_bytes(self.IMG_BYTES)
        resp = client.get("/api/workspace/raw", params={"path": "x.png", "download": "1"})
        assert resp.status_code == 401

    def test_serves_a_gitignored_file(self, client, test_token, tmp_workspace):
        (tmp_workspace / ".gitignore").write_text("*.png\n")
        (tmp_workspace / "hidden.png").write_bytes(self.IMG_BYTES)
        assert self._get(client, test_token, "hidden.png").content == self.IMG_BYTES


class TestWorkspaceSessionScope:
    """A job worker session runs in a provisioned worktree, so a read for that
    session resolves inside the worktree; the daemon workspace stays the default."""

    @pytest.fixture
    def worktree(self, tmp_path, mock_adapter):
        from tsugite_daemon.session_store import Session

        wt = tmp_path / "worktree"
        wt.mkdir()
        (wt / "README.md").write_text("# worktree\n")
        (wt / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\nworktree")
        mock_adapter.session_store.create_session(Session(id="job-1", workspace_override=str(wt)))
        return wt

    def _get(self, client, test_token, route, params):
        return client.get(route, params=params, headers={"Authorization": f"Bearer {test_token}"})

    def test_content_reads_the_session_worktree(self, client, test_token, tmp_workspace, worktree):
        (tmp_workspace / "README.md").write_text("# daemon\n")
        resp = self._get(client, test_token, "/api/workspace/content", {"path": "README.md", "session_id": "job-1"})
        assert resp.status_code == 200, resp.text
        assert resp.json()["content"] == "# worktree\n"

    def test_raw_reads_the_session_worktree(self, client, test_token, tmp_workspace, worktree):
        (tmp_workspace / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\ndaemon")
        resp = self._get(client, test_token, "/api/workspace/raw", {"path": "logo.png", "session_id": "job-1"})
        assert resp.status_code == 200, resp.text
        assert resp.content == b"\x89PNG\r\n\x1a\nworktree"

    def test_a_worktree_file_is_unreachable_without_the_session(self, client, test_token, worktree):
        resp = self._get(client, test_token, "/api/workspace/content", {"path": "README.md"})
        assert resp.status_code == 404

    @pytest.mark.parametrize(
        "session",
        [{}, {"session_id": "gone"}, {"session_id": "plain-1"}],
        ids=["no session id", "unknown session", "session without an override"],
    )
    def test_reads_the_daemon_workspace(self, client, test_token, tmp_workspace, mock_adapter, session):
        from tsugite_daemon.session_store import Session

        mock_adapter.session_store.create_session(Session(id="plain-1"))
        (tmp_workspace / "README.md").write_text("# daemon\n")
        resp = self._get(client, test_token, "/api/workspace/content", {"path": "README.md", **session})
        assert resp.status_code == 200, resp.text
        assert resp.json()["content"] == "# daemon\n"

    def test_traversal_out_of_the_session_worktree_is_refused(self, client, test_token, worktree):
        resp = self._get(client, test_token, "/api/workspace/content", {"path": "../escape.md", "session_id": "job-1"})
        assert resp.status_code == 403


class TestWorkspaceListEndpoint:
    def _get(self, client, test_token, query=""):
        return client.get(
            f"/api/workspace{query}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

    def _seed_tree(self, workspace):
        (workspace / "top.md").write_text("# top\n")
        (workspace / "sub").mkdir()
        (workspace / "sub" / "nested.md").write_text("# nested\n")
        (workspace / "sub" / "deeper").mkdir()
        (workspace / "sub" / "deeper" / "leaf.md").write_text("# leaf\n")

    def test_non_recursive_lists_only_one_level(self, client, test_token, tmp_workspace):
        self._seed_tree(tmp_workspace)
        resp = self._get(client, test_token)
        assert resp.status_code == 200, resp.text
        paths = {e["path"] for e in resp.json()["entries"]}
        assert paths == {"top.md", "sub"}

    def test_recursive_returns_full_flat_tree(self, client, test_token, tmp_workspace):
        self._seed_tree(tmp_workspace)
        resp = self._get(client, test_token, "?recursive=1")
        assert resp.status_code == 200, resp.text
        entries = resp.json()["entries"]
        paths = {e["path"] for e in entries}
        assert paths == {"top.md", "sub", "sub/nested.md", "sub/deeper", "sub/deeper/leaf.md"}
        by_path = {e["path"]: e for e in entries}
        assert by_path["sub"]["is_dir"] is True
        assert by_path["sub/deeper/leaf.md"]["is_dir"] is False
        assert "truncated" not in resp.json()

    def test_lists_binary_files(self, client, test_token, tmp_workspace):
        for name in ("report.docx", "scan.pdf", "photo.png", "blob.bin"):
            (tmp_workspace / name).write_bytes(b"\x89\x00\xff")
        paths = {e["path"] for e in self._get(client, test_token).json()["entries"]}
        assert {"report.docx", "scan.pdf", "photo.png", "blob.bin"} <= paths

    def test_recursive_refuses_subdir_traversal(self, client, test_token, tmp_workspace):
        resp = self._get(client, test_token, "?recursive=1&subdir=..")
        assert resp.status_code == 403

    def test_recursive_does_not_follow_symlink_escape(self, client, test_token, tmp_workspace, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.md").write_text("secret\n")
        (tmp_workspace / "link").symlink_to(outside, target_is_directory=True)
        (tmp_workspace / "top.md").write_text("# top\n")
        resp = self._get(client, test_token, "?recursive=1")
        assert resp.status_code == 200, resp.text
        paths = {e["path"] for e in resp.json()["entries"]}
        assert "top.md" in paths
        assert "link" not in paths
        assert "link/secret.md" not in paths

    def test_recursive_caps_and_flags_truncation(self, client, test_token, tmp_workspace, monkeypatch):
        import tsugite_daemon.adapters.http.workspace_files as ws_mod

        for i in range(5):
            (tmp_workspace / f"f{i}.md").write_text("x\n")
        monkeypatch.setattr(ws_mod, "MAX_WORKSPACE_ENTRIES", 2)
        resp = self._get(client, test_token, "?recursive=1")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body.get("truncated") is True
        assert len(body["entries"]) == 2

    def _seed_ignored(self, workspace):
        (workspace / ".gitignore").write_text("build/\n*.log\n")
        (workspace / "keep.md").write_text("# keep\n")
        (workspace / "debug.log").write_text("x\n")
        (workspace / "build").mkdir()
        (workspace / "build" / "out.md").write_text("x\n")
        (workspace / ".git").mkdir()
        (workspace / ".git" / "config.md").write_text("x\n")

    def test_ignored_paths_are_hidden_by_default(self, client, test_token, tmp_workspace):
        self._seed_ignored(tmp_workspace)
        entries = self._get(client, test_token, "?recursive=1").json()["entries"]
        assert {e["path"] for e in entries} == {".gitignore", "keep.md"}
        assert not any("ignored" in e for e in entries)

    def test_include_ignored_lists_and_marks_ignored_paths(self, client, test_token, tmp_workspace):
        self._seed_ignored(tmp_workspace)
        entries = self._get(client, test_token, "?recursive=1&include_ignored=1").json()["entries"]
        by_path = {e["path"]: e for e in entries}
        assert set(by_path) == {".gitignore", "keep.md", "debug.log", "build"}
        assert {p for p, e in by_path.items() if e.get("ignored")} == {"debug.log", "build"}

    def test_recursive_walk_lists_ignored_dirs_without_descending(self, client, test_token, tmp_workspace, monkeypatch):
        import tsugite_daemon.adapters.http.workspace_files as ws_mod

        (tmp_workspace / ".gitignore").write_text("big/\nsmall/\n")
        (tmp_workspace / "big").mkdir()
        for i in range(10):
            (tmp_workspace / "big" / f"f{i}.bin").write_text("x\n")
        (tmp_workspace / "small").mkdir()
        (tmp_workspace / "small" / "kept.bin").write_text("x\n")
        monkeypatch.setattr(ws_mod, "MAX_WORKSPACE_ENTRIES", 6)
        body = self._get(client, test_token, "?recursive=1&include_ignored=1").json()
        assert {"big", "small"} <= {e["path"] for e in body["entries"]}
        assert "truncated" not in body
        sub = self._get(client, test_token, "?subdir=small&include_ignored=1").json()["entries"]
        assert [e["path"] for e in sub] == ["small/kept.bin"]

    def test_include_ignored_never_lists_git(self, client, test_token, tmp_workspace):
        self._seed_ignored(tmp_workspace)
        paths = {e["path"] for e in self._get(client, test_token, "?recursive=1&include_ignored=1").json()["entries"]}
        assert not any(p == ".git" or p.startswith(".git/") for p in paths)
        one_level = {e["path"] for e in self._get(client, test_token, "?include_ignored=1").json()["entries"]}
        assert ".git" not in one_level

    def test_include_ignored_keeps_the_entry_cap(self, client, test_token, tmp_workspace, monkeypatch):
        import tsugite_daemon.adapters.http.workspace_files as ws_mod

        (tmp_workspace / ".gitignore").write_text("*.log\n")
        for i in range(5):
            (tmp_workspace / f"f{i}.log").write_text("x\n")
        monkeypatch.setattr(ws_mod, "MAX_WORKSPACE_ENTRIES", 2)
        body = self._get(client, test_token, "?recursive=1&include_ignored=1").json()
        assert body["truncated"] is True
        assert len(body["entries"]) == 2

    def test_subdir_listing_marks_ignored_from_the_target(self, client, test_token, tmp_workspace):
        self._seed_ignored(tmp_workspace)
        entries = self._get(client, test_token, "?subdir=build&include_ignored=1").json()["entries"]
        assert [(e["path"], e.get("ignored")) for e in entries] == [("build/out.md", True)]

    def test_subdir_of_an_ignored_dir_lists_nothing_without_include_ignored(self, client, test_token, tmp_workspace):
        self._seed_ignored(tmp_workspace)
        assert self._get(client, test_token, "?subdir=build").json()["entries"] == []

    def test_subdir_refuses_git_directory(self, client, test_token, tmp_workspace):
        self._seed_ignored(tmp_workspace)
        (tmp_workspace / "x" / ".git").mkdir(parents=True)
        for subdir in (".git", "x/.git", "x/../.git"):
            for extra in ("", "&include_ignored=1&recursive=1"):
                assert self._get(client, test_token, f"?subdir={subdir}{extra}").status_code == 403

    def test_ignored_entries_do_not_push_normal_ones_out_of_the_cap(
        self, client, test_token, tmp_workspace, monkeypatch
    ):
        import tsugite_daemon.adapters.http.workspace_files as ws_mod

        (tmp_workspace / ".gitignore").write_text("*.log\n")
        for i in range(5):
            (tmp_workspace / f"f{i}.log").write_text("x\n")
        (tmp_workspace / "d").mkdir()
        (tmp_workspace / "d" / "a.md").write_text("x\n")
        (tmp_workspace / "d" / "b.md").write_text("x\n")
        monkeypatch.setattr(ws_mod, "MAX_WORKSPACE_ENTRIES", 4)
        body = self._get(client, test_token, "?recursive=1&include_ignored=1").json()
        assert {"d/a.md", "d/b.md"} <= {e["path"] for e in body["entries"]}
        assert body["truncated"] is True

    def test_include_ignored_still_refuses_subdir_traversal(self, client, test_token, tmp_workspace):
        assert self._get(client, test_token, "?include_ignored=1&subdir=..").status_code == 403


class TestHTTPConfig:
    def test_config_defaults(self):
        config = HTTPConfig()
        assert config.enabled is False
        assert config.host == "127.0.0.1"
        assert config.port == 8374
