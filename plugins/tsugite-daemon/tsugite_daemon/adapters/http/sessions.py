"""SessionsMixin: sessions HTTP handlers for HTTPServer."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from tsugite_daemon.adapters.http.helpers import (
    HTTPAgentAdapter,
    agent_id_error,
    mounted_api_routes,
)
from tsugite_daemon.session_store import AliasConflictError, attention_fields

if TYPE_CHECKING:
    from tsugite_daemon.agent_store import Agent


class SessionsMixin:
    def _session_routes(self) -> list:
        return [
            *mounted_api_routes(
                "/api/sessions",
                "sessions",
                [
                    Route("/{session_id}/settings", self._session_settings_get, methods=["GET"]),
                    Route("/{session_id}/settings", self._session_settings_patch, methods=["PATCH"]),
                    Route("/", self._api_list_sessions, methods=["GET"]),
                    Route("/", self._api_start_session, methods=["POST"]),
                    Route("/{session_id}/metadata", self._api_get_metadata, methods=["GET"]),
                    Route("/{session_id}/metadata", self._api_update_metadata, methods=["PATCH"]),
                    Route("/{session_id}/metadata/{key}", self._api_delete_metadata, methods=["DELETE"]),
                    Route("/{session_id}/alias", self._api_claim_alias, methods=["PUT"]),
                    Route("/{session_id}/alias", self._api_release_alias, methods=["DELETE"]),
                    Route("/{session_id}", self._api_get_session, methods=["GET"]),
                    Route("/{session_id}", self._api_update_session, methods=["PATCH"]),
                    Route("/{session_id}/cancel", self._api_cancel_session, methods=["POST"]),
                    Route("/{session_id}/restart", self._api_restart_session, methods=["POST"]),
                    Route("/{session_id}/events", self._api_session_events, methods=["GET"]),
                    Route("/{session_id}/pin", self._api_pin_session, methods=["POST"]),
                    Route("/{session_id}/unpin", self._api_unpin_session, methods=["POST"]),
                    Route("/pinned/reorder", self._api_reorder_pins, methods=["POST"]),
                    # NB: clear-primary literal must precede {session_id}/set-primary -- Starlette matches in order.
                    Route("/clear-primary", self._api_clear_primary, methods=["POST"]),
                    Route("/{session_id}/set-primary", self._api_set_primary, methods=["POST"]),
                    Route("/{session_id}/mark-viewed", self._api_mark_viewed, methods=["POST"]),
                    Route("/{session_id}/dismiss-attention", self._api_dismiss_attention, methods=["POST"]),
                ],
            ),
        ]

    def _resolve_session_for_settings(
        self, request: Request
    ) -> tuple[Optional[HTTPAgentAdapter], Optional[str], Optional[JSONResponse]]:
        """Authenticate, then look up (adapter, session_id) for a
        /api/sessions/{session_id}/settings call."""
        if err := self._check_auth(request):
            return None, None, err
        session_id = request.path_params["session_id"]
        adapter = self.adapter
        if adapter is not None:
            try:
                adapter.session_store.get_session(session_id)
                return adapter, session_id, None
            except ValueError:
                pass
        return None, None, JSONResponse({"error": f"unknown session: {session_id}"}, status_code=404)

    def _resolve_effort_or_400(
        self, value: Any, model: Callable[[], str]
    ) -> tuple[Optional[str], Optional[JSONResponse]]:
        """Validate a reasoning_effort value against the model `model()` resolves."""
        if value is None:
            return None, None
        from tsugite.models import UnsupportedEffortError, resolve_reasoning_effort

        try:
            return resolve_reasoning_effort(model(), value), None
        except UnsupportedEffortError as err:
            return None, JSONResponse({"error": str(err), "supported": err.supported}, status_code=400)

    def _session_settings_payload(self, adapter: "HTTPAgentAdapter", session_id: str) -> dict:
        """A session's runtime overrides plus the daemon defaults they fall back to."""
        session = adapter.session_store.get_session(session_id)
        runtime = adapter.runtime
        return {
            "reasoning_effort": adapter.session_store.get_reasoning_effort(session_id),
            "model": adapter.session_store.get_model_override(session_id),
            "agent_file": session.agent_file,
            "context_limit": session.context_limit,
            "defaults": {
                "model": runtime.model,
                "context_limit": runtime.context_limit,
            },
        }

    @staticmethod
    def _effective_model(
        adapter: "HTTPAgentAdapter", model: Optional[str], agent_file: Optional[str], agent: "Agent"
    ) -> str:
        agent_path = adapter._resolve_agent_path(agent_file or agent.template, Path(agent.workspace))
        return model or agent.model or adapter.resolve_model(agent_path)

    def _chat_agent_or_400(self, adapter: "HTTPAgentAdapter", raw: str) -> Optional[JSONResponse]:
        agent_path = adapter._resolve_agent_path(raw)
        if agent_path is None:
            return JSONResponse({"error": f"unknown agent file: {raw}"}, status_code=400)
        resolved = agent_path.resolve()
        listed = any(resolved.is_relative_to(d.resolve()) for d, _, _ in self._get_allowed_agent_dirs())
        if not listed and not adapter.is_default_agent(agent_path):
            return JSONResponse({"error": f"agent file is not in an agent directory: {raw}"}, status_code=400)
        try:
            chat_capable = adapter.is_chat_capable(agent_path)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"error": f"cannot parse agent file {raw}: {exc}"}, status_code=400)
        if not chat_capable:
            return JSONResponse({"error": f"agent is not chat-capable: {raw}"}, status_code=400)
        return None

    def _validate_session_settings(
        self, adapter: "HTTPAgentAdapter", body: dict, agent: "Agent", session_id: Optional[str] = None
    ) -> tuple[dict, Optional[JSONResponse]]:
        """Validate the agent_file/model/reasoning_effort keys of `body` without applying them.

        Effort is checked against the model the session will run after this update.
        """
        updates: dict = {}
        store = adapter.session_store

        for key in ("agent_file", "model"):
            if key not in body:
                continue
            raw = body[key]
            if raw is None or raw == "":
                updates[key] = None
                continue
            if not isinstance(raw, str):
                return {}, JSONResponse({"error": f"{key} must be a string"}, status_code=400)
            if key == "agent_file":
                if err := self._chat_agent_or_400(adapter, raw):
                    return {}, err
            else:
                from tsugite.models import get_provider_and_model

                try:
                    get_provider_and_model(raw)
                except Exception as exc:  # noqa: BLE001
                    return {}, JSONResponse({"error": f"unknown model: {raw} ({exc})"}, status_code=400)
            updates[key] = raw

        stored_effort = session_id and store.get_reasoning_effort(session_id)
        if "reasoning_effort" in body or (stored_effort and updates):
            model = updates.get("model", session_id and store.get_model_override(session_id))
            agent_file = updates.get("agent_file", session_id and store.get_agent_file(session_id))
            updates["reasoning_effort"], err = self._resolve_effort_or_400(
                body.get("reasoning_effort", stored_effort),
                lambda: self._effective_model(adapter, model, agent_file, agent),
            )
            if err and "reasoning_effort" in body:
                return {}, err

        return updates, None

    def _apply_session_settings(self, adapter: "HTTPAgentAdapter", session_id: str, updates: dict) -> None:
        if not updates:
            return
        store = adapter.session_store
        if "agent_file" in updates:
            store.set_agent_file(session_id, updates["agent_file"])
        if "model" in updates:
            store.set_model_override(session_id, updates["model"])
        if "reasoning_effort" in updates:
            store.set_reasoning_effort(session_id, updates["reasoning_effort"])
        self.event_bus.emit(
            "session_update",
            {
                "action": "settings",
                "id": session_id,
                "model": store.get_model_override(session_id),
                "reasoning_effort": store.get_reasoning_effort(session_id),
                "agent_file": store.get_agent_file(session_id),
            },
        )

    async def _session_settings_get(self, request: Request) -> JSONResponse:
        adapter, session_id, err = self._resolve_session_for_settings(request)
        if err:
            return err
        return JSONResponse(self._session_settings_payload(adapter, session_id))

    async def _session_settings_patch(self, request: Request) -> JSONResponse:
        adapter, session_id, err = self._resolve_session_for_settings(request)
        if err:
            return err

        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)

        store = adapter.session_store
        agent = store.agents.for_session(store.get_session(session_id))
        updates, err = self._validate_session_settings(adapter, body, agent, session_id)
        if err:
            return err
        self._apply_session_settings(adapter, session_id, updates)

        return JSONResponse(self._session_settings_payload(adapter, session_id))

    async def _api_list_sessions(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        state = request.query_params.get("state")
        store = self.session_runner.store
        sessions = store.list_sessions(status=state)
        by_owner = store.open_attention_by_owner()
        return JSONResponse(
            {
                "sessions": [
                    {
                        "id": s.id,
                        "source": s.source,
                        "state": s.status,
                        "prompt": s.prompt or "",
                        "created_at": s.created_at,
                        "updated_at": s.last_active,
                        "error": s.error,
                        "title": s.title,
                        "metadata": s.metadata or {},
                        "is_primary": s.is_primary,
                        "agent_id": store.agents.effective_id(s.agent_id),
                        "alias": s.alias,
                        **attention_fields(by_owner.get(s.id, [])),
                    }
                    for s in sessions
                ]
            }
        )

    async def _api_start_session(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)

        prompt = body.get("prompt", "").strip()
        if not prompt:
            return JSONResponse({"error": "prompt is required"}, status_code=400)

        agents = self.session_runner.store.agents
        agent_id = body.get("agent_id")
        if err := agent_id_error(agents, agent_id):
            return err

        from tsugite_daemon.session_store import Session, SessionSource

        reasoning_effort, err = self._resolve_effort_or_400(
            body.get("reasoning_effort"),
            lambda: self._effective_model(
                self.adapter,
                body.get("model"),
                body.get("agent_file"),
                agents.get(agents.effective_id(agent_id)),
            ),
        )
        if err:
            return err

        session = Session(
            id=body.get("session_id", ""),
            source=SessionSource.BACKGROUND.value,
            prompt=prompt,
            model=body.get("model"),
            agent_file=body.get("agent_file"),
            agent_id=agent_id,
            reasoning_effort=reasoning_effort,
            notify=body.get("notify", []),
        )

        try:
            result = self.session_runner.start_session(session)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

        self.event_bus.emit("session_update", {"action": "started", "id": result.id})
        return JSONResponse(
            {"id": result.id, "status": result.status, "created_at": result.created_at},
            status_code=201,
        )

    def _alias_response(self, session_id: str, alias: Optional[str]) -> JSONResponse:
        self.event_bus.emit("session_update", {"action": "alias", "id": session_id, "alias": alias})
        return JSONResponse({"ok": True, "id": session_id, "alias": alias})

    async def _api_claim_alias(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        body = await self._optional_json_body(request)
        alias = body.get("alias")
        store = self.session_runner.store
        try:
            store.get_session(session_id)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        try:
            session = store.set_alias(session_id, alias)
        except AliasConflictError as e:
            return JSONResponse({"error": str(e)}, status_code=409)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return self._alias_response(session.id, session.alias)

    async def _api_release_alias(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        try:
            session = self.session_runner.store.clear_alias(session_id)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        return self._alias_response(session.id, session.alias)

    async def _api_get_session(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        try:
            return JSONResponse(self.session_runner.store.session_detail(session_id))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)

    async def _api_update_session(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON"}, status_code=400)
        title = body.get("title")
        status = body.get("status")
        pinned = body.get("pinned")
        has_pin_position = "pin_position" in body
        pin_position = body.get("pin_position")
        last_viewed_at = body.get("last_viewed_at")
        if title is None and status is None and pinned is None and not has_pin_position and last_viewed_at is None:
            return JSONResponse({"error": "No updatable fields provided"}, status_code=400)
        if status is not None and status != "completed":
            return JSONResponse({"error": "Only 'completed' status is allowed"}, status_code=400)
        runner = self.session_runner
        try:
            if (title is not None or status is not None) and runner.store.get_session(session_id).is_room_transcript:
                return JSONResponse(
                    {"error": "A room transcript is renamed and ended through the rooms API."},
                    status_code=400,
                )
            result = {}
            if title is not None:
                runner.rename_session(session_id, title)
                result["title"] = title
            if pinned is not None or has_pin_position:
                # When only pin_position is sent, keep the existing pinned state but route
                # through set_pin so siblings rebalance instead of leaving gaps.
                target_pinned = bool(pinned) if pinned is not None else runner.store.get_session(session_id).pinned
                session = runner.set_pin(session_id, target_pinned, position=pin_position if has_pin_position else None)
                result["pinned"] = session.pinned
                result["pin_position"] = session.pin_position
            if last_viewed_at is not None:
                session = runner.mark_viewed(session_id, ts=last_viewed_at or None)
                result["last_viewed_at"] = session.last_viewed_at
            if status is not None:
                # Clearing `resumable` is what actually ends a background chat: without
                # it the row would bounce straight back out of the ended bucket.
                runner.store.update_session(session_id, status=status, resumable=False)
                # update_session bumps last_active, which would leave the completed row unread.
                runner.mark_viewed(session_id)
                self.event_bus.emit("session_update", {"action": "completed", "id": session_id})
                result["status"] = status
            return JSONResponse({"ok": True, **result})
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)

    @staticmethod
    async def _optional_json_body(request: Request) -> dict:
        """Best-effort JSON body parse; missing/invalid bodies become {}."""
        try:
            body = await request.json()
        except Exception:
            return {}
        return body if isinstance(body, dict) else {}

    async def _api_pin_session(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        body = await self._optional_json_body(request)
        try:
            session = self.session_runner.set_pin(session_id, True, position=body.get("position"))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        return JSONResponse({"ok": True, "pinned": session.pinned, "pin_position": session.pin_position})

    async def _api_unpin_session(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        try:
            self.session_runner.set_pin(session_id, False)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        return JSONResponse({"ok": True})

    async def _api_reorder_pins(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON"}, status_code=400)
        ids = body.get("ids") if isinstance(body, dict) else None
        if not isinstance(ids, list) or not all(isinstance(s, str) for s in ids):
            return JSONResponse({"error": "ids must be a list of strings"}, status_code=400)
        ordered = self.session_runner.reorder_pins(ids)
        return JSONResponse({"ok": True, "ordered": [s.id for s in ordered]})

    async def _api_set_primary(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        try:
            self.session_runner.set_primary_session(session_id)
        except ValueError as e:
            msg = str(e)
            status = 404 if "not found" in msg else 400
            return JSONResponse({"error": msg}, status_code=status)
        return JSONResponse({"ok": True, "id": session_id, "is_primary": True})

    async def _api_clear_primary(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        user_id = request.query_params.get("user_id")
        if not user_id:
            return JSONResponse({"error": "user_id query param required"}, status_code=400)
        self.session_runner.clear_primary_session(user_id)
        return JSONResponse({"ok": True})

    async def _api_mark_viewed(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        body = await self._optional_json_body(request)
        try:
            session = self.session_runner.mark_viewed(session_id, ts=body.get("ts"))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        return JSONResponse({"ok": True, "last_viewed_at": session.last_viewed_at})

    async def _api_dismiss_attention(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        body = await self._optional_json_body(request)
        try:
            session = self.session_runner.clear_attention(session_id, body.get("delivery_id"))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        return JSONResponse(
            {
                "ok": True,
                "pending_deliveries": session.pending_delivery_ids,
                **attention_fields(self.session_runner.store.attention.open_records(session_id)),
            }
        )

    async def _api_cancel_session(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        try:
            self.session_runner.cancel_session(session_id)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        self.event_bus.emit("session_update", {"action": "cancelled", "id": session_id})
        return JSONResponse({"status": "cancelled"})

    async def _api_restart_session(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        try:
            old = self.session_runner.store.get_session(session_id)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)

        from tsugite_daemon.session_store import Session, SessionSource, SessionStatus

        restartable = {SessionStatus.FAILED.value, SessionStatus.CANCELLED.value}
        if old.status not in restartable:
            return JSONResponse({"error": f"cannot restart session in '{old.status}' state"}, status_code=400)

        # Carry forward per-session overrides + metadata so a restarted worker
        # session still runs in its provisioned worktree AND the JobsOrchestrator
        # still recognises it via metadata.job_id.
        new_session = Session(
            id="",
            source=old.source or SessionSource.BACKGROUND.value,
            prompt=old.prompt,
            model=old.model,
            agent_file=old.agent_file,
            agent_id=old.agent_id,
            notify=old.notify,
            workspace_override=old.workspace_override,
            metadata=dict(old.metadata or {}),
        )
        try:
            result = self.session_runner.start_session(new_session)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        self.event_bus.emit("session_update", {"action": "restarted", "id": result.id})
        return JSONResponse(
            {"id": result.id, "status": result.status, "restarted_from": session_id},
            status_code=201,
        )

    @staticmethod
    def _query_int(value: Optional[str]) -> Optional[int]:
        """Parse a non-negative int query param; None on absent/malformed."""
        if value is None:
            return None
        try:
            n = int(value)
        except (TypeError, ValueError):
            return None
        return n if n >= 0 else None

    async def _api_session_events(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        try:
            self.session_runner.store.get_session(session_id)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        after_id = self._query_int(request.query_params.get("after_id"))
        before_id = self._query_int(request.query_params.get("before_id"))
        limit = self._query_int(request.query_params.get("limit"))
        # Opt-in windowing only: the bare call keeps its exact {"events": [...]}
        # shape for other consumers.
        if after_id is None and before_id is None and limit is None:
            events = self.session_runner.store.read_events(session_id)
            return JSONResponse({"events": events})
        page = self.session_runner.store.read_events_page(
            session_id, after_id=after_id, before_id=before_id, limit=limit
        )
        return JSONResponse(page)

    async def _api_get_metadata(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        try:
            session = self.session_runner.store.get_session(session_id)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        return JSONResponse({"metadata": session.metadata or {}})

    async def _api_update_metadata(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Body must be a JSON object"}, status_code=400)
        try:
            session = self.session_runner.update_session_metadata(session_id, body)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return JSONResponse({"ok": True, "metadata": session.metadata or {}})

    async def _api_delete_metadata(self, request: Request) -> JSONResponse:
        if err := self._require_auth_and_sessions(request):
            return err
        session_id = request.path_params["session_id"]
        key = request.path_params["key"]
        try:
            session = self.session_runner.delete_session_metadata(session_id, key)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return JSONResponse({"ok": True, "metadata": session.metadata or {}})
