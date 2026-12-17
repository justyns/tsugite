"""Scheduler adapter: bridges the Scheduler into the daemon Gateway."""

import asyncio
import logging
import os
import subprocess
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from tsugite.agent_runner.models import AgentSkippedError
from tsugite.exceptions import AgentExecutionError
from tsugite.prompt_xml import El, Raw
from tsugite.tools.notify import notify_context, send_notification
from tsugite_daemon.adapters.base import BaseAdapter, ChannelContext
from tsugite_daemon.auth import SCOPE_SCRIPT_RUN, TokenStore
from tsugite_daemon.config import NotificationChannelConfig
from tsugite_daemon.scheduler import (
    DELIVERY_MODE_AUTO,
    DELIVERY_MODE_NEW,
    DELIVERY_MODE_PARENT,
    TARGET_SESSION_NONE,
    TARGET_SESSION_ORIGINATING,
    TARGET_SESSION_PRIMARY,
    RunResult,
    ScheduleEntry,
    Scheduler,
    is_auth_failure,
)
from tsugite_daemon.session_runner import DELIVERY_KIND_FYI, DELIVERY_KIND_NEEDS_ACK, MAX_CHAIN_DEPTH, chain_depth_scope
from tsugite_daemon.session_store import (
    METADATA_INCIDENT_KEY,
    METADATA_ORIGINATING_SESSION,
    Session,
    SessionSource,
    SessionStatus,
    alias_from_ref,
    create_interactive_session,
)

logger = logging.getLogger(__name__)

_MAX_RESULT_CHARS = 4000


def build_task_complete_message(task_id: str, chain_depth: int, prompt: str, result: str) -> str:
    """The `<background_task_complete>` card handed back to the originating session.

    Bodies are escaped: this card is delivered as a message, so it lands in the
    session's history and is peeled back off by the UI. A result carrying the
    closing tag would otherwise cut the card short and spill into the chat as
    though the user had typed it.
    """
    prompt_summary = prompt[:200] + ("…" if len(prompt) > 200 else "")
    return El(
        "background_task_complete",
        [
            El("prompt", [prompt_summary], inline=True),
            El("result", [result[:_MAX_RESULT_CHARS]]),
        ],
        {"id": task_id, "chain_depth": chain_depth},
    ).render(indent="  ")


def _scheduled_message_block(entry: ScheduleEntry) -> str:
    """Tag the message so the woken turn reads it as a reminder rather than as
    something the person just typed. The fire time is here because a reminder
    that says "it has been 2 hours" has no other way to check that it has."""
    return El(
        "scheduled_message",
        [entry.prompt],
        {"id": entry.id, "sent_at": datetime.now(timezone.utc).isoformat()},
    ).render()


def _recorded_run_outcome(conv_id: str | None) -> tuple[str, str | None]:
    """An agent that answered with unexecuted tool-call markup, or hit max_turns,
    returns text and records a non-success end.
    """
    from tsugite.history import get_history_backend

    if not conv_id:
        return "success", None
    backend = get_history_backend()
    if not backend.exists(conv_id):
        return "success", None
    summary = backend.load(conv_id).summary()
    return (summary.status or "success"), summary.error_message


def _resolve_originating(entry: ScheduleEntry, store) -> Session | None:
    sid = entry.originating_session_id
    return store.resolve_live(sid) if sid else None


def resolve_target_session(entry: ScheduleEntry, user_id: str | None, store) -> Session | None:
    """Resolve `entry.target_session` to a concrete Session, or None to skip injection.

    See ScheduleEntry.target_session for the legal value forms.
    """
    spec = entry.target_session
    if spec == TARGET_SESSION_NONE:
        return None
    if spec is None:
        return store.find_primary_session(user_id) or _resolve_originating(entry, store)
    if spec == TARGET_SESSION_PRIMARY:
        return store.find_primary_session(user_id)
    if spec == TARGET_SESSION_ORIGINATING:
        return _resolve_originating(entry, store)
    alias = alias_from_ref(spec)
    if alias is not None:
        try:
            return store.claim_aliased_session(alias, user_id=user_id)
        except ValueError as e:
            logger.warning("Schedule '%s' cannot target alias '%s': %s", entry.id, alias, e)
            return None
    return store.resolve_live(spec)


def _incident_session(entry: ScheduleEntry, user_id: str, store, event_bus=None) -> Session:
    key = entry.incident_key or entry.id
    existing = store.find_incident_session(user_id, key)
    if existing:
        return existing

    title = entry.incident_title or f"Incident: {entry.id}"
    session_id = create_interactive_session(
        store,
        user_id,
        title=title,
        event_bus=event_bus,
        metadata={"type": "ops", "topic": title, "schedule_id": entry.id, METADATA_INCIDENT_KEY: key},
        source=SessionSource.SCHEDULE.value,
        parent_id=entry.id,
    )
    return store.get_session(session_id)


def resolve_delivery_sessions(entry: ScheduleEntry, user_ids: list[str], store, event_bus=None) -> list[Session]:
    mode = entry.delivery_mode
    if mode == DELIVERY_MODE_PARENT:
        candidates = [_resolve_originating(entry, store)]
    elif mode == DELIVERY_MODE_NEW or (mode == DELIVERY_MODE_AUTO and entry.delivery_kind == DELIVERY_KIND_NEEDS_ACK):
        candidates = [_incident_session(entry, user_ids[0], store, event_bus)]
    else:
        candidates = [resolve_target_session(entry, user_id, store) for user_id in user_ids]

    return list({s.id: s for s in candidates if s is not None}.values())


class SchedulerAdapter:
    """Integrates the Scheduler with the daemon, executing runs via the daemon adapter."""

    def __init__(
        self,
        adapter: BaseAdapter,
        schedules_path: Path,
        notification_channels: dict[str, NotificationChannelConfig] | None = None,
        identity_map: dict[str, str] | None = None,
        token_store: TokenStore | None = None,
        tsugite_api_url: str = "",
        max_scheduled_agent_runs_per_day: int | None = None,
        timezone_name: str = "",
    ):
        self._adapter = adapter
        self._notification_channels = notification_channels or {}
        self._identity_map = identity_map or {}
        self._token_store = token_store
        self._tsugite_api_url = tsugite_api_url
        self._session_runner = None
        self._failure_tasks: set[asyncio.Task] = set()
        self.scheduler = Scheduler(
            schedules_path,
            self._run_agent,
            script_callback=self._run_script,
            session_message_callback=self._run_session_message,
            on_repeated_failure=self._on_repeated_failure,
            validate_agent_file=self._require_agent_path,
            max_scheduled_agent_runs_per_day=max_scheduled_agent_runs_per_day,
            on_daily_cap=self._on_daily_cap,
            timezone_name=timezone_name,
        )

    def set_session_runner(self, session_runner) -> None:
        """Set the SessionRunner reference (called after both are constructed)."""
        self._session_runner = session_runner

    async def start(self):
        await self.scheduler.start()

    async def stop(self):
        await self.scheduler.stop()

    def _on_repeated_failure(self, entry: ScheduleEntry) -> None:
        error = entry.last_error or "No error was recorded."
        if is_auth_failure(entry):
            provider = entry.model.split(":")[0] if entry.model else None
            title = f"Login expired: {provider or entry.id}"
            target = provider or "the model provider"
            message = (
                f"Schedule `{entry.id}` could not authenticate with {target}. "
                f"Log in to {target} again; scheduled runs keep failing until you do.\n\n{error}"
            )
        else:
            title = f"Schedule failing: {entry.id}"
            message = f"Schedule `{entry.id}` has failed {entry.consecutive_failures} runs in a row.\n\n{error}"
        self._notify_problem(entry, title, message)

    def _on_daily_cap(self, entry: ScheduleEntry, cap: int) -> None:
        self._notify_problem(
            entry,
            "Daily schedule cap reached",
            f"{cap} unattended agent runs have started today. Schedule `{entry.id}` and later agent and "
            "session_message fires are skipped until local midnight.",
        )

    def _notify_problem(self, entry: ScheduleEntry, title: str, message: str) -> None:
        adapter = self._adapter
        routed = replace(
            entry,
            target_session=entry.target_session_on_error or entry.target_session,
            delivery_mode=entry.delivery_mode_on_error or entry.delivery_mode,
        )
        task = asyncio.create_task(
            self._deliver_result(
                adapter,
                routed,
                message,
                self._resolve_channels(entry.notify) if entry.notify else [],
                source="schedule_failure",
                kind=DELIVERY_KIND_NEEDS_ACK,
                title=title,
            )
        )
        self._failure_tasks.add(task)
        task.add_done_callback(self._failure_tasks.discard)
        task.add_done_callback(self._log_failure_delivery)

    @staticmethod
    def _log_failure_delivery(task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception():
            logger.error("Repeated-failure delivery failed: %s", task.exception())

    def _resolve_channels(self, channel_names: list[str]) -> list[tuple[str, NotificationChannelConfig]]:
        """Resolve channel names to (name, config) tuples."""
        resolved = []
        for name in channel_names:
            config = self._notification_channels.get(name)
            if config:
                resolved.append((name, config))
            else:
                logger.warning("Notification channel '%s' not found in config, skipping", name)
        return resolved

    def _resolve_canonical_user(self, config: NotificationChannelConfig) -> str:
        """Resolve a notification channel's user to their canonical identity."""
        return self._identity_map.get(f"discord:{config.user_id}", config.user_id)

    def _create_run_session(self, entry: ScheduleEntry) -> tuple[str, bool]:
        """Create a Session record for a schedule run.

        Returns:
            The conv_id, and whether this run opened the record. A schedule with
            `session_id` reuses one record across every run, so only the run that
            opened one may discard it.
        """
        if entry.session_id:
            conv_id = f"sched_{entry.session_id}"
        else:
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            safe_id = entry.id.replace(":", "_")
            conv_id = f"sched_{safe_id}_{ts}"

        adapter = self._adapter
        metadata = {}
        if entry.originating_session_id:
            metadata[METADATA_ORIGINATING_SESSION] = entry.originating_session_id
        sched_session = Session(
            id=conv_id,
            source=SessionSource.SCHEDULE.value,
            status=SessionStatus.RUNNING.value,
            parent_id=entry.id,
            prompt=entry.prompt or entry.command or "",
            title=entry.id,
            metadata=metadata,
        )
        try:
            adapter.session_store.create_session(sched_session)
        except ValueError:
            return conv_id, False
        return conv_id, True

    def _update_run_session(self, conv_id: str, entry: ScheduleEntry, **fields):
        """Update a schedule run session's status."""
        try:
            self._adapter.session_store.update_session(conv_id, **fields)
        except ValueError as e:
            logger.warning("Schedule '%s' session update failed for %s: %s", entry.id, conv_id, e)

    async def _run_session_message(self, entry: ScheduleEntry) -> RunResult:
        """Send `entry.prompt` into an existing session and let it take a turn. Opens no session of its own."""
        if entry.chain_depth >= MAX_CHAIN_DEPTH:
            raise RuntimeError(f"Chain depth {entry.chain_depth} reached max {MAX_CHAIN_DEPTH}")

        store = self._adapter.session_store
        target = resolve_target_session(entry, self._delivery_recipients(self._adapter, entry, [])[0], store)
        if target is None or not target.is_reachable:
            await self._report_undeliverable(entry, target)
            ref = entry.target_session or (target.id if target else "unresolved")
            raise RuntimeError(f"Target session '{ref}' is not resumable")

        # A turn already running holds the session; a second one would have two
        # agent loops writing one history.
        if target.has_live_work:
            await asyncio.to_thread(
                self._session_runner.deliver_to_session,
                target.id,
                entry.prompt,
                source="schedule_message",
                kind=entry.delivery_kind,
                metadata={"schedule_id": entry.id},
            )
            return RunResult(output="delivered as a card; the session was mid-turn", session_id=target.id)

        with chain_depth_scope(entry.chain_depth + 1):
            result = await self._session_runner.reply_to_session(
                target.id,
                _scheduled_message_block(entry),
                source="schedule_message",
                metadata={"schedule_id": entry.id, **({"uncapped": True} if entry.uncapped else {})},
            )
        if result is None:
            raise RuntimeError(f"Target session '{target.id}' finished before the message could be sent")
        status, _ = _recorded_run_outcome(target.id)
        return RunResult(output=result, session_id=target.id, status="silent" if status == "silent" else "success")

    async def _report_undeliverable(self, entry: ScheduleEntry, target: Session | None) -> None:
        """Deliver a needs-ack card to the session that set the reminder. A one-off
        is removed as soon as it fires, so nothing else surfaces the error."""
        origin = _resolve_originating(entry, self._adapter.session_store)
        if not origin or (target and origin.id == target.id):
            return
        reason = "has already finished" if target else "no longer exists"
        try:
            await asyncio.to_thread(
                self._session_runner.deliver_to_session,
                origin.id,
                f"Scheduled message `{entry.id}` could not be delivered: its target session {reason}.\n\n{entry.prompt}",
                source="schedule_failure",
                kind=DELIVERY_KIND_NEEDS_ACK,
                title=f"Undelivered scheduled message: {entry.id}",
                metadata={"schedule_id": entry.id},
            )
        except Exception as e:
            logger.error("Undeliverable report for schedule '%s' failed: %s", entry.id, e)

    async def _record_script_output(self, entry: ScheduleEntry, conv_id: str, output: str) -> None:
        """Give the run session a transcript of its own. Must precede the status
        update: `deliver_to_session` drops a card aimed at a finished session."""
        if not self._session_runner:
            logger.debug("Schedule '%s' has no session runner; skipping script output", entry.id)
            return
        try:
            await asyncio.to_thread(
                self._session_runner.deliver_to_session,
                conv_id,
                output,
                source="schedule_script",
                kind=DELIVERY_KIND_FYI,
                title=f"Script output: {entry.id}",
                metadata={"schedule_id": entry.id},
            )
        except Exception as e:
            logger.warning("Schedule '%s' could not record script output in %s: %s", entry.id, conv_id, e)

    async def _run_script(self, entry: ScheduleEntry) -> RunResult:
        """Run a shell command directly (no LLM)."""
        logger.info("Schedule '%s' executing script: %s", entry.id, entry.command[:100])
        if entry.daemon_token and not self._token_store:
            raise RuntimeError(f"Schedule '{entry.id}' sets daemon_token but the daemon has no token store")
        conv_id, _opened = self._create_run_session(entry)

        env = None
        run_token = ""
        if entry.daemon_token:
            run_token = self._token_store.issue(schedule_id=entry.id, ttl=entry.script_timeout, scope=SCOPE_SCRIPT_RUN)
            env = {**os.environ, "TSUGITE_DAEMON_URL": self._tsugite_api_url, "TSUGITE_DAEMON_TOKEN": run_token}

        try:
            proc = await asyncio.to_thread(
                subprocess.run,
                entry.command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=entry.script_timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as e:
            timed_out = f"Script timed out after {entry.script_timeout}s"
            partial = "".join(
                c.decode(errors="replace") if isinstance(c, bytes) else c for c in (e.output, e.stderr) if c
            )[:2000]
            await self._record_script_output(entry, conv_id, f"{timed_out}: {partial}" if partial else timed_out)
            self._update_run_session(conv_id, entry, status=SessionStatus.FAILED.value, error=str(e))
            raise RuntimeError(timed_out) from e
        finally:
            if run_token:
                self._token_store.revoke(run_token)

        if proc.returncode != 0:
            output = (proc.stderr or proc.stdout or "")[:2000]
            failure = f"Script exited with code {proc.returncode}: {output}"
            await self._record_script_output(entry, conv_id, failure)
            self._update_run_session(conv_id, entry, status=SessionStatus.FAILED.value, error=failure)
            raise RuntimeError(failure)

        result = proc.stdout[:_MAX_RESULT_CHARS]
        await self._record_script_output(entry, conv_id, result)
        self._update_run_session(conv_id, entry, status=SessionStatus.COMPLETED.value, result=result[:2000])
        logger.info("Schedule '%s' script completed (exit 0)", entry.id)

        resolved_channels = self._resolve_channels(entry.notify) if entry.notify else []
        if resolved_channels:
            try:
                notification = f"**Schedule `{entry.id}` (script) completed:**\n\n```\n{result}\n```"
                await asyncio.to_thread(send_notification, notification, resolved_channels)
            except Exception as e:
                logger.error("Notification for script schedule '%s' failed: %s", entry.id, e)

        adapter = self._adapter
        if entry.inject_history and adapter:
            await self._deliver_result(adapter, entry, result, resolved_channels)

        return RunResult(output=result, session_id=conv_id)

    def _require_agent_path(self, agent_file: str) -> Path:
        resolved = self._adapter._resolve_agent_path(agent_file)
        if not resolved:
            raise ValueError(f"Agent file not found: {agent_file}")
        return resolved

    async def _run_agent(self, entry: ScheduleEntry) -> RunResult:
        adapter = self._adapter
        if not adapter:
            raise ValueError("No adapter available to run schedules")
        logger.info("Schedule '%s' executing: %s", entry.id, entry.prompt[:100])
        agent_path = self._require_agent_path(entry.agent_file) if entry.agent_file else None
        conv_id, opened_session = self._create_run_session(entry)
        user_id = "scheduler"
        metadata = {
            "schedule_id": entry.id,
            "running_tasks": self.scheduler.get_running_ids(),
            "conv_id_override": conv_id,
            "actual_fire_time": datetime.now(timezone.utc).isoformat(),
        }
        if entry.last_scheduled_for:
            metadata["scheduled_for"] = entry.last_scheduled_for
        if entry.uncapped:
            metadata["uncapped"] = True
        if entry.notify_tool:
            metadata["notify_tool"] = True
        if entry.model:
            metadata["model_override"] = entry.model
        if entry.skip_hooks:
            metadata["skip_hooks"] = entry.skip_hooks
        if entry.max_turns is not None:
            metadata["max_turns_override"] = entry.max_turns

        if agent_path:
            metadata["agent_file_override"] = str(agent_path)

        temp_token = ""
        if self._token_store:
            temp_token = self._token_store.issue(schedule_id=entry.id)
        metadata["tsugite_url"] = self._tsugite_api_url
        metadata["tsugite_token"] = temp_token

        channel_context = ChannelContext(
            source="scheduler",
            channel_id=None,
            user_id=user_id,
            reply_to=user_id,
            metadata=metadata,
        )

        resolved_channels = self._resolve_channels(entry.notify) if entry.notify else []

        from tsugite.interaction import NonInteractiveBackend, set_interaction_backend

        set_interaction_backend(NonInteractiveBackend())

        ctx = (
            notify_context(
                resolved_channels,
                on_notify=lambda message: self._deliver_to_sessions(
                    adapter,
                    entry,
                    message,
                    resolved_channels,
                    source="notify_user",
                    kind=DELIVERY_KIND_FYI,
                    raise_errors=True,
                ),
            )
            if entry.notify_tool
            else nullcontext()
        )
        try:
            with ctx:
                result = await adapter.handle_message(
                    user_id=user_id,
                    message=entry.prompt,
                    channel_context=channel_context,
                )
        except AgentSkippedError:
            # A guard that declines is the schedule working, not a run that happened.
            # The scheduler logs the skip and records it in the entry's run history.
            if opened_session:
                adapter.session_store.delete_session(conv_id)
            raise
        except AgentExecutionError as e:
            self._update_run_session(conv_id, entry, status=SessionStatus.FAILED.value, error=str(e))
            if resolved_channels:
                try:
                    notification = f"**Background task `{entry.id}` failed:**\n\n{e}"
                    if e.partial_output:
                        notification += f"\n\n**Partial output:**\n{e.partial_output[:2000]}"
                    await asyncio.to_thread(send_notification, notification, resolved_channels)
                except Exception as notify_err:
                    logger.error("Failure notification for schedule '%s' failed: %s", entry.id, notify_err)
            raise
        except Exception as e:
            # Anything else escaping handle_message must still leave the session in a terminal
            # state, otherwise the sidebar pins the card at "Starting..." indefinitely.
            self._update_run_session(conv_id, entry, status=SessionStatus.FAILED.value, error=str(e))
            raise
        finally:
            if temp_token and self._token_store:
                self._token_store.revoke(temp_token)

        status, error = _recorded_run_outcome(conv_id)
        if status == "silent":
            self._update_run_session(conv_id, entry, status=SessionStatus.COMPLETED.value, result=result[:2000])
            return RunResult(output=result, session_id=conv_id, status=status)

        # Runs before the status update. The on_complete fallback records in this run
        # session, which `deliver_to_session` refuses once it is finished.
        await self._handle_on_complete(entry, result, run_session_id=conv_id)
        session_status = SessionStatus.FAILED if status == "no_action" else SessionStatus.COMPLETED
        self._update_run_session(conv_id, entry, status=session_status.value, result=result[:2000])
        logger.info("Schedule '%s' completed", entry.id)

        await self._publish_result(adapter, entry, result[:_MAX_RESULT_CHARS], resolved_channels)

        return RunResult(output=result, session_id=conv_id, status=status, error=error)

    async def _auto_reply(
        self,
        adapter: BaseAdapter,
        entry: ScheduleEntry,
        truncated_result: str,
        resolved_channels: list[tuple[str, NotificationChannelConfig]],
    ) -> None:
        """Process background task result on the user's session and send a response."""
        for _name, config in resolved_channels:
            if config.type != "discord":
                # Webhook / web-push channels have no per-user chat session to
                # process the result on - deliver the raw result instead of
                # silently dropping it (auto_reply is set whenever any notify
                # channel is configured, not just Discord ones).
                try:
                    notification = f"**Background task `{entry.id}` completed:**\n\n{truncated_result}"
                    await asyncio.to_thread(send_notification, notification, [(_name, config)])
                except Exception as e:
                    logger.error("Auto-reply notification for '%s' via '%s' failed: %s", entry.id, _name, e)
                continue

            canonical = self._resolve_canonical_user(config)

            # Body stays verbatim: this card is prose the model reads, and unlike
            # <background_task_complete> nothing peels it back off the history.
            synthetic_message = El(
                "background_task",
                [
                    Raw(
                        "This task ran in the background. Process the result and provide a "
                        "concise, human-friendly summary to the user.\n\n"
                        f"Original prompt: {entry.prompt}\n\n"
                        f"Result:\n{truncated_result}"
                    )
                ],
                {"id": entry.id},
            ).render()

            channel_context = ChannelContext(
                source="background_task",
                channel_id=None,
                user_id=canonical,
                reply_to=canonical,
                metadata={"schedule_id": entry.id, "background_task": True},
            )

            try:
                response = await adapter.handle_message(
                    user_id=canonical,
                    message=synthetic_message,
                    channel_context=channel_context,
                )
                notification = f"**Background task `{entry.id}` result:**\n\n{response[:_MAX_RESULT_CHARS]}"
                await asyncio.to_thread(send_notification, notification, [(_name, config)])
            except Exception as e:
                logger.error("Auto-reply for schedule '%s' user '%s' failed: %s", entry.id, canonical, e)
                # Fall back to raw notification
                try:
                    notification = f"**Background task `{entry.id}` completed:**\n\n{truncated_result}"
                    await asyncio.to_thread(send_notification, notification, [(_name, config)])
                except Exception as e2:
                    logger.error("Fallback notification for '%s' also failed: %s", entry.id, e2)

    async def _publish_result(
        self,
        adapter: BaseAdapter,
        entry: ScheduleEntry,
        truncated: str,
        resolved_channels: list[tuple[str, NotificationChannelConfig]],
    ) -> None:
        if resolved_channels and entry.auto_reply:
            await self._auto_reply(adapter, entry, truncated, resolved_channels)
            return
        if resolved_channels:
            try:
                notification = f"**Schedule `{entry.id}` completed:**\n\n{truncated}"
                await asyncio.to_thread(send_notification, notification, resolved_channels)
            except Exception as e:
                logger.error("Auto-notify for schedule '%s' failed: %s", entry.id, e)
        if entry.inject_history:
            await self._deliver_result(adapter, entry, truncated, resolved_channels)

    def _delivery_recipients(
        self,
        adapter: BaseAdapter,
        entry: ScheduleEntry,
        resolved_channels: list[tuple[str, NotificationChannelConfig]],
    ) -> list[str]:
        """With several owners and nothing naming one, returns [""] so the run addresses no user."""
        users = [
            self._resolve_canonical_user(config) for _name, config in resolved_channels if config.type == "discord"
        ]
        if users:
            return users
        originating = _resolve_originating(entry, adapter.session_store)
        if originating and originating.user_id:
            return [originating.user_id]
        owners = sorted(adapter.session_store.default_primary_ids())
        if len(owners) > 1:
            logger.debug(
                "Schedule '%s' names no user and %d could be meant; delivering only to a named session",
                entry.id,
                len(owners),
            )
            return [""]
        return owners or [""]

    async def _deliver_result(
        self,
        adapter: BaseAdapter,
        entry: ScheduleEntry,
        truncated_result: str,
        resolved_channels: list[tuple[str, NotificationChannelConfig]],
        *,
        source: str = "schedule",
        kind: str | None = None,
        title: str | None = None,
    ) -> None:
        delivered = await asyncio.to_thread(
            self._deliver_to_sessions,
            adapter,
            entry,
            truncated_result,
            resolved_channels,
            source=source,
            kind=kind or entry.delivery_kind,
            title=title or entry.incident_title,
        )
        if not delivered and source == "schedule_failure" and resolved_channels:
            await asyncio.to_thread(send_notification, f"**{title}**\n\n{truncated_result}", resolved_channels)

    def _deliver_to_sessions(
        self,
        adapter: BaseAdapter,
        entry: ScheduleEntry,
        message: str,
        resolved_channels: list[tuple[str, NotificationChannelConfig]],
        *,
        source: str,
        kind: str,
        title: str | None = None,
        raise_errors: bool = False,
    ) -> bool:
        """Sync, for a worker thread. Returns False when no session is targeted or every delivery failed.

        A failed delivery is logged and skipped, or re-raised when `raise_errors` is set.
        """
        sessions = []
        if self._session_runner:
            recipients = self._delivery_recipients(adapter, entry, resolved_channels)
            sessions = resolve_delivery_sessions(entry, recipients, adapter.session_store, adapter.event_bus)
        if not sessions:
            logger.debug("Schedule '%s' has no delivery target; skipping delivery", entry.id)
            return False
        delivered = False
        for session in sessions:
            try:
                self._session_runner.deliver_to_session(
                    session.id,
                    message,
                    source=source,
                    kind=kind,
                    title=title,
                    metadata={"schedule_id": entry.id},
                    notify_channels=resolved_channels,
                )
                delivered = True
            except Exception as e:
                if raise_errors:
                    raise
                logger.error("Delivery for schedule '%s' to session '%s' failed: %s", entry.id, session.id, e)
        return delivered

    async def _handle_on_complete(self, entry: ScheduleEntry, result: str, run_session_id: str | None = None) -> None:
        """Handle on_complete callback after a background task finishes.

        `run_session_id` is where the result is recorded when the originating
        session has ended and takes no reply.
        """
        if not entry.on_complete or entry.on_complete.get("action") != "reply":
            return

        session_id = entry.originating_session_id
        if not session_id or not self._session_runner:
            logger.warning("on_complete for '%s' skipped: no session runner or originating session", entry.id)
            return

        if entry.chain_depth >= MAX_CHAIN_DEPTH:
            logger.warning(
                "Chain depth %d reached max %d for task '%s', skipping auto-reply",
                entry.chain_depth,
                MAX_CHAIN_DEPTH,
                entry.id,
            )
            return

        message = build_task_complete_message(entry.id, entry.chain_depth, entry.prompt, result)

        if self._session_runner.is_session_running(session_id):
            try:
                await asyncio.to_thread(
                    self._session_runner.deliver_to_session,
                    session_id,
                    message,
                    source="completion_callback",
                    metadata={"schedule_id": entry.id, "completion_callback": True},
                )
            except Exception as e:
                logger.error("Completion delivery for task '%s' failed: %s", entry.id, e)
            return

        with chain_depth_scope(entry.chain_depth + 1):
            try:
                reply = await self._session_runner.reply_to_session(
                    session_id,
                    message,
                    source="completion_callback",
                    metadata={"schedule_id": entry.id, "completion_callback": True},
                )
            except Exception as e:
                logger.error("on_complete reply to session '%s' failed: %s", session_id, e)
                return

        if reply is None:
            await self._record_undelivered_result(entry, run_session_id, result)

    async def _record_undelivered_result(self, entry: ScheduleEntry, run_session_id: str | None, result: str) -> None:
        """Keep a result the ended originating chat refused in the run's own transcript."""
        if not run_session_id:
            logger.warning("on_complete for '%s' has no run session to record the result in", entry.id)
            return
        try:
            await asyncio.to_thread(
                self._session_runner.deliver_to_session,
                run_session_id,
                result[:_MAX_RESULT_CHARS],
                source="completion_callback",
                title="Result undelivered: the originating chat has ended",
                metadata={"schedule_id": entry.id, "completion_callback": True},
            )
        except Exception as e:
            logger.warning("Schedule '%s' could not record its result in %s: %s", entry.id, run_session_id, e)
