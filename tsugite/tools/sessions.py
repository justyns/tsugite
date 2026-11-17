"""Session tools for agents to manage async agent sessions."""

import logging
from dataclasses import asdict
from typing import Optional

from . import call_on_loop, tool

logger = logging.getLogger(__name__)

_session_runner = None
_loop = None

CURRENT_SESSION = "current"


def set_session_runner(runner, loop=None):
    """Called by the daemon to set/clear the session runner reference."""
    global _session_runner, _loop
    _session_runner = runner
    _loop = loop


def _call(fn, *args, timeout=30, **kwargs):
    """Call a session runner method on the event loop thread (thread-safe)."""
    return call_on_loop(_loop, fn, *args, timeout=timeout, **kwargs)


def get_current_session_id():
    from tsugite_daemon.session_runner import get_current_session_id as _get

    return _get()


def _resolve_ref(ref: str) -> str:
    """A `name:<alias>` reference resolved to the id of the session holding it. Any
    other reference is returned unchanged."""
    from tsugite_daemon.session_store import alias_from_ref

    alias = alias_from_ref(ref)
    if alias is None:
        return ref
    session = _call(_session_runner.store.find_named_session, alias)
    if session is None:
        raise ValueError(f"No session holds alias '{alias}'")
    return session.id


def _resolve_session_arg(session_id: Optional[str]) -> str:
    sid = session_id if session_id and session_id != CURRENT_SESSION else get_current_session_id()
    if not sid:
        raise ValueError("No current session - pass session_id explicitly")
    live = _call(_session_runner.store.resolve_live, _resolve_ref(sid))
    return live.id if live else sid


@tool(require_daemon=True)
def session_reply(message: str, session_id: Optional[str] = None) -> dict:
    """Send a follow-up message to an existing session, continuing its conversation.

    A session that is already working has the message queued as its next turn,
    and the call returns straight away.

    Args:
        message: Message to send to the session.
        session_id: Session to reply to, or "name:<alias>" to address one by its alias.
            Defaults to the current session; "current" means the same.

    Returns:
        Dict with session_id, `status` ("delivered" or "queued"), and the agent's
        response when a turn ran, or `error` when the session's queue is full.
    """
    from tsugite_daemon.session_store import QueueFullError

    session_id = _resolve_session_arg(session_id)
    # `_call` hops to the daemon loop with a fresh context and `reply_to_session`
    # rebinds the current session to the target, so this read has to happen first.
    origin = get_current_session_id()
    metadata = {"from_session": origin} if origin and origin != session_id else None
    try:
        result = _call(_session_runner.reply_or_defer, session_id, message, metadata=metadata, timeout=120)
    except QueueFullError as e:
        return {"session_id": session_id, "error": str(e)}
    reply = result["response"]
    return {
        "session_id": session_id,
        "status": result["status"],
        "response": None if reply is None else str(reply)[:2000],
    }


@tool(require_daemon=True)
def session_fyi(message: str, session_id: str, title: Optional[str] = None) -> dict:
    """Send another session a note that never wakes it.

    The note lands as a card in the session's history, read on its next turn. If
    the session is mid-turn the card lands when that turn ends, and a finished
    session is not reached.

    Args:
        message: Note to send.
        session_id: Session to notify, or "name:<alias>" to address one by its alias.
        title: Optional card title.

    Returns:
        Dict with session_id and `status` ("delivered", "held" or "not_delivered").
    """
    target = _resolve_session_arg(session_id)
    origin = get_current_session_id()
    if origin and _call(_session_runner.live_id, origin) == target:
        raise ValueError("session_fyi sends to another session, not the current one")
    metadata = {"from_session": origin} if origin else None
    status = _call(
        _session_runner.deliver_to_session,
        target,
        message,
        source="session",
        kind="fyi",
        title=title,
        metadata=metadata,
    )
    return {"session_id": target, "status": status}


@tool(require_daemon=True)
def start_session(
    prompt: str,
    model: Optional[str] = None,
    agent_file: Optional[str] = None,
    session_id: Optional[str] = None,
    notify: Optional[list[str]] = None,
    notify_sessions: Optional[list[str]] = None,
) -> dict:
    """Start a new async agent session that runs in the background.

    IMPORTANT: Always confirm with the user before starting sessions.

    Args:
        prompt: Task instruction for the agent session.
        model: Optional model override.
        agent_file: Agent file name or path.
        session_id: Custom session ID. Auto-generated if not provided.
        notify: Notification channels for result delivery.
        notify_sessions: Session IDs to message when this session finishes.

    Returns:
        Session details including ID and status
    """
    from tsugite_daemon.session_store import Session, SessionSource

    # Inherit the sandbox: a sandboxed agent's spawned session must stay
    # sandboxed regardless of the target agent file's own config.
    from tsugite.agent_runner.helpers import sandbox_context_to_override

    metadata = {}
    sandbox_override = sandbox_context_to_override()
    if sandbox_override is not None:
        metadata["sandbox_override"] = sandbox_override

    session = Session(
        id=session_id or "",
        source=SessionSource.BACKGROUND.value,
        prompt=prompt,
        model=model,
        agent_file=agent_file,
        notify=notify or [],
        notify_sessions=notify_sessions or [],
        metadata=metadata,
    )
    result = _call(_session_runner.start_session, session, inherit_from=get_current_session_id())
    return asdict(result)


@tool(require_daemon=True)
def session_notify(notify_session: str, session_id: Optional[str] = None) -> dict:
    """Ask a session to message another session when it finishes.

    Args:
        notify_session: Session that receives the completion message. A session id,
            or "name:<alias>" to address a session by its alias.
        session_id: Session whose completion triggers the notification. Defaults to the
            current session; "current" means the same.

    Returns:
        Dict with session_id and its current notify targets.
    """
    session_id = _resolve_session_arg(session_id)
    session = _call(_session_runner.add_notify_session, session_id, _resolve_session_arg(notify_session))
    return {"session_id": session.id, "notify_sessions": list(session.notify_sessions)}


@tool(require_daemon=True)
def session_acknowledge(delivery_id: Optional[str] = None, session_id: Optional[str] = None) -> dict:
    """Acknowledge a delivery the user has now dealt with, clearing its needs-you flag.

    Args:
        delivery_id: Delivery to acknowledge, from `<pending_deliveries>`. Omit to
            acknowledge every outstanding delivery on the session.
        session_id: Session holding the delivery. Defaults to the current session;
            "current" means the same.

    Returns:
        Dict with session_id, whether the session still needs the user, and the
        delivery ids still outstanding.
    """
    session_id = _resolve_session_arg(session_id)
    session = _call(_session_runner.clear_attention, session_id, delivery_id)
    open_records = _call(_session_runner.store.attention.open_records, session.id)
    return {
        "session_id": session.id,
        "needs_attention": bool(open_records),
        "pending_deliveries": session.pending_delivery_ids,
    }


@tool(require_daemon=True)
def list_sessions(
    source: Optional[str] = None,
    status: Optional[str] = None,
    parent_id: Optional[str] = None,
) -> list:
    """List agent sessions with optional filters.

    Args:
        source: Filter by source type (interactive, schedule, webhook, background, spawned)
        status: Filter by status (active, running, completed, failed, etc.)
        parent_id: Filter by parent session/schedule ID

    Returns:
        List of sessions with id, source, status, created_at
    """
    sessions = _call(
        _session_runner.store.list_sessions,
        source=source,
        status=status,
        parent_id=parent_id,
    )
    return [
        {
            "id": s.id,
            "source": s.source,
            "status": s.status,
            "title": s.title,
            "prompt": (s.prompt or "")[:200],
            "created_at": s.created_at,
            "parent_id": s.parent_id,
        }
        for s in sessions
    ]


@tool(require_daemon=True)
def session_status(session_id: Optional[str] = None) -> dict:
    """Get detailed status of an agent session.

    Args:
        session_id: Session to check. Defaults to the current session; "current" means the same.

    Returns:
        Full session details
    """
    return _call(_session_runner.store.session_detail, _resolve_session_arg(session_id))


@tool(require_daemon=True)
def cancel_session(session_id: Optional[str] = None) -> dict:
    """Cancel a running agent session.

    Args:
        session_id: Session to cancel. Defaults to the current session; "current" means the same.

    Returns:
        Updated session details
    """
    session_id = _resolve_session_arg(session_id)
    _call(_session_runner.cancel_session, session_id)
    session = _call(_session_runner.store.get_session, session_id)
    return asdict(session)


@tool(require_daemon=True)
def rename_session(title: str, session_id: Optional[str] = None) -> dict:
    """Rename a session by setting its title.

    Args:
        title: New title for the session.
        session_id: Session to rename. Defaults to the current session; "current" means the same.

    Returns:
        Updated session details.
    """
    session = _call(_session_runner.rename_session, _resolve_session_arg(session_id), title)
    return {"session_id": session.id, "title": session.title}


@tool(require_daemon=True)
def pin_session(session_id: Optional[str] = None, position: Optional[int] = None) -> dict:
    """Pin a session to the top of the user's session list.

    Use sparingly. Pinned sessions stay at the top of the user's list.

    Args:
        session_id: Session to pin. Defaults to the current session; "current" means the same.
        position: Index in the pinned list. Appends to the end when omitted.

    Returns:
        Dict with session_id, pinned and pin_position.
    """
    session = _call(_session_runner.set_pin, _resolve_session_arg(session_id), True, position=position)
    return {"session_id": session.id, "pinned": session.pinned, "pin_position": session.pin_position}


@tool(require_daemon=True)
def unpin_session(session_id: Optional[str] = None) -> dict:
    """Unpin a session.

    Args:
        session_id: Session to unpin. Defaults to the current session; "current" means the same.

    Returns:
        Dict with session_id, pinned and pin_position.
    """
    session = _call(_session_runner.set_pin, _resolve_session_arg(session_id), False)
    return {"session_id": session.id, "pinned": session.pinned, "pin_position": session.pin_position}


@tool(require_daemon=True)
def reorder_pinned_sessions(ids: list[str]) -> dict:
    """Set the order of pinned sessions. Unknown or unpinned ids are skipped.

    Args:
        ids: Pinned session ids or name:<alias> refs in the order they should appear. An unheld alias raises;
            unknown or unpinned ids are skipped.

    Returns:
        Dict with ordered, the pinned session ids in their new order.
    """
    ordered = _call(_session_runner.reorder_pins, [_resolve_session_arg(i) for i in ids])
    return {"ordered": [s.id for s in ordered]}


@tool(require_daemon=True)
def session_metadata(key: str, value: Optional[str] = None, session_id: Optional[str] = None) -> dict:
    """Set, update, or delete a metadata key on a session.

    Keys persist across compaction except transient and run-scoped ones such as status_text.

    Args:
        key: Metadata key to set or delete.
        value: Value to set. Pass None to delete the key.
        session_id: Target session. Defaults to the current session; "current" means the same.

    Returns:
        Dict with session_id and updated metadata.
    """
    try:
        session_id = _resolve_session_arg(session_id)
        if value is None:
            session = _call(_session_runner.delete_session_metadata, session_id, key)
        else:
            session = _call(_session_runner.update_session_metadata, session_id, {key: value})
        return {"session_id": session_id, "metadata": session.metadata}
    except ValueError as e:
        return {"error": str(e)}


@tool(require_daemon=True)
def create_agent(
    id: str,
    name: Optional[str] = None,
    template: Optional[str] = None,
    model: Optional[str] = None,
    color: Optional[str] = None,
    identity: Optional[str] = None,
) -> dict:
    """Create an agent with a fresh workspace seeded from the workspace templates."""
    adapter = _session_runner.adapter
    if adapter is None:
        raise RuntimeError("create_agent needs the daemon adapter")
    agent = adapter.create_seeded_agent(id, name=name, template=template, model=model, color=color, identity=identity)
    return asdict(agent)


@tool(require_daemon=True)
def list_agents() -> list:
    """List agents with their id, name, model, color and whether each is the default."""
    return [
        {"id": a.id, "name": a.name, "model": a.model, "color": a.color, "is_default": a.is_default}
        for a in _call(_session_runner.store.agents.list)
    ]


def _current_room(room_id: Optional[str]):
    """`room_id`, else the room whose turn is running, else the newest open room of the current session."""
    from tsugite_daemon.rooms import get_current_room_id

    rooms = _session_runner.rooms
    room_id = room_id or get_current_room_id()
    if room_id:
        return _call(rooms.get, room_id)
    session_id = get_current_session_id()
    if not session_id:
        raise ValueError("No current session - pass room_id")
    return _call(rooms.room_for_session, session_id)


def _lead_room(room_id: Optional[str]):
    room = _current_room(room_id)
    _call(_session_runner.rooms.require_lead, room, get_current_session_id())
    return room


def _status(room) -> dict:
    return _call(_session_runner.rooms.status, room)


def _caller() -> str:
    session_id = get_current_session_id()
    if not session_id:
        raise ValueError("Room tools need a current session")
    return session_id


@tool(require_daemon=True)
def room_open(
    title: str,
    brief: Optional[str] = None,
    lead_agent: Optional[str] = None,
    lead_self: bool = False,
    job_id: Optional[str] = None,
    max_rounds: Optional[int] = None,
    notify_when: Optional[list[str]] = None,
) -> dict:
    """Open a group-chat room led by a fresh session of lead_agent (default yours) started on brief, or by you with lead_self=True, waking you with a report when it closes, hits max_rounds participant turns between user messages, needs the user or a turn fails (narrow with notify_when: closed, round_cap, attention, turn_failed), and closing it once job_id's acceptance criteria verify."""
    from tsugite_daemon.room_store import DEFAULT_MAX_ROUNDS, NOTIFY_EVENTS

    session_id = _caller()
    if not lead_self and not brief:
        raise ValueError("A fresh lead needs a brief. Pass brief, or lead the room yourself with lead_self=True")
    session = _call(_session_runner.store.get_session, session_id)
    room = _call(
        _session_runner.rooms.create,
        title,
        user_id=session.user_id,
        lead_session_id=session_id if lead_self else None,
        lead_agent_id=lead_agent or session.agent_id,
        max_rounds=DEFAULT_MAX_ROUNDS if max_rounds is None else max_rounds,
        job_id=job_id,
        opener_session_id=session_id,
        brief=brief,
        notify_when=NOTIFY_EVENTS if notify_when is None else notify_when,
    )
    return _status(room)


@tool(require_daemon=True)
def room_invite(agent: str, brief: str, room_id: Optional[str] = None) -> dict:
    """Invite an agent to a room you lead or opened (pass room_id as the opener), with a brief summarizing the room so far."""
    return _status(_call(_session_runner.rooms.invite_as, _current_room(room_id).id, agent, brief, _caller()))


@tool(require_daemon=True)
def room_handoff(handoffs: list[dict], mode: str = "sequential", room_id: Optional[str] = None) -> dict:
    """Hand the turn to participants given as [{agent, message}], sequential or parallel, and wake when all reply."""
    room = _lead_room(room_id)
    _call(_session_runner.rooms.handoff, room.id, handoffs, mode)
    return _status(_call(_session_runner.rooms.get, room.id))


@tool(require_daemon=True)
def room_close(room_id: Optional[str] = None) -> dict:
    """Close a room you lead or opened, stopping any running or queued participant turns."""
    return _status(_call(_session_runner.rooms.close_as, _current_room(room_id).id, _caller()))


@tool(require_daemon=True)
def room_post(room_id: str, message: str, wake: bool = True) -> dict:
    """Post in a room you opened, waking the participants it @mentions and then its lead, without resetting the room's rounds.

    With wake=False the message only joins the transcript: @mentions wake nobody, the lead is not woken and no round is spent."""
    return _status(_call(_session_runner.rooms.post_as_opener, room_id, message, _caller(), wake=wake))


@tool(require_daemon=True)
def room_list(all: bool = False) -> list:
    """List the status of the open rooms you opened, or of every open room with all=True."""
    return _call(_session_runner.rooms.list_status, None if all else _caller())


@tool(require_daemon=True)
def room_status(room_id: str) -> dict:
    """Get a room's status, rounds, participants, last message, attention items and job state, without its transcript."""
    return _status(_call(_session_runner.rooms.get, room_id))
