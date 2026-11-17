"""Custom exception classes for Tsugite."""

import builtins
from typing import Any, List, Literal, Optional

import httpx


class StateSerializationError(RuntimeError):
    """Raised when per-session state cannot be serialized to JSON.

    Attributes:
        session_id: Session whose state failed to persist (may be None for ad-hoc executors).
        key: The offending state key.
        reason: Short classification, e.g. "not-json-serializable" or "size-cap".
    """

    def __init__(
        self,
        message: str,
        session_id: Optional[str] = None,
        key: Optional[str] = None,
        reason: Optional[str] = None,
    ):
        super().__init__(message)
        self.session_id = session_id
        self.key = key
        self.reason = reason


class SandboxToolDeniedError(PermissionError):
    """Raised when a host-exec tool is refused because the agent runs sandboxed."""


class ToolUnavailableError(RuntimeError):
    """Raised when a tool cannot run in the current context."""


class AgentExecutionError(RuntimeError):
    """Raised when agent execution fails.

    Includes execution details for debugging and analysis.

    Attributes:
        message: Error message
        execution_steps: List of step results from agent execution
        token_usage: Token usage count (if available)
        cost: Cost of execution (if available)
        step_count: Number of steps taken
    """

    def __init__(
        self,
        message: str,
        execution_steps: Optional[List[Any]] = None,
        token_usage: Optional[int] = None,
        cost: Optional[float] = None,
        step_count: int = 0,
        partial_output: Optional[str] = None,
    ):
        super().__init__(message)
        self.execution_steps = execution_steps or []
        self.token_usage = token_usage
        self.cost = cost
        self.step_count = step_count
        self.partial_output = partial_output


def is_prompt_too_long_error(error: BaseException | str) -> bool:
    """Return True if `error` looks like a context-overflow signal from any provider.

    Centralized so the daemon retry, runner fallback, and UI footer all agree
    on what counts. The Claude Code CLI emits "Prompt is too long"; LiteLLM and
    OpenAI-compatible providers use "prompt too long" or "context length exceeded".
    """
    s = str(error).lower()
    return any(needle in s for needle in ("prompt is too long", "prompt too long", "context length exceeded"))


_TRANSIENT_NEEDLES = (
    "rate limit",
    "usage limit",
    "overloaded",
    "timed out",
    "timeout",
    "connection",
    "unauthorized",
    "invalid api key",
)
_PERMANENT_NEEDLES = ("not supported when using", "model_not_found")


def fallback_kind(error: BaseException) -> Optional[Literal["transient", "permanent"]]:
    """Classify a provider failure for model-chain fallback.

    ``transient`` (429, 5xx, 401/403/404, timeouts, connection errors, auth text) and
    ``permanent`` (model not on the account) advance the chain; only ``permanent`` also marks
    the member unavailable.
    ``None`` (context overflow, anything unrecognised) does not advance.
    """
    if is_prompt_too_long_error(error):
        return None
    text = str(error).lower()
    if any(needle in text for needle in _PERMANENT_NEEDLES):
        return "permanent"
    if isinstance(error, httpx.HTTPStatusError):
        code = error.response.status_code
        if code in (401, 403, 404, 429) or code >= 500:
            return "transient"
    if isinstance(error, (httpx.TransportError, TimeoutError, ConnectionError)):
        return "transient"
    if any(needle in text for needle in _TRANSIENT_NEEDLES):
        return "transient"
    return None


def is_unresumable_history_error(error: BaseException | str) -> bool:
    """Return True if `error` is the poisoned-transcript 400 from a resumed session.

    A resumed session-owning transcript (e.g. a Claude Code sidecar) that picked up
    an empty text content block makes the Anthropic API reject every request with
    "400 ... text content blocks must be non-empty". Retrying the same resume can
    never succeed, so the caller must abandon it and start a fresh session.
    """
    return "text content blocks must be non-empty" in str(error).lower()


def exception_from_name(name: Optional[str], message: str) -> Exception:
    """Rebuild an exception from a class name looked up in builtins, then this module."""
    cls = (getattr(builtins, name, None) or globals().get(name)) if name else None
    if isinstance(cls, type) and issubclass(cls, Exception):
        try:
            return cls(message)
        except TypeError:
            pass
    return RuntimeError(f"{name}: {message}" if name else message)
