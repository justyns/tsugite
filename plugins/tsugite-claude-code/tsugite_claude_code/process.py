"""Claude Code CLI subprocess provider.

Routes LLM calls through `claude --print` instead of a direct HTTP provider,
enabling Claude Max subscription auth. A user turn is sent as stream-json; its
`content` is a bare string for text-only turns, or an Anthropic content-block
list (text + image blocks) when the turn carries image attachments.
"""

import asyncio
import json
import logging
import os
import re
import tempfile
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

from tsugite.agent_runner.helpers import get_agent_env
from tsugite.cli.helpers import get_workspace_dir
from tsugite.providers.base import configured_binary, resolve_binary
from tsugite_claude_code.usage import record_rate_limit

logger = logging.getLogger(__name__)

# Env vars that must be unset to avoid "nested session" detection
_CLAUDE_ENV_VARS = {"CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "ANTHROPIC_API_KEY"}

# How long to wait for a graceful SIGTERM exit before escalating to SIGKILL.
_STOP_TIMEOUT_SECONDS = 5.0

# StreamReader buffer cap. asyncio defaults to 64KB, but a single stream-json
# line (a long answer plus the result event's usage/modelUsage payload) routinely
# exceeds that - and `readline()` then raises LimitOverrunError, crashing the turn
# on stdout or killing the stderr drain into a pipe deadlock. 16MB is ample.
_STREAM_READ_LIMIT = 16 * 1024 * 1024

# How long the child may produce nothing on stdout before the silence is reported.
# A line arrives per stream-json event, not per token, so a whole model turn can
# pass between two of them.
_STALL_WARN_SECONDS = 300.0
_STALL_WARN_ENV = "TSUGITE_CLAUDE_CODE_STALL_WARN_SECONDS"

# The CLI reads `@path` in a user turn as its own file-mention syntax and injects that
# file itself, below tsugite's tool layer and outside `allowed_secrets`. A backslash
# blocks it. Escaping every `@` would mangle decorators, e-mail addresses and npm scopes.
_AT_TOKEN = re.compile(r"@(\S+)")
_MENTION_TRAILERS = ",.;:!?)]}>\"'"


def _resolves_to_path(candidate: str, cwd: Path) -> bool:
    try:
        return (cwd / candidate).exists()
    except OSError:
        return False  # exists() raises ENAMETOOLONG rather than returning False.


def _escape_at_mentions(content: str | list, cwd: Path) -> str | list:
    def escape(match: re.Match) -> str:
        candidate = match.group(1).rstrip(_MENTION_TRAILERS)
        if candidate and _resolves_to_path(candidate, cwd):
            return "\\" + match.group(0)
        return match.group(0)

    if isinstance(content, str):
        return _AT_TOKEN.sub(escape, content)
    return [
        {**b, "text": _AT_TOKEN.sub(escape, b["text"])} if isinstance(b, dict) and b.get("type") == "text" else b
        for b in content
    ]


class ClaudeCodeProcess:
    """Manages a persistent claude CLI subprocess for LLM completions.

    Uses stream-json I/O format to send user turns via stdin and parse
    streaming responses from stdout. The subprocess holds conversation
    state in memory between turns.
    """

    def __init__(self, stall_warn_seconds: float | None = None):
        self._process: asyncio.subprocess.Process | None = None  # pylint: disable=no-member
        self._session_id: str | None = None
        self._system_prompt_file: str | None = None
        self._stderr_lines: list[str] = []
        self._stderr_task: asyncio.Task | None = None
        self._compacted: bool = False
        self._last_usage: dict = {}
        self._stall_warn_seconds = (
            stall_warn_seconds
            if stall_warn_seconds is not None
            else float(os.environ.get(_STALL_WARN_ENV, _STALL_WARN_SECONDS))
        )
        self._last_output_at: float = 0.0
        self._cwd: Path | None = None

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def compacted(self) -> bool:
        """Whether Claude Code auto-compacted during this session."""
        return self._compacted

    async def _drain_stderr(self) -> None:
        """Background task: read stderr lines so the pipe never fills up.

        Must keep draining even if one read fails - bailing on the first error
        (e.g. an over-limit line) lets the OS stderr buffer fill, which blocks
        the subprocess writing stderr and deadlocks the whole exchange.
        """
        while True:
            try:
                line = await self._process.stderr.readline()
            except asyncio.CancelledError:
                return
            except Exception:
                # A read error (e.g. transient decode/limit issue) must not stop
                # the drain. Keep the pipe moving until EOF.
                continue
            if not line:
                return
            self._stderr_lines.append(line.decode(errors="replace").rstrip())

    def _get_stderr(self) -> str:
        return "\n".join(self._stderr_lines[-20:])  # last 20 lines

    async def _read_stdout_line(self) -> bytes:
        """Read one stdout line, warning at every stall threshold the silence crosses.

        Cancelling the read discards no buffered data, so the retry resumes mid-line.
        """
        while True:
            try:
                line = await asyncio.wait_for(self._process.stdout.readline(), timeout=self._stall_warn_seconds)
            except asyncio.TimeoutError:
                self._warn_stalled()
                continue
            self._last_output_at = time.monotonic()
            return line

    def _warn_stalled(self) -> None:
        from tsugite.events import WarningEvent
        from tsugite.ui_context import get_event_bus

        idle = time.monotonic() - self._last_output_at
        message = f"Claude Code has produced no output for {idle:.0f}s; still waiting."
        logger.warning("%s (pid=%s, session=%s)", message, self._process.pid, self._session_id)
        event_bus = get_event_bus()
        if event_bus:
            event_bus.emit(WarningEvent(message=message, category="provider_stall"))

    async def start(
        self,
        model: str,
        system_prompt: str,
        resume_session: str | None = None,
        effort: str | None = None,
    ) -> None:
        """Launch persistent claude subprocess.

        Args:
            model: Model name (sonnet, opus, haiku, or full model ID)
            system_prompt: System prompt text
            resume_session: Optional session ID to resume instead of starting fresh
            effort: Optional reasoning effort level passed via ``--effort``
                (low, medium, high, xhigh, max).

        Raises:
            RuntimeError: If claude CLI is not found or fails to start
        """
        binary = resolve_binary("claude_code", "claude")
        if not binary:
            looked = configured_binary("claude_code") or f"claude on PATH: {os.environ.get('PATH', '')}"
            raise RuntimeError(
                f"Claude Code CLI not found ({looked}). Install it with `npm install -g @anthropic-ai/claude-code` "
                "or set plugins.claude_code.binary in config.json (Settings > Providers in the web UI)."
            )

        # Write system prompt to temp file
        fd, self._system_prompt_file = tempfile.mkstemp(suffix=".txt", prefix="tsugite_sysprompt_")
        with os.fdopen(fd, "w") as f:
            f.write(system_prompt)

        cmd = [
            binary,
            "--print",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--max-turns",
            "1",
            "--model",
            model,
            "--tools",
            "",
            "--strict-mcp-config",
            "--system-prompt-file",
            self._system_prompt_file,
        ]

        if resume_session:
            cmd.extend(["--resume", resume_session])
        else:
            cmd.extend(["--session-id", str(uuid.uuid4())])

        if effort:
            cmd.extend(["--effort", effort])

        # Copy env but unset keys that trigger nested-session guard or API key usage
        env = {k: v for k, v in {**os.environ, **get_agent_env()}.items() if k not in _CLAUDE_ENV_VARS}
        # `--system-prompt-file` above makes tsugite the author of the prompt, but the
        # CLI still injects the operator's ~/.claude/CLAUDE.md and the cwd's CLAUDE.md
        # on top of it - instructions written for a different tool, aimed at this agent.
        env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] = "1"

        workspace = get_workspace_dir()
        self._cwd = workspace
        self._process = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=str(workspace) if workspace is not None else None,
            limit=_STREAM_READ_LIMIT,
        )

        # Start draining stderr in background to prevent pipe buffer deadlock
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        mode = f"resume={resume_session}" if resume_session else "new session"
        logger.info(
            "Claude Code subprocess started (pid=%d, model=%s, effort=%s, %s)",
            self._process.pid,
            model,
            effort or "default",
            mode,
        )

    async def send_message(self, content: str | list) -> AsyncIterator[dict]:
        """Write user message to stdin and yield streaming events from stdout.

        Args:
            content: User message text, or an Anthropic content-block list
                (text + image blocks) for a multimodal turn. The CLI relays
                blocks to the API.

        Yields:
            Dicts with type "text_delta" (streaming chunk) or "result" (final)

        Raises:
            RuntimeError: If subprocess has crashed
        """
        content = _escape_at_mentions(content, self._cwd or Path.cwd())
        msg = {
            "type": "user",
            "message": {"role": "user", "content": content},
            "session_id": self._session_id or "default",
        }
        content_len = (
            len(content)
            if isinstance(content, str)
            else sum(len(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text")
        )
        self._process.stdin.write((json.dumps(msg) + "\n").encode())
        await self._process.stdin.drain()
        self._last_output_at = time.monotonic()
        logger.debug("Sent message (%d chars, ~%d est tokens): %.200s", content_len, content_len // 4, content)

        # Text already emitted as content_block_delta chunks. The CLI repeats the
        # full message text in the trailing `assistant` event, so without tracking
        # what we already streamed the consumer would accumulate it twice (the
        # duplicate-JSON / doubled-prose bug that marked passing Jobs stuck).
        streamed_text = ""

        while True:
            line = await self._read_stdout_line()
            if not line:
                stderr = self._get_stderr()
                raise RuntimeError(
                    f"Claude Code process ended unexpectedly (sent ~{content_len} chars). stderr: {stderr}"
                )

            raw = line.decode().strip()
            if not raw:
                continue

            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type", "")

            # Init event - capture session_id (arrives after first user message)
            if event_type == "system" and event.get("subtype") == "init":
                self._session_id = event.get("session_id")
                logger.debug("Init event received (session=%s)", self._session_id)
                continue

            # Compact boundary - Claude Code auto-compacted the conversation
            if event_type == "system" and event.get("subtype") == "compact_boundary":
                self._compacted = True
                logger.info(
                    "Claude Code auto-compacted (preTokens=%s)",
                    event.get("compactMetadata", {}).get("preTokens"),
                )
                continue

            # Content block delta (streaming with --include-partial-messages)
            if event_type == "content_block_delta":
                delta = event.get("delta", {})
                if delta.get("type") == "text_delta":
                    streamed_text += delta["text"]
                    yield {"type": "text_delta", "text": delta["text"]}

            # Full assistant message - extract text and usage from content blocks
            elif event_type == "assistant":
                message = event.get("message", {})
                usage = message.get("usage", {})
                if usage:
                    self._last_usage = usage
                content_blocks = message.get("content", [])
                # Claude CLI redacts thinking text, leaving an empty payload, so drop it
                # entirely rather than surfacing a content-free placeholder block.
                text = "".join(block.get("text", "") for block in content_blocks if block.get("type") == "text")
                # This event repeats the full message text. Emit only the part not
                # already streamed as content_block_delta chunks; otherwise the
                # consumer accumulates it twice. removeprefix is a no-op when no
                # deltas streamed (prefix "") or the text isn't a clean prefix.
                remainder = text.removeprefix(streamed_text)
                if remainder:
                    yield {"type": "text_delta", "text": remainder}
                streamed_text = ""

            # Final result
            elif event_type == "result":
                result_text = event.get("result", "")
                cost = event.get("total_cost_usd")
                duration = event.get("duration_ms")
                logger.debug("Result received (cost=$%s, %sms): %.200s", cost, duration, result_text)

                # Prefer usage from result event, fall back to last assistant event
                result_usage = event.get("usage")
                if not result_usage:
                    logger.debug(
                        "Result event missing usage; falling back to assistant event usage (cache tokens may be lost)"
                    )
                    result_usage = self._last_usage

                # modelUsage is keyed by model name, e.g. {"claude-sonnet-4-6": {"contextWindow": 200000}}
                context_window = None
                for model_data in (event.get("modelUsage") or {}).values():
                    context_window = model_data.get("contextWindow")
                    if context_window:
                        break

                yield {
                    "type": "result",
                    "text": result_text,
                    "cost_usd": cost,
                    "duration_ms": duration,
                    "session_id": event.get("session_id", self._session_id),
                    "input_tokens": result_usage.get("input_tokens") or 0,
                    "cache_creation_input_tokens": result_usage.get("cache_creation_input_tokens") or 0,
                    "cache_read_input_tokens": result_usage.get("cache_read_input_tokens") or 0,
                    "output_tokens": result_usage.get("output_tokens") or 0,
                    "context_window": context_window,
                    "is_error": bool(event.get("is_error")),
                    "subtype": event.get("subtype"),
                    "errors": event.get("errors") or [],
                }
                return

            elif event_type == "rate_limit_event":
                record_rate_limit(event.get("rate_limit_info") or {})

    async def stop(self) -> None:
        """Terminate subprocess and clean up temp files."""
        if self._stderr_task:
            self._stderr_task.cancel()
            self._stderr_task = None

        if self._process:
            try:
                self._process.terminate()
                try:
                    # Bounded wait: a wedged or SIGTERM-ignoring claude (it's a
                    # Node process) would otherwise hang this finally forever and
                    # leak a long-lived orphan. Escalate to SIGKILL on timeout.
                    await asyncio.wait_for(self._process.wait(), timeout=_STOP_TIMEOUT_SECONDS)
                except asyncio.TimeoutError:
                    logger.warning(
                        "Claude Code subprocess (pid=%s) ignored SIGTERM; sending SIGKILL", self._process.pid
                    )
                    self._process.kill()
                    await self._process.wait()
            except ProcessLookupError:
                pass
            self._process = None

        if self._system_prompt_file and os.path.exists(self._system_prompt_file):
            os.unlink(self._system_prompt_file)
            self._system_prompt_file = None
