"""History management CLI commands."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

console = Console()

history_app = typer.Typer(help="Manage conversation history")


def _format_duration(ms: Optional[int]) -> str:
    if not ms:
        return "-"
    if ms < 1000:
        return f"{ms}ms"
    secs = ms / 1000
    if secs < 60:
        return f"{secs:.1f}s"
    mins = secs / 60
    return f"{mins:.1f}m"


def _format_cost(cost: Optional[float]) -> str:
    if not cost:
        return "-"
    return f"${cost:.4f}"


def _status_style(status: Optional[str]) -> str:
    return {"success": "green", "error": "red", "no_action": "red", "interrupted": "yellow"}.get(status or "", "dim")


def _format_created(dt: Optional[datetime]) -> str:
    try:
        return dt.strftime("%Y-%m-%d %H:%M") if dt else "unknown"
    except (ValueError, TypeError):
        return "unknown"


def _parse_date(date_str: Optional[str]) -> Optional[datetime]:
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        raise typer.BadParameter(f"Invalid date format: {date_str}. Use YYYY-MM-DD")


@history_app.command("list")
def history_list(
    agent: str = typer.Option(None, "--agent", help="Filter by agent name"),
    status: str = typer.Option(None, "--status", help="Filter by status (success, error, interrupted, no_action)"),
    tool: str = typer.Option(None, "--tool", help="Filter by tool/function name"),
    since: str = typer.Option(None, "--since", help="Only sessions after this date (YYYY-MM-DD)"),
    before: str = typer.Option(None, "--before", help="Only sessions before this date (YYYY-MM-DD)"),
    limit: int = typer.Option(20, "--limit", "-n", help="Maximum number of results"),
):
    """List conversations with optional filters.

    Examples:
        tsugite history list
        tsugite history list --agent chat_assistant --status error
        tsugite history list --since 2026-01-01 --tool shell_exec
    """
    from tsugite.history import get_history_backend

    backend = get_history_backend()
    since_dt = _parse_date(since)
    before_dt = _parse_date(before)
    try:
        session_ids = backend.list_sessions(agent=agent, status=status, since=since_dt, before=before_dt)

        if not session_ids:
            console.print("[yellow]No conversations found[/yellow]")
            console.print("Conversations are saved automatically when you use chat mode.")
            return

        table = Table(title="Conversation History")
        table.add_column("ID", style="cyan", no_wrap=True)
        table.add_column("Agent", style="green")
        table.add_column("Status")
        table.add_column("Turns", justify="right")
        table.add_column("Tokens", justify="right", style="dim")
        table.add_column("Cost", justify="right", style="dim")
        table.add_column("Duration", justify="right", style="dim")
        table.add_column("Created", style="dim")

        count = 0
        for sid in session_ids:
            if count >= limit:
                break
            try:
                summary = backend.load(sid).summary()
                if tool and tool not in summary.functions_called:
                    continue

                status_text = Text(summary.status or "unknown", style=_status_style(summary.status))
                table.add_row(
                    sid,
                    summary.agent or "unknown",
                    status_text,
                    str(summary.turn_count),
                    f"{summary.total_tokens:,}" if summary.total_tokens > 0 else "-",
                    _format_cost(summary.total_cost),
                    _format_duration(summary.total_duration_ms),
                    _format_created(summary.created_at),
                )
                count += 1
            except Exception:
                continue

        console.print(table)

        console.print(
            "\n[dim]Use 'tsugite history show ID' to view details, 'tsugite history search QUERY' to search[/dim]"
        )

    except Exception as e:
        console.print(f"[red]Failed to list conversations: {e}[/red]")
        raise typer.Exit(1)


@history_app.command("search")
def history_search(
    query: str = typer.Argument(help="Text to search for in prompts, outputs, and tool names"),
    agent: str = typer.Option(None, "--agent", help="Filter by agent name"),
    status: str = typer.Option(None, "--status", help="Filter by status"),
    since: str = typer.Option(None, "--since", help="Only sessions after this date (YYYY-MM-DD)"),
    limit: int = typer.Option(20, "--limit", "-n", help="Maximum results"),
):
    """Search conversation history by text content.

    Searches across user prompts, agent outputs, and tool/function names.

    Examples:
        tsugite history search "deploy"
        tsugite history search "error" --status error --since 2026-01-01
    """
    from tsugite.history import get_history_backend

    backend = get_history_backend()
    since_dt = _parse_date(since)

    try:
        # Over-fetch when status/since narrow the results so the display limit still fills.
        search_limit = 200 if (status or since_dt) else limit
        hits = backend.search(query, agent=agent, limit=search_limit)

        table = Table(title=f"Search Results for '{query}'")
        table.add_column("ID", style="cyan", no_wrap=True)
        table.add_column("Agent", style="green")
        table.add_column("Match", max_width=60)
        table.add_column("Status")
        table.add_column("Created", style="dim")

        count = 0
        for hit in hits:
            if count >= limit:
                break
            try:
                summary = backend.load(hit["session_id"]).summary()
                if status and summary.status != status:
                    continue
                if since_dt and summary.created_at and summary.created_at < since_dt:
                    continue

                status_text = Text(summary.status or "unknown", style=_status_style(summary.status))
                table.add_row(
                    hit["session_id"],
                    summary.agent or "unknown",
                    hit.get("snippet", ""),
                    status_text,
                    _format_created(summary.created_at),
                )
                count += 1
            except Exception:
                continue

        if count == 0:
            console.print(f"[yellow]No matches found for '{query}'[/yellow]")
        else:
            console.print(table)

    except Exception as e:
        console.print(f"[red]Search failed: {e}[/red]")
        raise typer.Exit(1)


@history_app.command("show")
def history_show(
    conversation_id: str = typer.Argument(help="Conversation ID to show"),
    format: str = typer.Option("plain", "--format", "-f", help="Output format (plain, json, markdown)"),
):
    """Show full conversation details.

    Examples:
        tsugite history show 20251024_103000_chat_abc123
        tsugite history show 20251024_103000_chat_abc123 --format json
        tsugite history show 20251024_103000_chat_abc123 --format markdown
    """
    from tsugite.history import SessionSummary, get_history_backend

    try:
        backend = get_history_backend()
        events = backend.load(conversation_id).load_events()

        if not events:
            console.print(f"[yellow]Conversation '{conversation_id}' is empty[/yellow]")
            return

        summary = SessionSummary.from_events(events)

        if format == "json":
            output = json.dumps([e.model_dump(mode="json") for e in events], indent=2, ensure_ascii=False)
            print(output)
            return

        if format == "markdown":
            console.print(f"# Conversation: {conversation_id}\n")
            for label, value in [
                ("Agent", summary.agent),
                ("Model", summary.model),
                ("Created", summary.created_at),
                ("Status", summary.status),
            ]:
                if value:
                    console.print(f"- **{label}**: {value}")
            console.print()
            console.print("---\n")

            current_user: Optional[str] = None
            for event in events:
                if event.type == "user_input":
                    current_user = event.data.get("text", "")
                    console.print(f"## Turn ({event.ts})\n")
                    console.print(f"**User**: {current_user}\n")
                elif event.type == "model_response":
                    text = event.data.get("raw_content", "")
                    console.print(f"**Assistant**: {text}\n")
                elif event.type == "code_execution":
                    code = event.data.get("code", "")
                    console.print(f"```python\n{code}\n```\n")
                    console.print("---\n")
            return

        # plain
        console.print("=" * 60)
        console.print(f"Conversation: {conversation_id}")
        console.print(f"Agent: {summary.agent or 'unknown'}")
        console.print(f"Model: {summary.model or 'unknown'}")
        console.print(f"Created: {summary.created_at}")
        console.print(f"Status: {summary.status or 'unknown'}")
        console.print("=" * 60)
        console.print()

        for event in events:
            if event.type == "user_input":
                console.print(f"[{event.ts}]")
                console.print(f"User: {event.data.get('text', '')}")
            elif event.type == "model_response":
                console.print(f"Assistant: {event.data.get('raw_content', '')}")
                console.print()
                console.print("-" * 60)
                console.print()
            elif event.type == "code_execution":
                fn_list = event.data.get("tools_called") or []
                if fn_list:
                    console.print(f"  Functions: {', '.join(fn_list)}")

    except FileNotFoundError:
        console.print(f"[red]Conversation '{conversation_id}' not found[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Failed to load conversation: {e}[/red]")
        raise typer.Exit(1)


@history_app.command("export")
def history_export(
    conversation_id: str = typer.Argument(..., help="Session/conversation id to export"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Write to a file instead of stdout"),
):
    """Export a conversation as JSONL (one event per line), compatible with the legacy format."""
    from tsugite.history.sqlite_backend import SqliteHistoryBackend

    try:
        lines = list(SqliteHistoryBackend().export_jsonl(conversation_id))
    except FileNotFoundError:
        console.print(f"[red]Session not found:[/red] {conversation_id}")
        raise typer.Exit(1)

    text = "".join(line + "\n" for line in lines)
    if output:
        output.write_text(text)
        console.print(f"[green]Exported[/green] {len(lines)} events to {output}")
    else:
        typer.echo(text, nl=False)
