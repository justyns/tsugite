"""Daemon management CLI commands."""

import json
import logging
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from tsugite.daemon_client import DaemonClient, DaemonError

daemon_app = typer.Typer(help="Daemon management commands")
console = Console()

# Precedence: flag > TSUGITE_DAEMON_HOST/PORT > TSUGITE_DAEMON_URL > default.
HOST_OPTION = typer.Option(None, "--host", envvar="TSUGITE_DAEMON_HOST", help="Daemon HTTP host")
PORT_OPTION = typer.Option(None, "--port", "-p", envvar="TSUGITE_DAEMON_PORT", help="Daemon HTTP port")
TOKEN_OPTION = typer.Option(None, "--token", "-t", envvar="TSUGITE_DAEMON_TOKEN", help="Auth token")


def _get_questionary_style():
    """Lazy load questionary style."""
    from prompt_toolkit.styles import Style

    return Style(
        [
            ("qmark", "fg:ansicyan bold"),
            ("question", "bold"),
            ("answer", "fg:ansicyan bold"),
            ("pointer", "fg:ansicyan bold"),
            ("highlighted", "fg:ansiwhite bg:ansiblue"),
            ("selected", "fg:ansicyan"),
            ("separator", "fg:ansiblack"),
            ("instruction", ""),
            ("text", ""),
        ]
    )


def _prompt_bot_name(style) -> str:
    """Prompt for bot name."""
    import questionary

    return questionary.text(
        "Bot name (e.g., 'my-assistant'):",
        default="my-bot",
        style=style,
    ).ask()


def _prompt_token_file_path(style, bot_name: str) -> str:
    """Prompt for the file path that holds the Discord token."""
    import questionary

    default_path = f"~/.config/tsugite/discord-{bot_name}.token"
    return questionary.text(
        "Path to file containing Discord token:",
        default=default_path,
        style=style,
    ).ask()


def _prompt_command_prefix(style) -> str:
    """Prompt for command prefix."""
    import questionary

    return questionary.text(
        "Command prefix:",
        default="!",
        style=style,
    ).ask()


def _prompt_dm_policy(style) -> str:
    """Prompt for DM policy."""
    import questionary

    console.print("\n[bold]DM Policy:[/bold]")
    console.print("  • [cyan]allowlist[/cyan]: Only respond to users in allow list (recommended)")
    console.print("  • [cyan]open[/cyan]: Respond to any DM (use with caution)")

    return (
        questionary.select(
            "Select DM policy:",
            choices=["allowlist (Recommended)", "open"],
            style=style,
        )
        .ask()
        .split()[0]
    )  # Extract just "allowlist" or "open"


def _prompt_allowed_users(style) -> list[str]:
    """Prompt for allowed Discord user IDs."""
    import questionary

    console.print("\n[bold]Allowed Users:[/bold]")
    console.print("[dim]To get your Discord user ID:[/dim]")
    console.print("  1. Enable Developer Mode in Discord settings")
    console.print("  2. Right-click your username → Copy User ID")
    console.print()

    users_input = questionary.text(
        "Enter Discord user ID(s) (comma-separated):",
        style=style,
    ).ask()

    if not users_input:
        return []

    return [u.strip() for u in users_input.split(",") if u.strip()]


def _prompt_workspace_setup(style) -> tuple[str, Path, str]:
    """Prompt for workspace setup.

    Returns:
        Tuple of (workspace_name, workspace_path, agent_file)
    """
    import questionary

    from tsugite.workspace import Workspace

    workspaces = Workspace.list_workspaces()

    if workspaces:
        console.print("\n[bold]Workspace Setup:[/bold]")
        choices = [f"Use existing: {name}" for name in workspaces] + ["Create new workspace"]

        choice = questionary.select(
            "Select workspace:",
            choices=choices,
            style=style,
        ).ask()

        if choice and choice.startswith("Use existing:"):
            workspace_name = choice.split(": ")[1]
            workspace_path = Workspace.find_workspace_path(workspace_name)
            console.print(f"[dim]Using workspace at: {workspace_path}[/dim]")
        else:
            workspace_name, workspace_path = _create_new_workspace(style)
    else:
        console.print("\n[bold]Workspace Setup:[/bold]")
        console.print("[dim]No existing workspaces found. Creating new one...[/dim]")
        workspace_name, workspace_path = _create_new_workspace(style)

    agent_file = questionary.text(
        "Agent name (e.g., 'default', 'assistant', or path to .md file):",
        default="default",
        style=style,
    ).ask()

    return workspace_name, workspace_path, agent_file


def _create_new_workspace(style) -> tuple[str, Path]:
    """Create a new workspace interactively.

    Returns:
        Tuple of (workspace_name, workspace_path)
    """
    import questionary

    from tsugite.config import get_xdg_data_path
    from tsugite.workspace import Workspace

    workspace_name = questionary.text(
        "Workspace name:",
        default="discord-bot",
        style=style,
    ).ask()

    default_path = get_xdg_data_path("workspaces") / workspace_name
    path_input = questionary.text(
        "Workspace path:",
        default=str(default_path),
        style=style,
    ).ask()

    workspace_path = Path(path_input).expanduser()

    console.print(f"\n[dim]Creating workspace at: {workspace_path}[/dim]")

    workspace = Workspace.create(
        workspace_path,
        init_git=False,
    )

    console.print(f"[green]✓[/green] Created workspace: {workspace.name}")

    return workspace_name, workspace_path


def _config_to_dict(config) -> dict:
    """Convert DaemonConfig to serializable dict."""
    return {
        "state_dir": str(config.state_dir),
        "log_level": config.log_level,
        "default_workspace_dir": str(config.default_workspace_dir),
        "default_agent_file": config.default_agent_file,
        "discord_bots": [
            {
                "name": bot.name,
                **({"token_secret": bot.token_secret} if bot.token_secret else {}),
                **({"token_file": str(bot.token_file)} if bot.token_file else {}),
                "command_prefix": bot.command_prefix,
                "dm_policy": bot.dm_policy,
                "allow_from": bot.allow_from,
            }
            for bot in config.discord_bots
        ],
    }


def _show_generated_config(config_data: dict):
    """Display the generated config for review."""
    import yaml

    config_yaml = yaml.safe_dump(config_data, default_flow_style=False, sort_keys=False)
    console.print("\n[bold]Generated Configuration:[/bold]")
    console.print(Panel(config_yaml, border_style="cyan"))


def _show_next_steps(token_file: str, bot_name: str):
    """Display next steps for the user."""
    console.print("\n" + "=" * 60)
    console.print("[bold green]Setup Complete![/bold green]")
    console.print("=" * 60)

    console.print("\n[bold]Next Steps:[/bold]")
    console.print(f"  1. Save your Discord token to: [cyan]{token_file}[/cyan]")
    console.print(
        f'     [dim]mkdir -p $(dirname {token_file}) && echo "your-token" > {token_file} && chmod 600 {token_file}[/dim]'
    )
    console.print("  2. Start the daemon: [cyan]tsugite daemon[/cyan]")
    console.print("  3. DM your bot with: [cyan]!hello[/cyan]")

    console.print("\n[bold]Create a Discord Bot:[/bold]")
    console.print("  1. Go to: [cyan]https://discord.com/developers/applications[/cyan]")
    console.print("  2. Click 'New Application' and give it a name")
    console.print("  3. Go to [bold]Installation[/bold] → Set Install Link to [cyan]None[/cyan] → Save")
    console.print("  4. Go to [bold]Bot[/bold] tab:")
    console.print("     • Click 'Reset Token' → Copy the token")
    console.print("     • Disable 'Public Bot' (optional, for private use)")
    console.print("     • Enable 'Message Content Intent' [yellow](required)[/yellow]")
    console.print("     • Save")
    console.print("  5. Go to [bold]OAuth2 → URL Generator[/bold]:")
    console.print("     • Scopes: [cyan]bot[/cyan]")
    console.print("     • Bot Permissions:")
    console.print("       - Send Messages")
    console.print("       - Read Message History")
    console.print("       - Manage Messages")
    console.print("       - Create Public Threads")
    console.print("       - Create Private Threads")
    console.print("       - Send Messages in Threads")
    console.print("  6. Copy the generated URL and open it to invite the bot")

    console.print()


@daemon_app.command("init")
def init_daemon(
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite existing configuration"),
):
    """Interactive setup wizard for Discord bot."""
    import yaml
    from tsugite_daemon.config import load_daemon_config

    from tsugite.config import get_xdg_data_path, get_xdg_write_path

    console.print(
        Panel(
            "[bold]Discord Bot Setup Wizard[/bold]\n\n"
            "This wizard will help you configure a Discord bot for tsugite daemon.\n"
            "You'll need a Discord bot token from the Discord Developer Portal.",
            border_style="blue",
            title="Daemon Setup",
        )
    )

    config_path = get_xdg_write_path("daemon.yaml")

    existing_config = None
    if config_path.exists():
        console.print(f"\n[yellow]Existing config found at: {config_path}[/yellow]")
        if not force:
            if not typer.confirm("Add a new bot to existing config?", default=True):
                console.print("[dim]Use --force to overwrite existing config[/dim]")
                raise typer.Exit(0)
            try:
                existing_config = load_daemon_config(config_path)
            except Exception as e:
                console.print(f"[yellow]Warning: Could not load existing config: {e}[/yellow]")

    style = _get_questionary_style()

    console.print("\n[bold cyan]Bot Configuration[/bold cyan]")

    bot_name = _prompt_bot_name(style)
    if not bot_name:
        raise typer.Exit(1)

    token_file = _prompt_token_file_path(style, bot_name)
    if not token_file:
        raise typer.Exit(1)

    command_prefix = _prompt_command_prefix(style)
    if not command_prefix:
        raise typer.Exit(1)

    workspace_name, workspace_path, agent_file = _prompt_workspace_setup(style)
    if not workspace_name:
        raise typer.Exit(1)

    dm_policy = _prompt_dm_policy(style)
    if not dm_policy:
        raise typer.Exit(1)

    allowed_users = []
    if dm_policy == "allowlist":
        allowed_users = _prompt_allowed_users(style)

    if existing_config and not force:
        config_data = _config_to_dict(existing_config)
    else:
        config_data = {
            "state_dir": str(get_xdg_data_path("daemon")),
            "log_level": "info",
            "discord_bots": [],
        }

    config_data["default_workspace_dir"] = str(workspace_path)
    config_data["default_agent_file"] = agent_file

    bot_config = {
        "name": bot_name,
        "token_file": token_file,
        "command_prefix": command_prefix,
        "dm_policy": dm_policy,
    }
    if allowed_users:
        bot_config["allow_from"] = allowed_users

    config_data["discord_bots"].append(bot_config)

    _show_generated_config(config_data)

    if not typer.confirm("Save this configuration?", default=True):
        console.print("[yellow]Configuration not saved.[/yellow]")
        raise typer.Exit(0)

    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_data, f, default_flow_style=False, sort_keys=False)

    console.print(f"[green]✓[/green] Configuration saved to: {config_path}")

    _show_next_steps(token_file, bot_name)


@contextmanager
def _daemon_errors():
    """Print a daemon failure and exit 1."""
    try:
        yield
    except DaemonError as e:
        console.print(f"[red]Error ({e.status}):[/red] {e}" if e.status else f"[red]{e}[/red]")
        raise typer.Exit(1)


@daemon_app.command("sessions")
def list_sessions(
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """List active daemon sessions."""
    with _daemon_errors():
        sessions = DaemonClient(host, port, token).list_chat_sessions()
    if not sessions:
        console.print("No active sessions")
        return

    console.print("[bold]Sessions:[/bold]\n")
    for s in sessions:
        label = s.get("label", s["user_id"])
        conv_id = s.get("conversation_id", "")
        created = s.get("created_at", "")
        console.print(f"  [cyan]{s['user_id']}[/cyan] ({label})")
        console.print(f"    conversation: {conv_id}")
        if created:
            console.print(f"    created: {created}")


@daemon_app.command("compact")
def compact_session(
    user_id: str = typer.Option("web-anonymous", "--user", "-u", help="User ID to compact"),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Force compact a daemon session."""
    with _daemon_errors():
        data = DaemonClient(host, port, token).compact_chat(user_id)
    console.print(f"[green]✓[/green] Session compacted for user [cyan]{user_id}[/cyan]")
    console.print(f"  old: {data['old_conversation_id']}")
    console.print(f"  new: {data['new_conversation_id']}")


schedule_app = typer.Typer(help="Manage daemon schedules")
daemon_app.add_typer(schedule_app, name="schedule")


job_app = typer.Typer(help="Spawn, list and cancel daemon jobs")
daemon_app.add_typer(job_app, name="job")


session_app = typer.Typer(help="Manage daemon sessions")
daemon_app.add_typer(session_app, name="session")


def _cell(value) -> str:
    """Escape Rich markup and drop control characters from daemon-supplied text."""
    return escape(re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", str(value)))


@job_app.command("spawn")
def job_spawn(
    agent: str = typer.Argument(help="Agent to run the job"),
    prompt: str = typer.Argument(help="Task for the job"),
    ac: Optional[list[str]] = typer.Option(None, "--ac", help="Acceptance criterion (repeatable)"),
    executor: Optional[str] = typer.Option(None, "--executor", help="Job executor, e.g. cc"),
    repo: Optional[str] = typer.Option(None, "--repo", help="Repository for the job"),
    model: Optional[str] = typer.Option(None, "--model", help="Model override"),
    effort: Optional[str] = typer.Option(None, "--effort", help="Reasoning effort"),
    timeout_minutes: Optional[int] = typer.Option(None, "--timeout-minutes", help="Job timeout in minutes"),
    max_attempts: Optional[int] = typer.Option(None, "--max-attempts", help="Maximum verification attempts"),
    user_id: str = typer.Option("web-anonymous", "--user", "-u", help="User ID that owns the job"),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Spawn a job and print its id."""
    fields = dict(
        agent=agent,
        acceptance_criteria=ac,
        executor=executor,
        repo=repo,
        model=model,
        effort=effort,
        timeout_minutes=timeout_minutes,
        max_attempts=max_attempts,
    )
    with _daemon_errors():
        job = DaemonClient(host, port, token).create_job(
            user_id, prompt, **{k: v for k, v in fields.items() if v is not None}
        )
    console.print(job["job_id"])


@job_app.command("list")
def job_list(
    state: Optional[str] = typer.Option(None, "--state", help="Job state, or stuck/active/resolved/open"),
    limit: Optional[int] = typer.Option(None, "--limit", help="Maximum jobs to return (0 = all)"),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """List jobs, newest first."""
    from rich.table import Table

    with _daemon_errors():
        jobs = DaemonClient(host, port, token).list_jobs(state, limit)
    if not jobs:
        console.print("No jobs")
        return

    table = Table(show_header=True, header_style="bold")
    table.add_column("ID", style="cyan")
    table.add_column("State")
    table.add_column("Agent")
    table.add_column("Prompt")
    for j in jobs:
        table.add_row(_cell(j["job_id"]), _cell(j["state"]), _cell(j.get("agent") or ""), _cell(j["prompt"]))
    console.print(table)


@job_app.command("get")
def job_get(
    job_id: str = typer.Argument(help="Job ID"),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Show job details."""
    with _daemon_errors():
        data = DaemonClient(host, port, token).get_job(job_id)

    console.print(f"[bold]{_cell(data['job_id'])}[/bold]")
    console.print(f"  state:    {_cell(data['state'])}")
    console.print(f"  agent:    {_cell(data.get('agent') or '-')}")
    console.print(f"  prompt:   {_cell(data['prompt'])}")
    console.print(f"  attempts: {data['verify_attempts']}/{data['max_attempts']}")
    if data.get("pending_question"):
        console.print(f"  question: {_cell(data['pending_question'])}")
    if data.get("result"):
        console.print(f"  result:   {_cell(json.dumps(data['result'], ensure_ascii=False))}")
    if data.get("error"):
        console.print(f"  error:    [red]{_cell(data['error'])}[/red]")


@job_app.command("cancel")
def job_cancel(
    job_id: str = typer.Argument(help="Job ID"),
    reason: Optional[str] = typer.Option(None, "--reason", help="Cancellation reason"),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Cancel a job."""
    with _daemon_errors():
        DaemonClient(host, port, token).cancel_job(job_id, reason)
    console.print(f"[green]✓[/green] Cancelled job [cyan]{_cell(job_id)}[/cyan]")


@session_app.command("set-primary")
def session_set_primary(
    session_id: str = typer.Argument(help="Session ID to mark as primary"),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Mark a session as the user's primary for its agent."""
    with _daemon_errors():
        DaemonClient(host, port, token).set_primary_session(session_id)
    console.print(f"[green]✓[/green] Session [cyan]{session_id}[/cyan] is now primary")


@session_app.command("clear-primary")
def session_clear_primary(
    user_id: str = typer.Option("web-anonymous", "--user", "-u", help="User ID"),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Remove the primary flag from any of the user's sessions."""
    with _daemon_errors():
        DaemonClient(host, port, token).clear_primary_session(user_id)
    console.print(f"[green]✓[/green] Cleared primary for user [cyan]{user_id}[/cyan]")


@session_app.command("list")
def session_list(
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """List all daemon sessions, indicating which one is primary."""
    from rich.table import Table

    with _daemon_errors():
        sessions = DaemonClient(host, port, token).list_sessions()
    if not sessions:
        console.print("No sessions")
        return

    table = Table(show_header=True, header_style="bold")
    table.add_column("Primary", justify="center")
    table.add_column("ID", style="cyan")
    table.add_column("Title")
    table.add_column("State")
    for s in sessions:
        primary = "★" if s.get("is_primary") else ""
        table.add_row(primary, s["id"], s.get("title") or "", s.get("state", ""))
    console.print(table)


def _parse_every_to_cron(every: str) -> str:
    """Convert --every shorthand (e.g., '2h', '30m', '1d') to cron expression."""
    m = re.match(r"^(\d+)([mhd])$", every.strip())
    if not m:
        raise typer.BadParameter(f"Invalid --every format '{every}'. Use e.g. 30m, 2h, 1d")
    value, unit = int(m.group(1)), m.group(2)
    if unit == "m":
        if value < 1 or value > 59:
            raise typer.BadParameter("Minutes must be 1-59")
        return f"*/{value} * * * *"
    elif unit == "h":
        if value < 1 or value > 23:
            raise typer.BadParameter("Hours must be 1-23")
        return f"0 */{value} * * *"
    else:  # d
        if value != 1:
            raise typer.BadParameter("Only --every 1d is supported (use --cron for other day intervals)")
        return "0 0 * * *"


@schedule_app.command("list")
def schedule_list(
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """List all schedules."""
    from rich.table import Table

    with _daemon_errors():
        schedules = DaemonClient(host, port, token).list_schedules()
    if not schedules:
        console.print("No schedules configured")
        return

    table = Table(title="Schedules")
    table.add_column("ID", style="cyan")
    table.add_column("Type")
    table.add_column("Schedule")
    table.add_column("Enabled")
    table.add_column("Next Run")
    table.add_column("Last Status")

    for s in schedules:
        sched_str = s.get("cron_expr") or s.get("run_at") or ""
        enabled = "[green]yes[/green]" if s.get("enabled") else "[red]no[/red]"
        status = s.get("last_status") or "-"
        if status in ("error", "no_action"):
            status = f"[red]{status}[/red]"
        elif status == "success":
            status = f"[green]{status}[/green]"
        next_run = s.get("next_run") or "-"
        table.add_row(s["id"], s["schedule_type"], sched_str, enabled, next_run, status)

    console.print(table)


@schedule_app.command("add")
def schedule_add(
    schedule_id: str = typer.Argument(help="Unique schedule name"),
    prompt: str = typer.Option(..., "--prompt", "-p", help="Prompt to send"),
    cron: Optional[str] = typer.Option(None, "--cron", help="Cron expression (5 fields)"),
    at: Optional[str] = typer.Option(None, "--at", help="ISO datetime for one-off task"),
    every: Optional[str] = typer.Option(None, "--every", help="Simple interval (e.g., 30m, 2h, 1d)"),
    tz: str = typer.Option("UTC", "--timezone", "--tz", help="IANA timezone"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model override for this schedule"),
    no_inject_history: bool = typer.Option(
        False, "--no-inject-history", help="Don't inject result into user chat sessions"
    ),
    target_session: Optional[str] = typer.Option(
        None,
        "--target-session",
        help="Where the inject_history turn lands: primary, originating, none, name:<n>, or <session_id>",
    ),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Add a new schedule."""
    spec_count = sum(1 for x in (cron, at, every) if x is not None)
    if spec_count != 1:
        console.print("[red]Specify exactly one of --cron, --at, or --every[/red]")
        raise typer.Exit(1)

    if every:
        cron = _parse_every_to_cron(every)

    body = {
        "id": schedule_id,
        "prompt": prompt,
        "schedule_type": "once" if at else "cron",
        "timezone": tz,
        "inject_history": not no_inject_history,
    }
    if cron:
        body["cron_expr"] = cron
    if at:
        body["run_at"] = at
    if model:
        body["model"] = model
    if target_session:
        body["target_session"] = target_session

    with _daemon_errors():
        data = DaemonClient(host, port, token).create_schedule(**body)
    console.print(f"[green]✓[/green] Schedule [cyan]{schedule_id}[/cyan] created")
    if data.get("next_run"):
        console.print(f"  next run: {data['next_run']}")


@schedule_app.command("cleanup")
def schedule_cleanup(
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Remove all orphaned one-off schedules (disabled, already fired)."""
    with _daemon_errors():
        data = DaemonClient(host, port, token).cleanup_schedules()
    removed = data.get("removed", [])
    if not removed:
        console.print("Nothing to clean up")
        return
    for sid in removed:
        console.print(f"  removed: [cyan]{sid}[/cyan]")
    console.print(f"[green]✓[/green] Cleaned up {len(removed)} orphaned schedule(s)")


@schedule_app.command("remove")
def schedule_remove(
    schedule_id: str = typer.Argument(help="Schedule ID to remove"),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Remove a schedule."""
    with _daemon_errors():
        DaemonClient(host, port, token).delete_schedule(schedule_id)
    console.print(f"[green]✓[/green] Schedule [cyan]{schedule_id}[/cyan] removed")


@schedule_app.command("enable")
def schedule_enable(
    schedule_id: str = typer.Argument(help="Schedule ID"),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Enable a schedule."""
    with _daemon_errors():
        DaemonClient(host, port, token).enable_schedule(schedule_id)
    console.print(f"[green]✓[/green] Schedule [cyan]{schedule_id}[/cyan] enabled")


@schedule_app.command("disable")
def schedule_disable(
    schedule_id: str = typer.Argument(help="Schedule ID"),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Disable a schedule."""
    with _daemon_errors():
        DaemonClient(host, port, token).disable_schedule(schedule_id)
    console.print(f"[green]✓[/green] Schedule [cyan]{schedule_id}[/cyan] disabled")


@schedule_app.command("run")
def schedule_run(
    schedule_id: str = typer.Argument(help="Schedule ID to trigger now"),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Trigger a schedule immediately."""
    with _daemon_errors():
        DaemonClient(host, port, token).run_schedule(schedule_id)
    console.print(f"[green]✓[/green] Schedule [cyan]{schedule_id}[/cyan] triggered")


@schedule_app.command("show")
def schedule_show(
    schedule_id: str = typer.Argument(help="Schedule ID"),
    host: Optional[str] = HOST_OPTION,
    port: Optional[int] = PORT_OPTION,
    token: Optional[str] = TOKEN_OPTION,
):
    """Show schedule details."""
    with _daemon_errors():
        data = DaemonClient(host, port, token).get_schedule(schedule_id)

    console.print(f"[bold]{data['id']}[/bold]")
    console.print(f"  agent:    {escape(data['agent'])}")
    console.print(f"  prompt:   {escape(data['prompt'])}")
    console.print(f"  type:     {data['schedule_type']}")
    if data.get("cron_expr"):
        console.print(f"  cron:     {escape(data['cron_expr'])}")
    if data.get("run_at"):
        console.print(f"  run at:   {data['run_at']}")
    console.print(f"  timezone: {data['timezone']}")
    console.print(f"  enabled:  {'[green]yes[/green]' if data['enabled'] else '[red]no[/red]'}")
    console.print(f"  next run: {data.get('next_run') or '-'}")
    console.print(f"  last run: {data.get('last_run') or '-'}")
    if data.get("notify"):
        console.print(f"  notify:   {escape(', '.join(data['notify']))}")
    if data.get("notify_tool"):
        console.print("  notify_tool: [green]yes[/green]")
    if data.get("last_status"):
        console.print(f"  status:   {escape(data['last_status'])}")
    if data.get("last_error"):
        console.print(f"  error:    [red]{escape(data['last_error'])}[/red]")


token_app = typer.Typer(help="Manage API authentication tokens")
daemon_app.add_typer(token_app, name="token")


def _get_tokens_path(config_path: Optional[Path] = None) -> Path:
    """Resolve the daemon's token storage from its config so the CLI writes
    where the daemon reads. Previously the CLI always used the XDG default,
    so a daemon with a custom `state_dir` never saw CLI-created tokens.
    Falls back to the default state dir when no daemon config exists yet.
    """
    from tsugite_daemon.auth import TOKENS_FILENAME
    from tsugite_daemon.config import load_daemon_config

    from tsugite.config import get_xdg_data_path

    try:
        state_dir = load_daemon_config(config_path).state_dir
    except ValueError:
        state_dir = get_xdg_data_path("daemon")
    return state_dir / TOKENS_FILENAME


_TOKEN_CONFIG_OPTION = typer.Option(
    None, "--config", "-c", help="Daemon config to resolve state_dir from (default: ~/.config/tsugite/daemon.yaml)"
)


@token_app.command("create")
def token_create(
    name: str = typer.Option("", "--name", "-n", help="Name for the token (for identification)"),
    config: Optional[Path] = _TOKEN_CONFIG_OPTION,
):
    """Create a new admin API token."""
    from tsugite_daemon.auth import TokenStore

    store = TokenStore(_get_tokens_path(config))
    t, raw = store.create_admin_token(name=name)
    print(raw)
    err = Console(stderr=True)
    err.print(f"  name:    {name or '(unnamed)'}")
    err.print(f"  prefix:  {t.prefix}")
    err.print(f"  created: {t.created_at}")
    err.print("[dim]Save this token — it cannot be retrieved later.[/dim]")


@token_app.command("list")
def token_list(config: Optional[Path] = _TOKEN_CONFIG_OPTION):
    """List all admin API tokens."""
    from tsugite_daemon.auth import TokenStore

    store = TokenStore(_get_tokens_path(config))
    tokens = store.list_admin_tokens()
    if not tokens:
        console.print("[dim]No tokens configured.[/dim]")
        return
    for t in tokens:
        name = t.identity.removeprefix("admin:")
        console.print(f"  {t.prefix}...  [bold]{name or '(unnamed)'}[/bold]  created: {t.created_at}")


@token_app.command("revoke")
def token_revoke(
    name_or_prefix: str = typer.Argument(help="Token name or prefix to revoke"),
    config: Optional[Path] = _TOKEN_CONFIG_OPTION,
):
    """Revoke an admin API token."""
    from tsugite_daemon.auth import TokenStore

    store = TokenStore(_get_tokens_path(config))
    if store.revoke_admin_token(name_or_prefix):
        console.print(f"[green]Token '{name_or_prefix}' revoked.[/green]")
    else:
        console.print(f"[red]No token found matching '{name_or_prefix}'.[/red]")
        raise typer.Exit(1)


def _reexec(start_cwd: str) -> None:
    """Replace this process with a fresh daemon; exec discards buffered log records, so flush first."""
    console.print("[cyan]Restarting daemon...[/cyan]")
    os.chdir(start_cwd)
    logging.shutdown()
    os.execv(sys.executable, [sys.executable, *sys.argv])


@daemon_app.callback(invoke_without_command=True)
def daemon_main(
    ctx: typer.Context,
    config: Optional[Path] = typer.Option(
        None, "--config", "-c", help="Path to daemon config (default: ~/.config/tsugite/daemon.yaml)"
    ),
    log_file: Optional[Path] = typer.Option(None, "--log-file", help="Log to file (overrides config)"),
    log_level: Optional[str] = typer.Option(None, "--log-level", help="Log level (overrides config)"),
    log_to_console: Optional[bool] = typer.Option(
        None, "--log-to-console/--no-console-log", help="Log to stderr (default: true)"
    ),
):
    """Start tsugite daemon for Discord/Telegram bots."""
    if ctx.invoked_subcommand is not None:
        return

    import asyncio

    try:
        from tsugite_daemon.gateway import run_daemon
    except ModuleNotFoundError as e:
        console.print(
            "[red]The daemon battery is not installed.[/red] "
            "Install it with: [cyan]pip install tsugite-cli[daemon][/cyan]"
        )
        raise typer.Exit(1) from e

    overrides = {}
    if log_file is not None:
        overrides["log_file"] = log_file
    if log_level is not None:
        overrides["log_level"] = log_level
    if log_to_console is not None:
        overrides["log_to_console"] = log_to_console

    restarting = False
    # Agent code execution chdirs the whole process around, so the cwd at exec
    # time is not necessarily the one the daemon was started from.
    start_cwd = os.getcwd()

    try:
        restarting = asyncio.run(run_daemon(config, config_overrides=overrides or None))
    except (KeyboardInterrupt, SystemExit, RuntimeError):
        pass
    finally:
        console.print("\n[yellow]Daemon stopped[/yellow]")

    if restarting:
        _reexec(start_cwd)


__all__ = ["daemon_app"]
