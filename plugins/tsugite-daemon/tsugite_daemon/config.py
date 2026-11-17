"""Daemon configuration models."""

import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

from tsugite.constants import DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT


def _get_default_state_dir() -> Path:
    """Get the default state directory for daemon."""
    from tsugite.config import get_xdg_data_path

    return get_xdg_data_path("daemon")


class AutoCompactConfig(BaseModel):
    """Scheduled auto-compaction settings."""

    schedule: Optional[str] = None  # Cron expression, e.g. "0 0 * * *"
    min_turns: int = 1  # Skip if fewer turns since last compaction


class SandboxSettings(BaseModel):
    enabled: bool = False
    no_network: bool = False
    allow_domains: List[str] = Field(default_factory=list)
    extra_ro_binds: List[Path] = Field(default_factory=list)
    extra_rw_binds: List[Path] = Field(default_factory=list)
    pass_env: List[str] = Field(default_factory=list)


class RuntimeDefaults(BaseModel):
    """The daemon's resolved default runtime settings.

    Assembled from the `default_*` keys on DaemonConfig. Sessions override these
    individually; see SessionStore's per-session override fields.
    """

    workspace_dir: Path
    agent_file: str
    context_limit: Optional[int] = None  # Explicit override; auto-detected from model if unset
    model: Optional[str] = None
    compaction_model: Optional[str | List[str]] = None
    max_turns: Optional[int] = None
    timezone: str = ""  # IANA timezone for display (e.g. "America/Chicago")
    auto_compact: Optional[AutoCompactConfig] = None
    sandbox: Optional[SandboxSettings] = None
    topic_nudge_after_turns: int = 3


class DiscordBotConfig(BaseModel):
    """Configuration for a single Discord bot."""

    name: str
    token_secret: Optional[str] = None  # Resolved via tsugite.secrets.get_backend().get()
    token_file: Optional[Path] = None  # File path containing the token
    command_prefix: str = "!"
    guild_id: Optional[str] = None  # Sync app commands to this guild only (instant; good for dev)
    dm_policy: Literal["allowlist", "open"] = "allowlist"
    allow_from: List[str] = Field(default_factory=list)
    # Route name for DMs. Each Discord user's DMs land in their own session tagged
    # metadata.dm_route == this value. Channels and threads stay shared.
    # Set to "" to fall back to the user's default-interactive session.
    session_name: str = "discord"

    @model_validator(mode="after")
    def _validate_session_name(self):
        if self.session_name:
            from tsugite_daemon.session_store import validate_alias

            validate_alias(self.session_name)
        return self

    @model_validator(mode="after")
    def _validate_token_source(self):
        has_secret = self.token_secret is not None
        has_file = self.token_file is not None
        if has_secret == has_file:
            raise ValueError(f"DiscordBotConfig {self.name!r}: must set exactly one of token_secret, token_file")
        return self

    def resolve_token(self) -> str:
        """Resolve the bot token from its configured source.

        Called by the Discord adapter at bot start, after the secrets backend
        has been configured by `configure_from_daemon()`.
        """
        if self.token_secret is not None:
            from tsugite.secrets import get_backend

            value = get_backend().get(self.token_secret)
            if value is None:
                raise RuntimeError(
                    f"Discord bot {self.name!r}: secret {self.token_secret!r} not found in secrets backend"
                )
            return value
        if self.token_file is not None:
            return self.token_file.expanduser().read_text(encoding="utf-8").strip()
        raise RuntimeError(f"Discord bot {self.name!r}: no token source configured")


class NotificationChannelConfig(BaseModel):
    """Configuration for a notification channel (discord DM or webhook)."""

    type: Literal["discord", "webhook", "web-push"]
    # Discord fields
    user_id: Optional[str] = None
    bot: Optional[str] = None
    # Webhook fields
    url: Optional[str] = None
    method: str = "POST"
    headers: Dict[str, str] = Field(default_factory=dict)
    body_template: Optional[str] = None

    @model_validator(mode="after")
    def _validate_required_fields(self):
        if self.type == "discord":
            if not self.user_id or not self.bot:
                raise ValueError("Discord notification channels require 'user_id' and 'bot'")
        elif self.type == "webhook":
            if not self.url:
                raise ValueError("Webhook notification channels require 'url'")
        # web-push has no required fields. Subscriptions are managed via the API.
        return self


class HTTPConfig(BaseModel):
    """Configuration for the HTTP API server.

    image_max_edge / image_quality tune the browser-side re-encode the composer
    applies to photos before upload (downscale longest edge, re-encode JPEG).
    Served to the frontend via /api/health; read at page load, so a change takes
    effect on the next daemon (re)start, not via reload-config.
    """

    enabled: bool = False
    host: str = DEFAULT_DAEMON_HOST
    port: int = DEFAULT_DAEMON_PORT
    max_workspace_file_size: int = 1024 * 1024  # 1MB
    image_max_edge: int = 1568  # longest-edge px cap; the API downscales past this anyway
    image_quality: float = 0.85  # JPEG quality for the client re-encode (0..1)


class SchedulerSettings(BaseModel):
    max_scheduled_agent_runs_per_day: Optional[int] = Field(default=None, ge=1)


class PoolConfig(BaseModel):
    """A named cap on concurrently active Jobs."""

    max: int = Field(ge=1)
    # Waiting jobs allowed while the pool is full; None is unbounded, 0 rejects when full.
    queue_max: Optional[int] = Field(default=None, ge=0)


class DaemonConfig(BaseModel):
    """Main daemon configuration."""

    state_dir: Path = Field(default_factory=_get_default_state_dir)
    log_level: str = "info"
    log_file: Optional[Path] = None
    log_to_console: bool = True

    default_workspace_dir: Path
    default_agent_file: str = "default"
    default_model: Optional[str] = None
    default_compaction_model: Optional[str | List[str]] = None
    default_context_limit: Optional[int] = None
    default_max_turns: Optional[int] = None
    timezone: str = ""
    auto_compact: Optional[AutoCompactConfig] = None
    topic_nudge_after_turns: int = 3
    scheduler: SchedulerSettings = Field(default_factory=SchedulerSettings)

    discord_bots: List[DiscordBotConfig] = Field(default_factory=list)
    http: Optional[HTTPConfig] = None
    notification_channels: Dict[str, NotificationChannelConfig] = Field(default_factory=dict)
    identity_links: Dict[str, List[str]] = Field(default_factory=dict)
    plugins: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    sandbox: Optional[SandboxSettings] = None
    pools: Dict[str, PoolConfig] = Field(default_factory=dict)

    @property
    def runtime(self) -> RuntimeDefaults:
        """The default runtime settings a session starts from."""
        return RuntimeDefaults(
            workspace_dir=self.default_workspace_dir,
            agent_file=self.default_agent_file,
            context_limit=self.default_context_limit,
            model=self.default_model,
            compaction_model=self.default_compaction_model,
            max_turns=self.default_max_turns,
            timezone=self.timezone,
            auto_compact=self.auto_compact,
            sandbox=self.sandbox,
            topic_nudge_after_turns=self.topic_nudge_after_turns,
        )


def _expand_env_vars(data: dict, *keys: str) -> None:
    """Expand environment variables in the specified string-valued keys in-place."""
    for key in keys:
        if key in data and isinstance(data[key], str):
            data[key] = os.path.expandvars(data[key])


def _expand_paths(data: dict, *keys: str) -> None:
    """Expand user home directory in the specified path-valued keys in-place."""
    for key in keys:
        if key in data and data[key]:
            data[key] = Path(data[key]).expanduser()


def _expand_sandbox_binds(sandbox_data: dict) -> None:
    """Expand ${VAR} and ~ in sandbox bind-mount path lists in-place."""
    for key in ("extra_ro_binds", "extra_rw_binds"):
        binds = sandbox_data.get(key)
        if isinstance(binds, list):
            sandbox_data[key] = [str(Path(os.path.expandvars(p)).expanduser()) for p in binds]


def load_daemon_config(path: Optional[Path] = None) -> DaemonConfig:
    """Load daemon config from YAML.

    Args:
        path: Path to daemon config file. If None, uses default XDG location

    Returns:
        DaemonConfig instance

    Raises:
        ValueError: If config file not found or invalid
    """
    if path is None:
        from tsugite.config import get_xdg_config_path

        path = get_xdg_config_path("daemon.yaml")

    if not path.exists():
        raise ValueError(f"Daemon config not found: {path}")

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    for bot in data.get("discord_bots", []):
        if "token" in bot:
            raise ValueError(
                f"Discord bot {bot.get('name', '?')!r}: plaintext 'token:' is no longer supported. "
                "Use 'token_secret: <name>' (resolved via tsugite secrets store) "
                "or 'token_file: <path>' instead. "
                "Migrate with: tsu secrets set <name> (then update daemon.yaml)."
            )
        _expand_env_vars(bot, "token_file")
        _expand_paths(bot, "token_file")

    if isinstance(data.get("sandbox"), dict):
        _expand_sandbox_binds(data["sandbox"])

    if "agents" in data:
        raise ValueError(
            f"{path}: the daemon-level 'agents:' block is no longer supported. "
            "Hoist the single agent's keys to the top level: workspace_dir, agent_file, model, "
            "compaction_model, context_limit and max_turns become default_workspace_dir, "
            "default_agent_file, default_model, default_compaction_model, default_context_limit "
            "and default_max_turns; timezone, auto_compact and sandbox keep their names. "
            "scripts/migrate_daemon_agents.py in the tsugite repo does it for you."
        )

    for channel in data.get("notification_channels", {}).values():
        _expand_env_vars(channel, "url", "body_template")
        if "headers" in channel:
            channel["headers"] = {k: os.path.expandvars(v) for k, v in channel["headers"].items()}

    _expand_paths(data, "state_dir", "log_file", "default_workspace_dir")

    return DaemonConfig.model_validate(data)


def save_daemon_config(config: DaemonConfig, path: Optional[Path] = None) -> Path:
    """Save daemon config to YAML file.

    Args:
        config: DaemonConfig instance to save
        path: Path to save config. If None, uses default XDG location

    Returns:
        Path where config was saved
    """
    if path is None:
        from tsugite.config import get_xdg_write_path

        path = get_xdg_write_path("daemon.yaml")

    path.parent.mkdir(parents=True, exist_ok=True)

    # mode="json" ensures Path objects become strings
    config_data = config.model_dump(exclude_none=True, mode="json")

    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_data, f, default_flow_style=False, sort_keys=False)

    return path
