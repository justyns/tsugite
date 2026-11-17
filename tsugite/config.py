"""Tsugite configuration management."""

import json
import os
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator

# XDG Base Directory utilities


def get_xdg_config_path(filename: str) -> Path:
    """Get XDG-compliant config file path.

    Checks locations in order of precedence:
    1. $XDG_CONFIG_HOME/tsugite/{filename} (if XDG_CONFIG_HOME is set)
    2. ~/.config/tsugite/{filename} (XDG default)

    Returns the first existing file, or the preferred location for new files.

    Args:
        filename: Name of the config file (e.g., "config.json", "daemon.yaml")

    Returns:
        Path to config file
    """
    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    if xdg_config:
        xdg_path = Path(xdg_config) / "tsugite" / filename
        if xdg_path.exists():
            return xdg_path

    default_path = Path.home() / ".config" / "tsugite" / filename
    if default_path.exists():
        return default_path

    if xdg_config:
        return Path(xdg_config) / "tsugite" / filename
    return default_path


def get_xdg_write_path(filename: str) -> Path:
    """Get config path for writing operations.

    Uses XDG location ($XDG_CONFIG_HOME or ~/.config).

    Args:
        filename: Name of the config file

    Returns:
        Path where config should be written
    """
    return get_xdg_config_dir(filename)


def get_xdg_config_dir(subdir: str = "") -> Path:
    """Get XDG-compliant config directory path.

    Uses XDG Base Directory specification for config:
    - $XDG_CONFIG_HOME/tsugite/{subdir} (if XDG_CONFIG_HOME is set)
    - ~/.config/tsugite/{subdir} (XDG default)

    Args:
        subdir: Optional subdirectory within tsugite config (e.g., "skills")

    Returns:
        Path to config directory
    """
    xdg_base = os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))
    path = Path(xdg_base) / "tsugite"
    if subdir:
        path = path / subdir
    return path


def get_xdg_cache_path(subdir: str = "") -> Path:
    """Get XDG-compliant cache directory path.

    Uses XDG Base Directory specification for cache:
    - $XDG_CACHE_HOME/tsugite/{subdir} (if XDG_CACHE_HOME is set)
    - ~/.cache/tsugite/{subdir} (XDG default)

    Args:
        subdir: Optional subdirectory within tsugite cache (e.g., "attachments")

    Returns:
        Path to cache directory
    """
    xdg_base = os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
    path = Path(xdg_base) / "tsugite"
    if subdir:
        path = path / subdir
    return path


def get_xdg_data_path(subdir: str = "") -> Path:
    """Get XDG-compliant data directory path.

    Uses XDG Base Directory specification for data:
    - $XDG_DATA_HOME/tsugite/{subdir} (if XDG_DATA_HOME is set)
    - ~/.local/share/tsugite/{subdir} (XDG default)

    Args:
        subdir: Optional subdirectory within tsugite data (e.g., "history")

    Returns:
        Path to data directory
    """
    xdg_base = os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share"))
    path = Path(xdg_base) / "tsugite"
    if subdir:
        path = path / subdir
    return path


class SecretsConfig(BaseModel):
    """Secrets backend configuration. Extra fields are passed to the backend."""

    model_config = ConfigDict(extra="allow")

    provider: str = "env"


class BackendConfig(BaseModel):
    """Selects a swappable backend by name; extra fields pass through to it."""

    model_config = ConfigDict(extra="allow")

    backend: str


class HistoryConfig(BackendConfig):
    backend: str = "sqlite"


class SandboxSettings(BackendConfig):
    backend: str = "hozo"


class ExecutorConfig(BackendConfig):
    backend: str = "subprocess"


class EgressFilterConfig(BaseModel):
    """Sensitive strings that agent HTTP requests may not contain (case-insensitive)."""

    mode: Literal["reject", "warn", "off"] = "reject"
    strings: List[Annotated[str, StringConstraints(min_length=1)]] = Field(default_factory=list)


ModelAlias = Union[str, Annotated[List[str], Field(min_length=1)]]

NON_INTERACTIVE_ENV = {
    "PAGER": "cat",
    "MANPAGER": "cat",
    "GIT_PAGER": "cat",
    "LESS": "-R",
    "PIP_PROGRESS_BAR": "off",
    "TQDM_DISABLE": "1",
    "NO_COLOR": "1",
    "GIT_TERMINAL_PROMPT": "0",
}


class Config(BaseModel):
    """Tsugite configuration."""

    model_config = ConfigDict(
        extra="allow",
        str_strip_whitespace=True,
    )

    default_model: Optional[str] = None
    model_aliases: Dict[str, ModelAlias] = Field(default_factory=dict)
    default_base_agent: Optional[str] = None
    default_workspace: Optional[str] = None
    history_enabled: bool = True
    history_dir: Optional[Path] = None
    auto_context_enabled: bool = True
    auto_context_files: List[str] = Field(default_factory=lambda: [".tsugite/CONTEXT.md", "AGENTS.md", "CLAUDE.md"])
    auto_context_include_global: bool = True
    skill_paths: List[str] = Field(default_factory=list)
    agent_paths: List[str] = Field(default_factory=list)
    skill_ttl_default: int = 10
    plugins: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    secrets: Optional[SecretsConfig] = None
    history: Optional[HistoryConfig] = None
    sandbox: Optional[SandboxSettings] = None
    executor: Optional[ExecutorConfig] = None
    user_agent: Optional[str] = None
    egress_filter: Optional[EgressFilterConfig] = None
    non_interactive_env: Optional[Dict[str, str]] = None

    @field_validator("non_interactive_env")
    @classmethod
    def _valid_environ_entries(cls, value):
        for key, val in (value or {}).items():
            if not key or "=" in key or "\0" in key or "\0" in val:
                raise ValueError(f"invalid environment variable entry: {key!r}")
        return value

    def resolved_non_interactive_env(self) -> Dict[str, str]:
        """`non_interactive_env` when set (`{}` disables the defaults), else `NON_INTERACTIVE_ENV`."""
        return NON_INTERACTIVE_ENV if self.non_interactive_env is None else self.non_interactive_env


def get_config_path() -> Path:
    return get_xdg_config_path("config.json")


def load_config(path: Optional[Path] = None) -> Config:
    """Load Tsugite configuration from JSON file.

    Args:
        path: Path to config.json file. If None, uses default path

    Returns:
        Config object with loaded settings. Returns default config if file doesn't exist.
    """
    if path is None:
        path = get_config_path()

    if not path.exists():
        return Config()

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Convert history_dir string to Path if present
        if "history_dir" in data and data["history_dir"]:
            data["history_dir"] = Path(data["history_dir"])

        # Use Pydantic's model_validate for validation and construction
        try:
            return Config.model_validate(data)
        except ValidationError as e:
            if not any(err["loc"][:1] == ("non_interactive_env",) for err in e.errors()):
                raise
            print(f"Warning: Ignoring invalid non_interactive_env in {path}: {e}")
            del data["non_interactive_env"]
        return Config.model_validate(data)

    except json.JSONDecodeError as e:
        print(f"Warning: Failed to parse config at {path}: {e}")
        return Config()
    except ValidationError as e:
        print(f"Warning: Failed to load config from {path}: {e}")
        return Config()
    except Exception as e:
        print(f"Warning: Failed to load config from {path}: {e}")
        return Config()


def save_config(config: Config, path: Optional[Path] = None) -> None:
    """Save Tsugite configuration to JSON file.

    Args:
        config: Config object to save
        path: Path to config.json file. If None, uses default path

    Raises:
        IOError: If file cannot be written
    """
    if path is None:
        path = get_config_path()

    path.parent.mkdir(parents=True, exist_ok=True)

    # Use Pydantic's model_dump to serialize, excluding None values for cleaner output
    config_data = config.model_dump(exclude_none=True, mode="json")

    # Convert Path to string for JSON serialization
    if "history_dir" in config_data and config_data["history_dir"]:
        config_data["history_dir"] = str(config_data["history_dir"])

    # Remove empty model_aliases dict for cleaner output
    if "model_aliases" in config_data and not config_data["model_aliases"]:
        del config_data["model_aliases"]

    with open(path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2)


def update_config(path: Optional[Path], updater: Callable[[Config], None]) -> None:
    """Load config, apply update function, and save.

    This is a generic helper for modifying configuration. Use with a lambda
    or function that modifies the config object in place.

    Args:
        path: Path to config.json file. If None, uses default path
        updater: Function that modifies the config object

    Examples:
        # Set default model
        update_config(None, lambda cfg: setattr(cfg, "default_model", "ollama:qwen2.5-coder:7b"))

        # Add model alias
        update_config(None, lambda cfg: cfg.model_aliases.update({"cheap": "openai:gpt-4o-mini"}))

    """
    config = load_config(path)
    updater(config)
    save_config(config, path)


def remove_model_alias(alias: str, path: Optional[Path] = None) -> bool:
    """Remove a model alias from configuration.

    Args:
        alias: Alias name to remove
        path: Path to config.json file. If None, uses default path

    Returns:
        True if alias was removed, False if it didn't exist
    """
    config = load_config(path)
    if alias in config.model_aliases:
        del config.model_aliases[alias]
        save_config(config, path)
        return True
    return False


def get_model_alias(alias: str, path: Optional[Path] = None) -> Optional[ModelAlias]:
    """Get the value of an alias: a model string or a list of them.

    Args:
        alias: Alias name to look up
        path: Path to config.json file. If None, uses default path

    Returns:
        Alias value if alias exists, None otherwise
    """
    config = load_config(path)
    return config.model_aliases.get(alias)
