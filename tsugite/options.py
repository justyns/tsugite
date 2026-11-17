"""Option dataclasses for bundling related parameters."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import typer


def _resolve_bind_paths(flag: str, paths: Optional[List[str]]) -> List[Path]:
    resolved = []
    for p in paths or []:
        try:
            # Path("./~") normalizes to "~" before expanduser sees it.
            path = Path(p).expanduser() if p.startswith("~") else Path(p)
            resolved.append(path.resolve())
        except RuntimeError as e:
            raise typer.BadParameter(f"{p}: {e}", param_hint=flag) from e
    return resolved


@dataclass
class UIOptions:
    """Controls output display and user interaction."""

    plain: bool = False
    headless: bool = False
    no_color: bool = False
    final_only: bool = False
    verbose: bool = False
    show_reasoning: bool = True
    non_interactive: bool = False
    log_json: bool = False


@dataclass
class ExecutionOptions:
    """Controls how the agent executes."""

    model_override: Optional[str] = None
    max_turns_override: Optional[int] = None
    reasoning_effort_override: Optional[str] = None
    debug: bool = False
    stream: bool = False
    dry_run: bool = False
    return_token_usage: bool = False
    sandbox: bool = False
    allow_domains: List[str] = field(default_factory=list)
    no_network: bool = False
    extra_ro_binds: List[Path] = field(default_factory=list)
    extra_rw_binds: List[Path] = field(default_factory=list)
    pass_env: List[str] = field(default_factory=list)

    @classmethod
    def from_cli(
        cls,
        model: Optional[str] = None,
        debug: bool = False,
        stream: bool = False,
        dry_run: bool = False,
        sandbox: bool = False,
        no_sandbox: bool = False,
        allow_domain: Optional[List[str]] = None,
        no_network: bool = False,
        ro_bind: Optional[List[str]] = None,
        rw_bind: Optional[List[str]] = None,
        pass_env: Optional[List[str]] = None,
    ) -> "ExecutionOptions":
        return cls(
            model_override=model,
            debug=debug,
            stream=stream,
            dry_run=dry_run,
            sandbox=sandbox and not no_sandbox,
            allow_domains=list(allow_domain) if allow_domain else [],
            no_network=no_network,
            extra_ro_binds=_resolve_bind_paths("--ro-bind", ro_bind),
            extra_rw_binds=_resolve_bind_paths("--rw-bind", rw_bind),
            pass_env=list(pass_env) if pass_env else [],
        )


@dataclass
class HistoryOptions:
    """Controls conversation history."""

    enabled: bool = True
    continue_id: Optional[str] = None
    storage_dir: Optional[Path] = None
    max_turns: int = 50

    @classmethod
    def from_cli(
        cls,
        no_history: bool = False,
        continue_conversation: bool = False,
        conversation_id: Optional[str] = None,
        history_dir: Optional[str] = None,
        max_turns: int = 50,
    ) -> "HistoryOptions":
        return cls(
            enabled=not no_history,
            continue_id=conversation_id if continue_conversation else None,
            storage_dir=Path(history_dir) if history_dir else None,
            max_turns=max_turns,
        )


@dataclass
class AttachmentOptions:
    """Controls file attachments."""

    sources: List[str] = field(default_factory=list)
    refresh_cache: bool = False
    auto_context: Optional[bool] = None
