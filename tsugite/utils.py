"""Common utilities for Tsugite."""

import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import html2text
import yaml

from tsugite.config import load_config


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so a reader never sees a partial file.

    Writes a sibling temp file (same directory, so the rename stays on one
    filesystem) and atomically replaces the target. A failure discards the temp
    and leaves any existing file untouched, rather than truncating it in place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def convert_html_to_markdown(html: str) -> str:
    """Convert HTML to markdown using html2text.

    Args:
        html: HTML string to convert

    Returns:
        Markdown-formatted string
    """
    h = html2text.HTML2Text()
    h.ignore_links = False
    h.ignore_images = False
    h.body_width = 0
    return h.handle(html)


_GLOB_CHARS = frozenset("*?[")


def has_glob_chars(s: str) -> bool:
    """Return True if s contains any shell glob metacharacter (`*`, `?`, `[`)."""
    return any(c in _GLOB_CHARS for c in s)


def parse_yaml_frontmatter(content: str, label: str = "content") -> Tuple[Dict[str, Any], str]:
    """Parse YAML frontmatter from markdown content.

    Args:
        content: Markdown content with YAML frontmatter, optionally after a `#!` line
        label: Description of content type for error messages

    Returns:
        Tuple of (metadata dict, markdown content)

    Raises:
        ValueError: If frontmatter is missing or invalid
    """
    if content.startswith("#!"):
        content = content.partition("\n")[2]

    if not content.startswith("---"):
        raise ValueError(f"{label} must start with YAML frontmatter")

    parts = content.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"Invalid YAML frontmatter format in {label.lower()}")

    try:
        metadata = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML frontmatter in {label.lower()}: {e}") from e

    markdown_content = parts[2].strip()
    return metadata, markdown_content


def execute_shell_command(
    command: str,
    timeout: int = 30,
    shell: bool = True,
    cwd: "str | Path | None" = None,
    env: "dict[str, str] | None" = None,
) -> str:
    """Execute a shell command and return its output.

    Args:
        command: Shell command to execute
        timeout: Maximum execution time in seconds
        shell: Whether to use shell execution
        cwd: Directory to run in. Defaults to the bound workspace ContextVar,
            else the process cwd.
        env: Extra environment variables for the child process, merged on top of
            os.environ and the `non_interactive_env` config defaults.

    Returns:
        Command output including stdout, stderr, and exit code

    Raises:
        TimeoutError: If the command exceeds `timeout`
        RuntimeError: If command execution fails
    """
    if cwd is None:
        # Deferred import: tsugite.cli.helpers imports from tsugite.utils.
        from tsugite.cli.helpers import get_workspace_dir

        cwd = get_workspace_dir()
    resolved_cwd = str(cwd) if cwd is not None else None

    # Deferred import: tsugite.agent_runner.helpers imports from tsugite.utils.
    from tsugite.agent_runner.helpers import get_agent_env

    subprocess_env = {**os.environ, **load_config().resolved_non_interactive_env(), **get_agent_env(), **(env or {})}

    try:
        args = command if shell else shlex.split(command)
        result = subprocess.run(
            args,
            shell=shell,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
            cwd=resolved_cwd,
            env=subprocess_env,
        )

        output = "\n".join(part for part in (result.stdout, result.stderr) if part)
        if result.returncode != 0:
            output += f"\n[Exit code: {result.returncode}]"

        from tsugite.secrets.registry import get_registry

        return get_registry().mask(output) or "[No output]"

    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"Command timed out after {timeout}s") from exc
    except Exception as e:
        raise RuntimeError(f"Command execution failed: {e}") from e


def is_interactive() -> bool:
    """Check if running in an interactive terminal (TTY).

    Returns:
        True if running in an interactive terminal, False otherwise
    """
    return sys.stdin.isatty()


def has_stdin_data() -> bool:
    """Check if stdin has data available (pipe or redirect).

    Returns:
        True if stdin has data, False if interactive terminal or no data
    """
    import select

    if sys.stdin.isatty():
        return False

    ready, _, _ = select.select([sys.stdin], [], [], 0.0)
    return bool(ready)


def read_stdin() -> str:
    """Read all data from stdin.

    Returns:
        Content from stdin as string
    """
    return sys.stdin.read()


def should_use_plain_output() -> bool:
    """Detect if plain output mode should be used (no panels/boxes).

    Plain output is used when:
    - NO_COLOR environment variable is set
    - stdout is not a TTY (output is piped/redirected)

    Returns:
        True if plain output should be used, False otherwise
    """
    return bool(os.environ.get("NO_COLOR")) or not sys.stdout.isatty()


def ensure_file_exists(path: Path, context: str = "File") -> Path:
    """Ensure a file exists and return its resolved path.

    Args:
        path: Path to validate
        context: Context for error message (e.g., "Agent file", "Config file")

    Returns:
        Resolved absolute path

    Raises:
        ValueError: If path doesn't exist or is not a file
    """
    if not path.exists():
        raise ValueError(f"{context} not found: {path}")
    if not path.is_file():
        raise ValueError(f"{context} is not a file: {path}")
    return path.resolve()


def format_file_size(byte_count: int) -> str:
    """Format a byte count as a human-readable size string."""
    if byte_count < 1024:
        return f"{byte_count} bytes"
    elif byte_count < 1024 * 1024:
        return f"{byte_count / 1024:.1f} KB"
    else:
        return f"{byte_count / (1024 * 1024):.1f} MB"


def resolve_attachments(attachment_refs: List[str], refresh_cache: bool = False) -> List["Attachment"]:
    """Resolve attachment references to their content using handler system.

    Args:
        attachment_refs: List of attachment aliases
        refresh_cache: If True, bypass cache and re-fetch content

    Returns:
        List of Attachment objects

    Raises:
        ValueError: If an attachment cannot be resolved
    """
    from tsugite.attachments import get_attachment, get_handler
    from tsugite.attachments.base import Attachment, AttachmentContentType
    from tsugite.cache import get_cached_content, save_to_cache

    def as_text(name: str, text: str) -> Attachment:
        return Attachment(
            name=name,
            content=text,
            content_type=AttachmentContentType.TEXT,
            mime_type="text/plain",
            source_url=None,
        )

    resolved = []

    for ref in attachment_refs:
        # Get attachment from registry
        result = get_attachment(ref)
        handler = None

        # If not in registry, try to find a handler that can handle it directly
        if result is None:
            try:
                handler = get_handler(ref)
                # Handler found, use ref as source
                source = ref
                content = None
            except ValueError:
                # No handler found either
                raise ValueError(f"Attachment not found: '{ref}'")
        else:
            source, content = result

        # If inline content, use it directly as text attachment
        if content is not None:
            resolved.append(as_text(ref, content))
            continue

        # For file/URL references, check cache first (for text attachments only)
        if not refresh_cache:
            cached = get_cached_content(source)
            if cached:
                resolved.append(as_text(ref, cached))
                continue

        # Fetch content via handler
        try:
            if handler is None:
                handler = get_handler(source)

            # Check if handler supports multiple attachments (like AutoContextHandler)
            if hasattr(handler, "fetch_multiple"):
                # Fetch multiple attachments and add all to resolved list
                multiple_attachments = handler.fetch_multiple(source)
                for attachment in multiple_attachments:
                    # Cache text content
                    if attachment.content_type == AttachmentContentType.TEXT and attachment.content:
                        cache_key = f"{source}:{attachment.name}"
                        save_to_cache(cache_key, attachment.content)
                    resolved.append(attachment)
            else:
                # Single attachment - use normal fetch (returns Attachment object)
                fetched_attachment = handler.fetch(source)

                # Cache text content only (binary attachments with URLs don't need caching)
                if fetched_attachment.content_type == AttachmentContentType.TEXT and fetched_attachment.content:
                    save_to_cache(source, fetched_attachment.content)

                resolved.append(fetched_attachment)
        except Exception as e:
            raise ValueError(f"Failed to fetch attachment '{ref}' from {source}: {e}") from e

    return resolved


def expand_file_references(prompt: str, base_dir: Path) -> Tuple[str, List["Attachment"]]:
    """Expand @filename references in prompt by reading file contents.

    Finds patterns like @filename or @"path with spaces.txt", reads their contents,
    and returns them as Attachment objects. @filename:40:100 reads lines 40-100 and
    @filename:N reads one line. The @filename references in the prompt are replaced
    with just the filename (without @).

    Args:
        prompt: User prompt potentially containing @filename references
        base_dir: Base directory to resolve relative paths from

    Returns:
        Tuple of (updated_prompt, list_of_file_attachments)

    Raises:
        ValueError: If a referenced file cannot be read

    Examples:
        >>> expand_file_references("Analyze @test.py", Path("/tmp"))
        ("Analyze test.py", [Attachment(...)])
    """
    from tsugite.attachments.base import Attachment, AttachmentContentType

    # Pattern matches @filename or @"quoted filename"
    # Group 1: quoted path, Group 2: line range after the closing quote, Group 3: unquoted path
    # Unquoted paths must start with valid filename characters (not special symbols like #, $, etc.)
    pattern = r'@(?:"([^"]+)"((?::-?\d+){1,2}(?![\w-]))?|([a-zA-Z0-9_./\-][^\s]*))'

    file_attachments = []

    def collect_file_ref(match: re.Match) -> str:
        filename = match.group(1) or match.group(3)
        suffix = match.group(2) or ""
        reference = filename + suffix

        line_range = None
        if suffix:
            numbers = [int(n) for n in suffix[1:].split(":")]
            line_range = (numbers[0], numbers[-1])
        else:
            range_match = re.fullmatch(r"(.+?):(-?\d+)(?::(-?\d+))?", filename)
            if range_match and not (base_dir / filename).exists():
                filename, start, end = range_match.groups()
                line_range = (int(start), int(end or start))
        file_path = base_dir / filename

        # Check if file exists and is readable
        if not file_path.exists():
            raise ValueError(f"File not found: {filename}")

        if not file_path.is_file():
            raise ValueError(f"Path is not a file: {filename}")

        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"File is not a text file or has encoding issues: {filename}") from exc
        except PermissionError as exc:
            raise ValueError(f"Permission denied reading file: {filename}") from exc
        except Exception as e:
            raise ValueError(f"Failed to read file {filename}: {e}") from e

        name = filename
        if line_range:
            start, end = line_range
            lines = re.findall(r"[^\n]*\n|[^\n]+", content)
            if not 1 <= start <= end <= len(lines):
                raise ValueError(f"Line range {start}-{end} is out of range for {filename} ({len(lines)} lines)")
            content = "".join(lines[start - 1 : end])
            name = f"{filename}:{start}-{end}"

        # Store as Attachment object
        file_attachments.append(
            Attachment(
                name=name,
                content=content,
                content_type=AttachmentContentType.TEXT,
                mime_type="text/plain",
            )
        )

        # Replace @filename with just the filename in the prompt
        return reference

    # Replace all @filename references and collect contents as Attachments
    updated_prompt = re.sub(pattern, collect_file_ref, prompt)

    return updated_prompt, file_attachments
