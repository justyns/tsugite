"""Tsugite plugin: computer use tools that drive a virtual Linux desktop in a container."""

import json
import os
import secrets
import subprocess
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Optional

from tsugite.cli.helpers import resolve_workspace_path
from tsugite.config import load_config
from tsugite.tools import deny_when_sandboxed, tool

HELPER_SOURCE = (Path(__file__).parent / "atspi_helper.py").read_text()
READY_PROBE = ["bash", "-c", "xdpyinfo >/dev/null && : </dev/tcp/127.0.0.1/5900 && : </dev/tcp/127.0.0.1/6080"]
DEFAULT_IMAGE = f"ghcr.io/justyns/tsugite-desktop:{version('tsugite-computer')}"
BUTTONS = {"left": 1, "middle": 2, "right": 3}
SCROLL_BUTTONS = {"up": 4, "down": 5, "left": 6, "right": 7}
TYPE_ARGS = ("type", "--delay", 12, "--")
KEY_STATES = ("focused", "checked", "pressed", "selected", "expanded")


def _config() -> dict:
    return {"engine": "podman", "container": "tsugite-desktop", **load_config().plugins.get("computer", {})}


def _local_config() -> dict:
    cfg = _config()
    if cfg.get("exec"):
        raise RuntimeError(
            "computer_start and computer_stop manage only a local container. With a custom `exec` prefix, "
            "start and stop the desktop outside tsugite."
        )
    return cfg


def _check(
    argv: list, timeout: Optional[float], label: Optional[str] = None, env: Optional[dict] = None
) -> subprocess.CompletedProcess:
    result = subprocess.run(argv, capture_output=True, timeout=timeout, env=env)
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"`{label or argv[0]}` failed (exit {result.returncode}): {stderr}")
    return result


def _exec(*argv) -> subprocess.CompletedProcess:
    cfg = _config()
    prefix = cfg.get("exec") or [cfg["engine"], "exec", cfg["container"]]
    return _check([*prefix, *map(str, argv)], cfg.get("timeout", 60), label=argv[0])


def _helper(*args) -> dict:
    return json.loads(_exec("python3", "-c", HELPER_SOURCE, *args).stdout)


def _xdotool(*args) -> None:
    _exec("xdotool", *args)


def _interactive(node: dict) -> bool:
    return bool(node["actions"]) or node["editable"]


def _quote(text: Optional[str]) -> str:
    return json.dumps(text or "", ensure_ascii=False)


def _format_node(node: dict) -> str:
    line = f"[{node['id']}] {node['role']} {_quote(node['name'])}"
    if node["editable"] or (node["text"] and node["text"] != node["name"]):
        line += f" = {_quote(node['text'])}"
    if node["rect"] and node["rect"][2] > 0 and node["rect"][3] > 0:
        x, y, w, h = node["rect"]
        line += f" @({x + w // 2},{y + h // 2})"
    states = [s for s in KEY_STATES if s in node["states"]]
    if node["editable"]:
        states.append("editable")
    if _interactive(node) and "sensitive" not in node["states"]:
        states.append("disabled")
    return " ".join([line, *states])


def format_tree(apps: list) -> str:
    """Render the visible nodes that have a name, text or action as an indented tree."""
    lines = []

    def walk(node: dict, depth: int) -> None:
        rect = node["rect"]
        # AT-SPI reports unknown extents as -1. Those nodes stay, without coords.
        visible = "showing" in node["states"] and "visible" in node["states"] and rect and rect[2] != 0 and rect[3] != 0
        if node["role"] == "application" or (visible and (node["name"] or node["text"] or _interactive(node))):
            lines.append("  " * depth + _format_node(node))
            depth += 1
        for child in node["children"]:
            walk(child, depth)

    for app in apps:
        walk(app, 0)
    return "\n".join(lines)


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_start() -> dict:
    """Start the local desktop container and return its noVNC URL and VNC password."""
    cfg = _local_config()
    engine, container, port = cfg["engine"], cfg["container"], cfg.get("vnc_port", 6080)
    volume = ["-v", f"{cfg['home_volume']}:/home/desktop"] if cfg.get("home_volume") else []
    # VNC authentication uses only the first 8 characters.
    password = secrets.token_urlsafe(6)
    _check(
        [
            engine,
            "run",
            "-d",
            "--name",
            container,
            # A stable hostname keeps Firefox's profile lock valid on a persisted home volume.
            "--hostname",
            container,
            "-p",
            f"127.0.0.1:{port}:6080",
            "-e",
            f"WIDTH={cfg.get('width', 1280)}",
            "-e",
            f"HEIGHT={cfg.get('height', 800)}",
            "-e",
            "VNC_PASSWORD",
            *volume,
            cfg.get("image", DEFAULT_IMAGE),
        ],
        None,
        env={**os.environ, "VNC_PASSWORD": password},
    )
    for _ in range(50):
        try:
            up = (
                subprocess.run([engine, "exec", container, *READY_PROBE], capture_output=True, timeout=5).returncode
                == 0
            )
        except subprocess.TimeoutExpired:
            up = False
        if up:
            break
        time.sleep(0.2)
    else:
        subprocess.run([engine, "rm", "-f", container], capture_output=True)
        raise RuntimeError(f"Container {container} started but its display and noVNC did not come up after 50 checks")
    return {
        "container": container,
        "vnc_url": f"http://127.0.0.1:{port}/vnc.html?password={password}",
        "vnc_password": password,
    }


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_stop() -> str:
    """Stop and remove the local desktop container."""
    cfg = _local_config()
    _check([cfg["engine"], "rm", "-f", cfg["container"]], cfg.get("timeout", 60))
    return f"Removed {cfg['container']}"


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_screenshot(path: Optional[str] = None) -> str:
    """Save a PNG screenshot of the desktop into the workspace and return its path."""
    target = resolve_workspace_path(path or f"screenshots/computer-{datetime.now():%Y%m%d-%H%M%S-%f}.png")
    png = _exec("scrot", "--overwrite", "-").stdout
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(png)
    return str(target)


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_launch(command: str) -> str:
    """Start a program on the desktop in the background (e.g. "firefox https://example.com", "xterm")."""
    _exec("setsid", "-f", "sh", "-c", f"exec >/dev/null 2>&1 </dev/null; {command}")
    return f"Launched {command}"


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_click(x: int, y: int, button: str = "left", count: int = 1) -> str:
    """Click at screen coordinates (button: left, middle or right)."""
    if button not in BUTTONS:
        raise ValueError(f"Invalid button '{button}': must be one of {', '.join(BUTTONS)}")
    _xdotool("mousemove", x, y, "click", "--repeat", count, BUTTONS[button])
    return f"Clicked {button} x{count} at ({x},{y})"


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_move(x: int, y: int) -> str:
    """Move the mouse pointer to screen coordinates."""
    _xdotool("mousemove", x, y)
    return f"Moved to ({x},{y})"


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_drag(x1: int, y1: int, x2: int, y2: int) -> str:
    """Drag with the left button from (x1, y1) to (x2, y2)."""
    _xdotool("mousemove", x1, y1, "mousedown", 1, "mousemove", x2, y2, "mouseup", 1)
    return f"Dragged ({x1},{y1}) to ({x2},{y2})"


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_scroll(x: int, y: int, direction: str, amount: int = 3) -> str:
    """Scroll at screen coordinates (direction: up, down, left or right)."""
    if direction not in SCROLL_BUTTONS:
        raise ValueError(f"Invalid direction '{direction}': must be one of {', '.join(SCROLL_BUTTONS)}")
    _xdotool("mousemove", x, y, "click", "--repeat", amount, SCROLL_BUTTONS[direction])
    return f"Scrolled {direction} x{amount} at ({x},{y})"


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_type(text: str) -> str:
    """Type text into the focused window."""
    _xdotool(*TYPE_ARGS, text)
    return f"Typed {len(text)} characters"


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_key(keys: str) -> str:
    """Press xdotool key combos, space separated (e.g. "ctrl+s", "ctrl+a BackSpace", "Return")."""
    _xdotool("key", "--", *keys.split())
    return f"Pressed {keys}"


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_ui_tree(app: Optional[str] = None, max_depth: int = 40) -> str:
    """Show the accessibility tree of visible apps (id, role, name, text, center coords, states), optionally filtered by app name. Ids are child-index paths and shift when the UI changes."""
    tree = format_tree(_helper("tree", max_depth, *([app] if app else [])))
    return tree or "No accessible applications found"


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_ui_click(id: str) -> str:
    """Activate a UI element by its computer_ui_tree id, clicking its center when it has no action. Read the tree again after the UI changes."""
    result = _helper("click", id)
    if "action" in result:
        return f"Ran '{result['action']}' on {id}"
    x, y = result["center"]
    return computer_click(x, y)


@tool(category="computer", parent_only=True)
@deny_when_sandboxed
def computer_ui_set_text(id: str, text: str) -> str:
    """Replace the text of an editable UI element by its computer_ui_tree id, typing it in when the direct set fails."""
    result = _helper("set_text", id, text)
    if "center" not in result:
        return f"Set text of {id}"
    x, y = result["center"]
    replacement = TYPE_ARGS + (text,) if text else ("key", "BackSpace")
    _xdotool("mousemove", x, y, "click", 1, "key", "ctrl+a", *replacement)
    return f"Typed text into {id}"
