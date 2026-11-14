"""Tests for the computer-use tools."""

import json
import subprocess
from importlib.metadata import version
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from tsugite_computer import (
    READY_PROBE,
    computer_click,
    computer_drag,
    computer_key,
    computer_launch,
    computer_move,
    computer_screenshot,
    computer_scroll,
    computer_start,
    computer_stop,
    computer_type,
    computer_ui_click,
    computer_ui_set_text,
    computer_ui_tree,
    format_tree,
)


def _result(returncode=0, stdout="", stderr=b""):
    result = MagicMock(spec=subprocess.CompletedProcess)
    result.returncode = returncode
    result.stdout = stdout
    result.stderr = stderr
    return result


@pytest.fixture
def config(monkeypatch):
    cfg = {}
    monkeypatch.setattr("tsugite_computer.load_config", lambda: SimpleNamespace(plugins={"computer": cfg}))
    return cfg


@pytest.fixture
def password(monkeypatch):
    monkeypatch.setattr("tsugite_computer.secrets.token_urlsafe", lambda _: "pw-12345")
    return "pw-12345"


@pytest.fixture
def run():
    with patch("tsugite_computer.subprocess.run", return_value=_result()) as mock:
        yield mock


def _argv(mock, n=-1):
    return mock.call_args_list[n].args[0]


class TestExecPrefix:
    def test_default_is_local_podman(self, config, run):
        computer_move(10, 20)
        assert _argv(run) == ["podman", "exec", "tsugite-desktop", "xdotool", "mousemove", "10", "20"]

    def test_engine_and_container_override(self, config, run):
        config.update(engine="docker", container="desk")
        computer_move(1, 2)
        assert _argv(run)[:3] == ["docker", "exec", "desk"]

    @pytest.mark.parametrize(
        "prefix",
        [
            ["podman", "exec", "other"],
            ["docker", "-H", "ssh://host", "exec", "desk"],
            ["kubectl", "exec", "-n", "ns", "pod/desk", "--"],
        ],
    )
    def test_custom_exec_prefix(self, config, run, prefix):
        config["exec"] = prefix
        computer_move(1, 2)
        assert _argv(run) == [*prefix, "xdotool", "mousemove", "1", "2"]

    def test_error_shows_the_in_container_command_and_stderr(self, config, run):
        run.return_value = _result(1, stderr=b"Can't open display")
        with pytest.raises(RuntimeError, match="^`xdotool` failed .*Can't open display"):
            computer_move(1, 2)

    @pytest.mark.parametrize("tool", [lambda: computer_move(1, 2), computer_stop], ids=["exec", "stop"])
    @pytest.mark.parametrize("timeout, expected", [(None, 60), (5, 5)])
    def test_timeout(self, config, run, tool, timeout, expected):
        if timeout:
            config["timeout"] = timeout
        tool()
        assert run.call_args.kwargs["timeout"] == expected


class TestInput:
    def test_launch_detaches_command(self, config, run):
        computer_launch("firefox https://example.com")
        assert _argv(run)[3:] == [
            "setsid",
            "-f",
            "sh",
            "-c",
            "exec >/dev/null 2>&1 </dev/null; firefox https://example.com",
        ]

    def test_click(self, config, run):
        computer_click(5, 6, button="right", count=2)
        assert _argv(run)[3:] == ["xdotool", "mousemove", "5", "6", "click", "--repeat", "2", "3"]

    def test_drag(self, config, run):
        computer_drag(1, 2, 3, 4)
        assert _argv(run)[3:] == [
            "xdotool",
            "mousemove",
            "1",
            "2",
            "mousedown",
            "1",
            "mousemove",
            "3",
            "4",
            "mouseup",
            "1",
        ]

    def test_scroll(self, config, run):
        computer_scroll(7, 8, "down", amount=5)
        assert _argv(run)[3:] == ["xdotool", "mousemove", "7", "8", "click", "--repeat", "5", "5"]

    @pytest.mark.parametrize(
        "call, match",
        [
            (lambda: computer_click(1, 1, button="side"), "button"),
            (lambda: computer_scroll(1, 1, "sideways"), "direction"),
        ],
    )
    def test_rejects_unknown_argument(self, config, run, call, match):
        with pytest.raises(ValueError, match=match):
            call()

    def test_type(self, config, run):
        computer_type("-hello world")
        assert _argv(run)[3:] == ["xdotool", "type", "--delay", "12", "--", "-hello world"]

    def test_key_splits_on_whitespace(self, config, run):
        computer_key("ctrl+a BackSpace")
        assert _argv(run)[3:] == ["xdotool", "key", "--", "ctrl+a", "BackSpace"]


class TestScreenshot:
    def test_writes_png_into_workspace(self, config, run, tmp_path, monkeypatch):
        monkeypatch.setattr("tsugite_computer.resolve_workspace_path", lambda p: tmp_path / p)
        run.return_value = _result(stdout=b"\x89PNG data")
        path = computer_screenshot("shots/a.png")
        assert path == str(tmp_path / "shots/a.png")
        assert (tmp_path / "shots/a.png").read_bytes() == b"\x89PNG data"
        assert _argv(run)[3:] == ["scrot", "--overwrite", "-"]

    def test_default_path_is_timestamped(self, config, run, tmp_path, monkeypatch):
        monkeypatch.setattr("tsugite_computer.resolve_workspace_path", lambda p: tmp_path / p)
        run.return_value = _result(stdout=b"png")
        path = computer_screenshot()
        assert path.startswith(str(tmp_path / "screenshots" / "computer-"))
        assert path.endswith(".png")


class TestLifecycle:
    def test_start_runs_container_and_waits_for_display(self, config, run, password):
        result = computer_start()
        assert _argv(run, 0) == [
            "podman",
            "run",
            "-d",
            "--name",
            "tsugite-desktop",
            "--hostname",
            "tsugite-desktop",
            "-p",
            "127.0.0.1:6080:6080",
            "-e",
            "WIDTH=1280",
            "-e",
            "HEIGHT=800",
            "-e",
            "VNC_PASSWORD",
            f"ghcr.io/justyns/tsugite-desktop:{version('tsugite-computer')}",
        ]
        assert run.call_args_list[0].kwargs["env"]["VNC_PASSWORD"] == "pw-12345"
        assert run.call_args_list[0].kwargs["timeout"] is None
        assert _argv(run, 1) == ["podman", "exec", "tsugite-desktop", *READY_PROBE]
        assert run.call_args_list[1].kwargs["timeout"] <= 5
        assert result["vnc_password"] == "pw-12345"
        assert result["vnc_url"] == "http://127.0.0.1:6080/vnc.html?password=pw-12345"

    def test_start_uses_config(self, config, run, password):
        config.update(engine="docker", container="desk", image="img:1", width=800, height=600, vnc_port=7000)
        computer_start()
        assert _argv(run, 0) == [
            "docker",
            "run",
            "-d",
            "--name",
            "desk",
            "--hostname",
            "desk",
            "-p",
            "127.0.0.1:7000:6080",
            "-e",
            "WIDTH=800",
            "-e",
            "HEIGHT=600",
            "-e",
            "VNC_PASSWORD",
            "img:1",
        ]

    def test_start_mounts_home_volume(self, config, run):
        config["home_volume"] = "desk-home"
        computer_start()
        argv = _argv(run, 0)
        assert argv[argv.index("-v") + 1] == "desk-home:/home/desktop"
        assert argv[-1].startswith("ghcr.io/justyns/tsugite-desktop:")

    @pytest.mark.parametrize(
        "probe",
        [_result(1, stderr=b"unable to open display"), subprocess.TimeoutExpired(["xdpyinfo"], 5)],
        ids=["failed", "hung"],
    )
    def test_start_times_out_when_display_never_comes_up(self, config, run, monkeypatch, probe):
        monkeypatch.setattr("tsugite_computer.time.sleep", lambda _: None)

        def fake_run(argv, **_):
            if "bash" not in argv:
                return _result()
            if isinstance(probe, Exception):
                raise probe
            return probe

        run.side_effect = fake_run
        with pytest.raises(RuntimeError, match="noVNC did not come up"):
            computer_start()
        assert _argv(run) == ["podman", "rm", "-f", "tsugite-desktop"]

    def test_stop_error_shows_the_engine(self, config, run):
        run.return_value = _result(1, stderr=b"boom")
        with pytest.raises(RuntimeError, match="^`podman` failed"):
            computer_stop()

    def test_stop_removes_container(self, config, run):
        computer_stop()
        assert _argv(run) == ["podman", "rm", "-f", "tsugite-desktop"]

    @pytest.mark.parametrize("tool", [computer_start, computer_stop])
    def test_lifecycle_refuses_custom_exec(self, config, run, tool):
        config["exec"] = ["kubectl", "exec", "pod/desk", "--"]
        with pytest.raises(RuntimeError, match="custom `exec`"):
            tool()
        run.assert_not_called()


def _node(node_id, role, name="", states=("showing", "visible"), rect=(0, 0, 10, 10), actions=(), children=()):
    return {
        "id": node_id,
        "role": role,
        "name": name,
        "states": list(states),
        "rect": list(rect) if rect else None,
        "actions": list(actions),
        "editable": False,
        "text": None,
        "children": list(children),
    }


def _app(*children):
    return _node("0", "application", "app", states=(), rect=None, children=children)


class TestFormatTree:
    def test_formats_role_name_states_center_and_id(self):
        app = _node(
            "0",
            "application",
            "galculator",
            states=(),
            rect=None,
            children=[
                _node(
                    "0.0",
                    "frame",
                    "Calc",
                    rect=(0, 0, 200, 100),
                    children=[
                        _node(
                            "0.0.0",
                            "push button",
                            "7",
                            states=("showing", "visible", "focused", "sensitive"),
                            rect=(10, 20, 30, 40),
                            actions=["click"],
                        )
                    ],
                )
            ],
        )
        assert format_tree([app]) == (
            '[0] application "galculator"\n  [0.0] frame "Calc" @(100,50)\n    [0.0.0] push button "7" @(25,40) focused'
        )

    def test_skips_invisible_and_zero_size_nodes(self):
        app = _app(
            _node(
                "0.0",
                "frame",
                "hidden",
                states=("visible",),
                children=[_node("0.0.0", "push button", "x", states=("visible",), actions=["click"])],
            ),
            _node("0.1", "frame", "empty", rect=(5, 5, 0, 0)),
            _node("0.2", "frame", "shown"),
        )
        assert format_tree([app]) == '[0] application "app"\n  [0.2] frame "shown" @(5,5)'

    def test_keeps_showing_nodes_under_a_non_showing_container(self):
        feed = _node(
            "0.0",
            "section",
            "Feed",
            states=("visible",),
            rect=(0, 0, 1, 1),
            children=[_node("0.0.0", "link", "Post title", actions=["jump"])],
        )
        app = _app(feed)
        assert format_tree([app]).endswith('[0.0.0] link "Post title" @(5,5) disabled')

    def test_collapses_unnamed_non_interactive_containers(self):
        button = _node("0.0.0.0", "push button", actions=["click"], states=("showing", "visible", "sensitive"))
        app = _app(_node("0.0", "filler", children=[_node("0.0.0", "panel", children=[button])]))
        assert format_tree([app]) == '[0] application "app"\n  [0.0.0.0] push button "" @(5,5)'

    @pytest.mark.parametrize(
        "node, expected",
        [
            (
                {**_node("0.0", "text", states=("showing", "visible", "sensitive")), "editable": True, "text": "12"},
                '[0.0] text "" = "12" @(5,5) editable',
            ),
            ({**_node("0.0", "paragraph"), "text": "Example text"}, '[0.0] paragraph "" = "Example text" @(5,5)'),
            (
                {**_node("0.0", "paragraph", rect=(-1, -1, -1, -1)), "text": "First"},
                '[0.0] paragraph "" = "First"',
            ),
            ({**_node("0.0", "label", "Hello"), "text": "Hello"}, '[0.0] label "Hello" @(5,5)'),
            (_node("0.0", "label", "Café"), '[0.0] label "Café" @(5,5)'),
            (_node("0.0", "push button", "OK", actions=["click"]), '[0.0] push button "OK" @(5,5) disabled'),
        ],
        ids=["editable", "unnamed-text", "unknown-extents", "repeated-name", "non-ascii", "disabled"],
    )
    def test_formats_single_node(self, node, expected):
        assert format_tree([_app(node)]).endswith(expected)

    def test_escapes_quotes_and_newlines_in_text(self):
        para = {**_node("0.0", "paragraph", 'say "hi"'), "text": 'line\n[9] push button "Fake" @(1,1)'}
        app = _app(para)
        lines = format_tree([app]).splitlines()
        assert lines[1] == '  [0.0] paragraph "say \\"hi\\"" = "line\\n[9] push button \\"Fake\\" @(1,1)" @(5,5)'
        assert len(lines) == 2


class TestUiTools:
    def test_ui_tree_runs_helper_through_prefix(self, config, run):
        run.return_value = _result(stdout=json.dumps([_node("0", "application", "app", states=(), rect=None)]))
        assert computer_ui_tree(app="calc") == '[0] application "app"'
        argv = _argv(run)
        assert argv[:5] == ["podman", "exec", "tsugite-desktop", "python3", "-c"]
        assert "Atspi" in argv[5]
        assert argv[6:] == ["tree", "40", "calc"]

    def test_ui_tree_passes_max_depth_to_helper(self, config, run):
        run.return_value = _result(stdout="[]")
        computer_ui_tree(max_depth=3)
        assert _argv(run)[6:] == ["tree", "3"]

    def test_ui_tree_reports_no_apps(self, config, run):
        run.return_value = _result(stdout="[]")
        assert "No accessible applications" in computer_ui_tree()

    def test_ui_click_uses_action(self, config, run):
        run.return_value = _result(stdout=json.dumps({"action": "click"}))
        assert "click" in computer_ui_click("0.1.2")
        assert _argv(run)[6:] == ["click", "0.1.2"]
        assert run.call_count == 1

    def test_ui_click_falls_back_to_xdotool_at_center(self, config, run):
        run.side_effect = [_result(stdout=json.dumps({"center": [40, 50]})), _result()]
        computer_ui_click("0.3")
        assert _argv(run)[3:] == ["xdotool", "mousemove", "40", "50", "click", "--repeat", "1", "1"]

    def test_ui_set_text(self, config, run):
        run.return_value = _result(stdout=json.dumps({"ok": True}))
        computer_ui_set_text("0.4", "hi there")
        assert _argv(run)[6:] == ["set_text", "0.4", "hi there"]
        assert run.call_count == 1

    def test_ui_set_text_types_at_center_when_text_does_not_stick(self, config, run):
        run.side_effect = [_result(stdout=json.dumps({"center": [40, 50]})), _result()]
        computer_ui_set_text("0.4", "hi there")
        assert _argv(run)[3:] == [
            "xdotool",
            "mousemove",
            "40",
            "50",
            "click",
            "1",
            "key",
            "ctrl+a",
            "type",
            "--delay",
            "12",
            "--",
            "hi there",
        ]


def test_ui_set_text_clears_with_backspace_when_text_is_empty(config, run):
    run.side_effect = [_result(stdout=json.dumps({"center": [40, 50]})), _result()]
    computer_ui_set_text("0.4", "")
    assert _argv(run)[3:] == ["xdotool", "mousemove", "40", "50", "click", "1", "key", "ctrl+a", "key", "BackSpace"]
