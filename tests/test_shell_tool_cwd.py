"""`execute_shell_command` and `tools.shell.run` must run in the workspace
bound to the current task via the workspace ContextVar."""

import json

import pytest

from tsugite.cli.helpers import set_workspace_dir
from tsugite.config import NON_INTERACTIVE_ENV, Config, load_config
from tsugite.tools.shell import run as shell_run
from tsugite.utils import execute_shell_command


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "marker.txt").write_text("hello")
    return ws


def test_execute_shell_command_honors_cwd_kwarg(workspace):
    output = execute_shell_command("pwd", cwd=workspace)
    assert str(workspace) in output


def test_execute_shell_command_uses_workspace_cv_by_default(workspace):
    set_workspace_dir(workspace)
    output = execute_shell_command("ls")
    assert "marker.txt" in output


def test_execute_shell_command_explicit_cwd_overrides_cv(workspace, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "only_in_other.txt").write_text("x")
    set_workspace_dir(workspace)
    output = execute_shell_command("ls", cwd=other)
    assert "only_in_other.txt" in output
    assert "marker.txt" not in output


def test_shell_tool_run_uses_workspace_cv(workspace):
    set_workspace_dir(workspace)
    output = shell_run("pwd")
    assert str(workspace) in output


def test_run_passes_env_to_subprocess(workspace):
    set_workspace_dir(workspace)
    output = shell_run("echo got=$FOO", env={"FOO": "bar"})
    assert "got=bar" in output


def test_run_env_merges_with_os_environ(workspace, monkeypatch):
    monkeypatch.setenv("BASELINE", "yes")
    set_workspace_dir(workspace)
    output = shell_run('printf \'%s/%s\' "$BASELINE" "$FOO"', env={"FOO": "bar"})
    assert "yes/bar" in output


def test_run_env_does_not_pollute_parent_environ(workspace, monkeypatch):
    import os

    monkeypatch.delenv("ONLY_IN_CHILD", raising=False)
    set_workspace_dir(workspace)
    shell_run("true", env={"ONLY_IN_CHILD": "child"})
    assert "ONLY_IN_CHILD" not in os.environ


def test_run_env_none_preserves_old_behavior(workspace, monkeypatch):
    monkeypatch.setenv("PARENT_VAR", "yes")
    set_workspace_dir(workspace)
    output = shell_run("echo parent=$PARENT_VAR")
    assert "parent=yes" in output


def test_execute_shell_command_env_kwarg(workspace):
    output = execute_shell_command("echo $FOO", cwd=workspace, env={"FOO": "x"})
    assert "x" in output


def test_execute_shell_command_env_kwarg_shell_false(workspace):
    output = execute_shell_command("printenv FOO", cwd=workspace, shell=False, env={"FOO": "y"})
    assert "y" in output


def test_execute_shell_command_replaces_undecodable_bytes(workspace):
    output = execute_shell_command("printf 'ok\\313end'; printf 'err\\377' >&2", cwd=workspace)
    assert output == "ok�end\nerr�"


@pytest.mark.parametrize(
    "env, config, expected",
    [
        (None, None, "cat 0"),
        ({"PAGER": "mine"}, None, "mine 0"),
        (None, {"non_interactive_env": {}}, "less ambient"),
        (None, {"non_interactive_env": {"PAGER": "more"}}, "more ambient"),
    ],
)
def test_execute_shell_command_non_interactive_env(workspace, monkeypatch, xdg_config_file, env, config, expected):
    monkeypatch.setenv("PAGER", "less")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "ambient")
    xdg_config_file.write_text(json.dumps(config or {}))
    output = execute_shell_command("echo $PAGER $GIT_TERMINAL_PROMPT", cwd=workspace, env=env)
    assert output.strip() == expected


@pytest.mark.parametrize("env", [{"A=B": "x"}, {"": "x"}, {"A": "x\0y"}])
def test_non_interactive_env_rejects_invalid_entries(env):
    with pytest.raises(ValueError):
        Config(non_interactive_env=env)


def test_load_config_drops_invalid_non_interactive_env(xdg_config_file, capsys):
    xdg_config_file.write_text(json.dumps({"non_interactive_env": {"A=B": "x"}, "default_model": "m"}))
    config = load_config()
    assert config.default_model == "m"
    assert config.resolved_non_interactive_env() == NON_INTERACTIVE_ENV
    assert "invalid non_interactive_env" in capsys.readouterr().out


def test_load_config_warns_on_invalid_other_field(xdg_config_file, capsys):
    xdg_config_file.write_text(json.dumps({"default_model": 5}))
    assert load_config() == Config()
    assert "Failed to load config" in capsys.readouterr().out
