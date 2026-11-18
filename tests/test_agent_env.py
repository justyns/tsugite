"""Frontmatter `env` reaches run() and the sandbox pass-through list, rendered with Jinja."""

from unittest.mock import MagicMock, patch

import pytest

from tsugite.agent_runner import run_agent_async
from tsugite.agent_runner.helpers import build_sandbox_policy, get_agent_env
from tsugite.cli.helpers import PathContext
from tsugite.md_agents import AgentConfig
from tsugite.options import ExecutionOptions
from tsugite.tools.shell import run

AGENT = """---
name: env_agent
extends: none
model: openai:gpt-4o-mini
max_turns: 1
tools: []
env:
  TWG_DIR: "{{ workspace }}/.twg"
  FROM_FM: frontmatter
  OVERRIDDEN: frontmatter
---

Task: {{ user_prompt }}
"""


@pytest.mark.asyncio
async def test_frontmatter_env_is_rendered_and_applied_to_run(tmp_path, monkeypatch):
    monkeypatch.setenv("FROM_FM", "daemon")
    monkeypatch.setenv("OVERRIDDEN", "daemon")
    agent_file = tmp_path / "agent.md"
    agent_file.write_text(AGENT)
    seen = {}

    async def fake_run(prompt, return_full_result=False, stream=False):
        seen["env"] = dict(get_agent_env())
        seen["out"] = run('printf "%s|%s|%s" "$TWG_DIR" "$FROM_FM" "$OVERRIDDEN"', env={"OVERRIDDEN": "explicit"})
        return "done"

    agent = MagicMock(run=MagicMock(side_effect=fake_run), ended_no_action=False)
    with patch("tsugite.agent_runner.runner.TsugiteAgent", return_value=agent):
        await run_agent_async(
            agent_file,
            "go",
            path_context=PathContext(invoked_from=tmp_path, workspace_dir=tmp_path, effective_cwd=tmp_path),
        )

    assert seen["env"]["TWG_DIR"] == f"{tmp_path}/.twg"
    assert seen["out"] == f"{tmp_path}/.twg|frontmatter|explicit"
    assert get_agent_env() == {}


def test_frontmatter_env_names_reach_the_sandbox_allowlist(monkeypatch):
    monkeypatch.setattr("tsugite.core.sandbox.sandbox_available", lambda backend=None: True)
    config, ctx = build_sandbox_policy(
        ExecutionOptions(sandbox=True, pass_env=["KEEP"]), agent_config=AgentConfig(name="a", env={"TWG_DIR": "x"})
    )
    assert config.pass_env == ["KEEP", "TWG_DIR"]
    assert ctx.pass_env == ["KEEP"]


@pytest.mark.parametrize("name", ["A=B", ""])
def test_frontmatter_env_rejects_invalid_names(name):
    with pytest.raises(ValueError, match="env names"):
        AgentConfig(name="a", env={name: "x"})
