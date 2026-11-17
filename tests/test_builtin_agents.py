"""Tests for built-in agents."""

import pytest

from tsugite.agent_inheritance import find_agent_file, get_builtin_agents_path
from tsugite.agent_utils import list_local_agents
from tsugite.md_agents import parse_agent_file


class TestBuiltinAgents:
    def test_get_builtin_default_agent(self):
        """Test getting the package-provided default agent."""
        builtin_path = get_builtin_agents_path() / "default.md"
        assert builtin_path.exists(), f"Package agent file not found: {builtin_path}"

        agent = parse_agent_file(builtin_path)

        assert agent.config.name == "default"
        assert agent.config.description
        assert "helpful" in agent.config.instructions.lower()
        # Verify the agent path is within the builtin_agents directory
        assert get_builtin_agents_path() in agent.file_path.parents

    def test_find_builtin_agent(self, tmp_path):
        """Test that find_agent_file finds package-provided agents."""
        found = find_agent_file("default", tmp_path)

        assert found is not None
        assert found.exists()
        # Verify it's from the package directory
        builtin_dir = get_builtin_agents_path()
        assert builtin_dir in found.parents or found.parent == builtin_dir

    def test_list_includes_builtin(self, tmp_path):
        """Test that list_local_agents includes package-provided agents."""
        agents = list_local_agents(tmp_path)

        # Package agents should be in the "Built-in" category or mixed with others
        # Check that at least one package agent is present
        all_agents = []
        for category_agents in agents.values():
            all_agents.extend(category_agents)

        builtin_dir = get_builtin_agents_path()
        builtin_agents = [a for a in all_agents if builtin_dir in a.parents or a.parent == builtin_dir]
        assert len(builtin_agents) > 0, "No package agents found in list"


class TestBuiltinInheritance:
    def test_inheritance_uses_builtin_when_no_default_md(self, tmp_path):
        """Test that agents inherit from built-in when no default.md exists."""
        from tsugite.md_agents import parse_agent_file

        # Create an agent without explicit extends
        agent_file = tmp_path / "test.md"
        agent_file.write_text("""---
name: test_agent
tools: [read_file]
---

# Test Agent
Task: {{ user_prompt }}
""")

        agent = parse_agent_file(agent_file)

        # Agent should have inherited instructions from built-in
        assert agent.config.instructions
        assert "helpful" in agent.config.instructions.lower()

    def test_user_default_overrides_builtin(self, tmp_path):
        """Test that user's default.md overrides built-in."""
        from tsugite.md_agents import parse_agent_file

        # Create user's default.md
        tsugite_dir = tmp_path / ".tsugite"
        tsugite_dir.mkdir()
        default_file = tsugite_dir / "default.md"
        default_file.write_text("""---
name: default
instructions: Custom user instructions
---

# User Default
""")

        # Create agent
        agent_file = tmp_path / "test.md"
        agent_file.write_text("""---
name: test_agent
---

# Test Agent
""")

        agent = parse_agent_file(agent_file)

        # Should have user's custom instructions, not built-in
        assert "Custom user instructions" in agent.config.instructions
        assert "helpful" not in agent.config.instructions.lower()

    def test_extends_none_opts_out_of_builtin(self, tmp_path):
        """Test that extends: none opts out of built-in inheritance."""
        from tsugite.md_agents import parse_agent_file

        agent_file = tmp_path / "standalone.md"
        agent_file.write_text("""---
name: standalone
extends: none
---

# Standalone Agent
Task: {{ user_prompt }}
""")

        agent = parse_agent_file(agent_file)

        # Should not have built-in instructions
        assert not agent.config.instructions or "helpful" not in agent.config.instructions.lower()

    def test_builtin_agent_parseable(self):
        """Test that built-in agent can be parsed successfully."""
        builtin_path = get_builtin_agents_path() / "default.md"
        agent = parse_agent_file(builtin_path)

        assert agent.config.name == "default"
        assert agent.content
        assert "{{ user_prompt }}" in agent.content


class TestBuiltinDefaultAutoDiscovery:
    """Test default agent's auto-discovery features."""

    def test_builtin_default_has_spawn_agent_tool(self):
        """Test that default includes spawn_agent tool."""
        builtin_path = get_builtin_agents_path() / "default.md"
        agent = parse_agent_file(builtin_path)

        assert "spawn_agent" in agent.config.tools

    def test_builtin_default_has_prefetch(self):
        """Test that default has prefetch configured (skills, not agents)."""
        builtin_path = get_builtin_agents_path() / "default.md"
        agent = parse_agent_file(builtin_path)

        assert agent.config.prefetch is not None
        assert len(agent.config.prefetch) > 0

        prefetch_tools = [p.get("tool") for p in agent.config.prefetch]
        assert "get_skills_for_template" in prefetch_tools
        # list_agents was removed: agents now discover via list_available_agents() on demand.
        assert "list_agents" not in prefetch_tools

    def test_builtin_default_exposes_list_available_agents_tool(self):
        """Default agents discover sub-agents on demand via list_available_agents()."""
        builtin_path = get_builtin_agents_path() / "default.md"
        agent = parse_agent_file(builtin_path)

        assert "list_available_agents" in agent.config.tools

    def test_builtin_default_has_web_search_tool(self):
        """Test that default agent includes web_search tool."""
        builtin_path = get_builtin_agents_path() / "default.md"
        agent = parse_agent_file(builtin_path)

        assert "web_search" in agent.config.tools

    def test_builtin_default_has_fetch_text_tool(self):
        """Test that default agent includes fetch_text tool."""
        builtin_path = get_builtin_agents_path() / "default.md"
        agent = parse_agent_file(builtin_path)

        assert "fetch_text" in agent.config.tools

    def test_builtin_default_has_run_tool(self):
        """Test that default agent includes run (shell) tool."""
        builtin_path = get_builtin_agents_path() / "default.md"
        agent = parse_agent_file(builtin_path)

        assert "run" in agent.config.tools


class TestJobVerifierAgent:
    """Instruction-content constraints on the job_verifier builtin. Frontmatter
    invariants (tools, no response_format, turn budget) are pinned by
    tests/daemon/test_jobs_orchestrator.py::test_verifier_agent_resolves_to_hermetic_config."""

    def test_job_verifier_instructs_inspection_before_failing(self):
        agent = parse_agent_file(get_builtin_agents_path() / "job_verifier.md")
        content_lower = agent.content.lower()
        assert "read_file" in content_lower
        assert "inspect" in content_lower


@pytest.mark.parametrize(
    "name,tools",
    [
        ("job_worker", {"read_file", "list_files", "write_file", "edit_file", "run", "http_request", "web_search"}),
        ("onboard", {"read_file", "write_file", "return_value", "send_message"}),
    ],
)
def test_builtin_agent_does_not_inherit_default_tools(name, tools):
    agent = parse_agent_file(get_builtin_agents_path() / f"{name}.md")
    assert set(agent.config.tools) == tools
    assert agent.config.extends == "none"
