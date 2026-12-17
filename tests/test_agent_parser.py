"""Tests for the agent markdown parser."""

from pathlib import Path

import pytest

from tsugite.md_agents import (
    Agent,
    AgentConfig,
    extract_directives,
    parse_agent_file,
    validate_agent,
)


def test_parse_valid_agent_file(sample_agent_file):
    """Test parsing a valid agent file."""
    agent = parse_agent_file(sample_agent_file)

    assert isinstance(agent, Agent)
    assert agent.name == "test_agent"
    assert agent.config.model == "openai:gpt-4o-mini"
    assert agent.config.max_turns == 5
    assert "read_file" in agent.config.tools
    assert "write_file" in agent.config.tools
    assert "Provide concise" in agent.config.instructions

    # Check prefetch configuration
    assert len(agent.config.prefetch) == 1
    prefetch = agent.config.prefetch[0]
    assert prefetch["tool"] == "list_files"
    assert prefetch["assign"] == "file_listing"

    # Check content
    assert "You are a test agent." in agent.content
    assert "{{ user_prompt }}" in agent.content


def test_parse_minimal_agent_file(temp_dir):
    """Test parsing an agent file with minimal configuration."""
    content = """---
name: minimal_agent
extends: none
---

# Simple Agent
Just a basic agent.
"""
    agent_file = temp_dir / "minimal.md"
    agent_file.write_text(content)

    agent = parse_agent_file(agent_file)

    assert agent.name == "minimal_agent"
    assert agent.config.model is None  # Model is optional, will use config default
    assert agent.config.max_turns == 5  # Default
    assert agent.config.tools == []  # Default
    assert agent.config.prefetch == []  # Default


def test_parse_nonexistent_file(temp_dir):
    """Test parsing a file that doesn't exist."""
    nonexistent = temp_dir / "nonexistent.md"

    with pytest.raises(FileNotFoundError, match="Agent file not found"):
        parse_agent_file(nonexistent)


def test_parse_file_without_frontmatter(temp_dir):
    """Test parsing a file without YAML frontmatter."""
    content = "# Just markdown content\nNo frontmatter here."
    agent_file = temp_dir / "no_frontmatter.md"
    agent_file.write_text(content)

    with pytest.raises(ValueError, match="must start with YAML frontmatter"):
        parse_agent_file(agent_file)


def test_parse_file_invalid_frontmatter(temp_dir):
    """Test parsing a file with invalid YAML frontmatter."""
    content = """---
name: test
invalid: yaml: content: here
---

# Content
"""
    agent_file = temp_dir / "invalid_yaml.md"
    agent_file.write_text(content)

    with pytest.raises(ValueError, match="Invalid YAML frontmatter"):
        parse_agent_file(agent_file)


def test_parse_file_incomplete_frontmatter(temp_dir):
    """Test parsing a file with incomplete frontmatter markers."""
    content = """---
name: test
model: ollama:test

# Content without closing frontmatter
"""
    agent_file = temp_dir / "incomplete.md"
    agent_file.write_text(content)

    with pytest.raises(ValueError, match="Invalid YAML frontmatter format"):
        parse_agent_file(agent_file)


def test_agent_config_defaults():
    """Test AgentConfig default values."""
    config = AgentConfig(name="test")

    assert config.name == "test"
    assert config.model is None  # Model is optional, will use config default
    assert config.max_turns == 5
    assert config.tools == []
    assert config.prefetch == []
    assert config.instructions == ""


def test_extract_directives_basic():
    """Test extracting basic directives from content."""
    content = """
# Test Content

<!-- tsu:tool name=read_file args={"path": "test.txt"} assign=content -->

Some text.

<!-- tsu:await output=result -->

More text.
"""

    directives = extract_directives(content)

    assert len(directives) == 2

    # First directive
    tool_directive = directives[0]
    assert tool_directive["type"] == "tool"
    assert tool_directive["name"] == "read_file"
    assert tool_directive["assign"] == "content"

    # Second directive
    await_directive = directives[1]
    assert await_directive["type"] == "await"
    assert "output=result" in await_directive["raw_args"]


def test_extract_directives_empty():
    """Test extracting directives from content without any."""
    content = """
# No Directives

Just plain markdown content here.
No special comments.
"""

    directives = extract_directives(content)
    assert len(directives) == 0


def test_extract_directives_malformed():
    """Test extracting directives with malformed syntax."""
    content = """
<!-- tsu:tool incomplete args -->
<!-- not-tsu:tool name=test -->
<!-- tsu:tool name=valid_tool args={"test": "value"} -->
"""

    directives = extract_directives(content)

    # Should only extract the valid one
    assert len(directives) == 2  # One incomplete, one valid
    valid_directive = [d for d in directives if d.get("name") == "valid_tool"][0]
    assert valid_directive["type"] == "tool"


def test_validate_agent_valid(sample_agent_file):
    """Test validating a valid agent."""
    agent = parse_agent_file(sample_agent_file)
    errors = validate_agent(agent)

    assert len(errors) == 0


def test_validate_agent_missing_name(temp_dir):
    """Test validating an agent without a name."""
    content = """---
model: ollama:test
---

# Agent without name
"""
    agent_file = temp_dir / "no_name.md"
    agent_file.write_text(content)

    # This should fail during parsing since name is required
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        parse_agent_file(agent_file)


def test_validate_agent_missing_model(temp_dir):
    """Test validating an agent without a model (should use config default)."""
    content = """---
name: test_agent
extends: none
---

# Agent
"""
    agent_file = temp_dir / "no_model.md"
    agent_file.write_text(content)

    agent = parse_agent_file(agent_file)
    errors = validate_agent(agent)

    # Should be valid (will use config default at runtime)
    assert len(errors) == 0
    assert agent.config.model is None  # Model is optional


def test_validate_agent_invalid_tools(temp_dir):
    """Test validating an agent with invalid tool specifications."""
    content = """---
name: test_agent
tools: [123, "valid_tool", null]
---

# Agent
"""
    agent_file = temp_dir / "invalid_tools.md"
    agent_file.write_text(content)

    # Pydantic now validates tools at parse time - should raise ValidationError
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        parse_agent_file(agent_file)


def test_validate_agent_directive_errors(temp_dir):
    """Test validating an agent with directive errors."""
    content = """---
name: test_agent
---

# Agent

<!-- tsu:tool args={"test": "value"} -->
<!-- tsu:tool name=valid_tool args={"valid": true} -->
"""
    agent_file = temp_dir / "directive_errors.md"
    agent_file.write_text(content)

    agent = parse_agent_file(agent_file)
    errors = validate_agent(agent)

    # Should have error for tool directive without name
    assert len(errors) > 0
    assert any("Tool directive missing name" in error for error in errors)


def test_complex_frontmatter(temp_dir):
    """Test parsing agent with complex frontmatter structure."""
    content = """---
name: complex_agent
extends: none
model: ollama:qwen2.5-coder:14b
max_turns: 10
tools:
  - read_file
  - write_file
  - fetch_json
prefetch:
  - tool: list_files
    args:
      path: "."
      recursive: true
    assign: file_listing
  - tool: git_status
    assign: git_info
---

# Complex Agent

This agent has a complex configuration.
"""
    agent_file = temp_dir / "complex.md"
    agent_file.write_text(content)

    agent = parse_agent_file(agent_file)

    assert agent.name == "complex_agent"
    assert agent.config.model == "ollama:qwen2.5-coder:14b"
    assert agent.config.max_turns == 10
    assert len(agent.config.tools) == 3
    assert len(agent.config.prefetch) == 2

    # Check nested structure
    first_prefetch = agent.config.prefetch[0]
    assert first_prefetch["args"]["path"] == "."
    assert first_prefetch["args"]["recursive"] is True


def test_parse_docs_example_agent():
    """Parse the docs example agent to mirror the developer demo."""
    example_path = Path("docs/examples/agents/system_monitor.md")
    if not example_path.exists():
        pytest.skip("docs example agent not present")

    agent = parse_agent_file(example_path)

    assert agent.name == agent.config.name
    assert agent.config.tools  # Should include at least one tool

    directives = extract_directives(agent.content)
    assert len(directives) >= 1


@pytest.mark.parametrize(
    "model, alias_value, valid",
    [
        ("cheap", "openai:gpt-4o-mini", True),
        ("chain", ["openai:gpt-4o-mini", "ollama:qwen"], True),
        ("unknown", None, False),
    ],
)
def test_validate_agent_model_alias(tmp_path, monkeypatch, model, alias_value, valid):
    from tsugite.config import update_config

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    if alias_value:
        update_config(tmp_path / "tsugite" / "config.json", lambda cfg: cfg.model_aliases.update({model: alias_value}))
    agent_file = tmp_path / "a.md"
    agent_file.write_text(f"---\nname: a\nextends: none\nmodel: {model}\n---\n\n# A\n")

    errors = validate_agent(parse_agent_file(agent_file))

    assert (errors == []) is valid
