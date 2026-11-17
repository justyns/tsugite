"""Examples in the built-in skills must match what the code accepts."""

import inspect
import re

from tsugite.agent_runner.steps import evaluate_loop_condition
from tsugite.skill_discovery import get_builtin_skills_path
from tsugite.tools import schedule


def _skill_text(name: str) -> str:
    return (get_builtin_skills_path() / name / "SKILL.md").read_text()


def test_scheduling_skill_documents_real_parameters_and_tools():
    text = _skill_text("scheduling")
    assert "agent_file" in inspect.signature(schedule.schedule_create).parameters
    assert "- `agent_file` " in text
    assert "- `agent` " not in text
    assert "`agent` parameter" not in text
    for name in (
        "schedule_update",
        "schedule_run",
        "schedule_status",
        "schedule_cleanup",
        "background_task",
        "list_running_tasks",
    ):
        assert callable(getattr(schedule, name))
        assert f"`{name}(" in text


def test_agent_basics_repeat_until_example_evaluates():
    condition = re.search(r'repeat_until="([^"]*DONE[^"]*)"', _skill_text("tsugite-agent-basics")).group(1)
    assert evaluate_loop_condition(condition, {"result": "x DONE"}) is True
    assert evaluate_loop_condition(condition, {"result": "x"}) is False


def test_skill_authoring_has_no_stray_raw_tags():
    text = _skill_text("skill-authoring")
    assert text.count("{% raw %}") == 1
    assert text.count("{% endraw %}") == 1
