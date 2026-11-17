"""A model alias that resolves to a chain falls back between members on provider failures."""

import httpx
import pytest

from tsugite.config import Config
from tsugite.core.agent import TsugiteAgent
from tsugite.events.bus import EventBus
from tsugite.models import resolve_model_chain, unavailable_models
from tsugite.providers import get_provider
from tsugite.providers.base import CompletionResponse, StreamChunk, Usage

FINAL = 'Thought: ok.\n\n```python-exec\nfinal_answer("done")\n```'


def _http_error(status):
    request = httpx.Request("POST", "http://provider.test")
    return httpx.HTTPStatusError("failed", request=request, response=httpx.Response(status, request=request))


@pytest.fixture(autouse=True)
def _clean_unavailable():
    unavailable_models.clear()
    yield
    unavailable_models.clear()


@pytest.fixture
def aliases(monkeypatch):
    def install(**raw):
        parsed = Config(model_aliases=raw).model_aliases
        monkeypatch.setattr("tsugite.config.get_model_alias", parsed.get)

    return install


class _Calls(list):
    failures: dict


@pytest.fixture
def calls(monkeypatch):
    """Models the provider is asked for; `failures[model]` is raised instead of answering."""
    made = _Calls()
    failures = made.failures = {}

    async def acompletion(messages, model, stream, **kwargs):
        made.append(model)
        if model in failures:
            raise failures[model]
        return CompletionResponse(content=FINAL, usage=Usage(total_tokens=5), cost=0.0)

    monkeypatch.setattr(get_provider("openai"), "acompletion", acompletion)
    return made


def _agent(alias):
    return TsugiteAgent(model_string=alias, tools=[], max_turns=2)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("openai:a", ["openai:a"]),
        (["openai:a", "openai:b"], ["openai:a", "openai:b"]),
    ],
)
def test_alias_value_shapes_resolve_to_a_chain(aliases, value, expected):
    aliases(mine=value)
    assert resolve_model_chain("mine") == expected
    assert resolve_model_chain("openai:direct") == ["openai:direct"]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [_http_error(429), _http_error(503), _http_error(401), TimeoutError("timed out")])
async def test_transient_failure_moves_to_the_next_member_without_being_remembered(aliases, calls, error):
    aliases(frontier=["openai:m1", "openai:m2"])
    calls.failures["m1"] = error

    assert await _agent("frontier").run("go") == "done"
    assert calls == ["m1", "m2"]
    assert not unavailable_models


@pytest.mark.asyncio
async def test_duplicate_chain_member_does_not_loop(aliases, calls):
    aliases(frontier=["openai:m1", "openai:m1"])
    calls.failures["m1"] = _http_error(503)

    with pytest.raises(RuntimeError, match="No available model left"):
        await _agent("frontier").run("go")
    assert calls == ["m1", "m1"]


@pytest.mark.asyncio
async def test_permanent_failure_is_remembered(aliases, calls):
    aliases(frontier=["openai:m1", "openai:m2"])
    calls.failures["m1"] = RuntimeError("The 'm1' model is not supported when using Codex with a ChatGPT account.")

    await _agent("frontier").run("go")
    await _agent("frontier").run("go")

    assert calls == ["m1", "m2", "m2"]


@pytest.mark.asyncio
async def test_context_overflow_does_not_move_to_the_next_member(aliases, calls):
    aliases(frontier=["openai:m1", "openai:m2"])
    calls.failures["m1"] = RuntimeError("Prompt is too long")

    with pytest.raises(RuntimeError, match="too long"):
        await _agent("frontier").run("go")
    assert calls == ["m1"]


@pytest.mark.asyncio
async def test_pre_llm_call_failure_does_not_advance_the_chain(aliases, calls):
    aliases(frontier=["openai:m1", "openai:m2"])

    async def hook(messages, model):
        raise httpx.ConnectError("hook down")

    agent = _agent("frontier")
    agent._pre_llm_call = hook

    with pytest.raises(httpx.ConnectError):
        await agent.run("go")
    assert calls == []
    assert not unavailable_models


@pytest.mark.asyncio
async def test_plain_model_is_not_filtered_after_an_entitlement_error(aliases, calls):
    aliases(frontier=["openai:m1", "openai:m2"])
    calls.failures["m1"] = RuntimeError("The 'm1' model is not supported when using Codex with a ChatGPT account.")
    await _agent("frontier").run("go")

    calls.failures.clear()
    assert await _agent("openai:m1").run("go") == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("first_chunk", [{"content": "partial"}, {"reasoning_content": "thinking"}])
async def test_failure_after_streamed_output_does_not_move_to_the_next_member(aliases, monkeypatch, first_chunk):
    aliases(frontier=["openai:m1", "openai:m2"])
    made = []

    async def acompletion(messages, model, stream, **kwargs):
        made.append(model)

        async def chunks():
            yield StreamChunk(**first_chunk)
            raise _http_error(503)

        return chunks()

    monkeypatch.setattr(get_provider("openai"), "acompletion", acompletion)
    agent = TsugiteAgent(model_string="frontier", tools=[], max_turns=2, event_bus=EventBus())

    with pytest.raises(httpx.HTTPStatusError):
        await agent.run("go", stream=True)
    assert made == ["m1"]


def test_resume_context_goes_only_to_members_of_the_first_provider(aliases, monkeypatch):
    aliases(frontier=["openai:m1", "ollama:m2"])
    contexts = {}
    for name in ("openai", "ollama"):
        monkeypatch.setattr(get_provider(name), "set_context", lambda name=name, **kw: contexts.__setitem__(name, kw))

    agent = TsugiteAgent(
        model_string="frontier", tools=[], resume_session="s1", resume_after_compaction=True, resume_cost_baseline=1.5
    )
    assert contexts["openai"]["resume_session"] == "s1"

    agent._bind_member(1)
    assert "resume_session" not in contexts["ollama"]
    assert "resume_after_compaction" not in contexts["ollama"]
    assert "resume_cost_baseline" not in contexts["ollama"]
    assert contexts["ollama"]["previous_messages"] == agent.previous_messages
