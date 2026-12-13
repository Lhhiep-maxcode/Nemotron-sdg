from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, AuthenticationError, BadRequestError, InternalServerError

from retrieval_sdg import execution
from retrieval_sdg.conversation.config import ConversationSimulatorConfig
from retrieval_sdg.conversation.generator import ConversationSimulatorGenerator
from retrieval_sdg.conversation.incremental_generator import IncrementalConversationSimulatorGenerator
from retrieval_sdg.core import llm


@pytest.fixture
def retry_generator(monkeypatch):
    events = []
    failures = []
    cfg = {"tools": [], "engine": {"num_samples": 2}}
    monkeypatch.setattr(execution, "_sink", lambda rec: execution._publish_record(
        rec, cfg, SimpleNamespace(put=events.append)))
    monkeypatch.setattr(execution, "_failure_sink", lambda sample_id, detail: failures.append((sample_id, detail)))
    monkeypatch.setattr(execution, "_sample_max_attempts", 3)
    monkeypatch.setattr(execution, "_sample_retry_delay", 0)
    generator = object.__new__(IncrementalConversationSimulatorGenerator)
    generator._config = ConversationSimulatorConfig(name="conversation_messages")
    return generator, events, failures


def test_retry_starts_from_original_seed_and_publishes_only_success(retry_generator, monkeypatch):
    generator, events, failures = retry_generator
    seed = {execution.SAMPLE_ID: "sample", "query": "Original question", "persona": {"value": "original"}}
    calls = []

    def generate(self, data):
        calls.append(deepcopy(data))
        data["persona"]["value"] = "mutated"
        if len(calls) == 1:
            raise execution.SampleGenerationError("Insufficient tool hops: 1/3")
        return {**data, "conversation_messages": '[{"role":"assistant","content":"Answer"}]'}

    monkeypatch.setattr(ConversationSimulatorGenerator, "generate", generate)
    generator.generate(seed)
    assert len(calls) == 2 and calls[0] == calls[1] == seed
    assert seed["persona"]["value"] == "original"
    assert len(events) == 1 and events[0][0:2] == ("sample", "sample")
    assert failures[0][1]["will_retry"] and not failures[0][1]["fatal"]


def test_exhausted_empty_sample_stays_unfinished_and_next_sample_runs(retry_generator, monkeypatch):
    generator, events, failures = retry_generator
    calls = []

    def generate(self, data):
        calls.append(data["query"])
        data["conversation_messages"] = "[]" if data["query"] == "bad" else '[{"content":"Answer"}]'
        return data

    monkeypatch.setattr(ConversationSimulatorGenerator, "generate", generate)
    result = generator.generate({execution.SAMPLE_ID: "bad-id", "query": "bad"})
    assert result["conversation_messages"] == "[]"
    assert "sample_attempts_exhausted" in result["conversation_metadata"]
    assert len(failures) == 3 and events == []
    assert [detail["will_retry"] for _, detail in failures] == [True, True, False]
    generator.generate({execution.SAMPLE_ID: "good-id", "query": "good"})
    assert calls == ["bad", "bad", "bad", "good"]
    assert len(events) == 1 and events[0][1] == "good-id"


@pytest.mark.parametrize("failure", ["auth", "request", "code"])
def test_permanent_configuration_and_code_errors_remain_fatal(retry_generator, monkeypatch, failure):
    generator, events, failures = retry_generator
    response = httpx.Response(401 if failure == "auth" else 400,
                              request=httpx.Request("POST", "http://mock.test"))
    error = AuthenticationError("Invalid key", response=response, body=None) if failure == "auth" else \
        BadRequestError("Unsupported argument", response=response, body=None) if failure == "request" else \
        TypeError("Code bug")

    def generate(self, data):
        raise error

    monkeypatch.setattr(ConversationSimulatorGenerator, "generate", generate)
    with pytest.raises(type(error)):
        generator.generate({execution.SAMPLE_ID: "sample", "query": "Question"})
    assert events == [] and len(failures) == 1
    assert failures[0][1]["fatal"] and not failures[0][1]["will_retry"]


@pytest.mark.parametrize("kind", ["connection", "server"])
def test_transient_api_failures_are_retryable(kind):
    request = httpx.Request("POST", "http://mock.test")
    error = APIConnectionError(request=request) if kind == "connection" else \
        InternalServerError("Try again", response=httpx.Response(503, request=request), body=None)
    assert execution.retryable_sample_error(error)


def test_empty_response_reports_finish_reason_without_logging_prompt(monkeypatch, caplog):
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="", tool_calls=None), finish_reason="length")],
        usage=SimpleNamespace(completion_tokens=100))
    registry = {"model": "mock", "params": {"max_tokens": 100},
                "client": SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
                    create=lambda **kwargs: response)))}
    monkeypatch.setitem(llm._DIRECT_CLIENTS, "empty-test", registry)
    assert llm._direct_completion("empty-test", [{"role": "user", "content": "private prompt"}])["content"] == ""
    assert "alias=empty-test" in caplog.text and "finish_reason=length" in caplog.text
    assert "completion_tokens=100" in caplog.text
    assert "private prompt" not in caplog.text


def test_tool_call_with_empty_content_is_valid_and_not_reported_as_empty(monkeypatch, caplog):
    call = SimpleNamespace(id="call", type="function", function=SimpleNamespace(name="search", arguments="{}"))
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="", tool_calls=[call]), finish_reason="tool_calls")])
    monkeypatch.setitem(llm._DIRECT_CLIENTS, "tool-test", {"model": "mock", "params": {},
        "client": SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)))})
    result = llm._direct_completion("tool-test", [{"role": "user", "content": "Question"}])
    assert result["tool_calls"][0]["function"]["name"] == "search"
    assert "Empty model response" not in caplog.text
