import json
from dataclasses import replace

import pytest

from scifit.__main__ import main
from scifit.agent import run_agent
from scifit.cooling import cooling_model
from scifit.experiment import Experiment, fit_experiment, normalize_experiment
from scifit.openai_client import ModelRequestError


EVIDENCE = {
    "time_unit": None, "temperature_unit": None, "ambient_unit": None,
    "time_evidence": None, "temperature_evidence": None, "ambient_evidence": None,
}
REPORT = {"action": "report", "fields": []}


def experiment():
    times = [0, 30, 60, 90, 120]
    return Experiment("example", times, cooling_model(times, 90, 22, 0.005).tolist(),
                      time_unit="s", temperature_unit="C", ambient_value=22, ambient_unit="C")


def response(call_id, name, args, **extra):
    arguments = args if isinstance(args, str) else json.dumps(args)
    return {"status": "completed",
            "output": [{"type": "function_call", "call_id": call_id, "name": name, "arguments": arguments}],
            **extra}


def test_multistep_agent_reuses_the_scientific_pipeline():
    case = experiment()
    events = []
    steps = []
    opaque_reasoning = {"type": "reasoning", "encrypted_content": "opaque-provider-item"}

    def respond(*, input, tools):
        assert len(tools) == 3
        assert all(tool["strict"] for tool in tools)
        assert all(not tool["parameters"]["additionalProperties"] for tool in tools)
        steps.append(input)
        if len(steps) == 1:
            assert "temperature_values" not in json.loads(input[-1]["content"])
            reply = response("a", "normalize_experiment", EVIDENCE, model="sample-model",
                             usage={"input_tokens": 30, "raw_data": "do-not-log"}, request_id="req-1")
            reply["output"].insert(0, opaque_reasoning)
            return reply
        feedback = input[-1]
        assert feedback["type"] == "function_call_output"
        previous_result = json.loads(feedback["output"])
        if len(steps) == 2:
            assert input[2] == opaque_reasoning
            assert feedback["call_id"] == "a"
            assert previous_result["status"] == "normalized"
            return response("b", "fit_cooling", {})
        assert feedback["call_id"] == "b"
        assert previous_result["status"] == "ok"
        return response("c", "finish_analysis", REPORT)

    result = run_agent(case, respond, on_event=events.append)
    assert result == fit_experiment(normalize_experiment(case))
    assert [event["tool"] for event in events if event["event"] == "tool_call"] == [
        "normalize_experiment", "fit_cooling", "finish_analysis",
    ]
    assert events[-1]["status"] == "ok"
    assert events[1]["usage"] == {"input_tokens": 30}
    assert events[1]["request_id"] == "req-1"
    assert "opaque-provider-item" not in json.dumps(events)
    assert "do-not-log" not in json.dumps(events)


@pytest.mark.parametrize(
    ("case", "code", "fields"),
    [
        (replace(experiment(), time_column="time_min"), "unit_conflict", ["time_unit"]),
        (replace(experiment(), ambient_unit=None, ambient_value=None), "missing_ambient",
         ["ambient_value", "ambient_unit"]),
    ],
)
def test_blockers_can_be_returned_as_clarifications(case, code, fields):
    def respond(*, input, tools):
        if len(input) == 2:
            return response("a", "normalize_experiment", EVIDENCE)
        feedback = json.loads(input[-1]["output"])
        assert feedback["issue"]["code"] == code
        return response("b", "finish_analysis", {"action": "clarify", "fields": feedback["issue"]["fields"]})

    result = run_agent(case, respond)
    assert result["status"] == "needs_clarification"
    assert result["validation"]["issues"][0]["fields"] == fields
    assert result["estimate"] is None
    assert len(result["questions"]) == 1


def test_invalid_data_stops_before_model_contact():
    def must_not_call(**kwargs):
        pytest.fail("Invalid observations reached the model.")

    case = replace(experiment(), time_values=[0, 30, 30, 90, 120])
    result = run_agent(case, must_not_call)
    assert result["status"] == "invalid_input"
    assert result["validation"]["issues"][0]["code"] == "invalid_time"


@pytest.mark.parametrize(
    ("name", "args", "code"),
    [
        ("unknown", {}, "unknown_tool"),
        ("normalize_experiment", "{", "malformed_arguments"),
        ("normalize_experiment", "[]", "malformed_arguments"),
        ("normalize_experiment", {**EVIDENCE, "ambient_evidence": 22}, "invalid_arguments"),
        ("fit_cooling", {}, "normalization_required"),
        ("fit_cooling", {"ambient": 22}, "invalid_arguments"),
        ("finish_analysis", REPORT, "invalid_finish"),
    ],
)
def test_invalid_tool_calls_return_feedback_before_retry(name, args, code):
    count = 0

    def respond(*, input, tools):
        nonlocal count
        count += 1
        if count == 1:
            return response("a", name, args)
        feedback = json.loads(input[-1]["output"])
        assert input[-1]["call_id"] == "a"
        assert feedback["status"] == "invalid_tool_call"
        assert feedback["issue"]["code"] == code
        return response("b", "normalize_experiment", EVIDENCE)

    assert run_agent(experiment(), respond, max_iterations=2)["status"] == "iteration_limit"
    assert count == 2


def test_failed_renormalization_invalidates_an_old_fit():
    replies = iter([
        response("a", "normalize_experiment", EVIDENCE),
        response("b", "fit_cooling", {}),
        response("c", "normalize_experiment", {**EVIDENCE, "time_evidence": "Fabricated source"}),
        response("d", "finish_analysis", REPORT),
    ])
    events = []
    result = run_agent(experiment(), lambda **_: next(replies), max_iterations=4, on_event=events.append)
    assert result["status"] == "iteration_limit"
    assert result["estimate"] is None
    errors = [event["issue"]["code"] for event in events if event.get("issue")]
    assert errors == ["invalid_evidence", "invalid_finish"]


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        ({"status": "completed", "output": []}, "no_tool_call"),
        ({"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text"}]}]},
         "no_tool_call"),
        ({"status": "completed", "output": [{"type": "message", "content": [{"type": "refusal"}]}]},
         "model_refusal"),
        ({"status": "incomplete", "output": []}, "incomplete_response"),
        ({"status": "failed", "output": []}, "api_error"),
        ({"status": "completed", "output": None}, "incomplete_response"),
        (None, "incomplete_response"),
        (response(None, "fit_cooling", {}), "invalid_tool_call"),
        ({"status": "completed", "output": response("a", "fit_cooling", {})["output"] * 2},
         "invalid_tool_call"),
    ],
)
def test_invalid_or_unsuccessful_model_responses_stop(reply, status):
    calls = []

    def respond(**request):
        calls.append(request)
        return reply

    assert run_agent(experiment(), respond)["status"] == status
    assert len(calls) == 1


def test_duplicate_call_id_cannot_execute_again():
    events = []
    result = run_agent(experiment(), lambda **_: response("a", "normalize_experiment", EVIDENCE),
                       on_event=events.append)
    assert result["status"] == "invalid_tool_call"
    assert sum(event["event"] == "tool_call" for event in events) == 1


def test_an_incomplete_response_never_executes_its_tool():
    events = []
    reply = response("a", "normalize_experiment", EVIDENCE)
    reply.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    result = run_agent(experiment(), lambda **_: reply, on_event=events.append)
    assert result["status"] == "incomplete_response"
    assert "token limit" in result["validation"]["issues"][0]["message"]
    assert events[1]["incomplete_reason"] == "max_output_tokens"
    assert not any(event["event"] == "tool_call" for event in events)


@pytest.mark.parametrize("error", [
    TimeoutError(), ModelRequestError("api_error", "A model error", "req-2", 429),
])
def test_model_exceptions_have_observable_terminal_status(error):
    def respond(**kwargs):
        raise error

    events = []
    expected = "api_timeout" if isinstance(error, TimeoutError) else "api_error"
    assert run_agent(experiment(), respond, on_event=events.append)["status"] == expected
    assert events[1]["event"] == "model_error"
    assert events[1]["status"] == expected
    assert events[1]["request_id"] == getattr(error, "request_id", None)


def test_mock_cli_works_without_credentials(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["--mock", "--trace"]) == 0
    printed = capsys.readouterr()
    assert [result["status"] for result in json.loads(printed.out)] == [
        "ok", "needs_clarification", "unreliable_fit",
    ]
    assert json.loads(printed.err.splitlines()[0])["configuration"]["provider"] == "mock"
