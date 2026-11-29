"""Exercise the real SDK against an in-memory HTTP transport."""

import json

import pytest

from scifit.__main__ import _mock_cases, _mock_response
from scifit.agent import run_agent
from scifit.openai_client import OpenAIResponder


@pytest.fixture
def local_sdk(monkeypatch):
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    sdk = openai.OpenAI
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setenv("SCIFIT_OPENAI_MODEL", "configured-model")
    monkeypatch.setenv("SCIFIT_REASONING_EFFORT", "low")

    def connect(handler):
        def create(**kwargs):
            transport = httpx.MockTransport(handler)
            return sdk(http_client=httpx.Client(transport=transport), **kwargs)

        monkeypatch.setattr(openai, "OpenAI", create)
        return OpenAIResponder()

    return httpx, connect


def test_responses_sdk_round_trip_with_local_transport(local_sdk):
    httpx, connect = local_sdk
    requests = []

    def handler(request):
        assert request.url.host == "api.openai.com"
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content)
        requests.append(body)
        assert body["model"] == "configured-model"
        assert body["reasoning"] == {"effort": "low"}
        assert body["store"] is False
        assert body["parallel_tool_calls"] is False
        assert body["service_tier"] == "default"
        assert "reasoning.encrypted_content" in body["include"]
        if len(requests) > 1:
            assert any(item.get("encrypted_content") == "opaque" for item in body["input"])
        reply = _mock_response(input=body["input"], tools=body["tools"])
        reply.update(id=f"resp_{len(requests)}", object="response", model="configured-model",
                     usage={"input_tokens": 40, "output_tokens": 10, "total_tokens": 50,
                            "input_tokens_details": {"cached_tokens": 5, "cache_write_tokens": 0},
                            "output_tokens_details": {"reasoning_tokens": 4}})
        reply["output"].insert(0, {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"})
        return httpx.Response(200, json=reply, headers={"x-request-id": f"req_{len(requests)}"})

    respond = connect(handler)
    events = []
    try:
        result = run_agent(_mock_cases()[0], respond, on_event=events.append)
    finally:
        respond.close()
    assert result["status"] == "ok"
    assert len(requests) == 3
    assert events[1]["request_id"] == "req_1"
    assert events[1]["usage"]["total_tokens"] == 50
    assert events[1]["usage"]["cached_input_tokens"] == 5
    assert events[1]["usage"]["reasoning_tokens"] == 4
    assert "opaque" not in json.dumps(events)


@pytest.mark.parametrize(("failure", "status"), [("timeout", "api_timeout"), ("rate_limit", "api_error")])
def test_sdk_errors_are_mapped_without_retries_or_raw_payloads(local_sdk, failure, status):
    httpx, connect = local_sdk
    calls = []

    def handler(request):
        calls.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("local timeout detail", request=request)
        return httpx.Response(429, json={"error": {"message": "local private error detail",
                                                   "code": "insufficient_quota"}},
                              headers={"x-request-id": "req_limit"})

    respond = connect(handler)
    events = []
    try:
        result = run_agent(_mock_cases()[0], respond, on_event=events.append)
    finally:
        respond.close()
    assert result["status"] == status
    assert len(calls) == 1
    assert "detail" not in json.dumps([result, events])
    if failure == "rate_limit":
        assert events[1]["http_status"] == 429
        assert events[1]["request_id"] == "req_limit"
        assert events[1]["error_code"] == "insufficient_quota"


def test_model_access_check_uses_metadata_endpoint(local_sdk):
    httpx, connect = local_sdk
    paths = []

    def handler(request):
        paths.append(request.url.path)
        assert request.method == "GET"
        return httpx.Response(200, json={"id": "configured-model", "object": "model"},
                              headers={"x-request-id": "req_model"})

    respond = connect(handler)
    try:
        assert respond.verify_model() == {"model": "configured-model", "request_id": "req_model"}
    finally:
        respond.close()
    assert paths == ["/v1/models/configured-model"]


def test_project_dotenv_supplies_missing_values_and_shell_overrides(monkeypatch, tmp_path):
    openai = pytest.importorskip("openai")
    from types import SimpleNamespace

    file = tmp_path / ".env"
    file.write_text(
        "OPENAI_API_KEY='local-only-placeholder'\n"
        "SCIFIT_OPENAI_MODEL=dotenv-model\n"
        "SCIFIT_REASONING_EFFORT=low\n",
        encoding="utf-8-sig",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("SCIFIT_OPENAI_MODEL", raising=False)
    monkeypatch.setenv("SCIFIT_REASONING_EFFORT", "medium")

    def local_client(**kwargs):
        assert kwargs["api_key"] == "local-only-placeholder"
        return SimpleNamespace()

    monkeypatch.setattr(openai, "OpenAI", local_client)
    respond = OpenAIResponder(env_file=file)
    assert respond.configuration == {"provider": "openai", "model": "dotenv-model", "reasoning_effort": "medium"}
