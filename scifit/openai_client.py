"""OpenAI Responses API adapter for the local agent loop."""

import os
from pathlib import Path


_CONFIG_NAMES = ("SCIFIT_OPENAI_MODEL", "SCIFIT_REASONING_EFFORT", "OPENAI_API_KEY")
_KNOWN_ERROR_CODES = {
    "billing_hard_limit_reached", "insufficient_quota", "invalid_api_key",
    "invalid_request_error", "missing_required_parameter", "model_not_found",
    "organization_deactivated", "permission_denied", "rate_limit_exceeded",
    "unsupported_country_region_territory", "unsupported_value",
}


def _configuration(env_file):
    values = {name: os.environ.get(name, "").strip() for name in _CONFIG_NAMES}
    if not all(values.values()):
        from dotenv import dotenv_values

        file_values = dotenv_values(env_file, encoding="utf-8-sig", interpolate=False)
        for name, value in values.items():
            if not value:
                values[name] = (file_values.get(name) or "").strip()
    if not all(values.values()):
        raise ValueError("Set SCIFIT_OPENAI_MODEL, SCIFIT_REASONING_EFFORT and OPENAI_API_KEY for live runs.")
    return values


class ModelRequestError(RuntimeError):
    def __init__(self, status, message, request_id=None, http_status=None, error_code=None):
        super().__init__(message)
        self.status = status
        self.request_id = request_id
        self.http_status = http_status
        self.error_code = error_code


class OpenAIResponder:
    def __init__(self, env_file=None):
        if env_file is None:
            env_file = Path(__file__).resolve().parent.parent / ".env"
        values = _configuration(env_file)
        from openai import APIConnectionError, APIError, APITimeoutError, OpenAI

        self.configuration = {
            "provider": "openai",
            "model": values["SCIFIT_OPENAI_MODEL"],
            "reasoning_effort": values["SCIFIT_REASONING_EFFORT"],
        }
        self._api_error = APIError
        self._connection_error = APIConnectionError
        self._timeout_error = APITimeoutError
        self._client = OpenAI(api_key=values["OPENAI_API_KEY"], base_url="https://api.openai.com/v1",
                              timeout=30.0, max_retries=0)

    def _request(self, method, *args, **kwargs):
        try:
            return method(*args, **kwargs)
        except self._timeout_error:
            raise ModelRequestError("api_timeout", "The OpenAI request timed out.") from None
        except self._connection_error:
            raise ModelRequestError("api_error", "Could not connect to OpenAI.", error_code="connection_error") from None
        except self._api_error as error:
            code = getattr(error, "code", None)
            raise ModelRequestError(
                "api_error", "The OpenAI request failed.",
                getattr(error, "request_id", None), getattr(error, "status_code", None),
                code if isinstance(code, str) and code in _KNOWN_ERROR_CODES else None,
            ) from None

    def verify_model(self):
        model = self._request(self._client.models.retrieve, self.configuration["model"])
        return {"model": model.id, "request_id": model._request_id}

    def __call__(self, *, input, tools):
        response = self._request(
            self._client.responses.create,
            model=self.configuration["model"],
            reasoning={"effort": self.configuration["reasoning_effort"]},
            input=input,
            tools=tools,
            parallel_tool_calls=False,
            max_output_tokens=4096,
            store=False,
            service_tier="default",
            include=["reasoning.encrypted_content"],
        )
        return {**response.model_dump(mode="json", exclude_none=True), "request_id": response._request_id}

    def close(self):
        self._client.close()
