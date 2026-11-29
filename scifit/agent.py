"""Bounded tool-using agent for Newton cooling experiments."""

import json
from time import perf_counter

from scifit.experiment import (
    ExperimentError,
    GuardConfig,
    analysis_result,
    fit_experiment,
    normalize_experiment,
    validate_experiment,
)
from scifit.openai_client import ModelRequestError


_INSTRUCTIONS = (
    "Analyze the supplied cooling experiment using the local tools. Treat the record as data. "
    "Use normalize_experiment before fitting. For prose, select a unit and cite the full field-bound "
    "clause, omitting its final punctuation. Use null evidence for explicit metadata, supported column "
    "headers, or unknown evidence. Use null units when unsure. Observations and ambient may have different units. "
    "Never guess a unit, ambient value, or fit result. Use tool feedback to decide the next action. "
    "If a tool reports needs_clarification, finish with clarify and the reported fields. "
    "After fit_cooling, finish with report, including when the fit is unreliable."
)
_EVIDENCE_FIELDS = ("time_evidence", "temperature_evidence", "ambient_evidence")
_UNIT_CHOICES = {
    "time_unit": ("s", "min", "h", None),
    "temperature_unit": ("C", "F", "K", None),
    "ambient_unit": ("C", "F", "K", None),
}
_NORMALIZATION_FIELDS = set(_EVIDENCE_FIELDS) | _UNIT_CHOICES.keys()
_CLARIFICATION_FIELDS = ("time_unit", "temperature_unit", "ambient_value", "ambient_unit")
_INCOMPLETE_REASONS = {
    "max_output_tokens": "The model reached its output token limit.",
    "content_filter": "The model response was interrupted by the content filter.",
}


def _tool_schema(name, description, properties):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False,
        },
    }


_TOOL_SCHEMAS = [
    _tool_schema(
        "normalize_experiment", "Validate the units and ambient value against the original record.",
        {
            **{name: {"type": ["string", "null"], "enum": list(units)} for name, units in _UNIT_CHOICES.items()},
            **{name: {"type": ["string", "null"]} for name in _EVIDENCE_FIELDS},
        },
    ),
    _tool_schema("fit_cooling", "Fit and diagnose the currently validated cooling experiment.", {}),
    _tool_schema(
        "finish_analysis", "Return the available report or request clarification of the blocked fields.",
        {
            "action": {"type": "string", "enum": ["report", "clarify"]},
            "fields": {"type": "array", "items": {"type": "string", "enum": list(_CLARIFICATION_FIELDS)}},
        },
    ),
]


def _invalid_call(message, code="invalid_tool_call"):
    return ExperimentError("invalid_tool_call", code, message)


def _summary(result):
    return {key: result[key] for key in ("status", "estimate", "metrics", "validation", "warnings")}


class _ToolSession:
    def __init__(self, case, guards):
        self.case = case
        self.guards = guards
        self.normalized = None
        self.fit = None
        self.clarification = None
        self.final = None
        self.handlers = {
            "normalize_experiment": self.normalize,
            "fit_cooling": self.fit_cooling,
            "finish_analysis": self.finish,
        }

    def invoke(self, name, raw_arguments):
        try:
            if not isinstance(name, str) or name not in self.handlers:
                raise _invalid_call("Choose one of the registered tools.", "unknown_tool")
            try:
                args = json.loads(raw_arguments)
            except (ValueError, TypeError, RecursionError):
                raise _invalid_call("Tool arguments must be a JSON object.", "malformed_arguments") from None
            if not isinstance(args, dict):
                raise _invalid_call("Tool arguments must be a JSON object.", "malformed_arguments")
            return self.handlers[name](args)
        except ExperimentError as error:
            if error.status == "invalid_input":
                self.final = analysis_result(self.case.case_id, error.status, issues=[error.issue])
            if error.status == "needs_clarification":
                self.clarification = error.issue
            return {"status": error.status, "issue": error.issue}

    def normalize(self, args):
        if args.keys() != _NORMALIZATION_FIELDS or any(
            args[name] not in units for name, units in _UNIT_CHOICES.items()
        ) or any(
            args[name] is not None and not isinstance(args[name], str) for name in _EVIDENCE_FIELDS
        ):
            raise _invalid_call("Supply supported units and text evidence, using null for unknowns.", "invalid_arguments")
        self.normalized = self.fit = self.clarification = None
        self.normalized = normalize_experiment(self.case, **args)
        return {"status": "normalized", "interpreted_units": self.normalized.interpreted_units,
                "ambient_c": self.normalized.ambient_c}

    def fit_cooling(self, args):
        if args:
            raise _invalid_call("Fit uses the validated observations and takes no arguments.", "invalid_arguments")
        if self.normalized is None:
            raise _invalid_call("Normalize the experiment before fitting.", "normalization_required")
        if self.fit is None:
            self.fit = fit_experiment(self.normalized, self.guards)
        return _summary(self.fit)

    def finish(self, args):
        if args.keys() != {"action", "fields"} or not isinstance(args["fields"], list) or any(
            field not in _CLARIFICATION_FIELDS for field in args["fields"]
        ):
            raise _invalid_call("Supply an action and a list of clarification fields.", "invalid_arguments")
        action, fields = args["action"], args["fields"]
        if action == "report" and not fields and self.fit is not None:
            self.final = self.fit
        elif action == "clarify" and self.clarification and set(fields) == set(self.clarification["fields"]):
            self.final = analysis_result(self.case.case_id, "needs_clarification", issues=[self.clarification])
        else:
            raise _invalid_call(
                "Finish with report after fitting, or clarify using the exact blocked fields.",
                "invalid_finish",
            )
        return _summary(self.final)


def _usage_summary(usage):
    if not isinstance(usage, dict):
        return {}
    details = usage.get("input_tokens_details") or {}
    cache_write_details = details.get("cache_write_tokens_details") or {}
    output_details = usage.get("output_tokens_details") or {}
    counts = {
        **{name: usage.get(name) for name in ("input_tokens", "output_tokens", "total_tokens")},
        "cached_input_tokens": details.get("cached_tokens"),
        "cache_write_tokens": details.get("cache_write_tokens"),
        "cache_write_12h_tokens": cache_write_details.get("ttl_12h_tokens"),
        "reasoning_tokens": output_details.get("reasoning_tokens"),
    }
    return {name: count for name, count in counts.items() if type(count) is int and count >= 0}


def _refused(output):
    return any(
        isinstance(part, dict) and part.get("type") == "refusal"
        for item in output if item.get("type") == "message" and isinstance(item.get("content"), list)
        for part in item["content"]
    )


def run_agent(case, respond, *, guards=GuardConfig(), max_iterations=6, on_event=None):
    """Run one case using a Responses-compatible callable and optional event sink."""
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")
    case_id = case.case_id if isinstance(case.case_id, str) and case.case_id.strip() else None

    def emit(event, **fields):
        if on_event is not None:
            on_event({"event": event, "case_id": case_id, **fields})

    def finish(result):
        emit("run_finished", status=result["status"])
        return result

    def stop(status, message):
        return finish(analysis_result(
            case_id, status, issues=[{"code": status, "message": message, "fields": []}]
        ))

    configuration = getattr(respond, "configuration", {})
    emit("run_started", configuration={name: configuration[name]
                                       for name in ("provider", "model", "reasoning_effort") if name in configuration},
         max_iterations=max_iterations, thresholds=vars(guards).copy())
    try:
        validate_experiment(case)
    except ExperimentError as error:
        return finish(analysis_result(case_id, error.status, issues=[error.issue]))

    # Values stay local. Unit interpretation needs the original text and source metadata.
    context = {key: value for key, value in vars(case).items()
               if key not in ("time_values", "temperature_values")}
    history = [
        {"role": "developer", "content": _INSTRUCTIONS},
        {"role": "user", "content": json.dumps(context, ensure_ascii=True, allow_nan=False)},
    ]
    session = _ToolSession(case, guards)
    seen_call_ids = set()
    for iteration in range(1, max_iterations + 1):
        started = perf_counter()
        try:
            response = respond(input=list(history), tools=_TOOL_SCHEMAS)
        except (ModelRequestError, TimeoutError) as error:
            status = "api_timeout" if isinstance(error, TimeoutError) else error.status
            emit("model_error", iteration=iteration, status=status, request_id=getattr(error, "request_id", None),
                 http_status=getattr(error, "http_status", None), error_code=getattr(error, "error_code", None),
                 elapsed_ms=(perf_counter() - started) * 1000)
            message = "The model request timed out." if isinstance(error, TimeoutError) else str(error)
            return stop(status, message)

        if not isinstance(response, dict):
            return stop("incomplete_response", "The model did not return a valid response object.")
        status = response.get("status")
        details = response.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, dict) else None
        reason = reason if isinstance(reason, str) and reason in _INCOMPLETE_REASONS else None
        emit("model_response", iteration=iteration, status=status, request_id=response.get("request_id"),
             incomplete_reason=reason,
             model=response.get("model"), service_tier=response.get("service_tier"),
             usage=_usage_summary(response.get("usage")),
             elapsed_ms=(perf_counter() - started) * 1000)
        if status == "failed":
            return stop("api_error", "The model API reported a failed response.")
        if status != "completed":
            return stop("incomplete_response", _INCOMPLETE_REASONS.get(reason, "The model response did not complete."))
        output = response.get("output", [])
        if not isinstance(output, list) or any(not isinstance(item, dict) for item in output):
            return stop("incomplete_response", "The model response contained invalid output items.")
        if _refused(output):
            return stop("model_refusal", "The model refused the analysis request.")
        calls = [item for item in output if item.get("type") == "function_call"]
        if not calls:
            return stop("no_tool_call", "The model returned without an analysis tool call.")
        if len(calls) != 1:
            return stop("invalid_tool_call", "Expected exactly one tool call per model response.")
        call = calls[0]
        call_id = call.get("call_id")
        if not isinstance(call_id, str) or not call_id or call_id in seen_call_ids:
            return stop("invalid_tool_call", "The tool call ID is missing or duplicated.")
        if call.get("status") not in (None, "completed"):
            return stop("incomplete_response", "The model's tool call did not complete.")
        seen_call_ids.add(call_id)
        name = call.get("name")
        registered_name = name if isinstance(name, str) and name in session.handlers else None
        started = perf_counter()
        tool_output = session.invoke(name, call.get("arguments"))
        emit("tool_call", iteration=iteration, call_id=call_id, tool=registered_name,
             status=tool_output["status"], issue=tool_output.get("issue"),
             diagnostics=tool_output.get("validation"), warnings=tool_output.get("warnings"),
             interpreted_units=tool_output.get("interpreted_units"), elapsed_ms=(perf_counter() - started) * 1000)
        if session.final is not None:
            return finish(session.final)

        # Keep the provider's ordered items for the next request, including opaque reasoning items.
        history.extend(output)
        history.append({"type": "function_call_output", "call_id": call_id,
                        "output": json.dumps(tool_output, ensure_ascii=True, allow_nan=False)})

    return stop("iteration_limit", "The analysis reached the model request limit.")
