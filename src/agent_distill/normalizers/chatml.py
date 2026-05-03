"""Normalizer for ChatML/OpenAI-style message lists."""

from __future__ import annotations

import json
from typing import Any

from agent_distill.schemas import Observation, ObservationResult, Step, ToolCall, Trajectory


def normalize_chatml_messages(messages: list[dict[str, Any]]) -> Trajectory:
    steps: list[Step] = []
    pending_tool_step: Step | None = None

    for index, message in enumerate(messages, start=1):
        role = message.get("role", "unknown")
        if role == "assistant":
            tool_calls = [_normalize_chatml_tool_call(call, index, i) for i, call in enumerate(message.get("tool_calls") or [])]
            pending_tool_step = Step(
                step_id=index,
                source="assistant",
                role="assistant",
                message=message.get("content"),
                tool_calls=tool_calls,
                raw=message,
            )
            steps.append(pending_tool_step)
        elif role == "tool":
            result = ObservationResult(
                source_call_id=message.get("tool_call_id"),
                content=message.get("content"),
                raw=message,
            )
            if pending_tool_step is not None:
                if pending_tool_step.observation is None:
                    pending_tool_step.observation = Observation()
                pending_tool_step.observation.results.append(result)
            else:
                steps.append(
                    Step(
                        step_id=index,
                        source="tool",
                        role="tool",
                        observation=Observation(results=[result], raw=message),
                        raw=message,
                    )
                )
        else:
            pending_tool_step = None
            steps.append(
                Step(
                    step_id=index,
                    source=role if role in {"system", "user"} else "unknown",
                    role=role,
                    message=message.get("content"),
                    raw=message,
                )
            )

    return Trajectory(format="chatml", raw_events=messages, steps=steps)


def _normalize_chatml_tool_call(call: dict[str, Any], step_index: int, call_index: int) -> ToolCall:
    function = call.get("function") or {}
    raw_args = function.get("arguments")
    args: dict[str, Any] = {}
    if isinstance(raw_args, dict):
        args = raw_args
        raw_args = None
    elif isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                args = parsed
        except json.JSONDecodeError:
            pass

    return ToolCall(
        tool_call_id=str(call.get("id") or f"call_{step_index}_{call_index}"),
        tool_name=str(function.get("name") or call.get("name") or "unknown"),
        arguments=args,
        raw_arguments=raw_args,
        raw=call,
    )

