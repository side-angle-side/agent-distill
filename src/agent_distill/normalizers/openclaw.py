"""Normalizer for OpenClaw session-v3 message events."""

from __future__ import annotations

import json
from typing import Any

from agent_distill.schemas import Observation, ObservationResult, Step, StepMetrics, ToolCall, Trajectory


def normalize_openclaw_events(events: list[dict[str, Any]]) -> Trajectory:
    steps: list[Step] = []
    pending_tool_step: Step | None = None

    for index, event in enumerate(events, start=1):
        message = event.get("message", {}) if event.get("type") == "message" else {}
        role = message.get("role", "unknown")
        content = message.get("content", "")

        if role == "assistant":
            text, tool_calls = _extract_assistant_content(content, index)
            metrics = _extract_usage(message.get("usage") or {})
            pending_tool_step = Step(
                step_id=index,
                source="assistant",
                role="assistant",
                message=text,
                tool_calls=tool_calls,
                metrics=metrics,
                raw=event,
            )
            steps.append(pending_tool_step)
        elif role == "toolResult":
            result = ObservationResult(
                source_call_id=message.get("toolCallId") or message.get("tool_call_id"),
                content=content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                raw=event,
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
                        role="toolResult",
                        observation=Observation(results=[result], raw=event),
                        raw=event,
                    )
                )
        elif role in {"user", "system"}:
            pending_tool_step = None
            steps.append(
                Step(
                    step_id=index,
                    source=role,
                    role=role,
                    message=_content_to_text(content),
                    raw=event,
                )
            )
        else:
            pending_tool_step = None
            steps.append(
                Step(
                    step_id=index,
                    source="unknown",
                    role=role,
                    message=_content_to_text(content),
                    raw=event,
                )
            )

    return Trajectory(format="openclaw-session-v3", raw_events=events, steps=steps)


def _extract_assistant_content(content: Any, step_index: int) -> tuple[str | None, list[ToolCall]]:
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return _content_to_text(content), []

    texts: list[str] = []
    calls: list[ToolCall] = []
    for idx, block in enumerate(content):
        if not isinstance(block, dict):
            texts.append(str(block))
            continue
        block_type = block.get("type")
        if block_type == "text":
            texts.append(str(block.get("text", "")))
        elif block_type in {"toolCall", "tool_use"}:
            calls.append(_normalize_openclaw_tool_call(block, step_index, idx))

    text = "\n".join(part for part in texts if part).strip() or None
    return text, calls


def _normalize_openclaw_tool_call(block: dict[str, Any], step_index: int, block_index: int) -> ToolCall:
    raw_args = block.get("arguments") or block.get("input") or {}
    args: dict[str, Any] = {}
    raw_arg_text: str | None = None
    if isinstance(raw_args, dict):
        args = raw_args
    elif isinstance(raw_args, str):
        raw_arg_text = raw_args
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                args = parsed
        except json.JSONDecodeError:
            pass

    return ToolCall(
        tool_call_id=str(block.get("id") or block.get("toolCallId") or f"call_{step_index}_{block_index}"),
        tool_name=str(block.get("name") or block.get("function_name") or "unknown"),
        arguments=args,
        raw_arguments=raw_arg_text,
        raw=block,
    )


def _content_to_text(content: Any) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(block))
        return "\n".join(part for part in parts if part)
    return json.dumps(content, ensure_ascii=False)


def _extract_usage(usage: dict[str, Any]) -> StepMetrics | None:
    if not usage:
        return None
    cost = usage.get("cost") or {}
    return StepMetrics(
        prompt_tokens=usage.get("input") or usage.get("prompt_tokens"),
        completion_tokens=usage.get("output") or usage.get("completion_tokens"),
        cached_tokens=usage.get("cacheRead") or usage.get("cached_tokens"),
        total_tokens=usage.get("totalTokens") or usage.get("total_tokens"),
        cost_usd=cost.get("total") if isinstance(cost, dict) else None,
        raw=usage,
    )

