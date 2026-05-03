"""Export canonical records to ChatML-style training messages."""

from __future__ import annotations

import json
from typing import Any, Literal

from agent_distill.schemas import Record, Step, ToolCall

ToolFormat = Literal["openai"]


def record_to_chatml_messages(record: Record, tool_format: ToolFormat = "openai") -> list[dict[str, Any]]:
    """Convert a normalized record into ChatML/OpenAI-style messages.

    The exporter keeps only user/assistant/tool-facing steps. System prompt is
    emitted as the first message when present.
    """

    if tool_format != "openai":
        raise ValueError(f"Unsupported tool format: {tool_format}")

    messages: list[dict[str, Any]] = []
    if record.task.system_prompt:
        messages.append({"role": "system", "content": record.task.system_prompt})

    emitted_user_prompt = False
    if record.task.user_prompt:
        messages.append({"role": "user", "content": record.task.user_prompt})
        emitted_user_prompt = True

    for step in record.trajectory.steps:
        if step.source == "system":
            if not record.task.system_prompt and step.message:
                messages.insert(0, {"role": "system", "content": step.message})
            continue

        if step.source == "user":
            if emitted_user_prompt and step.message == record.task.user_prompt:
                continue
            messages.append({"role": "user", "content": step.message or ""})
            continue

        if step.source == "assistant":
            messages.append(_assistant_step_to_message(step))
            if step.observation:
                for result in step.observation.results:
                    if result.content is None and result.stdout is None and result.stderr is None:
                        continue
                    content = result.content
                    if content is None:
                        content = "\n".join(
                            part
                            for part in [
                                f"stdout:\n{result.stdout}" if result.stdout is not None else "",
                                f"stderr:\n{result.stderr}" if result.stderr is not None else "",
                            ]
                            if part
                        )
                    tool_message: dict[str, Any] = {
                        "role": "tool",
                        "content": content,
                    }
                    if result.source_call_id:
                        tool_message["tool_call_id"] = result.source_call_id
                    messages.append(tool_message)
            continue

        if step.source == "tool" and step.observation:
            for result in step.observation.results:
                messages.append(
                    {
                        "role": "tool",
                        "content": result.content or "",
                        **({"tool_call_id": result.source_call_id} if result.source_call_id else {}),
                    }
                )

    return messages


def _assistant_step_to_message(step: Step) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": step.message or "",
    }
    if step.tool_calls:
        msg["tool_calls"] = [_tool_call_to_openai(call) for call in step.tool_calls]
    return msg


def _tool_call_to_openai(call: ToolCall) -> dict[str, Any]:
    return {
        "id": call.tool_call_id,
        "type": "function",
        "function": {
            "name": call.tool_name,
            "arguments": call.raw_arguments
            if call.raw_arguments is not None
            else json.dumps(call.arguments, ensure_ascii=False, sort_keys=True),
        },
    }

