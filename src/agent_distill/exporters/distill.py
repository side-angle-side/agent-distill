"""Export canonical records into distillation datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_distill.exporters.chatml import record_to_chatml_messages
from agent_distill.schemas import Record, Step, dataclass_to_dict
from agent_distill.validators.reproducibility import assess_reproducibility


def record_metadata(record: Record) -> dict[str, Any]:
    repro = assess_reproducibility(record)
    return {
        "record_id": record.record_id,
        "source": record.source.name,
        "source_task_id": record.task.source_task_id,
        "domain": record.task.domain,
        "trajectory_format": record.trajectory.format,
        "score": record.score.overall,
        "passed": record.score.passed,
        "reproducible": repro.ok,
        "missing_reproducibility": repro.missing,
        "quality": record.labels.quality.quality,
        "safety": dataclass_to_dict(record.labels.safety),
    }


def record_to_sft_example(record: Record) -> dict[str, Any] | None:
    messages = record_to_chatml_messages(record)
    if not any(message.get("role") == "assistant" for message in messages):
        return None
    return {
        "messages": messages,
        "metadata": record_metadata(record),
    }


def record_to_tool_trajectory_example(record: Record) -> dict[str, Any] | None:
    tool_steps = []
    for step in record.trajectory.steps:
        if not step.tool_calls:
            continue
        tool_steps.append(
            {
                "step_id": step.step_id,
                "session_id": step.session_id,
                "message": step.message,
                "reasoning": step.reasoning,
                "tool_calls": [dataclass_to_dict(call) for call in step.tool_calls],
                "observation": dataclass_to_dict(step.observation) if step.observation else None,
                "metrics": dataclass_to_dict(step.metrics) if step.metrics else None,
            }
        )
    if not tool_steps:
        return None
    return {
        "record_id": record.record_id,
        "source": record.source.name,
        "task": {
            "source_task_id": record.task.source_task_id,
            "domain": record.task.domain,
            "user_prompt": record.task.user_prompt,
        },
        "steps": tool_steps,
        "metadata": record_metadata(record),
    }


def record_to_step_action_examples(record: Record) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    context_messages: list[dict[str, Any]] = []

    if record.task.system_prompt:
        context_messages.append({"role": "system", "content": record.task.system_prompt})
    if record.task.user_prompt:
        context_messages.append({"role": "user", "content": record.task.user_prompt})

    for step in record.trajectory.steps:
        if step.source == "system":
            if step.message:
                context_messages.append({"role": "system", "content": step.message})
            continue
        if step.source == "user":
            if step.message and step.message != record.task.user_prompt:
                context_messages.append({"role": "user", "content": step.message})
            continue
        if step.source != "assistant":
            _append_observation_to_context(context_messages, step)
            continue

        if step.message or step.tool_calls:
            examples.append(
                {
                    "record_id": record.record_id,
                    "source": record.source.name,
                    "step_id": step.step_id,
                    "context_messages": list(context_messages),
                    "target_message": step.message,
                    "target_tool_calls": [dataclass_to_dict(call) for call in step.tool_calls],
                    "metadata": record_metadata(record),
                }
            )

        context_messages.append(_assistant_step_to_message(step))
        if step.observation:
            for result in step.observation.results:
                context_messages.append(
                    {
                        "role": "tool",
                        "content": result.content or result.stdout or "",
                        **({"tool_call_id": result.source_call_id} if result.source_call_id else {}),
                    }
                )

    return examples


def export_distill_records(records: list[Record], output_dir: str | Path) -> dict[str, int]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    sft_count = 0
    tool_count = 0
    step_count = 0

    with (
        (output / "sft_messages.jsonl").open("w", encoding="utf-8") as sft_fh,
        (output / "tool_trajectories.jsonl").open("w", encoding="utf-8") as tool_fh,
        (output / "step_actions.jsonl").open("w", encoding="utf-8") as step_fh,
    ):
        for record in records:
            sft = record_to_sft_example(record)
            if sft:
                sft_fh.write(_json_line(sft))
                sft_count += 1

            tool = record_to_tool_trajectory_example(record)
            if tool:
                tool_fh.write(_json_line(tool))
                tool_count += 1

            for step in record_to_step_action_examples(record):
                step_fh.write(_json_line(step))
                step_count += 1

    return {
        "sft_messages": sft_count,
        "tool_trajectories": tool_count,
        "step_actions": step_count,
    }


def _assistant_step_to_message(step: Step) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": step.message or ""}
    if step.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.tool_call_id,
                "type": "function",
                "function": {
                    "name": call.tool_name,
                    "arguments": call.raw_arguments
                    if call.raw_arguments is not None
                    else json.dumps(call.arguments, ensure_ascii=False, sort_keys=True),
                },
            }
            for call in step.tool_calls
        ]
    return message


def _append_observation_to_context(context_messages: list[dict[str, Any]], step: Step) -> None:
    if not step.observation:
        return
    for result in step.observation.results:
        context_messages.append(
            {
                "role": "tool",
                "content": result.content or result.stdout or "",
                **({"tool_call_id": result.source_call_id} if result.source_call_id else {}),
            }
        )


def _json_line(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"
