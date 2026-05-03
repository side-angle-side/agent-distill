"""Normalizer for ATIF-v1.2 trajectories used by LiveClawBench."""

from __future__ import annotations

import json
from typing import Any

from agent_distill.schemas import Observation, ObservationResult, Step, StepMetrics, ToolCall, Trajectory


def normalize_atif_trajectory(trajectory: dict[str, Any] | str) -> Trajectory:
    if isinstance(trajectory, str):
        trajectory = json.loads(trajectory)

    steps: list[Step] = []
    for index, raw_step in enumerate(trajectory.get("steps", []), start=1):
        source = raw_step.get("source", "unknown")
        if source == "agent":
            tool_calls = [
                ToolCall(
                    tool_call_id=str(call.get("tool_call_id") or f"call_{index}_{i}"),
                    tool_name=str(call.get("function_name") or call.get("name") or "unknown"),
                    arguments=call.get("arguments") if isinstance(call.get("arguments"), dict) else {},
                    raw_arguments=call.get("arguments") if isinstance(call.get("arguments"), str) else None,
                    raw=call,
                )
                for i, call in enumerate(raw_step.get("tool_calls") or [])
            ]
            observation = _normalize_observation(raw_step.get("observation"))
            metrics = raw_step.get("metrics") or {}
            steps.append(
                Step(
                    step_id=int(raw_step.get("step_id") or index),
                    source="assistant",
                    role="assistant",
                    message=raw_step.get("message"),
                    reasoning=raw_step.get("reasoning_content"),
                    tool_calls=tool_calls,
                    observation=observation,
                    metrics=StepMetrics(
                        prompt_tokens=metrics.get("prompt_tokens"),
                        completion_tokens=metrics.get("completion_tokens"),
                        cached_tokens=metrics.get("cached_tokens"),
                        total_tokens=metrics.get("total_tokens"),
                        raw=metrics,
                    )
                    if metrics
                    else None,
                    raw=raw_step,
                )
            )
        elif source == "user":
            steps.append(
                Step(
                    step_id=int(raw_step.get("step_id") or index),
                    source="user",
                    role="user",
                    message=raw_step.get("message"),
                    raw=raw_step,
                )
            )
        else:
            steps.append(
                Step(
                    step_id=int(raw_step.get("step_id") or index),
                    source="unknown",
                    role=str(source),
                    message=raw_step.get("message"),
                    raw=raw_step,
                )
            )

    return Trajectory(
        format="atif-v1.2",
        raw_events=list(trajectory.get("steps", [])),
        steps=steps,
        raw=trajectory,
    )


def _normalize_observation(raw_observation: Any) -> Observation | None:
    if not raw_observation:
        return None
    raw_results = raw_observation.get("results", []) if isinstance(raw_observation, dict) else []
    return Observation(
        results=[
            ObservationResult(
                source_call_id=result.get("source_call_id"),
                content=result.get("content"),
                raw=result,
            )
            for result in raw_results
        ],
        raw=raw_observation if isinstance(raw_observation, dict) else {"value": raw_observation},
    )

