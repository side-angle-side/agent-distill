import json

from agent_distill.exporters.distill import (
    export_distill_records,
    record_to_sft_example,
    record_to_step_action_examples,
    record_to_tool_trajectory_example,
)
from agent_distill.schemas import (
    EnvironmentSpec,
    Observation,
    ObservationResult,
    Record,
    SourceInfo,
    Step,
    TaskSpec,
    ToolCall,
    Trajectory,
)


def test_distill_exports_sft_tool_and_step_examples(tmp_path):
    record = _tool_record()

    sft = record_to_sft_example(record)
    tool = record_to_tool_trajectory_example(record)
    steps = record_to_step_action_examples(record)

    assert sft is not None
    assert sft["messages"][0]["role"] == "system"
    assert any("tool_calls" in message for message in sft["messages"])
    assert tool is not None
    assert tool["steps"][0]["tool_calls"][0]["tool_name"] == "bash"
    assert len(steps) == 1
    assert steps[0]["target_tool_calls"][0]["tool_name"] == "bash"

    counts = export_distill_records([record, _task_only_record()], tmp_path)
    assert counts == {"sft_messages": 1, "tool_trajectories": 1, "step_actions": 1}

    sft_lines = (tmp_path / "sft_messages.jsonl").read_text(encoding="utf-8").splitlines()
    tool_lines = (tmp_path / "tool_trajectories.jsonl").read_text(encoding="utf-8").splitlines()
    step_lines = (tmp_path / "step_actions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(sft_lines) == 1
    assert len(tool_lines) == 1
    assert len(step_lines) == 1
    assert json.loads(sft_lines[0])["metadata"]["record_id"] == "source:tool"


def test_task_only_record_does_not_export_training_examples():
    record = _task_only_record()

    assert record_to_sft_example(record) is None
    assert record_to_tool_trajectory_example(record) is None
    assert record_to_step_action_examples(record) == []


def _tool_record() -> Record:
    return Record(
        record_id="source:tool",
        source=SourceInfo(name="unit"),
        task=TaskSpec(
            source_task_id="task-1",
            system_prompt="You are OpenClaw.",
            user_prompt="Inspect input.",
            domain="file",
        ),
        environment=EnvironmentSpec(type="unknown"),
        trajectory=Trajectory(
            format="openclaw-session-v3",
            steps=[
                Step(
                    step_id=1,
                    source="assistant",
                    role="assistant",
                    message="I will inspect input.",
                    tool_calls=[
                        ToolCall(
                            tool_call_id="call_1",
                            tool_name="bash",
                            arguments={"cmd": "cat /tmp_workspace/input.txt"},
                        )
                    ],
                    observation=Observation(
                        results=[ObservationResult(source_call_id="call_1", content="hello")]
                    ),
                )
            ],
        ),
    )


def _task_only_record() -> Record:
    return Record(
        record_id="source:task-only",
        source=SourceInfo(name="unit"),
        task=TaskSpec(source_task_id="task-2", user_prompt="Do a task."),
        trajectory=Trajectory(format="unknown"),
    )
