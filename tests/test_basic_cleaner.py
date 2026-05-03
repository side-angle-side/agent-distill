from agent_distill.cleaners.basic import CleanConfig, clean_records, reject_reasons
from agent_distill.schemas import (
    Observation,
    ObservationResult,
    Record,
    SourceInfo,
    Step,
    TaskSpec,
    ToolCall,
    Trajectory,
)


def test_cleaner_keeps_basic_assistant_tool_record():
    record = _tool_record()

    result = clean_records([record])

    assert len(result.kept) == 1
    assert len(result.rejected) == 0
    assert result.kept[0].labels.quality.quality == "silver"
    assert result.kept[0].labels.quality.tool_valid is True


def test_cleaner_rejects_task_only_by_default():
    record = Record(
        record_id="task-only",
        source=SourceInfo(name="unit"),
        task=TaskSpec(source_task_id="task-1", user_prompt="Do it."),
        trajectory=Trajectory(format="unknown"),
    )

    assert reject_reasons(record) == ["missing_assistant_step"]


def test_cleaner_can_require_tool_calls():
    record = Record(
        record_id="no-tool",
        source=SourceInfo(name="unit"),
        task=TaskSpec(source_task_id="task-1", user_prompt="Do it."),
        trajectory=Trajectory(
            steps=[Step(step_id=1, source="assistant", role="assistant", message="Done.")]
        ),
    )

    reasons = reject_reasons(record, CleanConfig(require_tool_call=True))

    assert "missing_tool_call" in reasons


def test_cleaner_rejects_secret_like_content():
    record = _tool_record()
    record.trajectory.steps[0].observation.results[0].content = "OPENAI_API_KEY='sk-abcdefghijklmnopqrstuvwxyz'"

    reasons = reject_reasons(record)

    assert "contains_secret" in reasons


def test_cleaner_rejects_too_many_steps():
    record = _tool_record()
    record.trajectory.steps = [
        Step(step_id=i, source="assistant", role="assistant", message="x")
        for i in range(5)
    ]

    reasons = reject_reasons(record, CleanConfig(max_steps=3))

    assert "too_many_steps" in reasons


def test_clean_records_reports_reason_counts():
    kept = _tool_record()
    rejected = Record(
        record_id="task-only",
        source=SourceInfo(name="unit"),
        task=TaskSpec(source_task_id="task-2", user_prompt="Do it."),
    )

    result = clean_records([kept, rejected])

    assert len(result.kept) == 1
    assert len(result.rejected) == 1
    assert result.reason_counts == {"missing_assistant_step": 1}


def _tool_record() -> Record:
    return Record(
        record_id="tool",
        source=SourceInfo(name="unit"),
        task=TaskSpec(source_task_id="task-1", user_prompt="Inspect input."),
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
