from agent_distill.schemas import (
    EnvironmentSpec,
    Observation,
    ObservationResult,
    Record,
    Score,
    SourceInfo,
    Step,
    TaskSpec,
    ToolCall,
    Trajectory,
    Usage,
    record_from_json,
    record_to_json,
    validate_record,
)


def test_record_json_roundtrip_preserves_nested_steps_and_tool_calls():
    record = Record(
        record_id="unit:task:run",
        source=SourceInfo(name="unit", license="MIT"),
        task=TaskSpec(source_task_id="task-1", user_prompt="Create a report."),
        environment=EnvironmentSpec(type="docker", root="/tmp_workspace", timeout_seconds=60),
        trajectory=Trajectory(
            format="openclaw-session-v3",
            steps=[
                Step(
                    step_id=1,
                    source="assistant",
                    role="assistant",
                    message="I will inspect inputs.",
                    tool_calls=[
                        ToolCall(
                            tool_call_id="call_1",
                            tool_name="bash",
                            arguments={"cmd": "ls /tmp_workspace"},
                        )
                    ],
                    observation=Observation(
                        results=[
                            ObservationResult(source_call_id="call_1", content="input.csv")
                        ]
                    ),
                )
            ],
        ),
        score=Score(overall=1.0, passed=True),
        usage=Usage(total_tokens=123),
    )

    loaded = record_from_json(record_to_json(record))

    assert loaded.record_id == "unit:task:run"
    assert loaded.source.name == "unit"
    assert loaded.task.source_task_id == "task-1"
    assert loaded.trajectory.steps[0].tool_calls[0].tool_name == "bash"
    assert loaded.trajectory.steps[0].observation.results[0].content == "input.csv"
    assert validate_record(loaded) == []


def test_validate_record_reports_required_fields_and_score_range():
    record = Record(
        record_id="",
        source=SourceInfo(name=""),
        task=TaskSpec(source_task_id=""),
        score=Score(overall=1.5),
    )

    errors = validate_record(record)

    assert "record_id is required" in errors
    assert "source.name is required" in errors
    assert "task.source_task_id is required" in errors
    assert "score.overall must be between 0.0 and 1.0" in errors

