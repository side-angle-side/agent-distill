from agent_distill.reporting.quality import format_missing_table, format_quality_table, summarize_records
from agent_distill.schemas import (
    EnvironmentSpec,
    FileSpec,
    Observation,
    ObservationResult,
    Record,
    SourceInfo,
    Step,
    TaskSpec,
    ToolCall,
    Trajectory,
    VerifierSpec,
)


def test_quality_summary_counts_reproducibility_and_tool_coverage():
    records = [_reproducible_record(), _non_reproducible_record()]

    summaries = summarize_records(records)

    assert len(summaries) == 2
    by_source = {summary.source: summary for summary in summaries}
    wild = by_source["wildclawbench"]
    coder = by_source["openclaw_coder"]

    assert wild.records == 1
    assert wild.reproducible == 1
    assert wild.with_workspace == 1
    assert wild.with_verifier == 1
    assert wild.with_tool_calls == 1
    assert wild.chatml_exportable == 1

    assert coder.records == 1
    assert coder.reproducible == 0
    assert coder.with_workspace == 0
    assert "environment.type" in coder.missing_counts
    assert "verifier" in coder.missing_counts


def test_quality_tables_render_expected_columns():
    summaries = summarize_records([_reproducible_record(), _non_reproducible_record()])

    quality = format_quality_table(summaries)
    missing = format_missing_table(summaries)

    assert "source" in quality
    assert "avg_steps" in quality
    assert "wildclawbench" in quality
    assert "openclaw_coder" in quality
    assert "environment.type" in missing
    assert "verifier" in missing


def _reproducible_record() -> Record:
    return Record(
        record_id="wild:1",
        source=SourceInfo(name="wildclawbench"),
        task=TaskSpec(source_task_id="task-1", user_prompt="Inspect file.", system_prompt="You are OpenClaw."),
        environment=EnvironmentSpec(
            type="docker",
            root="/tmp_workspace",
            workspace_path="/tmp/workspace",
            required_outputs=[FileSpec(path="/tmp_workspace/results/out.md", role="output")],
            timeout_seconds=60,
        ),
        verifier=VerifierSpec(type="python", code="def grade(**kwargs): return {'overall_score': 1.0}"),
        trajectory=Trajectory(
            format="openclaw-session-v3",
            steps=[
                Step(
                    step_id=1,
                    source="assistant",
                    role="assistant",
                    message="I will inspect.",
                    tool_calls=[
                        ToolCall(
                            tool_call_id="call_1",
                            tool_name="bash",
                            arguments={"cmd": "cat /tmp_workspace/input.txt"},
                        )
                    ],
                    observation=Observation(
                        results=[ObservationResult(source_call_id="call_1", content="ok")]
                    ),
                )
            ],
        ),
    )


def _non_reproducible_record() -> Record:
    return Record(
        record_id="coder:1",
        source=SourceInfo(name="openclaw_coder"),
        task=TaskSpec(source_task_id="row-1", user_prompt="List files."),
        trajectory=Trajectory(
            format="chatml",
            steps=[
                Step(
                    step_id=1,
                    source="assistant",
                    role="assistant",
                    message="Done.",
                )
            ],
        ),
    )
