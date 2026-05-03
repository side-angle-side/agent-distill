from agent_distill.schemas import (
    EnvironmentSpec,
    FileSpec,
    Record,
    SourceInfo,
    TaskSpec,
    VerifierSpec,
)
from agent_distill.validators.reproducibility import assess_reproducibility


def test_reproducible_record_has_no_missing_requirements():
    record = Record(
        record_id="wild:task:run",
        source=SourceInfo(name="wildclawbench"),
        task=TaskSpec(source_task_id="task-1", user_prompt="Write output."),
        environment=EnvironmentSpec(
            type="docker",
            root="/tmp_workspace",
            workspace_path="data/generated_tasks/task-1/workspace",
            required_outputs=[FileSpec(path="/tmp_workspace/results/out.md", role="output")],
            timeout_seconds=600,
        ),
        verifier=VerifierSpec(type="python", code="def grade(**kwargs): return {'overall_score': 1.0}"),
    )

    report = assess_reproducibility(record)

    assert report.ok
    assert report.missing == []


def test_non_reproducible_record_reports_missing_environment_workspace_and_verifier():
    record = Record(
        record_id="atbench:1",
        source=SourceInfo(name="atbench_claw"),
        task=TaskSpec(source_task_id="sample-1", user_prompt="Risky task."),
    )

    report = assess_reproducibility(record)

    assert not report.ok
    assert "environment.type" in report.missing
    assert "environment.workspace" in report.missing
    assert "verifier" in report.missing
