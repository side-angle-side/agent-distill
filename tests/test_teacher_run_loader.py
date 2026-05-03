import json
from pathlib import Path

from agent_distill.exporters.distill import record_to_sft_example
from agent_distill.loaders.teacher_runs import load_teacher_run_records, teacher_run_to_record
from agent_distill.schemas import validate_record


def test_teacher_run_to_record_ingests_trace_score_usage_and_artifacts(tmp_path: Path):
    task_dir = _make_generated_task(tmp_path / "tasks" / "task_a")
    run_dir = _make_run(tmp_path / "runs" / "task_a" / "run_1")

    record = teacher_run_to_record(task_dir, run_dir)

    assert validate_record(record) == []
    assert record.record_id == "teacher_run:task_a:run_1"
    assert record.source.name == "teacher_run"
    assert record.task.user_prompt == "Read `/tmp_workspace/input.txt` and write `/tmp_workspace/results/out.json`."
    assert record.environment.workspace_path.endswith("tasks/task_a/workspace")
    assert record.trajectory.format == "openclaw-session-v3"
    assert record.trajectory.steps[1].tool_calls[0].tool_name == "bash"
    assert record.score.overall == 1.0
    assert record.score.passed is True
    assert record.usage.total_tokens == 12
    assert any(artifact.role == "trace" for artifact in record.artifacts)
    assert record_to_sft_example(record) is not None


def test_load_teacher_run_records_discovers_runs(tmp_path: Path):
    _make_generated_task(tmp_path / "tasks" / "task_a")
    _make_run(tmp_path / "runs" / "task_a" / "run_1")
    _make_run(tmp_path / "runs" / "task_a" / "run_2")

    records = load_teacher_run_records(tmp_path / "tasks", tmp_path / "runs")

    assert [record.record_id for record in records] == [
        "teacher_run:task_a:run_1",
        "teacher_run:task_a:run_2",
    ]


def _make_generated_task(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "workspace").mkdir()
    (path / "workspace" / "input.txt").write_text("hello\n", encoding="utf-8")
    (path / "task.md").write_text(
        """# Task A

## Prompt

Read `/tmp_workspace/input.txt` and write `/tmp_workspace/results/out.json`.
""",
        encoding="utf-8",
    )
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "task_id": "task_a",
                "source": "unit",
                "domain": "file",
                "expected_outputs": ["/tmp_workspace/results/out.json"],
                "source_record_id": "source:1",
                "source_dataset": "unit_source",
            }
        ),
        encoding="utf-8",
    )
    (path / "run_config.json").write_text(
        json.dumps(
            {
                "workspace_root": "/tmp_workspace",
                "timeout_seconds": 60,
                "network": "disabled",
                "skills": [],
                "env_vars": [],
                "model": {"provider": "mock", "name": "mock"},
            }
        ),
        encoding="utf-8",
    )
    (path / "grader.py").write_text(
        "def grade(**kwargs):\n    return {'overall_score': 1.0}\n",
        encoding="utf-8",
    )
    return path


def _make_run(path: Path) -> Path:
    path.mkdir(parents=True)
    events = [
        {"type": "message", "message": {"role": "user", "content": "Read file."}},
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I will read it."},
                    {"type": "toolCall", "id": "call_1", "name": "bash", "arguments": {"cmd": "cat /tmp_workspace/input.txt"}},
                ],
            },
        },
        {"type": "message", "message": {"role": "toolResult", "toolCallId": "call_1", "content": "hello"}},
    ]
    (path / "chat.jsonl").write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    (path / "score.json").write_text(json.dumps({"overall_score": 1.0}), encoding="utf-8")
    (path / "usage.json").write_text(json.dumps({"total_tokens": 12, "elapsed_time": 1.2}), encoding="utf-8")
    (path / "agent.log").write_text("ok\n", encoding="utf-8")
    (path / "task_output").mkdir()
    return path
