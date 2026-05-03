import json
from pathlib import Path

from agent_distill.runners.teacher import TeacherRunConfig, run_generated_task


def test_mock_teacher_runner_generates_trace_score_and_outputs(tmp_path: Path):
    task = _make_line_count_task(tmp_path / "task_line_count")

    result = run_generated_task(
        task,
        TeacherRunConfig(output_root=tmp_path / "runs", backend="mock", run_id="run_1"),
    )

    assert result.ok
    assert result.run_dir is not None
    assert (result.run_dir / "chat.jsonl").is_file()
    assert (result.run_dir / "agent.log").is_file()
    assert (result.run_dir / "score.json").is_file()
    assert (result.run_dir / "usage.json").is_file()
    assert (result.run_dir / "task_output" / "workspace" / "results" / "line_count.json").is_file()
    score = json.loads((result.run_dir / "score.json").read_text(encoding="utf-8"))
    assert score["overall_score"] == 1.0
    rows = [
        json.loads(line)
        for line in (result.run_dir / "chat.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows[1]["message"]["role"] == "assistant"
    assert rows[1]["message"]["content"][1]["type"] == "toolCall"


def test_teacher_runner_rejects_invalid_generated_task(tmp_path: Path):
    task = tmp_path / "bad_task"
    task.mkdir()

    result = run_generated_task(task, TeacherRunConfig(output_root=tmp_path / "runs", backend="mock"))

    assert not result.ok
    assert result.error and result.error.startswith("validation_failed:")


def test_openclaw_runner_uses_configured_binary_state_and_workspace_mount(tmp_path: Path):
    task = _make_line_count_task(tmp_path / "task_line_count")
    fake_openclaw = tmp_path / "fake_openclaw.py"
    fake_openclaw.write_text(
        """#!/usr/bin/env python3
import json
import os
import pathlib
import sys

args = sys.argv
session_id = args[args.index('--session-id') + 1]
state = pathlib.Path(os.environ['OPENCLAW_STATE_DIR'])
session_dir = state / 'agents' / 'main' / 'sessions'
session_dir.mkdir(parents=True, exist_ok=True)
workspace = pathlib.Path.cwd()
lines = [line for line in (workspace / 'input.txt').read_text().splitlines() if line.strip()]
(workspace / 'results').mkdir(exist_ok=True)
(workspace / 'results' / 'line_count.json').write_text(json.dumps({'non_empty_lines': len(lines)}))
events = [
    {'type': 'message', 'message': {'role': 'user', 'content': 'fake'}},
    {'type': 'message', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'fake'}, {'type': 'toolCall', 'id': 'call_1', 'name': 'bash', 'arguments': {'cmd': 'fake'}}]}},
    {'type': 'message', 'message': {'role': 'toolResult', 'toolCallId': 'call_1', 'content': 'ok'}},
]
(session_dir / f'{session_id}.jsonl').write_text('\\n'.join(json.dumps(e) for e in events) + '\\n')
print('fake openclaw completed')
""",
        encoding="utf-8",
    )
    fake_openclaw.chmod(0o755)

    result = run_generated_task(
        task,
        TeacherRunConfig(
            output_root=tmp_path / "runs",
            backend="openclaw",
            run_id="run_openclaw",
            openclaw_bin=str(fake_openclaw),
            openclaw_state_dir=tmp_path / "state",
            workspace_mount=tmp_path / "tmp_workspace_mount",
        ),
    )

    assert result.ok
    assert result.run_dir is not None
    score = json.loads((result.run_dir / "score.json").read_text(encoding="utf-8"))
    assert score["overall_score"] == 1.0
    chat = (result.run_dir / "chat.jsonl").read_text(encoding="utf-8")
    assert "toolCall" in chat
    assert (result.run_dir / "task_output" / "workspace" / "results" / "line_count.json").is_file()


def _make_line_count_task(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "workspace").mkdir()
    (path / "workspace" / "input.txt").write_text("alpha\nbeta\n\n", encoding="utf-8")
    (path / "task.md").write_text(
        """# Line Count

## Prompt

Read `/tmp_workspace/input.txt`, count non-empty lines, and write `/tmp_workspace/results/line_count.json`.
""",
        encoding="utf-8",
    )
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "task_id": "task_line_count",
                "source": "unit",
                "domain": "file",
                "expected_outputs": ["/tmp_workspace/results/line_count.json"],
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
                "model": {"provider": "mock", "name": "mock"},
            }
        ),
        encoding="utf-8",
    )
    (path / "grader.py").write_text(
        """def grade(**kwargs):
    import json
    from pathlib import Path
    path = Path('/tmp_workspace/results/line_count.json')
    if not path.exists():
        return {'overall_score': 0.0}
    data = json.loads(path.read_text())
    return {'overall_score': 1.0 if data.get('non_empty_lines') == 2 else 0.0}
""",
        encoding="utf-8",
    )
    return path
