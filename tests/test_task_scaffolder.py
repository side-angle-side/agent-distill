import json
from pathlib import Path

from agent_distill.generators.scaffold import ScaffoldConfig, scaffold_record, scaffold_records
from agent_distill.schemas import (
    EnvironmentSpec,
    FileSpec,
    Record,
    SourceInfo,
    TaskSpec,
    VerifierSpec,
)
from agent_distill.validators.generated_task import validate_generated_task


def test_scaffold_record_materializes_valid_generated_task(tmp_path: Path):
    workspace = _make_workspace(tmp_path)
    record = _record(workspace)
    output = tmp_path / "generated"

    result = scaffold_record(
        record,
        ScaffoldConfig(output_root=output, model_provider="openrouter", model_name="teacher", network="disabled"),
    )

    assert result.ok
    assert result.task_dir is not None
    assert (result.task_dir / "task.md").is_file()
    assert (result.task_dir / "workspace" / "input.txt").read_text(encoding="utf-8") == "hello\n"
    assert json.loads((result.task_dir / "metadata.json").read_text(encoding="utf-8"))["source_record_id"] == "wild:1"
    assert json.loads((result.task_dir / "run_config.json").read_text(encoding="utf-8"))["model"]["name"] == "teacher"
    assert "def grade" in (result.task_dir / "grader.py").read_text(encoding="utf-8")
    assert validate_generated_task(result.task_dir).ok


def test_scaffold_skips_non_reproducible_record(tmp_path: Path):
    record = Record(
        record_id="coder:1",
        source=SourceInfo(name="openclaw_coder"),
        task=TaskSpec(source_task_id="row-1", user_prompt="List files."),
    )

    result = scaffold_record(record, ScaffoldConfig(output_root=tmp_path / "generated"))

    assert not result.ok
    assert any(error.startswith("not_reproducible:") for error in result.errors)


def test_scaffold_does_not_overwrite_without_flag(tmp_path: Path):
    workspace = _make_workspace(tmp_path)
    record = _record(workspace)
    output = tmp_path / "generated"

    first = scaffold_record(record, ScaffoldConfig(output_root=output))
    second = scaffold_record(record, ScaffoldConfig(output_root=output))

    assert first.ok
    assert not second.ok
    assert second.errors == ["task_dir_exists"]


def test_scaffold_records_processes_batch(tmp_path: Path):
    workspace = _make_workspace(tmp_path)
    results = scaffold_records([_record(workspace)], ScaffoldConfig(output_root=tmp_path / "generated"))

    assert len(results) == 1
    assert results[0].ok


def _make_workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace_src"
    workspace.mkdir()
    (workspace / "input.txt").write_text("hello\n", encoding="utf-8")
    return workspace


def _record(workspace: Path) -> Record:
    return Record(
        record_id="wild:1",
        source=SourceInfo(name="wildclawbench"),
        task=TaskSpec(
            source_task_id="task_demo",
            name="Demo Task",
            domain="file",
            domains=["file"],
            user_prompt="Read `/tmp_workspace/input.txt` and write `/tmp_workspace/results/out.md`.",
            raw={"expected_behavior": "Read the input.", "grading_criteria": "- [ ] output exists"},
        ),
        environment=EnvironmentSpec(
            type="docker",
            root="/tmp_workspace",
            workspace_path=str(workspace),
            visible_files=[FileSpec(path=str(workspace), kind="directory", role="input")],
            required_outputs=[FileSpec(path="/tmp_workspace/results/out.md", role="output")],
            timeout_seconds=60,
        ),
        verifier=VerifierSpec(
            type="python",
            code="def grade(**kwargs):\n    return {'overall_score': 1.0}\n",
        ),
    )
