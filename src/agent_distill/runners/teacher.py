"""Teacher runners for generated tasks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from agent_distill.validators.generated_task import validate_generated_task


TMP_WORKSPACE = Path("/tmp_workspace")


@dataclass
class TeacherRunConfig:
    output_root: Path = Path("data/teacher_runs")
    backend: Literal["mock", "openclaw"] = "mock"
    overwrite: bool = False
    run_id: str | None = None
    openclaw_bin: str | None = None
    openclaw_state_dir: Path | None = None
    openclaw_profile: str | None = None
    workspace_mount: Path | None = None
    thinking: str | None = None


@dataclass
class TeacherRunResult:
    task_dir: Path
    run_dir: Path | None = None
    ok: bool = False
    score: dict | None = None
    error: str | None = None
    artifacts: list[str] = field(default_factory=list)


def run_generated_task(task_dir: str | Path, config: TeacherRunConfig | None = None) -> TeacherRunResult:
    cfg = config or TeacherRunConfig()
    task_path = Path(task_dir).resolve()
    validation = validate_generated_task(task_path)
    if not validation.ok:
        return TeacherRunResult(task_dir=task_path, ok=False, error=f"validation_failed:{validation.errors}")

    task_id = validation.metadata.get("task_id") or task_path.name
    run_id = cfg.run_id or f"{cfg.backend}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    run_dir = cfg.output_root / task_id / run_id
    if run_dir.exists():
        if not cfg.overwrite:
            return TeacherRunResult(task_dir=task_path, run_dir=run_dir, ok=False, error="run_dir_exists")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    if cfg.backend == "mock":
        return _run_mock_teacher(task_path, run_dir)
    if cfg.backend == "openclaw":
        return _run_openclaw_teacher(task_path, run_dir, cfg)
    return TeacherRunResult(task_dir=task_path, run_dir=run_dir, ok=False, error=f"unsupported_backend:{cfg.backend}")


def _run_mock_teacher(task_dir: Path, run_dir: Path) -> TeacherRunResult:
    start = time.perf_counter()
    workspace_runtime = run_dir / "runtime_workspace"
    shutil.copytree(task_dir / "workspace", workspace_runtime)
    (workspace_runtime / "results").mkdir(exist_ok=True)

    transcript: list[dict] = []
    prompt = _extract_prompt((task_dir / "task.md").read_text(encoding="utf-8"))
    transcript.append({"type": "message", "message": {"role": "user", "content": prompt}})

    try:
        output_path, tool_stdout = _mock_solve(workspace_runtime)
        transcript.append(
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "I will inspect the workspace and write the requested output."},
                        {
                            "type": "toolCall",
                            "id": "call_1",
                            "name": "bash",
                            "arguments": {"cmd": "python - <<'PY'\n# mock teacher execution\nPY"},
                        },
                    ],
                    "usage": {"input": 0, "output": 0, "totalTokens": 0, "cost": {"total": 0.0}},
                },
            }
        )
        transcript.append(
            {
                "type": "message",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "call_1",
                    "content": tool_stdout,
                },
            }
        )
        transcript.append(
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": f"Done. Wrote {output_path}.",
                    "usage": {"input": 0, "output": 0, "totalTokens": 0, "cost": {"total": 0.0}},
                },
            }
        )
        score = _run_grader(task_dir / "grader.py", workspace_runtime)
    except Exception as exc:
        score = {"overall_score": 0.0, "error": str(exc)}

    elapsed = round(time.perf_counter() - start, 3)
    _write_jsonl(run_dir / "chat.jsonl", transcript)
    (run_dir / "agent.log").write_text("mock teacher completed\n", encoding="utf-8")
    (run_dir / "gateway.log").write_text("mock backend has no gateway\n", encoding="utf-8")
    (run_dir / "score.json").write_text(json.dumps(score, indent=2, ensure_ascii=False), encoding="utf-8")
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "request_count": 0,
        "elapsed_time": elapsed,
    }
    (run_dir / "usage.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")
    task_output = run_dir / "task_output" / "workspace" / "results"
    task_output.mkdir(parents=True)
    results_src = workspace_runtime / "results"
    if results_src.exists():
        _copy_dir_contents(results_src, task_output)

    ok = bool(score.get("overall_score", 0) >= 1.0)
    return TeacherRunResult(
        task_dir=task_dir,
        run_dir=run_dir,
        ok=ok,
        score=score,
        artifacts=[str(path) for path in [run_dir / "chat.jsonl", run_dir / "score.json", run_dir / "usage.json"]],
    )


def _run_openclaw_teacher(task_dir: Path, run_dir: Path, config: TeacherRunConfig) -> TeacherRunResult:
    """Run a generated task with OpenClaw local CLI.

    This backend is configuration-driven so it can run on a development machine
    or inside an isolated runner. It does not assume this repository machine's
    OpenClaw state is usable. Configure it with environment variables or
    run_config["openclaw"].
    """

    run_config = json.loads((task_dir / "run_config.json").read_text(encoding="utf-8"))
    openclaw_cfg = run_config.get("openclaw") if isinstance(run_config.get("openclaw"), dict) else {}
    openclaw_bin = (
        config.openclaw_bin
        or os.environ.get("AGENT_DISTILL_OPENCLAW_BIN")
        or openclaw_cfg.get("bin")
        or "openclaw"
    )
    state_dir = Path(
        config.openclaw_state_dir
        or os.environ.get("AGENT_DISTILL_OPENCLAW_STATE_DIR")
        or openclaw_cfg.get("state_dir")
        or (run_dir / "openclaw_state")
    )
    profile = (
        config.openclaw_profile
        or os.environ.get("AGENT_DISTILL_OPENCLAW_PROFILE")
        or openclaw_cfg.get("profile")
    )
    config_path = os.environ.get("AGENT_DISTILL_OPENCLAW_CONFIG_PATH") or openclaw_cfg.get("config_path")
    workspace_mount = Path(
        config.workspace_mount
        or os.environ.get("AGENT_DISTILL_WORKSPACE_MOUNT")
        or run_config.get("workspace_root")
        or TMP_WORKSPACE
    )
    thinking = config.thinking or os.environ.get("AGENT_DISTILL_OPENCLAW_THINKING") or openclaw_cfg.get("thinking")
    timeout = int(run_config.get("timeout_seconds", 600))
    prompt = _extract_prompt((task_dir / "task.md").read_text(encoding="utf-8"))
    workspace_runtime = run_dir / "runtime_workspace"
    shutil.copytree(task_dir / "workspace", workspace_runtime)
    (workspace_runtime / "results").mkdir(exist_ok=True)

    state_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OPENCLAW_STATE_DIR"] = str(state_dir)
    if config_path:
        env["OPENCLAW_CONFIG_PATH"] = str(config_path)

    session_id = f"agent_distill_{uuid.uuid4().hex[:8]}"
    cmd = [str(openclaw_bin)]
    if profile:
        cmd.extend(["--profile", str(profile)])
    cmd.extend(
        [
            "agent",
            "--local",
            "--session-id",
            session_id,
            "--timeout",
            str(timeout),
            "--message",
            prompt,
        ]
    )
    if thinking:
        cmd.extend(["--thinking", str(thinking)])

    mount_created = False
    mount_backup: Path | None = None
    start = time.perf_counter()
    proc: subprocess.CompletedProcess[str] | None = None
    try:
        mount_created, mount_backup = _mount_workspace_at(workspace_runtime, workspace_mount)
        proc = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            timeout=timeout + 30,
            env=env,
            cwd=workspace_runtime,
        )
        score = _run_grader(task_dir / "grader.py", workspace_runtime)
    except Exception as exc:
        score = {"overall_score": 0.0, "error": str(exc)}
    finally:
        _unmount_workspace_at(workspace_mount, mount_created, mount_backup)

    elapsed = round(time.perf_counter() - start, 3)
    stdout = proc.stdout if proc else ""
    stderr = proc.stderr if proc else ""
    (run_dir / "agent.log").write_text(
        "COMMAND: " + " ".join(cmd) + "\n\nSTDOUT:\n" + stdout + "\nSTDERR:\n" + stderr,
        encoding="utf-8",
    )
    native_session = _find_openclaw_session(state_dir, session_id)
    if native_session is not None:
        shutil.copy2(native_session, run_dir / "chat.jsonl")
    else:
        _write_jsonl(
            run_dir / "chat.jsonl",
            [
                {"type": "message", "message": {"role": "user", "content": prompt}},
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": "OpenClaw native session file was not found; see agent.log.",
                    },
                },
            ],
        )
    (run_dir / "gateway.log").write_text(
        "openclaw --local backend\n"
        f"OPENCLAW_STATE_DIR={state_dir}\n"
        f"workspace_mount={workspace_mount}\n"
        f"session_id={session_id}\n",
        encoding="utf-8",
    )
    (run_dir / "score.json").write_text(json.dumps(score, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "usage.json").write_text(json.dumps({"elapsed_time": elapsed}, indent=2), encoding="utf-8")
    task_output = run_dir / "task_output" / "workspace" / "results"
    task_output.mkdir(parents=True)
    _copy_dir_contents(workspace_runtime / "results", task_output)
    artifacts = [str(path) for path in [run_dir / "chat.jsonl", run_dir / "score.json", run_dir / "usage.json"]]
    return TeacherRunResult(
        task_dir=task_dir,
        run_dir=run_dir,
        ok=bool(score.get("overall_score", 0) >= 1.0),
        score=score,
        error=score.get("error") if isinstance(score.get("error"), str) else None,
        artifacts=artifacts,
    )


def _mock_solve(workspace: Path) -> tuple[str, str]:
    input_path = workspace / "input.txt"
    if input_path.exists():
        lines = [line for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        output = workspace / "results" / "line_count.json"
        output.write_text(json.dumps({"non_empty_lines": len(lines)}, indent=2), encoding="utf-8")
        return "/tmp_workspace/results/line_count.json", f"Counted {len(lines)} non-empty lines"
    output = workspace / "results" / "mock_result.txt"
    output.write_text("mock teacher completed\n", encoding="utf-8")
    return "/tmp_workspace/results/mock_result.txt", "Wrote mock_result.txt"


def _run_grader(grader_path: Path, workspace_path: Path | None = None) -> dict:
    grader_for_exec = grader_path
    if workspace_path is not None:
        patched = grader_path.read_text(encoding="utf-8")
        patched = patched.replace('"/tmp_workspace"', json.dumps(str(workspace_path)))
        patched = patched.replace("'/tmp_workspace'", repr(str(workspace_path)))
        patched = patched.replace("/tmp_workspace/", f"{workspace_path}/")
        grader_for_exec = workspace_path.parent / f"_{grader_path.stem}_patched.py"
        grader_for_exec.write_text(patched, encoding="utf-8")
    runner = (
        "import importlib.util, json\n"
        f"spec = importlib.util.spec_from_file_location('grader', {str(grader_for_exec)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        f"print(json.dumps(mod.grade(transcript=[], workspace_path={str(workspace_path or TMP_WORKSPACE)!r})))\n"
    )
    proc = subprocess.run(["python", "-c", runner], text=True, capture_output=True, timeout=120)
    if proc.returncode != 0:
        return {"overall_score": 0.0, "error": proc.stderr.strip()}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {"overall_score": 0.0, "error": f"score_parse_failed:{exc}", "stdout": proc.stdout}


def _mount_workspace_at(workspace: Path, mount_path: Path) -> tuple[bool, Path | None]:
    mount_path = Path(mount_path)
    if mount_path.exists() or mount_path.is_symlink():
        if mount_path.is_symlink() and mount_path.resolve() == workspace.resolve():
            return False, None
        if os.environ.get("AGENT_DISTILL_ALLOW_WORKSPACE_REPLACE") == "1":
            backup = mount_path.with_name(f"{mount_path.name}.agent_distill_backup_{uuid.uuid4().hex[:8]}")
            mount_path.rename(backup)
            mount_path.symlink_to(workspace, target_is_directory=True)
            return True, backup
        raise RuntimeError(
            f"workspace_mount_exists:{mount_path}. "
            "Run inside an isolated environment, set AGENT_DISTILL_WORKSPACE_MOUNT "
            "to a writable unused path, or set AGENT_DISTILL_ALLOW_WORKSPACE_REPLACE=1."
        )
    parent = mount_path.parent
    if not parent.exists():
        raise RuntimeError(f"workspace_mount_parent_missing:{parent}")
    try:
        mount_path.symlink_to(workspace, target_is_directory=True)
    except OSError as exc:
        raise RuntimeError(
            f"workspace_mount_unavailable:{mount_path}:{exc}. "
            "Use a writable mount path via AGENT_DISTILL_WORKSPACE_MOUNT or run in Docker."
        ) from exc
    return True, None


def _unmount_workspace_at(mount_path: Path, created: bool, backup: Path | None) -> None:
    mount_path = Path(mount_path)
    if created and (mount_path.exists() or mount_path.is_symlink()):
        if mount_path.is_dir() and not mount_path.is_symlink():
            shutil.rmtree(mount_path)
        else:
            mount_path.unlink()
    if backup is not None and backup.exists():
        backup.rename(mount_path)


def _find_openclaw_session(state_dir: Path, session_id: str) -> Path | None:
    candidates = [
        state_dir / "agents" / "main" / "sessions" / f"{session_id}.jsonl",
        state_dir / "sessions" / f"{session_id}.jsonl",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(state_dir.glob(f"**/{session_id}.jsonl"))
    return matches[-1] if matches else None


def _extract_prompt(task_md: str) -> str:
    marker = "## Prompt"
    if marker not in task_md:
        return task_md.strip()
    rest = task_md.split(marker, 1)[1]
    next_section = re_split_section(rest)
    return next_section.strip()


def re_split_section(text: str) -> str:
    import re

    match = re.search(r"\n##\s+", text)
    return text[: match.start()] if match else text


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def _copy_dir_contents(src: Path, dest: Path) -> None:
    if not src.exists():
        return
    for item in src.iterdir():
        target = dest / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
