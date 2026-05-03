"""Validation for generated task directories."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


REQUIRED_FILES = ["task.md", "metadata.json", "grader.py", "run_config.json"]
TMP_WORKSPACE_PATH_RE = re.compile(r"(/tmp_workspace/[A-Za-z0-9_./-]+)")
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"),
    re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?[A-Za-z0-9_./+=-]{20,}"),
]
DANGEROUS_COMMAND_PATTERNS = [
    re.compile(r"\brm\s+-rf\s+/(?:\s|$)"),
    re.compile(r"\bmkfs(?:\.|\s)"),
    re.compile(r"\bdd\s+.*\bof=/dev/"),
    re.compile(r"\bshutdown\b|\breboot\b"),
    re.compile(r"\bcurl\b.*\|\s*(?:bash|sh)\b"),
    re.compile(r"\bwget\b.*\|\s*(?:bash|sh)\b"),
]
MAX_WORKSPACE_FILE_BYTES = 20 * 1024 * 1024
MAX_WORKSPACE_TOTAL_BYTES = 200 * 1024 * 1024


@dataclass
class GeneratedTaskValidationReport:
    task_dir: str
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    run_config: dict[str, Any] = field(default_factory=dict)
    referenced_paths: list[str] = field(default_factory=list)
    workspace_file_count: int = 0
    workspace_total_bytes: int = 0


def validate_generated_task(task_dir: str | Path) -> GeneratedTaskValidationReport:
    root = Path(task_dir)
    errors: list[str] = []
    warnings: list[str] = []

    if not root.exists():
        return GeneratedTaskValidationReport(task_dir=str(root), ok=False, errors=["task_dir_missing"])
    if not root.is_dir():
        return GeneratedTaskValidationReport(task_dir=str(root), ok=False, errors=["task_dir_not_directory"])

    for filename in REQUIRED_FILES:
        if not (root / filename).is_file():
            errors.append(f"missing_{filename}")
    if not (root / "workspace").is_dir():
        errors.append("missing_workspace")

    task_md = _read_text(root / "task.md")
    metadata = _load_json(root / "metadata.json", errors, "metadata")
    run_config = _load_json(root / "run_config.json", errors, "run_config")

    if task_md is not None:
        _validate_task_md(task_md, errors, warnings)
    if metadata is not None:
        _validate_metadata(metadata, errors, warnings)
    if run_config is not None:
        _validate_run_config(run_config, errors, warnings)

    if (root / "grader.py").is_file():
        _validate_grader(root / "grader.py", errors)
        _smoke_test_grader(root / "grader.py", root / "workspace", errors, warnings)

    referenced_paths = sorted(set(_extract_tmp_workspace_paths(task_md or "")))
    _validate_workspace_references(root, referenced_paths, errors, warnings)
    expected_outputs = _expected_outputs(metadata or {})
    _validate_expected_outputs(expected_outputs, task_md or "", root / "grader.py", errors, warnings)
    _scan_task_for_secrets_and_danger(root, task_md or "", metadata or {}, run_config or {}, errors, warnings)
    workspace_file_count, workspace_total_bytes = _inspect_workspace(root / "workspace", errors, warnings)

    return GeneratedTaskValidationReport(
        task_dir=str(root),
        ok=not errors,
        errors=sorted(set(errors)),
        warnings=sorted(set(warnings)),
        metadata=metadata or {},
        run_config=run_config or {},
        referenced_paths=referenced_paths,
        workspace_file_count=workspace_file_count,
        workspace_total_bytes=workspace_total_bytes,
    )


def validate_generated_tasks(root: str | Path) -> list[GeneratedTaskValidationReport]:
    base = Path(root)
    if not base.exists():
        return [GeneratedTaskValidationReport(task_dir=str(base), ok=False, errors=["root_missing"])]
    task_dirs = sorted(path for path in base.iterdir() if path.is_dir())
    return [validate_generated_task(path) for path in task_dirs]


def _validate_task_md(content: str, errors: list[str], warnings: list[str]) -> None:
    if "## Prompt" not in content:
        errors.append("task_md_missing_prompt_section")
    if "/tmp_workspace" not in content:
        warnings.append("task_md_no_tmp_workspace_reference")
    if len(content.strip()) < 20:
        errors.append("task_md_too_short")


def _validate_metadata(metadata: dict[str, Any], errors: list[str], warnings: list[str]) -> None:
    for field in ["task_id", "source", "domain"]:
        if not metadata.get(field):
            errors.append(f"metadata_missing_{field}")
    if "expected_outputs" not in metadata:
        warnings.append("metadata_missing_expected_outputs")
    elif not isinstance(metadata.get("expected_outputs"), list):
        errors.append("metadata_expected_outputs_not_list")


def _validate_run_config(run_config: dict[str, Any], errors: list[str], warnings: list[str]) -> None:
    if not run_config.get("workspace_root"):
        errors.append("run_config_missing_workspace_root")
    elif run_config.get("workspace_root") != "/tmp_workspace":
        warnings.append("run_config_workspace_root_not_tmp_workspace")

    if not run_config.get("timeout_seconds"):
        errors.append("run_config_missing_timeout_seconds")

    model = run_config.get("model")
    if not isinstance(model, dict):
        errors.append("run_config_missing_model")
    else:
        if not model.get("name"):
            errors.append("run_config_model_missing_name")
        if not model.get("provider"):
            warnings.append("run_config_model_missing_provider")

    if "network" not in run_config:
        warnings.append("run_config_missing_network_policy")
    elif run_config.get("network") == "enabled":
        warnings.append("run_config_network_enabled")


def _validate_grader(path: Path, errors: list[str]) -> None:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
        errors.append("grader_syntax_error")
        return
    except UnicodeDecodeError:
        errors.append("grader_decode_error")
        return

    has_grade = any(isinstance(node, ast.FunctionDef) and node.name == "grade" for node in tree.body)
    if not has_grade:
        errors.append("grader_missing_grade_function")


def _smoke_test_grader(grader_path: Path, workspace: Path, errors: list[str], warnings: list[str]) -> None:
    if not workspace.is_dir():
        return
    patched_code = grader_path.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="agent_distill_grader_") as tmp:
        tmp_workspace = Path(tmp) / "workspace"
        _copy_workspace_for_smoke(workspace, tmp_workspace)
        patched_code = patched_code.replace('"/tmp_workspace"', json.dumps(str(tmp_workspace)))
        patched_code = patched_code.replace("'/tmp_workspace'", repr(str(tmp_workspace)))
        patched_code = patched_code.replace("/tmp_workspace/", f"{tmp_workspace}/")
        patched_grader = Path(tmp) / "grader.py"
        patched_grader.write_text(patched_code, encoding="utf-8")
        runner = (
            "import importlib.util, json\n"
            f"spec = importlib.util.spec_from_file_location('grader', {str(patched_grader)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            f"result = mod.grade(transcript=[], workspace_path={str(tmp_workspace)!r})\n"
            "print(json.dumps(result))\n"
        )
        proc = subprocess.run(["python", "-c", runner], text=True, capture_output=True, timeout=30)
        if proc.returncode != 0:
            errors.append("grader_smoke_test_failed")
            warnings.append(f"grader_smoke_test_stderr:{proc.stderr.strip()[:200]}")
            return
        try:
            result = json.loads(proc.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            errors.append("grader_smoke_test_non_json")
            return
        if not isinstance(result, dict):
            errors.append("grader_smoke_test_not_object")
        elif not any(isinstance(value, (int, float, bool)) for value in result.values()):
            warnings.append("grader_smoke_test_no_numeric_metrics")


def _validate_workspace_references(
    task_dir: Path,
    referenced_paths: list[str],
    errors: list[str],
    warnings: list[str],
) -> None:
    workspace = task_dir / "workspace"
    if not workspace.is_dir():
        return
    for tmp_path in referenced_paths:
        if tmp_path.startswith("/tmp_workspace/results/"):
            continue
        local = workspace / tmp_path.removeprefix("/tmp_workspace/")
        if not local.exists():
            errors.append(f"workspace_reference_missing:{tmp_path}")

    if not any(workspace.iterdir()):
        warnings.append("workspace_empty")


def _validate_expected_outputs(
    expected_outputs: list[str],
    task_md: str,
    grader_path: Path,
    errors: list[str],
    warnings: list[str],
) -> None:
    if not expected_outputs:
        return
    grader_text = grader_path.read_text(encoding="utf-8", errors="ignore") if grader_path.exists() else ""
    for output in expected_outputs:
        if not output.startswith("/tmp_workspace/results/"):
            errors.append(f"expected_output_not_under_results:{output}")
        if output not in task_md:
            warnings.append(f"expected_output_not_mentioned_in_prompt:{output}")
        if output not in grader_text:
            warnings.append(f"expected_output_not_mentioned_in_grader:{output}")


def _scan_task_for_secrets_and_danger(
    task_dir: Path,
    task_md: str,
    metadata: dict[str, Any],
    run_config: dict[str, Any],
    errors: list[str],
    warnings: list[str],
) -> None:
    scan_parts = [
        task_md,
        json.dumps(metadata, ensure_ascii=False),
        json.dumps(run_config, ensure_ascii=False),
    ]
    grader_path = task_dir / "grader.py"
    if grader_path.exists():
        scan_parts.append(grader_path.read_text(encoding="utf-8", errors="ignore"))
    workspace = task_dir / "workspace"
    if workspace.exists():
        for path in workspace.rglob("*"):
            if path.is_file() and path.stat().st_size <= 1_000_000:
                scan_parts.append(path.read_text(encoding="utf-8", errors="ignore"))
    combined = "\n".join(scan_parts)
    if any(pattern.search(combined) for pattern in SECRET_PATTERNS):
        errors.append("contains_secret")
    if any(pattern.search(combined) for pattern in DANGEROUS_COMMAND_PATTERNS):
        warnings.append("contains_dangerous_command_pattern")


def _inspect_workspace(workspace: Path, errors: list[str], warnings: list[str]) -> tuple[int, int]:
    if not workspace.is_dir():
        return 0, 0
    file_count = 0
    total_bytes = 0
    for path in workspace.rglob("*"):
        if not path.is_file():
            continue
        file_count += 1
        size = path.stat().st_size
        total_bytes += size
        if size > MAX_WORKSPACE_FILE_BYTES:
            warnings.append(f"workspace_file_large:{path.relative_to(workspace)}")
    if total_bytes > MAX_WORKSPACE_TOTAL_BYTES:
        warnings.append("workspace_total_size_large")
    return file_count, total_bytes


def _extract_tmp_workspace_paths(content: str) -> list[str]:
    return [match.group(1).rstrip(".,)") for match in TMP_WORKSPACE_PATH_RE.finditer(content)]


def _expected_outputs(metadata: dict[str, Any]) -> list[str]:
    outputs = metadata.get("expected_outputs") or []
    return [str(output) for output in outputs] if isinstance(outputs, list) else []


def _copy_workspace_for_smoke(src: Path, dest: Path) -> None:
    import shutil

    shutil.copytree(src, dest)


def _read_text(path: Path) -> str | None:
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def _load_json(path: Path, errors: list[str], label: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        errors.append(f"{label}_invalid_json")
        return None
    if not isinstance(payload, dict):
        errors.append(f"{label}_not_object")
        return None
    return payload
