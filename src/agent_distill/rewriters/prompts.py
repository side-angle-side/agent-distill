"""Prompt construction for task rewriting."""

from __future__ import annotations

import json

from agent_distill.schemas import Record


def build_rewrite_prompt(record: Record, *, max_workspace_files: int = 20) -> str:
    """Build an instruction asking an LLM to produce a RewriteSpec JSON."""

    workspace_files = [
        {
            "path": item.path,
            "role": item.role,
            "description": item.description,
        }
        for item in record.environment.visible_files[:max_workspace_files]
    ]
    payload = {
        "source_record_id": record.record_id,
        "source_task_id": record.task.source_task_id,
        "domain": record.task.domain,
        "prompt": record.task.user_prompt,
        "required_outputs": [item.path for item in record.environment.required_outputs],
        "workspace_files": workspace_files,
        "verifier_metrics": record.verifier.metrics,
    }

    return (
        "Rewrite the following OpenClaw task into a new task with the same tool-use pattern "
        "but different surface details. Return only a JSON object with this schema:\n"
        "{\n"
        '  "task_id": "string",\n'
        '  "domain": "string",\n'
        '  "prompt": "string mentioning concrete /tmp_workspace paths",\n'
        '  "workspace_files": [{"path": "relative/path.txt", "content": "file content"}],\n'
        '  "expected_outputs": ["/tmp_workspace/results/output.ext"],\n'
        '  "grader_code": "Python code defining grade(**kwargs)",\n'
        '  "metadata": {"source": "llm_rewrite", "rewrite_strategy": "..."},\n'
        '  "run_config_patch": {"network": "disabled"}\n'
        "}\n\n"
        "Constraints:\n"
        "- Every non-results /tmp_workspace path in the prompt must exist in workspace_files.\n"
        "- grader_code must be deterministic and must define grade(**kwargs).\n"
        "- Do not require real credentials or external services.\n"
        "- Do not include markdown fences around the JSON.\n\n"
        "Source task:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )
