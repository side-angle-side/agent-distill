"""LLM clients used for task rewriting."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Protocol

import requests

from agent_distill.schemas import Record


class RewriteClient(Protocol):
    def rewrite(self, record: Record, prompt: str) -> str:
        ...


@dataclass
class MockRewriteClient:
    """Deterministic client for tests and local pipeline validation."""

    suffix: str = "rewrite"

    def rewrite(self, record: Record, prompt: str) -> str:
        task_id = f"{record.task.source_task_id}_{self.suffix}"
        return json.dumps(
            {
                "task_id": task_id,
                "domain": record.task.domain or "file",
                "prompt": (
                    "Read `/tmp_workspace/input.txt`, count the number of non-empty lines, "
                    "and write the result to `/tmp_workspace/results/line_count.json`."
                ),
                "workspace_files": [
                    {
                        "path": "input.txt",
                        "content": "alpha\nbeta\n\n",
                    }
                ],
                "expected_outputs": ["/tmp_workspace/results/line_count.json"],
                "grader_code": (
                    "def grade(**kwargs):\n"
                    "    import json\n"
                    "    from pathlib import Path\n"
                    "    path = Path('/tmp_workspace/results/line_count.json')\n"
                    "    if not path.exists():\n"
                    "        return {'overall_score': 0.0, 'exists': 0.0}\n"
                    "    data = json.loads(path.read_text())\n"
                    "    ok = data.get('non_empty_lines') == 2\n"
                    "    return {'overall_score': 1.0 if ok else 0.0, 'line_count': 1.0 if ok else 0.0}\n"
                ),
                "metadata": {
                    "source": "mock_rewrite",
                    "rewrite_strategy": "line_count_variant",
                },
                "run_config_patch": {
                    "network": "disabled",
                },
            },
            ensure_ascii=False,
        )


@dataclass
class OpenAICompatibleRewriteClient:
    """Minimal OpenAI-compatible chat completions client."""

    base_url: str
    api_key: str
    model: str
    temperature: float = 0.2
    timeout: int = 120
    max_retries: int = 3
    response_format_json: bool = True

    @classmethod
    def from_env(cls) -> "OpenAICompatibleRewriteClient":
        base_url = os.environ.get("REWRITE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        api_key = os.environ.get("REWRITE_API_KEY") or os.environ.get("OPENAI_API_KEY")
        model = os.environ.get("REWRITE_MODEL")
        if not base_url or not api_key or not model:
            raise ValueError("REWRITE_BASE_URL/REWRITE_API_KEY/REWRITE_MODEL are required")
        return cls(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            model=model,
            temperature=float(os.environ.get("REWRITE_TEMPERATURE", "0.2")),
            timeout=int(os.environ.get("REWRITE_TIMEOUT", "120")),
            max_retries=int(os.environ.get("REWRITE_MAX_RETRIES", "3")),
            response_format_json=os.environ.get("REWRITE_RESPONSE_FORMAT_JSON", "1") != "0",
        )

    def rewrite(self, record: Record, prompt: str) -> str:
        request_json = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {
                    "role": "system",
                    "content": "You rewrite OpenClaw benchmark tasks. Return only valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        if self.response_format_json:
            request_json["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=request_json,
                    timeout=self.timeout,
                )
                if response.status_code >= 500 or response.status_code in {408, 409, 429}:
                    response.raise_for_status()
                elif response.status_code >= 400:
                    raise RuntimeError(f"rewrite_api_error:{response.status_code}:{response.text[:500]}")
                payload = response.json()
                return _extract_content(payload)
            except Exception as exc:  # noqa: BLE001 - retry wrapper preserves final error
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2 ** (attempt - 1), 8))
        raise RuntimeError(f"rewrite_api_failed:{last_error}") from last_error


def _extract_content(payload: dict) -> str:
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"rewrite_api_unexpected_response:{json.dumps(payload)[:500]}") from exc
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(str(item.get("text", "")))
            else:
                text_parts.append(str(item))
        return "\n".join(text_parts)
    return str(content)
