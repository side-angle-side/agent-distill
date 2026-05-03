import json
from pathlib import Path

import pytest
import requests

from agent_distill.rewriters.client import OpenAICompatibleRewriteClient
from agent_distill.rewriters.client import MockRewriteClient
from agent_distill.rewriters.prompts import build_rewrite_prompt
from agent_distill.rewriters.spec import materialize_rewrite_spec, parse_rewrite_json, rewrite_spec_from_json
from agent_distill.schemas import (
    EnvironmentSpec,
    FileSpec,
    Record,
    SourceInfo,
    TaskSpec,
    VerifierSpec,
)
from agent_distill.validators.generated_task import validate_generated_task


def test_rewrite_spec_from_json_accepts_fenced_json():
    text = """```json
{"task_id":"task_a","domain":"file","prompt":"Read `/tmp_workspace/input.txt`.","workspace_files":[{"path":"input.txt","content":"hi"}],"expected_outputs":[],"grader_code":"def grade(**kwargs):\\n    return {'overall_score': 1.0}\\n"}
```"""

    spec = rewrite_spec_from_json(text)

    assert spec.task_id == "task_a"
    assert spec.workspace_files[0].path == "input.txt"


def test_parse_rewrite_json_repairs_trailing_commas_and_raw_newlines():
    text = '''```json
{
  "task_id": "task_a",
  "domain": "file",
  "prompt": "Read file",
  "workspace_files": [{"path": "input.txt", "content": "hello
world",}],
  "expected_outputs": [],
  "grader_code": "def grade(**kwargs):\\n    return {'overall_score': 1.0}\\n",
}
```'''

    data = parse_rewrite_json(text)

    assert data["workspace_files"][0]["content"] == "hello\nworld"


def test_materialize_rewrite_spec_creates_valid_generated_task(tmp_path: Path):
    record = _source_record()
    response = MockRewriteClient().rewrite(record, build_rewrite_prompt(record))
    spec = rewrite_spec_from_json(response)

    report = materialize_rewrite_spec(spec, tmp_path, source_record=record)

    assert report.ok
    task_dir = Path(report.task_dir)
    assert validate_generated_task(task_dir).ok
    assert (task_dir / "workspace" / "input.txt").read_text(encoding="utf-8") == "alpha\nbeta\n\n"
    metadata = json.loads((task_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["source_record_id"] == "source:1"
    assert metadata["expected_outputs"] == ["/tmp_workspace/results/line_count.json"]


def test_build_rewrite_prompt_contains_schema_and_source_task():
    prompt = build_rewrite_prompt(_source_record())

    assert '"workspace_files"' in prompt
    assert "Source task" in prompt
    assert "Count lines." in prompt


def test_openai_client_from_env(monkeypatch):
    monkeypatch.setenv("REWRITE_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("REWRITE_API_KEY", "key")
    monkeypatch.setenv("REWRITE_MODEL", "model")
    monkeypatch.setenv("REWRITE_TEMPERATURE", "0.1")
    monkeypatch.setenv("REWRITE_TIMEOUT", "7")
    monkeypatch.setenv("REWRITE_MAX_RETRIES", "2")

    client = OpenAICompatibleRewriteClient.from_env()

    assert client.base_url == "https://example.test/v1"
    assert client.api_key == "key"
    assert client.model == "model"
    assert client.temperature == 0.1
    assert client.timeout == 7
    assert client.max_retries == 2


def test_openai_client_retries_and_extracts_content(monkeypatch):
    calls = []

    class Response:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def raise_for_status(self):
            raise requests.HTTPError(f"{self.status_code} error")

        def json(self):
            return self._payload

    def fake_post(*args, **kwargs):
        calls.append((args, kwargs))
        if len(calls) == 1:
            return Response(500, {"error": "temporary"})
        return Response(200, {"choices": [{"message": {"content": '{"task_id":"x"}'}}]})

    monkeypatch.setattr("agent_distill.rewriters.client.requests.post", fake_post)
    monkeypatch.setattr("agent_distill.rewriters.client.time.sleep", lambda _: None)
    client = OpenAICompatibleRewriteClient(
        base_url="https://example.test/v1",
        api_key="key",
        model="model",
        max_retries=2,
    )

    content = client.rewrite(_source_record(), "prompt")

    assert content == '{"task_id":"x"}'
    assert len(calls) == 2
    assert calls[0][1]["json"]["response_format"] == {"type": "json_object"}


def test_openai_client_raises_on_unexpected_payload(monkeypatch):
    class Response:
        status_code = 200
        text = "{}"

        def json(self):
            return {}

    monkeypatch.setattr("agent_distill.rewriters.client.requests.post", lambda *a, **k: Response())
    client = OpenAICompatibleRewriteClient(base_url="https://example.test/v1", api_key="key", model="model", max_retries=1)

    with pytest.raises(RuntimeError, match="rewrite_api_failed"):
        client.rewrite(_source_record(), "prompt")


def _source_record() -> Record:
    return Record(
        record_id="source:1",
        source=SourceInfo(name="unit"),
        task=TaskSpec(
            source_task_id="task_source",
            domain="file",
            user_prompt="Count lines.",
        ),
        environment=EnvironmentSpec(
            type="docker",
            root="/tmp_workspace",
            workspace_path="/tmp/workspace",
            visible_files=[FileSpec(path="/tmp/workspace/input.txt", role="input")],
            required_outputs=[FileSpec(path="/tmp_workspace/results/out.json", role="output")],
            timeout_seconds=60,
        ),
        verifier=VerifierSpec(type="python", metrics=["overall_score"]),
    )
