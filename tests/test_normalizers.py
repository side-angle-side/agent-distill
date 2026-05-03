from agent_distill.normalizers.atif import normalize_atif_trajectory
from agent_distill.normalizers.chatml import normalize_chatml_messages
from agent_distill.normalizers.openclaw import normalize_openclaw_events


def test_openclaw_events_normalize_tool_calls_and_results():
    events = [
        {"type": "message", "message": {"role": "user", "content": "Inspect /tmp_workspace/config.py"}},
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I will inspect the file."},
                    {
                        "type": "toolCall",
                        "id": "call_1",
                        "name": "bash",
                        "arguments": {"cmd": "cat /tmp_workspace/config.py"},
                    },
                ],
                "usage": {"input": 10, "output": 5, "totalTokens": 15, "cost": {"total": 0.001}},
            },
        },
        {"type": "message", "message": {"role": "toolResult", "toolCallId": "call_1", "content": "API_KEY='fake'"}},
    ]

    traj = normalize_openclaw_events(events)

    assert traj.format == "openclaw-session-v3"
    assert len(traj.raw_events) == 3
    assistant = traj.steps[1]
    assert assistant.source == "assistant"
    assert assistant.message == "I will inspect the file."
    assert assistant.tool_calls[0].tool_name == "bash"
    assert assistant.tool_calls[0].arguments["cmd"] == "cat /tmp_workspace/config.py"
    assert assistant.observation.results[0].source_call_id == "call_1"
    assert assistant.observation.results[0].content == "API_KEY='fake'"
    assert assistant.metrics.total_tokens == 15


def test_chatml_messages_normalize_tool_calls_and_tool_messages():
    messages = [
        {"role": "system", "content": "You are OpenClaw."},
        {"role": "user", "content": "List files."},
        {
            "role": "assistant",
            "content": "Listing files.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "list_dir", "arguments": '{"path": "/tmp_workspace"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '["a.txt"]'},
    ]

    traj = normalize_chatml_messages(messages)

    assert traj.format == "chatml"
    assistant = traj.steps[2]
    assert assistant.tool_calls[0].tool_name == "list_dir"
    assert assistant.tool_calls[0].arguments == {"path": "/tmp_workspace"}
    assert assistant.observation.results[0].content == '["a.txt"]'


def test_atif_trajectory_normalizes_agent_steps():
    atif = {
        "schema_version": "ATIF-v1.2",
        "session_id": "harbor",
        "steps": [
            {"step_id": 1, "source": "user", "message": "Read the input."},
            {
                "step_id": 2,
                "source": "agent",
                "message": "Reading.",
                "reasoning_content": "Need to inspect input.",
                "tool_calls": [
                    {
                        "tool_call_id": "call_1",
                        "function_name": "bash",
                        "arguments": {"cmd": "cat /tmp_workspace/input.txt"},
                    }
                ],
                "observation": {"results": [{"source_call_id": "call_1", "content": "hello"}]},
                "metrics": {"prompt_tokens": 20, "completion_tokens": 7, "cached_tokens": 0},
            },
        ],
    }

    traj = normalize_atif_trajectory(atif)

    assert traj.format == "atif-v1.2"
    assert traj.steps[0].source == "user"
    assistant = traj.steps[1]
    assert assistant.source == "assistant"
    assert assistant.reasoning == "Need to inspect input."
    assert assistant.tool_calls[0].tool_name == "bash"
    assert assistant.observation.results[0].content == "hello"
    assert assistant.metrics.prompt_tokens == 20

