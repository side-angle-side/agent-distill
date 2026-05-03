from agent_distill.exporters.chatml import record_to_chatml_messages
from agent_distill.schemas import (
    Observation,
    ObservationResult,
    Record,
    SourceInfo,
    Step,
    TaskSpec,
    ToolCall,
    Trajectory,
)


def test_record_exports_to_openai_chatml_tool_messages():
    record = Record(
        record_id="sample:1",
        source=SourceInfo(name="unit"),
        task=TaskSpec(
            source_task_id="task-1",
            system_prompt="You are OpenClaw.",
            user_prompt="List the workspace.",
        ),
        trajectory=Trajectory(
            format="chatml",
            steps=[
                Step(
                    step_id=1,
                    source="assistant",
                    role="assistant",
                    message="I will list it.",
                    tool_calls=[
                        ToolCall(
                            tool_call_id="call_1",
                            tool_name="list_dir",
                            arguments={"path": "/tmp_workspace"},
                        )
                    ],
                    observation=Observation(
                        results=[
                            ObservationResult(
                                source_call_id="call_1",
                                content='["input.txt"]',
                            )
                        ]
                    ),
                )
            ],
        ),
    )

    messages = record_to_chatml_messages(record)

    assert messages[0] == {"role": "system", "content": "You are OpenClaw."}
    assert messages[1] == {"role": "user", "content": "List the workspace."}
    assert messages[2]["role"] == "assistant"
    assert messages[2]["tool_calls"][0]["id"] == "call_1"
    assert messages[2]["tool_calls"][0]["function"]["name"] == "list_dir"
    assert '"path": "/tmp_workspace"' in messages[2]["tool_calls"][0]["function"]["arguments"]
    assert messages[3] == {
        "role": "tool",
        "content": '["input.txt"]',
        "tool_call_id": "call_1",
    }

