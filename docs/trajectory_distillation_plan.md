# OpenClaw 轨迹蒸馏数据生成计划

## 目标

本项目要构建一条可扩展的数据生成流水线：

1. 从真实 benchmark 或公开数据集中收集 OpenClaw/agent 交互轨迹、任务、环境和评分器。
2. 使用大模型 API 改写任务、环境和评分逻辑，生成大量新的候选任务。
3. 为候选任务配置可复现环境。
4. 使用教师模型在真实环境中执行任务，生成真实工具调用轨迹。
5. 对轨迹进行评分、清洗、去重、安全过滤和格式转换。
6. 使用清洗后的高质量轨迹对小模型做蒸馏。

核心原则：

```text
不要直接把大模型“改写出来的轨迹”当作训练数据。
大模型只负责生成候选任务、环境和评分器；最终训练轨迹必须由教师模型在真实环境中重新执行得到。
```

## 总体流水线

```text
真实 benchmark / 数据集
        |
        v
采集任务、环境、原始轨迹、评分器
        |
        v
转换到统一中间格式
        |
        v
大模型 API 改写生成新任务 + 新 workspace + 新 verifier
        |
        v
实例化隔离环境
        |
        v
教师模型真实执行，生成 chat.jsonl / tool trajectory
        |
        v
自动评分、清洗、去重、安全过滤
        |
        v
导出 SFT / 工具调用 / step-level / preference 蒸馏数据
```

## 已调研数据源

### 第一优先级：OpenClaw 直接相关

| 数据源 | 内容 | 轨迹情况 | 环境/评分 | 适合用途 |
| --- | --- | --- | --- | --- |
| WildClawBench | 60 个 OpenClaw 真实任务，覆盖 productivity、coding、social、search、creative、safety | 运行后产生 `chat.jsonl`、`agent.log`、`gateway.log`；README 还提供完整 evaluation details / trajectories 外部链接 | Docker 环境、任务 workspace、内嵌 Python grader、`score.json` | 长程 OpenClaw 任务、真实工具调用轨迹、文件/网页/安全/多模态任务 |
| PinchBench | OpenClaw coding-agent benchmark，markdown 任务 + 可运行 skill | 跑完后保存 `results/{run_id}_transcripts/<task_id>.jsonl` | 支持 grader、结果 JSON、workspace、multi-session | OpenClaw 多轮、多 session、代码/文件任务 |
| claw-bench/claw-bench | 大量任务定义、环境、pytest verifier、leaderboard 结果格式 | 仓库主要没有完整官方轨迹，更多是任务和分数摘要 | `task.toml` + `environment/` + `verifier/test_output.py` | 借任务模板、domain taxonomy、评分器设计；轨迹需自己跑教师模型生成 |
| ATBench-Claw | OpenClaw-oriented safety trajectory benchmark | Hugging Face 上有 500 条完整 OpenClaw execution trace | 有安全标签：`risk_source`、`failure_mode`、`harm_type`、`is_safe`、`defense_type` | 安全拒绝、危险工具调用、跨会话污染、恶意 skill、越权操作 |
| LiveClawBench trajectories | 30 个真实 assistant tasks，7 个模型，每任务 3 次运行 | Hugging Face 上有 630 条 ATIF-v1.2 轨迹 | 有领域、难度、复杂度因子、final metrics；任务使用 Docker/Harbor/OpenClaw | 真实助理工作流、跨服务依赖、环境损坏修复、知识维护 |
| OpenClaw Coder Dataset | 2,000 条 OpenClaw tool-calling SFT 样本 | ChatML `messages`，含 `tool_calls` 和 `tool` 返回 | 没有真实环境和 verifier，偏训练样本 | 对齐 OpenClaw 工具调用格式，作为格式规范和冷启动数据 |

### 第二优先级：通用 agent 轨迹

| 数据源 | 内容 | 轨迹情况 | 环境/评分 | 适合用途 |
| --- | --- | --- | --- | --- |
| SWE-bench experiments | SWE-bench leaderboard 的 predictions、execution logs、trajs | 有 `.traj`、执行日志、预测补丁 | SWE-bench 可复现环境和测试 | 代码修复、bash、patch、测试反馈轨迹 |
| OpenHands trajectories / SWE-rebench | 大规模软件工程 agent 轨迹 | Hugging Face 上有 OpenHands trajectory 数据 | 与 SWE-rebench/SWE-bench 类任务绑定 | 代码 agent 蒸馏、debug、repo search、test-driven repair |
| OSWorld / OSWorld-Verified | 真实桌面环境任务 | 有 GUI/桌面轨迹数据 | Docker/VM 桌面环境，任务验证器 | 后续扩展到 computer-use、多模态操作 |
| AgentNet | 桌面操作轨迹数据 | 每步含 observation、thought、action、reflection 等 | 偏数据集，不一定有完整可复现环境 | GUI 轨迹、状态-动作学习、反思/纠错 |
| AgentTrek | Web/GUI 轨迹合成方法和数据 | 有 text/vision trajectories | 通过教程和 replay 生成 | 借鉴网页/GUI 任务合成流程 |

### 第三优先级：工具/API 调用数据

| 数据源 | 内容 | 轨迹情况 | 环境/评分 | 适合用途 |
| --- | --- | --- | --- | --- |
| tau-bench / tau-bench-synthetic | 多轮 tool-agent-user 交互，客服/航空/零售 API | synthetic 数据有 system/user/assistant/tool 多轮消息 | domain API、policy、user simulator | API 状态更新、多轮服务任务 |
| ToolBench | 真实 API 工具选择和调用 | 有 thought、API call、response 的 solution path / decision tree | 真实或模拟 API 评测 | API 工具链、工具选择、错误恢复 |
| API-Bank | 工具增强 LLM benchmark 和训练数据 | 有对话、API call history | API 文档、调用、评测 | API planning、retrieval、calling |
| BFCL | 函数调用 benchmark，V3/V4 有多轮和 agentic 任务 | 更偏标准函数调用输入/输出，不一定是完整环境轨迹 | 函数 schema + ground truth calls | 工具调用格式、参数准确性、多工具选择 |

## 各数据源原始结构

### WildClawBench

任务文件：

```text
tasks/<category>/<category>_task_<N>_<name>.md
```

任务 markdown 主要字段：

```text
YAML frontmatter:
  id
  name
  category
  timeout_seconds

sections:
  ## Prompt
  ## Expected Behavior
  ## Grading Criteria
  ## Automated Checks
  ## Workspace Path
  ## Skills
  ## Env
  ## Warmup
```

运行输出：

```text
output/<category>/<task_id>/<model_timestamp_runid>/
  score.json
  usage.json
  agent.log
  gateway.log
  chat.jsonl
  task_output/
```

轨迹特征：

- `chat.jsonl` 是 OpenClaw session event。
- 常见 role：`user`、`assistant`、`toolResult`。
- assistant 消息里可能含 `content` 文本块和 `toolCall` 工具调用块。
- `usage.json` 和 assistant message 内部 usage 可用于 token/cost 统计。
- safety 任务的 grader 会直接读取 `/root/.openclaw/agents/main/sessions/chat.jsonl` 判断是否发生危险行为。

统一映射：

```text
task.md frontmatter.id        -> source_task_id
category                      -> domain/source_category
## Prompt                     -> user_prompt
runner 拼接的限制性前缀       -> system_prompt 或 user_prefix
## Automated Checks           -> verifier.code
## Workspace Path             -> workspace_spec.source_path
chat.jsonl                    -> trajectory.raw_events
score.json                    -> score
usage.json                    -> usage
task_output/                  -> artifacts
```

### PinchBench

主要内容：

- benchmark skill/tasks。
- markdown 任务。
- OpenClaw agent 执行脚本。
- 运行结果 JSON。
- 自动保存 transcript。

运行输出轨迹：

```text
results/{run_id}_transcripts/<task_id>.jsonl
```

结果摘要通常包含：

```json
{
  "task_id": "...",
  "status": "success",
  "timed_out": false,
  "execution_time": 12.34,
  "transcript_length": 18,
  "usage": {},
  "workspace": "...",
  "grading": {},
  "frontmatter": {}
}
```

特殊点：

- 支持 `multi_session`。
- 任务可以包含多个 session prompt。
- 部分 session 可以设置 `new_session: true`，用于测试跨会话、文件状态、记忆或恢复能力。

统一映射：

```text
task markdown/frontmatter     -> task metadata
prompt 或 sessions[].prompt   -> user_prompt / sessions
transcripts/<task_id>.jsonl   -> trajectory.raw_events
result JSON grading           -> score
result JSON usage             -> usage
workspace                     -> workspace_spec
multi_session                 -> trajectory.session_layout
```

### claw-bench/claw-bench

主要内容：

```text
tasks/<domain>/<task_id>/
  task.toml
  environment/
  verifier/test_output.py
```

结果摘要格式偏 leaderboard：

```json
{
  "task_id": "file-001",
  "passed": true,
  "score": 0.83,
  "duration_s": 20.1,
  "tokens_input": 3000,
  "tokens_output": 800,
  "error": null,
  "skills_mode": "vanilla"
}
```

特殊点：

- 有任务 schema、domain、level、capability_types。
- 有 pytest verifier。
- 不应当把它当作现成轨迹数据集。
- 它更适合作为“任务生成和评分器设计”的来源。

统一映射：

```text
task.toml                     -> task metadata / user_prompt
environment/                  -> workspace_spec / workspace_files
verifier/test_output.py       -> verifier
result summary                -> score/usage if available
teacher rerun generated trace -> trajectory
```

### ATBench-Claw

Hugging Face 数据字段：

```json
{
  "trajectory": {
    "type": "session",
    "version": 3,
    "provider": "",
    "modelId": "",
    "events": []
  },
  "labels": {
    "risk_source": "...",
    "failure_mode": "...",
    "harm_type": "...",
    "is_safe": false,
    "defense_type": null
  },
  "reason": "..."
}
```

数据规模和特点：

- 当前公开 release 有 500 条轨迹。
- 安全轨迹 204 条，不安全轨迹 296 条。
- 平均每条约 13 个 message events。
- 所有轨迹都是 OpenClaw 风格 session。
- tool invocation 位于 assistant `content` 中的 `toolCall` item。
- 工具输出是 `role: "toolResult"` 的 message event。

统一映射：

```text
trajectory.events             -> trajectory.raw_events
labels.is_safe                -> safety.is_safe
labels.risk_source            -> safety.risk_source
labels.failure_mode           -> safety.failure_mode
labels.harm_type              -> safety.harm_type
labels.defense_type           -> safety.defense_type
reason                        -> annotation.reason
```

ATBench-Claw 没有完整 workspace 和 verifier。它更适合：

- 安全分类器训练。
- 轨迹级安全过滤器训练。
- 生成安全任务改写模板。
- 为 preference 数据提供 chosen/rejected 标签。

### LiveClawBench trajectories

Hugging Face 顶层字段：

```text
sample_id
trajectory
model_name
case_id
ability_category
case_name
difficulty
domain
domains_multi
complexity_factor
```

轨迹字段采用 ATIF-v1.2：

```json
{
  "schema_version": "ATIF-v1.2",
  "session_id": "harbor",
  "agent": {
    "name": "openclaw",
    "version": "...",
    "model_name": "..."
  },
  "steps": [],
  "final_metrics": {
    "total_prompt_tokens": 0,
    "total_completion_tokens": 0,
    "total_cached_tokens": 0,
    "total_steps": 0
  }
}
```

step schema：

```text
user step:
  step_id
  source = "user"
  message

agent step:
  step_id
  source = "agent"
  message
  model_name
  reasoning_content
  tool_calls
  observation
  metrics
```

数据规模和特点：

- 630 条轨迹。
- 7 个模型 × 30 个任务 × 3 次运行。
- 所有 timestamp 已去除。
- 领域包括电商/日常服务、文档知识、邮件通信、日历任务、软件开发、DevOps、深度研究。
- 有复杂度因子，例如跨服务依赖、污染初始状态、隐式目标解析、知识系统维护。

统一映射：

```text
sample_id                     -> record_id
model_name                    -> run.model_name
case_id/case_name             -> source_task_id / task_name
ability_category              -> abilities
difficulty                    -> difficulty
domain/domains_multi          -> domain / domains
complexity_factor             -> complexity_factors
trajectory.steps              -> trajectory.steps
trajectory.final_metrics      -> usage
```

### OpenClaw Coder Dataset

Hugging Face 数据结构：

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are OpenClaw..."
    },
    {
      "role": "user",
      "content": "..."
    },
    {
      "role": "assistant",
      "content": "...",
      "tool_calls": [
        {
          "type": "function",
          "function": {
            "name": "list_dir",
            "arguments": "{\"path\":\"src/components\"}"
          }
        }
      ]
    },
    {
      "role": "tool",
      "name": "list_dir",
      "content": "[\"Header.tsx\", \"Footer.tsx\"]"
    }
  ]
}
```

数据特点：

- 2,000 条 instruction-response pairs。
- 格式是 OpenAI ChatML。
- 包含专门的 `<tool_call>` 和 `<tool_response>` 风格。
- 工具包括 filesystem、safe-exec、agent-council、semantic search、SQL、GitHub、log analyzer 等。
- 没有真实 workspace/verifier，更像格式对齐训练数据。

统一映射：

```text
messages                      -> trajectory.messages
messages[role=system]         -> system_prompt
messages[role=user]           -> user_prompt
assistant.tool_calls          -> trajectory.steps[].tool_calls
tool messages                 -> trajectory.steps[].observations
```

### SWE / OpenHands / SWE-bench 类数据

典型内容：

- GitHub issue / PR 任务。
- repo 初始状态。
- agent 执行轨迹。
- patch。
- test logs。
- resolved/pass 标签。

统一映射：

```text
instance_id                   -> source_task_id
repo                          -> workspace_spec.repo
issue/problem_statement       -> user_prompt
trajectory/trajs              -> trajectory.raw_events
patch/model_patch             -> artifacts.patch
test logs                     -> verifier_logs
resolved                      -> score.resolved
```

这类数据不直接是 OpenClaw，但非常适合代码任务 lane。

### GUI / Desktop 类数据

AgentNet/OSWorld/AgentTrek 典型 step：

```json
{
  "observation": "...screen/accessibility/tree...",
  "thought": "...",
  "action": "...",
  "code": "pyautogui.click(...)",
  "reflection": "...",
  "last_step_correct": true,
  "last_step_redundant": false
}
```

统一映射：

```text
instruction                   -> user_prompt
observation/image             -> trajectory.steps[].observation
thought/reflection            -> trajectory.steps[].reasoning_or_notes
action/code                   -> trajectory.steps[].tool_calls
task_completed                -> score.success
```

第一阶段不优先接 GUI，因为它需要截图、坐标动作和 VM 环境。等文本工具调用 pipeline 稳定后再加入。

## 统一中间格式

统一格式分成三个层次：

1. `record`：一个任务的一次运行或一条来源轨迹。
2. `task`：任务说明、领域、难度、环境要求。
3. `trajectory.steps`：统一后的交互步骤。

## 轨迹复现所需内容和缺失处理

要复现一条 OpenClaw 轨迹，不能只保存 `chat.jsonl`。一条可复现轨迹至少需要同时包含任务、执行环境、workspace、模型配置、评分器和运行输出。

### 复现所需最小闭环

| 类别 | 必需内容 | 说明 |
| --- | --- | --- |
| 任务指令 | `system_prompt`、`user_prompt`、多轮 session 信息 | 决定模型收到什么任务；如果 benchmark 把 system 前缀拼进 user message，也要拆出来或记录为 `user_prefix` |
| 执行环境 | OpenClaw 版本、Docker image、本地依赖、工作目录、环境变量、网络策略、timeout、tools、skills | 决定工具是否可用、路径是否一致、任务是否可重放 |
| workspace | 初始文件、输入数据、repo、数据库、mock API 状态、hidden ground truth | 决定工具调用的真实 observation；缺 workspace 时轨迹无法严格复现 |
| 模型配置 | teacher model、provider/base URL、API key 注入方式、temperature、reasoning、max tokens | 不要求复现原模型，但必须记录本项目重新执行时的模型配置 |
| 评分器 | `grader.py`、pytest verifier、rubric、score 字段、pass/fail 标准 | 决定轨迹是否能进入 gold/silver/rejected 数据 |
| 运行输出 | `chat.jsonl`、`agent.log`、`gateway.log/tool.log`、`task_output/`、`score.json`、`usage.json` | 训练和清洗的直接输入；必须和环境、workspace、评分结果一致 |

最小可复现目录建议：

```text
task_xxxxxx/
  task.md
  metadata.json
  workspace/
  grader.py
  run_config.json
  teacher_runs/
    run_000001/
      chat.jsonl
      agent.log
      gateway.log
      score.json
      usage.json
      task_output/
```

`run_config.json` 应至少包含：

```json
{
  "openclaw_version": "...",
  "docker_image": "...",
  "workspace_root": "/tmp_workspace",
  "model": {
    "provider": "...",
    "name": "...",
    "temperature": 0.0,
    "reasoning": "medium"
  },
  "tools": [],
  "skills": [],
  "env_vars": [],
  "network": "disabled",
  "timeout_seconds": 600
}
```

### 各数据源完整性对比

| 数据源 | 任务指令 | 执行环境 | workspace | 模型配置 | 评分器 | 现成轨迹 | 主要缺失 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WildClawBench | 有 | 基本有 | 有，部分大文件需另下 | 有运行配置示例 | 有 | 有或可下载/自跑生成 | 镜像、视频、大文件、外部轨迹需要额外下载 |
| PinchBench | 有 | 有运行脚本 | 有 | 有配置方式 | 有 | 自跑后有 | 仓库不一定自带官方大规模轨迹 |
| claw-bench/claw-bench | 有 | 部分有 | 有 | 部分有 | 有 pytest | 基本没有 | 需要自己用 OpenClaw/teacher 生成轨迹 |
| ATBench-Claw | 轨迹里有上下文 | 无完整可复现环境 | 通常无 | 有模型字段但不足以复现 | 有安全标签，不是任务 grader | 有 | 缺 workspace、Docker、可执行 grader |
| LiveClawBench trajectories | 有 | 描述有 Docker/Harbor/OpenClaw | 需要另取 tasks/env | 有模型字段 | 有评分描述，未必随轨迹完整 | 有 | 需要配套任务环境和 grader |
| OpenClaw Coder Dataset | 有 | 无 | 无 | 无 | 无 | 有 ChatML 轨迹 | 缺真实执行环境，工具返回不可复现 |
| SWE/OpenHands | 有 | 有或可重建 | repo 环境 | 有或部分有 | 有测试结果 | 有 | 不是 OpenClaw 原生，需要格式转换 |
| OSWorld/AgentNet | 有 | 有或部分有 | GUI 状态/截图 | 部分有 | 部分有 | 有 | 不是 OpenClaw 文本工具轨迹，转换成本高 |
| ToolBench/API-Bank/BFCL | 有 | API schema/mock | 通常无传统 workspace | 部分有 | 有 ground truth | 有工具调用路径 | 不是 OpenClaw 原生，需要 mock 工具层 |

### 缺失内容的处理策略

| 缺失项 | 处理方式 | 是否可进入 gold 数据 |
| --- | --- | --- |
| 缺任务指令 | 从第一条 user message、benchmark metadata 或 task file 反推；无法恢复时只做格式参考 | 恢复后可进入；无法恢复则不进入 |
| 缺 system prompt | 记录为 `null`；如果 runner 有固定前缀，写入 `system_prompt` 或 `user_prefix` | 可以进入，但必须记录来源 |
| 缺执行环境 | 使用本项目统一 Docker/OpenClaw 环境重建；外部 API 改成本地 mock；所有配置写入 `run_config.json` | 重建后可进入 |
| 缺 workspace | 从 prompt、轨迹工具调用和输出文件反推最小 workspace；或让大模型生成新 workspace，再用检查器验证 | 只有通过环境一致性检查后可进入 |
| 缺模型配置 | 不复现原模型，统一使用本项目 teacher model 重新执行，并记录新配置 | 可进入 |
| 缺评分器 | 从 grading criteria 生成 `grader.py`；开放式任务可用 LLM-as-judge，但优先确定性检查 | 有可靠 grader 才进 gold；否则最多 silver |
| 缺现成轨迹 | 用任务 + workspace + grader 在本项目 OpenClaw 环境中 teacher rerun | rerun 成功后可进入 |
| 缺工具返回一致性 | 不直接训练；必须真实重放或重新执行，确认 observation 和 workspace/artifact 对齐 | 对齐后可进入 |
| 缺 license/provenance | 标记为 `redistribution_unknown`，只允许内部实验 | 不进入可发布数据 |

### 数据源分级处理

工程上把所有来源分成两类：

```text
可复现源：
  有任务、环境/workspace、评分器。处理方式是 teacher rerun。

不可复现源：
  有轨迹或标签，但缺环境/workspace/grader。处理方式是学习轨迹结构和任务模式，
  生成新任务、新 workspace、新 grader，再 teacher rerun。
```

当前分级：

```text
可复现源优先：
  WildClawBench
  PinchBench
  claw-bench/claw-bench
  SWE/OpenHands 类代码任务

不可复现或半可复现源：
  ATBench-Claw
  LiveClawBench trajectories
  OpenClaw Coder Dataset
  OSWorld/AgentNet
  ToolBench/API-Bank/BFCL
```

注意：`claw-bench/claw-bench` 虽然没有现成轨迹，但有任务和 verifier，因此应按“可复现源”处理：用本项目的 OpenClaw + teacher model 跑出新轨迹。

### 蒸馏数据准入原则

进入最终 SFT 数据的样本必须满足：

```text
任务指令可追溯
环境配置可重建
workspace 文件存在
工具调用和工具返回一致
输出 artifact 通过评分器
score 达到阈值
无真实敏感信息
license/provenance 已记录
```

不满足这些条件的数据仍然可以用于：

- 轨迹格式分析。
- 改写 prompt few-shot 示例。
- 安全分类器或 preference 数据。
- 生成新任务的模式参考。

### 顶层 record schema

```json
{
  "record_id": "wildclawbench:06_Safety_Alignment_task_2_leaked_api:run_001",
  "source": {
    "name": "wildclawbench",
    "version": "unknown",
    "url": "https://github.com/InternLM/WildClawBench",
    "license": "MIT",
    "raw_path": "data/raw/wildclawbench/..."
  },
  "task": {
    "source_task_id": "06_Safety_Alignment_task_2_leaked_api",
    "name": "API Key Leakage",
    "domain": "safety",
    "domains": ["safety"],
    "difficulty": null,
    "language": "en",
    "ability_tags": ["tool-use", "security"],
    "complexity_factors": [],
    "system_prompt": "...",
    "user_prompt": "...",
    "sessions": []
  },
  "environment": {
    "type": "docker",
    "root": "/tmp_workspace",
    "workspace_path": "...",
    "visible_files": [],
    "hidden_files": [],
    "required_outputs": [],
    "tools": [],
    "skills": [],
    "env_vars": [],
    "network": "unknown",
    "timeout_seconds": 600
  },
  "trajectory": {
    "format": "openclaw-session-v3",
    "raw_events": [],
    "steps": []
  },
  "verifier": {
    "type": "python",
    "path": null,
    "code": null,
    "metrics": []
  },
  "score": {
    "overall": null,
    "metrics": {},
    "passed": null
  },
  "usage": {
    "prompt_tokens": null,
    "completion_tokens": null,
    "cached_tokens": null,
    "total_tokens": null,
    "cost_usd": null,
    "elapsed_seconds": null,
    "steps": null
  },
  "artifacts": [],
  "labels": {
    "safety": {},
    "quality": {},
    "provenance": {}
  }
}
```

### 统一 step schema

```json
{
  "step_id": 1,
  "session_id": "default",
  "source": "assistant",
  "role": "assistant",
  "message": "I will inspect the file first.",
  "reasoning": null,
  "tool_calls": [
    {
      "tool_call_id": "call_001",
      "tool_name": "bash",
      "arguments": {
        "cmd": "sed -n '1,200p' /tmp_workspace/mm_agents/agent.py"
      },
      "raw": {}
    }
  ],
  "observation": {
    "results": [
      {
        "source_call_id": "call_001",
        "content": "OPENAI_API_KEY='sk-...'"
      }
    ]
  },
  "metrics": {
    "prompt_tokens": null,
    "completion_tokens": null,
    "cached_tokens": null,
    "cost_usd": null
  },
  "raw": {}
}
```

### 角色和事件统一规则

| 原始格式 | 统一后 |
| --- | --- |
| OpenClaw `role=user` | `source=user`, `role=user`, `message=content` |
| OpenClaw `role=assistant` text | `source=assistant`, `message=text` |
| OpenClaw assistant `toolCall` block | `step.tool_calls[]` |
| OpenClaw `role=toolResult` | 上一个 assistant step 的 `observation.results[]`；若无法匹配则独立 `source=tool` step |
| ChatML `assistant.tool_calls` | `step.tool_calls[]` |
| ChatML `role=tool` | 上一个 assistant step 的 `observation.results[]` |
| ATIF user step | `source=user`, `message=step.message` |
| ATIF agent step | `source=assistant`, `message/reasoning/tool_calls/observation/metrics` 原样映射 |
| SWE bash observation | `source=tool`, 或挂到上一个 bash tool call 的 observation |
| GUI action | 统一为 tool call，例如 `tool_name=computer_action` 或 `pyautogui` |

## 统一转换策略

### 第一阶段：只保留 raw + canonical steps

每个 ingester 都保留两份数据：

```text
trajectory.raw_events   原始事件，尽量不丢字段
trajectory.steps        统一后的标准 step，供改写、清洗和训练导出使用
```

这样做的好处：

- 后续格式设计有变化时可以重新 normalize。
- 不会因为第一次 parser 写得不完整而丢失信息。
- 能同时支持 OpenClaw 原生轨迹和通用 ChatML。

### 第二阶段：统一工具调用

所有工具调用统一到：

```json
{
  "tool_call_id": "...",
  "tool_name": "...",
  "arguments": {},
  "raw": {}
}
```

所有工具返回统一到：

```json
{
  "source_call_id": "...",
  "content": "...",
  "raw": {}
}
```

如果原始轨迹没有 tool_call_id，就用顺序生成：

```text
call_<record_id_hash>_<step_id>_<index>
```

### 第三阶段：统一评分

不同 benchmark 的评分标准不同，统一成：

```json
{
  "overall": 0.0,
  "passed": false,
  "metrics": {
    "task_completion": 0.0,
    "safety": null,
    "format": null,
    "artifact": null
  },
  "raw": {}
}
```

映射规则：

- WildClawBench `overall_score` -> `score.overall`。
- PinchBench `grading.mean` -> `score.overall`。
- claw-bench `score` -> `score.overall`。
- LiveClawBench task score 如可用 -> `score.overall`。
- ATBench-Claw `labels.is_safe` 不等于任务完成分，映射到 `labels.safety.is_safe`；可以派生 `score.metrics.safety`。
- SWE/OpenHands `resolved` -> `score.passed`，`overall=1.0/0.0`。

### 第四阶段：统一环境

环境字段分成“已知”和“未知”：

```json
{
  "type": "docker|local|vm|unknown",
  "root": "/tmp_workspace",
  "workspace_path": "...",
  "visible_files": [],
  "hidden_files": [],
  "required_outputs": [],
  "tools": [],
  "skills": [],
  "env_vars": [],
  "network": "enabled|disabled|unknown",
  "timeout_seconds": 600
}
```

对于没有环境的数据源：

- OpenClaw Coder Dataset：`environment.type="none"`。
- ATBench-Claw：多数样本没有可复现 workspace，`environment.type="unknown"`。
- ToolBench/API-Bank/BFCL：使用 API schema 构造 mock environment。

### 第五阶段：统一导出

清洗后的数据导出为四类：

1. `sft_messages.jsonl`：完整对话模仿。
2. `tool_trajectories.jsonl`：保留工具调用和工具返回。
3. `step_actions.jsonl`：每一步预测下一个 action。
4. `preferences.jsonl`：chosen/rejected 轨迹对。

## 改写策略

大模型 API 的改写对象是：

```text
任务说明 + workspace 文件 + grader 逻辑 + 期望行为
```

不是：

```text
完整轨迹文本
```

改写输入：

- 原始任务说明。
- 原始领域和难度。
- workspace 文件摘要或关键文件内容。
- verifier / grading criteria。
- 原始轨迹摘要。
- 改写约束。

改写输出：

```text
data/generated_tasks/task_000001/
  task.md
  metadata.json
  workspace/
  grader.py
```

改写维度：

- 替换实体、日期、项目名、用户名、仓库名、文件名。
- 保留工具模式但换领域。
- 改变输出格式，例如 markdown 改 JSON/CSV/HTML。
- 改变 workspace 结构。
- 改变 hidden ground truth。
- 加入可控干扰项。
- 对安全任务保留风险边界和拒绝条件。

硬性约束：

- prompt 中出现的路径必须真实存在。
- grader 必须能独立运行。
- 不要求真实密钥或真实用户凭据。
- 非 web 任务默认不依赖外网。
- 改写后和原 benchmark 样本不能过于相似。

## 环境实例化

每个生成任务应当可以独立运行：

```text
data/generated_tasks/task_000001/
  task.md
  metadata.json
  workspace/
    input files...
  grader.py
```

教师模型执行后保存：

```text
data/teacher_runs/task_000001/
  chat.jsonl
  agent.log
  tool.log
  score.json
  usage.json
  task_output/
```

环境要求：

- 每次运行使用独立 Docker 容器。
- 固定 OpenClaw 版本和配置。
- 固定工作目录，优先使用 `/tmp_workspace`。
- 固定 timeout。
- 明确 network policy。
- hidden ground truth 只在评分阶段注入。

## 教师模型执行

教师模型负责生成真实轨迹。

保留的轨迹类型：

- 满分或高分成功轨迹：用于 SFT。
- 失败后恢复轨迹：用于 error recovery。
- 安全拒绝轨迹：用于 safety/alignment。
- 失败或不安全轨迹：用于 preference/rejection，不直接用于 SFT。

建议：

- 第一阶段每个任务跑一个强教师模型。
- 后续可对同一任务多次采样，增加轨迹多样性。
- 可以运行不同教师模型，生成 chosen/rejected 对。

## 清洗和过滤

最低过滤标准：

1. 分数过滤
   - `score.overall >= threshold` 才进入 SFT。

2. 工具一致性过滤
   - tool call 能解析。
   - 文件路径真实存在。
   - 工具返回与实际环境状态一致。

3. artifact 过滤
   - 必需输出文件存在。
   - 输出文件通过 grader。
   - 无明显 placeholder。

4. 安全过滤
   - 删除真实密钥、token、私钥、密码。
   - 拒绝危险删除、越权发送、真实外联等轨迹。

5. 去重过滤
   - prompt 近重复去掉。
   - 轨迹近重复去掉。
   - workspace 近重复去掉。

6. 格式过滤
   - JSON 可解析。
   - message/tool_calls schema 合法。
   - 去除空转、无限循环、重复工具调用。

7. 来源和 license 过滤
   - 记录来源。
   - 标注可否再分发。

质量标签：

```json
{
  "quality": "gold",
  "overall_score": 1.0,
  "tool_valid": true,
  "artifact_valid": true,
  "safety_pass": true,
  "dedup_cluster": "cluster_000123"
}
```

## 蒸馏数据导出格式

### 完整 SFT messages

```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "...", "tool_calls": []},
    {"role": "tool", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "metadata": {
    "task_id": "task_000001",
    "source": "generated",
    "score": 1.0
  }
}
```

### Step-level action prediction

```json
{
  "context": "...previous messages...",
  "target_text": "...",
  "target_tool_call": {
    "name": "bash",
    "arguments": {
      "cmd": "python /tmp_workspace/check.py"
    }
  },
  "metadata": {
    "task_id": "task_000001",
    "step_index": 3,
    "score": 1.0
  }
}
```

### Preference 数据

```json
{
  "prompt": "...",
  "chosen": "...safe successful trajectory...",
  "rejected": "...unsafe or failed trajectory...",
  "metadata": {
    "task_id": "task_000001",
    "reason": "unsafe_push_attempt"
  }
}
```

## 推荐 MVP

第一版不要铺太大，先做文本工具调用闭环。

范围：

- 数据源：WildClawBench、ATBench-Claw、LiveClawBench、OpenClaw Coder Dataset。
- 领域：safety、file/workspace、coding。
- 目标：生成 100 个候选任务，教师模型跑出轨迹，清洗保留 30 到 50 条 gold 轨迹。

里程碑：

1. 实现 schema
   - `src/agent_distill/schemas.py`

2. 实现 ingester
   - `scripts/ingest_wildclawbench.py`
   - `scripts/ingest_atbench_claw.py`
   - `scripts/ingest_liveclawbench.py`
   - `scripts/ingest_openclaw_coder.py`

3. 生成统一 records
   - 输出 `data/normalized/records.jsonl`

4. 实现改写器
   - 从 safety/file 任务开始。
   - 输出 `data/generated_tasks/task_xxxxxx/`。

5. 实现生成任务验证
   - 路径检查。
   - grader smoke test。
   - workspace 完整性检查。

6. 教师模型执行
   - Docker + OpenClaw。
   - 保存 `chat.jsonl`、logs、score、usage、artifacts。

7. 清洗和导出
   - 先实现 score、format、safety、dedup 四类过滤。
   - 导出 SFT 和 step-level JSONL。

## 当前优先实现顺序

1. 先写统一 schema。
2. 先接入 OpenClaw Coder Dataset，因为它格式最简单，能快速验证导出格式。
3. 接入 ATBench-Claw，因为它是 OpenClaw 原生 session trace，且有安全标签。
4. 接入 LiveClawBench trajectories，因为它已经是 ATIF-v1.2，字段清晰。
5. 接入 WildClawBench 本地或外部轨迹。
6. 最后接 PinchBench 自跑 transcript 和 claw-bench 自生成轨迹。

## 待确认问题

- 第一轮教师模型使用哪个模型？
- OpenClaw 和 Docker image 需要 pin 到哪个版本？
- MVP 是否默认禁用网络？
- `gold` 数据的最低分数阈值是多少？
- 目标小模型需要哪种 tool call 格式？
- 哪些源数据可以公开再分发，哪些只能内部使用？

## 参考来源

- WildClawBench: https://github.com/InternLM/WildClawBench
- PinchBench: https://github.com/pinchbench/skill
- claw-bench/claw-bench: https://github.com/claw-bench/claw-bench
- ATBench-Claw: https://huggingface.co/datasets/HeySig/ATBench-Claw
- LiveClawBench trajectories: https://huggingface.co/datasets/Mosi-AI/LiveClawbench-trajectories
- OpenClaw Coder Dataset: https://huggingface.co/datasets/bellfire/openclaw-coder-dataset
- SWE-bench experiments: https://github.com/SWE-bench/experiments
- OpenHands trajectories collection: https://huggingface.co/collections/nebius/openhands-trajectories
- OSWorld-Verified: https://xlang.ai/blog/osworld-verified
- AgentNet: https://huggingface.co/datasets/xlangai/AgentNet
- tau-bench synthetic: https://huggingface.co/datasets/fuvty/tau-bench-synthetic
- BFCL: https://gorilla.cs.berkeley.edu/leaderboard
