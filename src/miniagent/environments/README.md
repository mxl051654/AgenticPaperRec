# Environments / Methods 设计说明

本目录下的实现可以分成两大类：

- 执行型 Env：负责命令执行隔离与运行时管理（`execute` 为核心）
- 方法型 Env：负责对话处理策略（记忆、指令追踪、关系图等），可通过 hook 影响模型上下文

## 1. 总体抽象

统一入口在 `__init__.py` 的 `_ENVIRONMENT_MAPPING`：

- 执行型：`local` / `docker` / `singularity` / `bubblewrap` / `contree` / `swerex_*`
- 方法型：`instruction_tracker` / `graphif` / `memoryos`
- 任务特化：`multi_if`（映射到 `tasks/multi_if/tools.py`）

所有 Env 共享最小接口：

- `execute(action, cwd, timeout)`：执行动作（通常是 bash 或 tool）
- `get_template_vars()`：向提示词模板暴露状态信息
- `serialize()`：将配置/内部状态写入轨迹

方法型 Env 额外可实现：

- `set_get_messages(fn)`：读取当前消息历史
- `prepare_model_messages(messages, template_vars)`：在模型调用前改写消息（注入上下文）
- `on_model_response(messages, response)`：在模型回复后回写状态/记忆

## 2. 设计对比（Env / Methods）

| 类别 | 代表实现 | 核心职责 | 对消息的影响 | 典型场景 |
|---|---|---|---|---|
| 执行型 | `local` | 本机 `subprocess.run` 执行 | 无 | 本地开发、快速调试 |
| 执行型 | `docker` / `singularity` | 容器/沙箱执行 + 超时/环境变量管理 | 无 | 可复现评测、隔离运行 |
| 执行型 | `bubblewrap` / `contree` / `swerex_*` | 更强隔离或远程执行 | 无 | 大规模评测、云端执行 |
| 方法型 | `instruction_tracker` | 指令抽取、版本化、状态编辑 | 有（可自动注入用户消息） | 多约束、多轮指令不丢失 |
| 方法型 | `graphif` | 构建回合关系图（global/anchor/modify/summary） | 有（可自动注入关系上下文） | 强依赖“上一轮/之前内容”的任务 |
| 方法型 | `memoryos` | 真实 MemoryOS 检索+写回（短/中/长期） | 有（system 或 user 注入） | 长上下文、多会话个性化 |
| 任务特化 | `multi_if` | IFEval 风格原子约束校验工具集 | 间接（通过工具反馈） | 约束遵循评测 |

## 3. 关键区别：执行型 vs 方法型

执行型 Env 的目标是“在哪里跑命令”：

- 关注资源边界、进程生命周期、工作目录、环境变量转发、超时、清理逻辑
- 对模型输入上下文通常透明，不改写消息

方法型 Env 的目标是“如何组织上下文”：

- 关注 user-assistant 轮次结构化、检索、摘要、约束提取、状态回写
- 通过 `prepare_model_messages` 在模型调用前做替换/拼接
- 与工具调用并不冲突，但其核心是“默认管线能力”，不是必须由模型显式调用

## 4. `mode=default/tool` 模式策略（方法型）

`instruction_tracker` 与 `graphif` 均支持：

- `mode: default`
  - 在用户输入后自动执行分析
  - 分析结果按 `injection_strategy: append|replace` 注入最新 user 消息
- `mode: tool`
  - 保留原始工具调用路径（`track_instructions` / `graphif`）
  - 由模型按需触发

该设计使方法能力既能“默认生效”，又保留“显式工具化”兼容路径。

## 5. `memoryos` 的集成形态

`memoryos` 采用“包裹式 Env”设计：

- 执行层：委托给 `base_environment`（默认可用 `noop` 或 `local`）
- 记忆层：
  - 读：`prepare_model_messages` 中检索 `retrieved_pages / user_knowledge / assistant_knowledge`
  - 写：`on_model_response` 与增量 ingest 里将 user-assistant 配对回写
- 注入层：`injection_mode`
  - `append_user`：拼接到最新用户消息
  - `prepend_system`：拼接到 system 消息

默认嵌入模型优先本地 BGE（存在即用）：

- `/data/hf/BAAI/bge-m3`
- `/data/hf/BAAI/bge-base-en-v1.5`
- `/data/hf/BAAI/bge-large-zh-v1.5`

## 6. 选型建议

- 只关心代码执行：优先执行型 Env（`local` / `docker` / `singularity`）
- 关心多轮一致性与约束跟踪：启用 `instruction_tracker` 或 `graphif`
- 关心跨轮记忆与长期个性化：启用 `memoryos`
- 关心 IFEval 约束评估：用 `multi_if`（任务特化，不建议当通用会话 Env）

## 7. 最小配置示例

### 执行型（本地）

```yaml
environment:
  environment_class: local
  timeout: 30
```

### 方法型（MemoryOS + 本地执行）

```yaml
environment:
  environment_class: memoryos
  injection_mode: append_user
  retrieval_top_k: 3
  base_environment_default_type: local
  base_environment:
    environment_class: local
    timeout: 30
```

### 方法型（Instruction Tracker 默认模式）

```yaml
environment:
  environment_class: instruction_tracker
  mode: default
  injection_strategy: append
```

## Extras（执行后端）

- `extra/swerex_docker.py` - 使用 [swerex](https://github.com/swe-agent/swe-rex) 的 Docker 运行时
- `extra/swerex_modal.py` - 使用 [Modal](https://modal.com) + [swerex](https://github.com/swe-agent/swe-rex)
- `extra/bubblewrap.py` - 基于 [bubblewrap](https://github.com/containers/bubblewrap) 的轻量沙箱
- `extra/contree.py` - 基于 [ConTree](https://contree.dev) 的容器执行
