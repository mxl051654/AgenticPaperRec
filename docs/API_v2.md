# 个性化论文推荐 · 接口交接文档 v2

> 部署侧见 [READMEv2.md](../READMEv2.md)。本文件定义**对外 HTTP 接口契约**。
> 所有端点均已声明 Pydantic `response_model`，完整机器可读契约见 `/openapi.json` 与 `/docs`。

## 总览

| 项 | 值 |
|---|---|
| Base URL | `http://<host>:8001` |
| 认证 | 除注册/登录外需 `Authorization: Bearer <token>` |
| 请求体 | `application/json` |
| 推荐响应 | `text/event-stream`（SSE）；其余为 `application/json` |
| 错误格式 | 统一 `{"detail": "<中文消息>"}`（见下"错误响应"） |
| 交互文档 | `GET /docs`（Swagger）· `GET /openapi.json` |

### 设计原则
- **RESTful 直返数据**：成功响应直接返回数据对象，HTTP 2xx 表意（不加 `{code,data}` 信封，保持简洁）。
- **个性化不入 query**：检索模式/rerank/文献类型等配置走"用户偏好"接口，推荐时内部读取注入。
- **字段对齐前端**：响应字段即前端消费字段，无冗余。

---

## 错误响应（统一格式）

所有错误均为 HTTP 4xx/5xx，body 统一：
```jsonc
{ "detail": "<中文可读消息>" }
```
- 业务错误（如 401 未登录、404 会话不存在、409 用户名冲突）：`detail` 为字符串。
- 参数校验错误（422）：归一为 `detail` 字符串 + 保留 `errors` 数组供程序化处理：
  ```jsonc
  { "detail": "参数校验失败：body.username: String should have at least 3 characters",
    "errors": [ { "loc": ["body","username"], "msg": "...", "type": "..." } ] }
  ```
- 常见状态码：`400` 参数非法 · `401` 未登录/令牌失效 · `404` 资源不存在 · `409` 冲突（用户名已存在）· `422` 校验失败 · `5xx` 服务异常。

---

## (1) 用户登录交互

### 注册 `POST /api/v1/auth/register` → `AuthResponse`
| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `username` | string | ✅ | 3–32 位字母/数字/下划线 |
| `password` | string | ✅ | 6–128 位 |
```jsonc
// 200
{ "id": 7, "username": "alice", "token": "eyJ..." }
```

### 登录 `POST /api/v1/auth/login` → `AuthResponse`
```jsonc
// req { "username": "alice", "password": "secret123" }
// 200 { "id": 7, "username": "alice", "token": "eyJ..." }
// 401 { "detail": "用户名或密码错误" }
```

### 当前用户 `GET /api/v1/auth/me` → `UserOut`
```jsonc
{ "id": 7, "username": "alice", "created_at": "2026-06-23T..." }
```

### 会话（登录后承载多轮历史）

| 方法·路径 | response_model | 说明 |
|---|---|---|
| `GET /api/v1/sessions` | `SessionOut[]` | 我的会话列表（新→旧） |
| `POST /api/v1/sessions` | `SessionOut` | 建会话，body `{ "title"?: string }` |
| `GET /api/v1/sessions/{id}` | `SessionDetail` | 会话 + 完整消息历史 |
| `PATCH /api/v1/sessions/{id}` | `RenameResponse` | 改标题，body `{ "title": string }` |
| `DELETE /api/v1/sessions/{id}` | `OkResponse` | 删除会话 |
| `POST /api/v1/sessions/{id}/summarize-title` | `RenameResponse` | LLM 重生成标题 |

**`SessionOut`**
```jsonc
{ "id": "d296a373696b", "title": "智能体在土木工程",
  "created_at": "...", "updated_at": "...", "msg_count": 4 }
```
**`SessionDetail`** = `SessionOut` + `messages: MessageOut[]`
```jsonc
{ "...同上", "messages": [
  { "id": 50, "role": "user", "content": "...", "meta": {...}, "created_at": "..." } ] }
```
> `GET /sessions/{id}` 经 response_model 过滤，不再泄漏 `user_id` 等内部字段。
> 所有会话端点的归属校验已统一由 `_own_session` 处理，非本人会话返回 `404`。

---

## (2) 用户偏好（画像 + 检索/排序配置）

> **v2 关键**：原 `POST /recommend` 请求体里的**检索模式 / rerank / 文献类型**三配置整合到此，推荐时内部读取注入，客户端无需每次传。

### 获取 `GET /api/v1/users/me/personalization` → `PersonalizationDetailResponse`
```jsonc
{
  "profile": { /* 用户画像，见下 */ },
  "config":  { /* 检索/排序配置，见下 */ },
  "defaults": { "profile": {...}, "config": {...} },   // 默认值
  "fields":  { "profile": [...], "config": [...] }      // 表单元数据（label/type/options）
}
```

### 编辑 `PUT /api/v1/users/me/personalization` → `ProfileResponse`（部分更新）
```jsonc
// req（未传字段保持原值）
{ "profile": { "preferred_collection": "journal" },
  "config":  { "retrieval_mode": "hybrid", "enable_rerank": false } }
// 200 { "profile": {...}, "config": {...} }
```

### 自动总结 `POST /api/v1/users/me/personalization/summarize?apply=true` → `SummarizeProfileResponse`
```jsonc
{ "ok": true, "applied": true, "profile": {...}, "turns_seen": 8 }
```

### `profile` 字段
| 字段 | 类型 | 说明 |
|---|---|---|
| `research_interests` `preferred_topics` `preferred_methods` `preferred_domains` `preferred_venues` `negative_preferences` | string[] | 兴趣/主题/方法/领域/来源/排除项（逗号分隔转数组） |
| `preferred_collection` | enum | ★ 文献类型：`journal\|conference\|thesis\|report\|patent\|standard\|techupdates`（**全程锁定**该类型） |
| `preferred_year_range` | `{from,to}` | 偏好年份区间 |
| `language` | enum | `zh\|en\|both` |
| `recommend_style` | enum | `brief\|standard\|detailed` |

### `config` 字段
| 字段 | 类型 | 说明 |
|---|---|---|
| `use_dialogue_history` `use_user_profile` `query_rewrite` | bool | 多轮/画像/改写开关 |
| `preference_weight` `relevance_weight` `diversity_weight` `freshness_weight` | float 0–1 | 排序权重 |
| `retrieval_mode` | enum | ★ 检索模式：`keyword`(BM25)\|`semantic`(向量)\|`hybrid`(混合) |
| `enable_rerank` | bool | ★ 召回后是否 rerank（+~7s/查询） |
| `deduplicate_by_doc_id` `max_chunks_per_doc` | bool / int | 去重聚合 |
| `generate_recommend_reason` `reason_granularity` | bool / enum | 推荐理由开关与粒度 |

---

## (3) 推荐 / 查询（SSE 流式）

`POST /api/v1/recommend` → 流式 `text/event-stream`（`stream=true`，默认）/ `RecommendResponse`（`stream=false`）

### 请求（v2 精简）
| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `query` | string | ❌ | 主题，≤2000 字；空则按偏好画像推荐 |
| `session_id` | string | ❌ | 传入则计入会话历史并注入画像/多轮上下文 |
| `stream` | bool | ❌ | 默认 `true` |
| `top_n` | int | ❌ | 最终推荐篇数 1–30，默认 10 |

> **v2 已移除**（改由偏好读取，勿传）：`collection`、`retrieval_mode`、`enable_rerank`、`year_filter`、`top_k`、`model_name`。
> 匿名调用（不带 token）可用，但不持久化、不注入个性化。

### 非流式响应 `RecommendResponse`（`stream=false`）
```jsonc
{ "status": "success", "answer": "已推荐论文：\n- ...", "session_id": "d296..." }
```

### SSE 事件流（完整推理工具调用链，前端可直接渲染）

每行 `data: <json>\n\n`，结束发 `data: [DONE]\n\n`。一次推荐事件序列：
```
session_start → [ status(query_gen) → thinking* → tool_executing → tool_result
                  → status(filter) → thinking* → filtered_papers ]×N → done
```
| `type` | 关键字段 | 含义 |
|---|---|---|
| `session_start` | `session_id` | 会话开始 |
| `status` | `phase`(query_gen\|filter), `round`, `content` | 阶段进度（如"🔍 第2轮检索中…"） |
| `thinking` | `content`(增量) | **LLM 推理文本**（检索策略/筛选理由），流式拼接 |
| `tool_executing` | `tool="search_batch"`, `args` | **工具调用入参**：queries/keywords/collection 等 |
| `tool_result` | `tool`, `output`(截断), `returncode` | **工具返回**：命中论文摘要 |
| `filtered_papers` | `round`, `papers[]`, `evaluation` | **本轮筛选+重排序结果** |
| `done` | `submission`, `exit_status` | 结束 |
| `error` | `message` | 出错（流内错误，非 HTTP 错误） |

**`filtered_papers.papers[]`**（已按相关度降序，前端按序追加、`doc_id` 去重）
```jsonc
{ "doc_id": "HY_A25D...", "title": "...", "authors": ["..."],
  "year": 2022, "source": "实验技术与管理", "abstract": "...", "score": 0.71 }
```
**`filtered_papers.evaluation`**
```jsonc
{ "good": true, "sufficient": false,
  "reason": "应用领域=土木工程；方法=智能体。已覆盖结构健康监测角度。" }
```
> `sufficient=true` 时本轮后提前结束；否则继续下一轮（最多 6 轮）。

### 前端渲染建议
每轮渲染一个折叠块：`thinking`（怎么想）→ `tool_executing`（搜什么）→ `tool_result`（拿到什么）→ `filtered_papers`（保留排序了哪几篇）；`status.content` 作进度文案。

---

## 附：内部代理（不纳入对外契约）

`POST /api/v1/searchKnowledgeChunks` · `POST /api/paper/fetchPaperInfo`：仅供测试页绕过 CORS 调检索/全文网关，直返上游响应，**不计入对外接口契约**。

---

## 附：v1 → v2 迁移要点

| 项 | v1 | v2 |
|---|---|---|
| 响应契约 | 多数端点裸 dict、无 `response_model` | 全部声明 `response_model`，OpenAPI 完整 |
| 会话归属校验 | 各端点重复 inline | 统一 `_own_session` dependency |
| 422 校验错误 | `{detail:[{loc,msg}...]}` 数组 | 归一 `{detail:"中文"}` + `errors` |
| 会话详情 | 泄漏 `user_id` | response_model 过滤，仅留对外字段 |
| 检索三配置 | 在 `POST /recommend` 请求体 | 移到 `PUT /personalization` |
| `POST /recommend` 请求体 | 7+ 字段 | 仅 `query/session_id/stream/top_n` |
| 文献类型偏好 | "首轮优先"提示，常被轮换压制 | **全程锁定**该 collection |
| filter 兜底 | 判空时按分数硬塞（曾引入垃圾） | **已去除**，判空即跳过本轮 |
| filter 判定 | 标题严格 AND（冷门交叉全剔） | 应用领域严格 + 方法宽松排序，看标题+摘要 |

> 未标注 v2 的字段与 v1 一致，向后兼容。
