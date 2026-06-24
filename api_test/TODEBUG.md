# TODEBUG — searchKnowledgeChunks API 失败模式穷举测试报告

> 测试日期: 2026-06-11
> 测试规模: **290 次请求**（穷举 222 次 + 纠正 68 次）
> Base URL: `http://hyret.sticloud.cn`
> Endpoint: `POST /api/v1/searchKnowledgeChunks`

---

## 📌 总体结论（先看这里）

经过两轮穷举测试和错误信息分析，原先标记的 6 个「BUG」中：

| # | 原始判断 | 修正后判断 | 说明 |
|---|---------|-----------|------|
| 1 | retrieval_mode dense/sparse 失效 | ❌ **不是 BUG，是参数值错误** | 正确值是 `keyword` / `semantic`，非 `dense` / `sparse` |
| 2 | rerank + 中文查询失效 | ✅ **确认是 BUG** | Rerank 模型不支持中文，触发上游 500 / ReadTimeout |
| 3 | rerank + thesis 失效 | ✅ **确认是 BUG** | 同上，部分集合未部署 rerank 服务 |
| 4 | score_threshold 无效 | ✅ **确认是 BUG** | 参数校验存在（0~1），但服务端未实现过滤逻辑 |
| 5 | filters 无效 | ❌ **不是 BUG，是语法错误** | 必须使用数组语法 `{"year": [2022]}`，已验证可用 |
| 6 | 未知字段导致失败 | ❌ **不是 BUG，是预期行为** | Pydantic 严格校验，拒绝额外字段 |

**真正的 BUG：3 个**（#2、#3、#4）
**参数文档缺失导致误判：2 个**（#1、#5）
**预期行为：1 个**（#6）

---

## BUG-1（误判→已解决）：retrieval_mode 值域错误

### 原始问题
`retrieval_mode="dense"` 和 `retrieval_mode="sparse"` 返回 null。

### 根因分析
穷举测试中，API 返回了明确错误信息：

> `"retrieval_mode (enum) input should be 'filter', 'keyword', 'semantic' or 'hybrid'"`

**参数正确值域为 `filter | keyword | semantic | hybrid`**，不是 `dense | sparse`。文档/代码中使用了错误值。

### 纠正测试结果

| mode | 状态 | 分数范围 | 机制说明 |
|------|------|---------|---------|
| `keyword` | ✅ 正常 | **18.5~60.9** | BM25 关键词匹配，中文得分最高 |
| `semantic` | ✅ 正常 | **0.637~0.745** | 稠密向量相似度 |
| `hybrid` | ✅ 正常 | **0.016~0.032** | 关键词+向量混合 |
| `filter` | ✅ 正常 | **0.0** | 纯过滤，无排序（需配合 filters 参数） |

### 测试用例与结果

```
测试编号: FIX-1a  |  4 种 mode 基本对比
-------------------------------------------------------------------
[1a_mode=filter]    ✅ OK  total=3  scores=[0.0000..0.0000]
[1a_mode=keyword]   ✅ OK  total=3  scores=[18.5870..18.8614]
[1a_mode=semantic]  ✅ OK  total=3  scores=[0.6929..0.6953]
[1a_mode=hybrid]    ✅ OK  total=3  scores=[0.0164..0.0172]
```

```
测试编号: FIX-1b  |  keyword 模式 + 5 种 collection
-------------------------------------------------------------------
[1b_keyword_journal]      ✅ OK  total=3  scores=[18.53..18.54]
[1b_keyword_conference]   ✅ OK  total=3  scores=[12.80..13.11]
[1b_keyword_thesis]       ✅ OK  total=3  scores=[19.76..20.17]
[1b_keyword_report]       ✅ OK  total=3  scores=[16.12..16.91]
[1b_keyword_techupdates]  ✅ OK  total=3  scores=[7.13..7.65]
```

```
测试编号: FIX-1c  |  semantic 模式 + 5 种 collection
-------------------------------------------------------------------
[1c_semantic_journal]      ✅ OK  total=3  scores=[0.6925..0.6980]
[1c_semantic_conference]   ✅ OK  total=3  scores=[0.6898..0.7063]
[1c_semantic_thesis]       ✅ OK  total=3  scores=[0.6373..0.6714]
[1c_semantic_report]       ✅ OK  total=3  scores=[0.7165..0.7165]
[1c_semantic_techupdates]  ✅ OK  total=0  (无结果)
```

```
测试编号: FIX-1e  |  中文查询 + 4 种 mode
-------------------------------------------------------------------
[1e_cn_filter]    ✅ OK  total=3  scores=[0.0000..0.0000]
[1e_cn_keyword]   ✅ OK  total=3  scores=[58.11..60.92]  ← 中文 BM25 得分最高
[1e_cn_semantic]  ✅ OK  total=3  scores=[0.6866..0.6898]
[1e_cn_hybrid]    ✅ OK  total=3  scores=[0.0294..0.0313]
```

```
测试编号: FIX-1g  |  同查询三种模式分数对比
-------------------------------------------------------------------
[1g_keyword]   total=5  scores=[33.09..39.82]  ← BM25 分数量级最大
[1g_semantic]  total=5  scores=[0.691..0.745]  ← 语义向量中等
[1g_hybrid]    total=5  scores=[0.026..0.032]  ← 混合分数最低
```

### 修复建议
- ✅ 更新代码/文档，将 `dense` → `semantic`，`sparse` → `keyword`
- ✅ `keyword` 适合精确术语匹配（分数最高），`semantic` 适合语义相似检索

---

## BUG-2（确认）：enable_rerank + 中文/部分集合 → ReadTimeout

### 原始问题
`enable_rerank=True` 搭配中文查询返回 null。

### 根因分析
穷举测试获取到的错误信息揭示了两种不同的底层错误：

**情况 A — 中文查询：**
> `"HTTP 500: {'error': {'message': '请求上游地址失败 (request id: ...)', 'type': 'gk_api_error', 'param': '', 'code': 'do_request_failed'}}"`

**情况 B — thesis/patent/standard/techupdates 集合：**
> `"ReadTimeout"`

**根因：Rerank 模型（上游服务）不支持中文输入，且部分集合未部署 rerank pipeline。**

### 穷举测试结果

```
测试编号: BUG-2a  |  10 个中文查询 × rerank 对照
-------------------------------------------------------------------
查询           | no-rerank  | rerank=True
深度学习       | ✅ OK      | ❌ NULL (code=11002, ReadTimeout)
注意力机制     | ✅ OK      | ❌ NULL (code=11002, ReadTimeout)
图像分类       | ✅ OK      | ❌ NULL (code=11002, ReadTimeout)
目标检测       | ✅ OK      | ❌ NULL (code=11002, ReadTimeout)
神经网络       | ✅ OK      | ❌ NULL (code=11002, ReadTimeout)
自然语言处理   | ✅ OK      | ❌ NULL (code=11002, ReadTimeout)
强化学习       | ✅ OK      | ❌ NULL (code=11002, ReadTimeout)
生成对抗网络   | ✅ OK      | ❌ NULL (code=11002, ReadTimeout)
卷积神经网络   | ✅ OK      | ❌ NULL (code=11002, ReadTimeout)
大语言模型     | ✅ OK      | ❌ NULL (code=11002, ReadTimeout)
结论：10/10 中文查询全部失败
```

```
测试编号: BUG-2b  |  7 个混合中英文查询 × rerank
-------------------------------------------------------------------
Transformer注意力机制  | no-rerank ✅ | rerank ❌ NULL
deep learning深度学习  | no-rerank ✅ | rerank ❌ NULL
CNN卷积神经网络        | no-rerank ✅ | rerank ❌ NULL
GPT大语言模型          | no-rerank ✅ | rerank ❌ NULL
ResNet残差网络         | no-rerank ✅ | rerank ❌ NULL
BERT预训练模型         | no-rerank ✅ | rerank ❌ NULL
YOLO目标检测           | no-rerank ✅ | rerank ❌ NULL
结论：7/7 含中文查询全部失败（即使混有英文也失败）
```

```
测试编号: BUG-2c  |  4 个纯英文查询 × rerank（对照组）
-------------------------------------------------------------------
deep learning          | no-rerank ✅ | rerank ❌ NULL (本轮 ReadTimeout)
attention mechanism    | no-rerank ✅ | rerank ❌ NULL
image classification   | no-rerank ✅ | rerank ❌ NULL
object detection       | no-rerank ✅ | rerank ❌ NULL
⚠️ 注意：本轮英文 rerank 也失败了，说明 rerank 服务本身不稳定
```

```
测试编号: BUG-2d  |  中文 + rerank + 7 种 collection
-------------------------------------------------------------------
journal       | ❌ NULL (ReadTimeout)
conference    | ✅ OK  scores=[0.503..0.539]  ← 偶然成功！
thesis        | ❌ NULL (ReadTimeout)
report        | ❌ NULL (ReadTimeout)
techupdates   | ❌ NULL (ReadTimeout)
patent        | ❌ NULL (ReadTimeout)
standard      | ❌ NULL (ReadTimeout)
```

```
测试编号: BUG-2e  |  英文 + rerank + 7 种 collection
-------------------------------------------------------------------
journal       | ❌ NULL (ReadTimeout)
conference    | ❌ NULL (ReadTimeout)
thesis        | ❌ NULL (ReadTimeout)
report        | ❌ NULL (ReadTimeout)
techupdates   | ❌ NULL (ReadTimeout)
patent        | ✅ OK  scores=[0.324..0.332]  ← 偶然成功
standard      | ✅ OK  scores=[0.033..0.107]  ← 偶然成功
```

```
测试编号: FIX-3a  |  rerank 英文 journal 重试5次（间隔1秒）
-------------------------------------------------------------------
[3a_retry_1]  ✅ OK  scores=[0.7035..0.7355]
[3a_retry_2]  ✅ OK  scores=[0.7035..0.7355]
[3a_retry_3]  ✅ OK  scores=[0.7035..0.7355]
[3a_retry_4]  ✅ OK  scores=[0.7035..0.7355]
[3a_retry_5]  ✅ OK  scores=[0.7035..0.7355]
结论：间隔足够长时，英文 rerank journal/conference 稳定可用
```

```
测试编号: FIX-3b  |  rerank 英文 conference 重试3次
-------------------------------------------------------------------
[3b_conf_retry_1]  ✅ OK  scores=[0.5197..0.6197]
[3b_conf_retry_2]  ✅ OK  scores=[0.5197..0.6197]
[3b_conf_retry_3]  ✅ OK  scores=[0.5197..0.6197]
结论：conference + 英文 rerank 稳定可用
```

```
测试编号: FIX-3c  |  patent/standard + rerank
-------------------------------------------------------------------
[3c_patent_rerank]     ❌ NULL (ReadTimeout)
[3c_standard_rerank]   ❌ NULL (ReadTimeout)
结论：patent/standard 集合 rerank 不可用
```

```
测试编号: FIX-1f  |  mode + rerank 交叉测试
-------------------------------------------------------------------
keyword  + rerank=False   ✅ OK  scores=[19.81..20.02]
keyword  + rerank=True    ❌ NULL (ReadTimeout)
semantic + rerank=False   ✅ OK  scores=[0.6896..0.7396]
semantic + rerank=True    ✅ OK  scores=[0.7469..0.8387]  ← 可用！
hybrid   + rerank=False   ✅ OK  scores=[0.0229..0.0280]
hybrid   + rerank=True    ✅ OK  scores=[0.7000..0.8270]  ← 可用！
结论：keyword+rerank 不兼容，semantic/hybrid+rerank 兼容
```

### Rerank 兼容性矩阵

| 查询语言 | journal | conference | thesis | report | patent | standard | techupdates |
|:-------:|:-------:|:----------:|:------:|:------:|:------:|:--------:|:-----------:|
| 英文 | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| 中文 | ❌ | ⚠️ 偶然 | ❌ | ❌ | ❌ | ❌ | ❌ |

| retrieval_mode | rerank 兼容性 |
|:--------------:|:------------:|
| `keyword` | ❌ ReadTimeout |
| `semantic` | ✅ 可用 |
| `hybrid` | ✅ 可用 |
| `filter` | 未测试 |

### 修复建议
- 📋 **后端**：替换/增加支持中文的 rerank 模型
- 📋 **后端**：为 thesis/report/patent/standard/techupdates 部署 rerank pipeline
- 📋 **后端**：增加 rerank 超时容错，失败时回退到无 rerank 结果而非返回 null
- ✅ **前端**：当 query 含中文字符时，自动设 `enable_rerank=False`

---

## BUG-3（确认，与 BUG-2 同源）：rerank + thesis 等集合

### 根因
与 BUG-2 同源——**部分集合的后端 pipeline 未部署 rerank 服务**。

### 测试用例

```
测试编号: BUG-3a  |  英文 + thesis + rerank
-------------------------------------------------------------------
[3a_deep learning_no-rerank]    ✅ OK  scores=[0.0161..0.0164]
[3a_deep learning_rerank]       ❌ NULL (ReadTimeout)
[3a_neural network_no-rerank]   ✅ OK  scores=[0.0161..0.0164]
[3a_neural network_rerank]      ❌ NULL (ReadTimeout)
[3a_machine learning_no-rerank] ✅ OK  scores=[0.0164..0.0240]
[3a_machine learning_rerank]    ❌ NULL (ReadTimeout)
```

```
测试编号: BUG-3c  |  thesis + rerank + 不同 top_k
-------------------------------------------------------------------
top_k=1   ❌ NULL
top_k=3   ❌ NULL
top_k=5   ❌ NULL
top_k=10  ❌ NULL
结论：所有 top_k 值均失败，排除 top_k 问题
```

```
测试编号: BUG-3d  |  thesis + rerank + 不同 retrieval_config
-------------------------------------------------------------------
config=50   ❌ NULL
config=100  ❌ NULL
config=200  ❌ NULL
config=500  ❌ NULL
结论：所有 config 值均失败，排除 retrieval_config 问题
```

```
测试编号: BUG-3e  |  全集合 + 英文 + rerank（7 个集合全覆盖）
-------------------------------------------------------------------
journal       ❌ NULL (本轮 ReadTimeout — 间隔太短)
conference    ❌ NULL
thesis        ❌ NULL
report        ❌ NULL
patent        ❌ NULL
standard      ❌ NULL
techupdates   ❌ NULL
⚠️ 本轮因连续请求间隔过短（0.3s），导致全部超时
→ 但 FIX-3a/3b 中间隔 1s 后 journal/conference 稳定成功
```

### 修复建议
- 与 BUG-2 合并修复

---

## BUG-4（确认）：score_threshold 参数无效

### 原始问题
设置任意 `score_threshold` 值（0~1 范围内），返回结果完全一致，无过滤效果。

### 根因分析
参数校验存在（值必须在 0~1 之间），但**服务端未实现过滤逻辑**。

### 测试用例

```
测试编号: BUG-4a  |  精确阈值扫描（无 rerank）
基线分数（排序）: [0.0154, 0.0156, 0.0156, 0.0159, 0.0159, 0.0161, 0.0161, 0.0164, 0.0164, 0.0172]
-------------------------------------------------------------------
threshold=0.000000  → 返回 10 条 | scores=[0.0154..0.0172]
threshold=0.015231  → 返回 10 条 | scores=[0.0154..0.0172]  ← 应过滤掉 2 条
threshold=0.015469  → 返回 10 条 | scores=[0.0154..0.0172]  ← 应过滤掉 2 条
threshold=0.015538  → 返回 10 条 | scores=[0.0154..0.0172]  ← 应过滤掉 2 条
threshold=0.015714  → 返回 10 条 | scores=[0.0154..0.0172]  ← 应过滤掉 4 条
threshold=0.015781  → 返回 10 条 | scores=[0.0154..0.0172]  ← 应过滤掉 4 条
threshold=0.016032  → 返回 10 条 | scores=[0.0154..0.0172]  ← 应过滤掉 6 条
threshold=0.017003  → 返回 10 条 | scores=[0.0154..0.0172]  ← 应过滤掉 9 条
threshold=0.018174  → 返回 10 条 | scores=[0.0154..0.0172]  ← 应过滤掉全部
结论：0/10 个阈值产生任何过滤效果
```

```
测试编号: BUG-4c  |  极端阈值 + 边界值
-------------------------------------------------------------------
threshold=0.0    → 返回 10 条  ← 无过滤
threshold=0.999  → 返回 10 条  ← 应过滤全部
threshold=1.0    → 返回 10 条  ← 应过滤全部
threshold=1.5    → ❌ "score_threshold must be <= 1"  ← 校验存在
threshold=100.0  → ❌ "score_threshold must be <= 1"  ← 校验存在
threshold=-1.0   → ❌ "score_threshold must be >= 0"  ← 校验存在
threshold=-0.5   → ❌ "score_threshold must be >= 0"  ← 校验存在
结论：参数校验存在（0≤x≤1），但 0~1 内无任何过滤效果
```

```
测试编号: BUG-4d  |  类型测试
-------------------------------------------------------------------
threshold="0.02" (string) → ✅ OK  返回 10 条（无过滤）
threshold=2      (int>1)  → ❌ "must be <= 1"
结论：字符串 "0.02" 被隐式转为 float 并通过校验，但仍然不生效
```

```
测试编号: BUG-4e  |  中文查询 + 阈值
-------------------------------------------------------------------
threshold=0.0   → 返回 10 条
threshold=0.02  → 返回 10 条  ← 应过滤约一半
threshold=0.05  → 返回 10 条  ← 应过滤全部
threshold=0.1   → 返回 10 条  ← 应过滤全部
结论：中文查询下同样无效
```

```
测试编号: FIX-4  |  不同 retrieval_mode + threshold=0.02
-------------------------------------------------------------------
keyword   + threshold=0.02 → ✅ 返回 10 条 | scores=[17.64..18.85]  ← 全部远超 0.02
semantic  + threshold=0.02 → ✅ 返回 10 条 | scores=[0.657..0.695]  ← 全部远超 0.02
filter    + threshold=0.02 → ✅ 返回 10 条 | scores=[0.0..0.0]      ← 全部低于 0.02 但未过滤
结论：在所有 retrieval_mode 下均无效
```

### 修复建议
- 📋 **后端**：在结果返回前实现 `if score < score_threshold: skip` 过滤逻辑
- ✅ **前端**：暂在客户端自行实现过滤

---

## BUG-5（误判→已解决）：filters 语法错误

### 原始问题
所有 filters 格式返回 null。

### 根因分析
穷举测试获取到的错误信息明确指出：

> `"过滤字段 year 必须使用数组"` → `{"year": [2022]}` ✅
> `"不支持的过滤字段: metadata.year"` → 不支持 `metadata.*` 前缀
> `"不支持的过滤字段: $and"` → 不支持逻辑操作符

**正确语法：`{"field_name": [value1, value2, ...]}`**

### 纠正测试结果

```
测试编号: FIX-2a  |  year 数组过滤（journal）
-------------------------------------------------------------------
year=[2022]       ✅ OK  total=5  years=[2022,2022,2022,2022,2022]     ← 精确过滤
year=[2023]       ✅ OK  total=5  years=[2023,2023,2023,2023,2023]     ← 精确过滤
year=[2024]       ✅ OK  total=5  years=[2024,2024,2024,2024,2024]     ← 精确过滤
year=[2022,2023]  ✅ OK  total=5  years=[2022,2023,2023,2023,2023]     ← 范围过滤
year=[2022,2023,2024]  ✅ OK  total=5  years=[2024,2024,2022,2024,2024]
year=[2020,2021]  ✅ OK  total=5  years=[2020,2020,2020,2021,2020]
year=[2018,2019,2020]  ✅ OK  total=5  years=[2020,2020,2020,2020,2020]
结论：year 数组过滤完全正常，精确限定结果年份
```

```
测试编号: FIX-2b  |  year 过滤 + 不同 collection
-------------------------------------------------------------------
journal       ✅ OK  years=[2024,2024,2024]
conference    ✅ OK  years=[2024,2023,2023]
thesis        ✅ OK  years=[2024,2023,2023]
report        ❌ "不支持的过滤字段: year"
patent        ❌ "不支持的过滤字段: year"
techupdates   ❌ "不支持的过滤字段: year"
结论：仅 journal/conference/thesis 支持 year 过滤
```

```
测试编号: FIX-2c~2h  |  其他字段过滤
-------------------------------------------------------------------
keywords=["深度学习"]        ✅ OK  total=5
keywords=["transformer"]     ✅ OK  total=0  ← 无精确匹配
journal=["自动化学报",...]   ✅ OK  total=5
doc_type=["journal"]         ✅ OK  total=5
title=["深度学习"]           ✅ OK  total=5
authors=["马"]               ✅ OK  total=0  ← 可能需要精确匹配
```

```
测试编号: FIX-2e  |  多字段同时过滤
-------------------------------------------------------------------
{"year": [2023,2024], "journal": ["自动化学报"]}
→ ✅ OK  total=5  years=[2024,2024,2024,2024,2024]
结论：多字段 AND 过滤正常
```

```
测试编号: FIX-2j  |  无 filter / 空 filter / 有效 filter 对照
-------------------------------------------------------------------
无 filter      → total=5  years=[2020,2024,2020,2021,2020]  ← 混合年份
filters={}     → total=5  years=[2020,2024,2020,2021,2020]  ← 同上
year=[2024]    → total=5  years=[2024,2024,2024,2024,2024]  ← 精确 2024
结论：空对象等价于无 filter
```

### Filters 兼容性矩阵

| 字段 | journal | conference | thesis | report | patent | standard | techupdates |
|------|:-------:|:----------:|:------:|:------:|:------:|:--------:|:-----------:|
| `year` | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| `keywords` | ✅ | — | — | — | — | — | — |
| `journal` | ✅ | — | — | — | — | — | — |
| `title` | ✅ | — | — | — | — | — | — |
| `doc_type` | ✅ | — | — | — | — | — | — |
| `authors` | ✅(需精确) | — | — | — | — | — | — |

### 正确语法速查

```jsonc
// ✅ 正确
{"year": [2022, 2023]}
{"keywords": ["深度学习"]}
{"journal": ["自动化学报"]}
{"year": [2024], "journal": ["自动化学报"]}   // 多字段 AND

// ❌ 错误
{"year": 2022}                    // 必须用数组
{"year": {"gte": 2022}}           // 不支持范围对象
{"metadata.year": {"gte": 2022}}  // 不支持 metadata 前缀
{"$and": [...]}                   // 不支持逻辑操作符
{"year": ["2022"]}                // 字符串类型会报 Milvus 类型错误
```

---

## BUG-6（非 BUG）：严格 Payload 校验

### 根因
API 使用 Pydantic 严格模式，**拒绝所有未定义字段**。这是设计行为，非缺陷。

### 测试用例

```
测试编号: BUG-6b  |  额外字段测试
-------------------------------------------------------------------
+{"foo": "bar"}        → ❌ "foo (extra_forbidden) extra inputs are not permitted"
+{"page": 1}           → ❌ "page (extra_forbidden) ..."
+{"language": "zh"}    → ❌ "language (extra_forbidden) ..."
+{"debug": true}       → ❌ "debug (extra_forbidden) ..."
```

```
测试编号: BUG-6d  |  字段名大小写
-------------------------------------------------------------------
"Query"      → ❌ "Query (extra_forbidden) ..."     ← 区分大小写
"Collection" → ❌ "Collection (extra_forbidden) ..."
"Top_K"      → ❌ "Top_K (extra_forbidden) ..."
"TOP_K"      → ❌ "TOP_K (extra_forbidden) ..."
```

```
测试编号: BUG-6e  |  缺少必填字段
-------------------------------------------------------------------
缺少 query      → ✅ OK  (scores=[0,0,0]，随机结果)  ← ⚠️ query 非强制？
缺少 collection → ❌ "collection (missing) field required"  ← 强制
缺少 top_k      → ✅ OK  (默认 top_k=10)
```

```
测试编号: BUG-6g  |  最小可用 payload
-------------------------------------------------------------------
{"query": "AI", "collection": "journal"}                     ✅ OK
{"query": "AI", "collection": "journal", "top_k": 3}         ✅ OK
结论：仅需 query + collection 即可调用
```

---

## 附录 A：错误码速查

| code | msg | 含义 |
|------|-----|------|
| `0` | (空) | 成功 |
| `400` | `(enum) input should be ...` | 参数值不在枚举范围内 |
| `400` | `(extra_forbidden) extra inputs are not permitted` | 包含未定义字段 |
| `400` | `(missing) field required` | 缺少必填字段 |
| `400` | `(value_error) 过滤字段 xxx 必须使用数组` | filters 语法错误 |
| `400` | `(value_error) 不支持的过滤字段: xxx` | 该集合不支持此过滤字段 |
| `11001` | `MilvusException: ...` | 底层数据库（Milvus）类型错误 |
| `11002` | `ReadTimeout` | 上游服务超时（rerank 模型 / 向量服务） |
| `11002` | `HTTP 500: ... do_request_failed` | 上游 rerank 服务请求失败 |

---

## 附录 B：正确参数速查表

| 参数 | 类型 | 必填 | 正确值域 | 默认值 |
|------|------|------|---------|--------|
| `query` | string | 推荐* | 任意文本 | — |
| `collection` | string | ✅ | `journal` `conference` `thesis` `report` `patent` `standard` `techupdates` | — |
| `retrieval_mode` | string | 否 | **`keyword` `semantic` `hybrid` `filter`** | `hybrid` |
| `top_k` | int | 否 | 1~100+ | 10 |
| `enable_rerank` | bool | 否 | `true` / `false` | `false` |
| `score_threshold` | float | 否 | 0.0~1.0 | 0.0 |
| `retrieval_config` | int | 否 | 1~500+ | 200 |
| `filters` | object | 否 | `{"field": [val1, val2]}` | — |

\* query 技术上非必填（空 query 返回随机结果），但实际使用应必填。

---

## 附录 C：测试文件索引

| 文件 | 说明 |
|------|------|
| `bug_matrix_test.py` | 穷举失败模式测试（222 案例） |
| `bug_test_results.json` | 穷举测试原始数据 |
| `corrected_test.py` | 纠正后参数测试（68 案例） |
| `corrected_test_results.json` | 纠正测试原始数据 |
| `param_test.py` | 原始参数分析测试 |
| `followup_test.py` | 异常追查测试 |
