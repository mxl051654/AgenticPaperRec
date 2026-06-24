# 🔥 7B以下最强开源重排序(Reranker)模型盘点（截至2026年6月）

## 一、通用重排序 — 第一梯队

### 1. Qwen3-Reranker-0.6B ⭐ 推荐

| 指标 | 分数 |
|---|---|
| **参数量** | 0.6B（约596M） |
| **MTEB-R** | 65.80 |
| **MMTEB-R** | 66.36 |
| **MLDR** | 67.28 |
| **MTEB-Code** | 73.42 |
| **上下文** | 32K tokens |
| **语言** | 100+ |

- **亮点**：sub-1B 中最全面，全面超越 BGE-reranker-v2-m3（57.03）、Jina-multilingual-reranker-v2（58.22）
- **下载**：[HuggingFace](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)
- **论文**：[arXiv 2506.05176](https://arxiv.org/abs/2506.05176)

### 2. Jina-Reranker-v3

| 指标 | 分数 |
|---|---|
| **参数量** | 0.6B（基于Qwen3-0.6B骨干） |
| **BEIR nDCG@10** | 61.85（所有评测reranker中最高） |
| **架构** | Listwise重排序 |

- **亮点**：超越 1.5B 的 mxbai-rerank-large-v2（61.44），比前代 v2 提升 4.79%
- **论文**：[arXiv 2509.25085](https://arxiv.org/abs/2509.25085)

### 3. Ettin Reranker 系列（极致轻量）⭐ 新品

| 尺寸 | 参数量 | NDCG@10 | 对比 |
|---|---|---|---|
| Ettin-17M | 17M | 0.5576 | 超 33M MiniLM-L12 |
| Ettin-32M | **32M** | **0.5779** | **超 568M BGE-m3（17倍效率）** |
| Ettin-68M | 68M | — | — |
| Ettin-150M | 150M | — | — |
| Ettin-400M | 400M | — | — |
| Ettin-1B | 1B | — | 匹配 1.54B 前代模型 |

- **亮点**：基于 ModernBERT，32M 即超 568M 老模型，极致参数效率
- **来源**：[HuggingFace Blog (2026.05)](https://huggingface.co/blog/ettin-reranker)
- **注意**：分数尚未正式集成到 MTEB 排行榜（GitHub issue #4695 跟踪中）

### 4. BAAI/bge-reranker-v2-m3（经典基线）

| 指标 | 分数 |
|---|---|
| **参数量** | 568M |
| **架构** | XLM-RoBERTa (CrossEncoder) |
| **月下载** | ~1400万 |

- **亮点**：多语言支持好，部署广泛，作为基线仍被大量引用
- **下载**：[HuggingFace](https://huggingface.co/BAAI/bge-reranker-v2-m3)

---

## 二、学术文献领域专用 ⭐

### 1. MXBAI (mixedbread-rerank) — 科学领域最强

- **在 SciRerankBench 上的表现**：在 SSLI（语义相似但逻辑无关）和 CC（反事实上下文）两个挑战设置中，**5个学科全部第一**（生物/地理/化学/物理/数学）
- **代价**：推理速度最慢（10.96s/查询 vs BGE/BCE 的 3.5s）
- **来源**：[arXiv 2508.08742](https://arxiv.org/abs/2508.08742) 独立评测确认

### 2. SPECTER2 — 学术文献嵌入/检索专用

| 指标 | 说明 |
|---|---|
| **参数量** | ~110M（基于 SciBERT） |
| **训练数据** | 620万科学论文引用三元组 |
| **任务适配器** | Proximity（检索）、Adhoc Query（科学搜索）等4种 |
| **覆盖领域** | 23个学科 |

- **下载**：[HuggingFace](https://huggingface.co/allenai/specter2)
- **论文**：EMNLP 2023, [arXiv 2211.13308](https://arxiv.org/abs/2211.13308)
- **注意**：严格来说是 embedding 模型，但提供了检索适配器

### 3. SciRerankBench — 首个科学RAG重排序基准

- 覆盖 5 个学科、4.5K 问答对、源自 2.5 亿篇学术文献
- 评测了 13 种重排序模型 × 5 种 LLM × 5 种任务类型
- **关键发现**：Cross-encoder 架构（BGE/BCE/Jina/MXBAI）在科学 RAG 中效果最好

---

## 三、推荐选型

| 场景 | 推荐模型 | 理由 |
|---|---|---|
| **通用最强（7B以下）** | Qwen3-Reranker-0.6B | MTEB 各项最高，多语言，32K上下文 |
| **BEIR基准最优** | Jina-Reranker-v3 | nDCG@10=61.85 全场最高 |
| **极致轻量部署** | Ettin-32M | 32M参数超568M老模型 |
| **学术文献专用** | MXBAI + SPECTER2 | MXBAI科学领域recall最高，SPECTER2为文献检索量身定制 |
| **稳定基线** | BGE-reranker-v2-m3 | 多语言成熟方案，生态完善 |

---

## 四、相关论文与资源

| 资源 | 链接 |
|---|---|
| Qwen3-Reranker 论文 | [arXiv 2506.05176](https://arxiv.org/abs/2506.05176) |
| Jina-Reranker-v3 论文 | [arXiv 2509.25085](https://arxiv.org/abs/2509.25085) |
| Ettin Reranker 博客 | [HuggingFace Blog](https://huggingface.co/blog/ettin-reranker) |
| SciRerankBench 论文 | [arXiv 2508.08742](https://arxiv.org/abs/2508.08742) |
| SPECTER2 论文 | [arXiv 2211.13308](https://arxiv.org/abs/2211.13308) |
| CoRank 框架论文 | [arXiv 2505.13757](https://arxiv.org/abs/2505.13757) |
| MTEB 排行榜 | [HuggingFace Spaces](https://huggingface.co/spaces/mteb/leaderboard) |

---

## ⚠️ 注意事项

1. 各模型分数基于不同的第一阶段检索器（Qwen3-Embedding vs jina-embeddings-v3），**跨模型分数不宜直接对比**
2. 目前**不存在**专门针对学术文献领域微调的7B以下独立 reranker 模型（SPECTER2 是 embedding 模型，MXBAI 是通用模型但碰巧在科学领域最强）
3. 该领域更新极快（Ettin 一个月前才发布），建议持续关注 MTEB 排行榜
4. 大部分性能分数为模型作者自报告，而非独立的第三方评测
5. 学术文献领域的评测基准（SciRerankBench）为2025年8月新发布，科学重排序领域的标准化评测仍在发展中

---

*本报告由 Claude Code 深度研究生成，时间范围截至2026年6月。*
