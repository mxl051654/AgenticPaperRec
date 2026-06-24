# API 测试目录

本目录包含完整的测试流程脚本，用于测试两个核心接口：

1. `POST /api/v1/searchKnowledgeChunks` 片段检索接口
2. `POST /api/paper/fetchPaperInfo` 文献全文读取接口

## 目录结构

- `test_api.py`：单个脚本，执行检索并根据第一个结果的 `doc_id` 获取全文。
- `run_test_flow.sh`：完整执行流程脚本，封装环境变量与测试参数。

## 使用方式

```bash
cd /data/mxl/PR/api_test
bash run_test_flow.sh
```

### 可选环境变量

- `SEARCH_API_BASE_URL`：API 基础地址，默认 `http://hyret.sticloud.cn`
- `SEARCH_API_KEY`：API Key，默认使用脚本内提供的值
- `QUERY`：检索查询词，默认 `深度学习`
- `COLLECTION`：文献集合类型，默认 `journal`
- `TOP_K`：检索返回片段数量，默认 `5`
- `OUTPUT_MD`：保存的 Markdown 文件名，默认 `full_text.md`

### 例子

```bash
SEARCH_API_KEY=sk-feiaENRuDb6eUP2a6393eedf55d6-6718-d070 \
QUERY="计算机视觉" \
COLLECTION=conference \
TOP_K=3 \
OUTPUT_MD=paper.md \
BASE_URL=http://hyret.sticloud.cn \
bash run_test_flow.sh
```
