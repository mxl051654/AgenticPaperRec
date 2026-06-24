#!/usr/bin/env bash
set -euo pipefail

# api_test/run_test_flow.sh
# 完整测试流程：先检索片段，再根据第一个检索结果获取全文 Markdown。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

QUERY="${QUERY:-深度学习}"
COLLECTION="${COLLECTION:-journal}"
TOP_K="${TOP_K:-5}"
OUTPUT_MD="${OUTPUT_MD:-full_text.md}"
BASE_URL="${BASE_URL:-http://hyret.sticloud.cn}"
API_KEY="${SEARCH_API_KEY:-sk-feiaENRuDb6eUP2a6393eedf55d6-6718-d070}"

export SEARCH_API_BASE_URL="$BASE_URL"
export SEARCH_API_KEY="$API_KEY"

echo "Running full API test flow..."
echo "  QUERY=$QUERY"
echo "  COLLECTION=$COLLECTION"
echo "  TOP_K=$TOP_K"
echo "  OUTPUT_MD=$OUTPUT_MD"
echo "  BASE_URL=$BASE_URL"

env | grep -E 'SEARCH_API_(BASE_URL|KEY)' || true

python3 "$SCRIPT_DIR/test_api.py" \
  --query "$QUERY" \
  --collection "$COLLECTION" \
  --top_k "$TOP_K" \
  --save-markdown "$OUTPUT_MD"

echo "Test flow complete. Markdown output saved to: $OUTPUT_MD"
