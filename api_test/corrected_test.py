#!/usr/bin/env python3
"""
Corrected tests based on new discoveries from exhaustive testing.
Key revelations:
  1. retrieval_mode valid values: 'filter', 'keyword', 'semantic', 'hybrid' (NOT 'dense'/'sparse')
  2. filters require ARRAY syntax: {"year": [2022, 2023]}
  3. Rerank failures are ReadTimeout / upstream 500 errors (intermittent)
  4. score_threshold has server validation [0,1] but no filtering logic
  5. Payload uses strict Pydantic validation
"""
import json
import os
import time
from datetime import datetime
import requests

BASE_URL = os.environ.get("SEARCH_API_BASE_URL", "http://hyret.sticloud.cn")
API_KEY = os.environ.get("SEARCH_API_KEY", "sk-feiaENRuDb6eUP2a6393eedf55d6-6718-d070")
HEADERS = {"Content-Type": "application/json", "apikey": API_KEY}
SEARCH_PATH = "/api/v1/searchKnowledgeChunks"
results_log = []


def call_api(payload, label, verbose=True):
    url = BASE_URL.rstrip("/") + SEARCH_PATH
    entry = {"label": label, "payload": payload, "timestamp": datetime.now().isoformat()}
    try:
        r = requests.post(url, headers=HEADERS, json=payload, timeout=60)
        entry["http_status"] = r.status_code
        body = r.json()
        entry["status"] = body.get("status")
        entry["code"] = body.get("code")
        entry["msg"] = body.get("msg", "")
        data = body.get("data")
        if data is None:
            entry["result_type"] = "NULL_DATA"
            entry["total"] = 0
            entry["num_results"] = 0
            entry["scores"] = []
            if verbose:
                print(f"    [{label}] ❌ NULL | code={entry['code']} | msg={entry['msg'][:120]}")
        else:
            results = data.get("results") or []
            entry["result_type"] = "OK"
            entry["total"] = data.get("total", 0)
            entry["num_results"] = len(results)
            entry["scores"] = [item.get("score", 0) for item in results]
            entry["first_title"] = (results[0].get("metadata") or {}).get("title", "")[:60] if results else ""
            entry["years"] = [(item.get("metadata") or {}).get("year", "?") for item in results]
            if verbose:
                s = entry["scores"]
                yrs = entry["years"]
                print(f"    [{label}] ✅ OK | total={entry['total']} | returned={len(results)}" +
                      (f" | scores=[{min(s):.4f}..{max(s):.4f}]" if s else "") +
                      f" | years={yrs}")
    except Exception as e:
        entry["result_type"] = "EXCEPTION"
        entry["error"] = str(e)
        if verbose:
            print(f"    [{label}] 💥 EXCEPTION: {e}")
    results_log.append(entry)
    return entry


print("=" * 80)
print("  CORRECTED TESTS — Based on Error Message Revelations")
print(f"  Time: {datetime.now().isoformat()}")
print("=" * 80)

# ===========================================================
# FIX-1: retrieval_mode correct values
# ===========================================================
print("\n" + "=" * 80)
print("  FIX-1: retrieval_mode = 'filter' | 'keyword' | 'semantic' | 'hybrid'")
print("=" * 80)

print("\n  --- 1a. 四种正确 mode 基本测试 ---")
for mode in ["filter", "keyword", "semantic", "hybrid"]:
    call_api({"query": "deep learning", "collection": "journal", "top_k": 3, "retrieval_mode": mode}, f"1a_mode={mode}")
    time.sleep(0.5)

print("\n  --- 1b. keyword 模式 + 不同 collection ---")
for col in ["journal", "conference", "thesis", "report", "techupdates"]:
    call_api({"query": "neural network", "collection": col, "top_k": 3, "retrieval_mode": "keyword"}, f"1b_keyword_{col}")
    time.sleep(0.5)

print("\n  --- 1c. semantic 模式 + 不同 collection ---")
for col in ["journal", "conference", "thesis", "report", "techupdates"]:
    call_api({"query": "neural network", "collection": col, "top_k": 3, "retrieval_mode": "semantic"}, f"1c_semantic_{col}")
    time.sleep(0.5)

print("\n  --- 1d. filter 模式 + 不同 collection ---")
for col in ["journal", "conference", "thesis"]:
    call_api({"query": "neural network", "collection": col, "top_k": 3, "retrieval_mode": "filter"}, f"1d_filter_{col}")
    time.sleep(0.5)

print("\n  --- 1e. 中文查询 + 不同 mode ---")
for mode in ["filter", "keyword", "semantic", "hybrid"]:
    call_api({"query": "深度学习 神经网络", "collection": "journal", "top_k": 3, "retrieval_mode": mode}, f"1e_cn_mode={mode}")
    time.sleep(0.5)

print("\n  --- 1f. mode + rerank 组合 ---")
for mode in ["keyword", "semantic", "hybrid"]:
    for rerank in [False, True]:
        call_api({"query": "transformer attention", "collection": "journal", "top_k": 3,
                   "retrieval_mode": mode, "enable_rerank": rerank}, f"1f_{mode}_rerank={rerank}")
        time.sleep(0.5)

print("\n  --- 1g. 各 mode 分数对比（同查询）---")
for mode in ["keyword", "semantic", "hybrid"]:
    call_api({"query": "reinforcement learning policy gradient", "collection": "journal",
               "top_k": 5, "retrieval_mode": mode}, f"1g_compare_{mode}")
    time.sleep(0.5)

# ===========================================================
# FIX-2: filters correct ARRAY syntax
# ===========================================================
print("\n" + "=" * 80)
print("  FIX-2: filters = 数组语法 {\"field\": [val1, val2, ...]}")
print("=" * 80)

print("\n  --- 2a. year 数组过滤 (journal) ---")
year_arrays = [
    ("2022", [2022]),
    ("2023", [2023]),
    ("2024", [2024]),
    ("2022-2023", [2022, 2023]),
    ("2022-2024", [2022, 2023, 2024]),
    ("2020-2021", [2020, 2021]),
    ("2018-2020", [2018, 2019, 2020]),
]
for label, years in year_arrays:
    call_api({"query": "深度学习", "collection": "journal", "top_k": 5, "filters": {"year": years}},
             f"2a_year_{label}")
    time.sleep(0.5)

print("\n  --- 2b. year 过滤 + 不同 collection ---")
for col in ["journal", "conference", "thesis", "report", "patent", "techupdates"]:
    call_api({"query": "deep learning", "collection": col, "top_k": 3, "filters": {"year": [2023, 2024]}},
             f"2b_{col}_year_2023-24")
    time.sleep(0.5)

print("\n  --- 2c. keywords 数组过滤 ---")
call_api({"query": "深度学习", "collection": "journal", "top_k": 5, "filters": {"keywords": ["深度学习"]}},
         "2c_kw_deep")
time.sleep(0.5)
call_api({"query": "transformer", "collection": "journal", "top_k": 5, "filters": {"keywords": ["transformer", "attention"]}},
         "2c_kw_transformer")
time.sleep(0.5)

print("\n  --- 2d. journal 数组过滤 ---")
call_api({"query": "深度学习", "collection": "journal", "top_k": 5,
           "filters": {"journal": ["自动化学报", "自动化学报（英文版）"]}}, "2d_journal_auto")
time.sleep(0.5)

print("\n  --- 2e. 多字段同时过滤 ---")
call_api({"query": "深度学习", "collection": "journal", "top_k": 5,
           "filters": {"year": [2023, 2024], "journal": ["自动化学报"]}}, "2e_multi_year_journal")
time.sleep(0.5)

print("\n  --- 2f. doc_type 过滤 ---")
call_api({"query": "深度学习", "collection": "journal", "top_k": 5,
           "filters": {"doc_type": ["journal"]}}, "2f_doc_type")
time.sleep(0.5)

print("\n  --- 2g. authors 过滤 ---")
call_api({"query": "深度学习", "collection": "journal", "top_k": 5,
           "filters": {"authors": ["马"]}}, "2g_authors")
time.sleep(0.5)

print("\n  --- 2h. title 过滤 ---")
call_api({"query": "深度学习", "collection": "journal", "top_k": 5,
           "filters": {"title": ["深度学习"]}}, "2h_title")
time.sleep(0.5)

print("\n  --- 2i. conference + year 数组 ---")
call_api({"query": "deep learning", "collection": "conference", "top_k": 5,
           "filters": {"year": [2023, 2024]}}, "2i_conf_year")
time.sleep(0.5)

print("\n  --- 2j. 无 filter vs 空过滤 vs 有效过滤（三组对照）---")
call_api({"query": "深度学习", "collection": "journal", "top_k": 5}, "2j_no_filter")
time.sleep(0.3)
call_api({"query": "深度学习", "collection": "journal", "top_k": 5, "filters": {}}, "2j_empty_filter")
time.sleep(0.3)
call_api({"query": "深度学习", "collection": "journal", "top_k": 5, "filters": {"year": [2024]}}, "2j_year_2024")
time.sleep(0.3)

# ===========================================================
# FIX-3: Rerank 间歇性 ReadTimeout 深测
# ===========================================================
print("\n" + "=" * 80)
print("  FIX-3: Rerank 间歇性 ReadTimeout 深度测试")
print("=" * 80)

# 重试 rerank 英文查询多次，观察成功率
print("\n  --- 3a. rerank 英文 journal 重试5次 ---")
for i in range(5):
    call_api({"query": "deep learning neural network", "collection": "journal", "top_k": 3, "enable_rerank": True},
             f"3a_retry_{i+1}")
    time.sleep(1.0)  # longer interval

print("\n  --- 3b. rerank 英文 conference 重试3次 ---")
for i in range(3):
    call_api({"query": "deep learning", "collection": "conference", "top_k": 3, "enable_rerank": True},
             f"3b_conf_retry_{i+1}")
    time.sleep(1.0)

print("\n  --- 3c. rerank patent/standard（上次偶然成功的集合）---")
call_api({"query": "deep learning", "collection": "patent", "top_k": 3, "enable_rerank": True}, "3c_patent_rerank")
time.sleep(1.0)
call_api({"query": "deep learning", "collection": "standard", "top_k": 3, "enable_rerank": True}, "3c_standard_rerank")
time.sleep(1.0)

print("\n  --- 3d. rerank 中文 conference（上次偶然成功的集合+中文）---")
call_api({"query": "深度学习", "collection": "conference", "top_k": 3, "enable_rerank": True}, "3d_cn_conf_rerank")
time.sleep(1.0)

# ===========================================================
# FIX-4: score_threshold 交互测试
# ===========================================================
print("\n" + "=" * 80)
print("  FIX-4: score_threshold 与 filters / mode 交互")
print("=" * 80)

print("\n  --- 4a. score_threshold + keyword mode ---")
call_api({"query": "deep learning", "collection": "journal", "top_k": 10,
           "retrieval_mode": "keyword", "score_threshold": 0.02}, "4a_keyword_th=0.02")
time.sleep(0.5)

print("\n  --- 4b. score_threshold + semantic mode ---")
call_api({"query": "deep learning", "collection": "journal", "top_k": 10,
           "retrieval_mode": "semantic", "score_threshold": 0.02}, "4b_semantic_th=0.02")
time.sleep(0.5)

print("\n  --- 4c. score_threshold + filter mode ---")
call_api({"query": "deep learning", "collection": "journal", "top_k": 10,
           "retrieval_mode": "filter", "score_threshold": 0.02}, "4c_filter_th=0.02")
time.sleep(0.5)

# ===========================================================
# Summary
# ===========================================================
print("\n" + "=" * 80)
print("  SUMMARY")
print("=" * 80)

# Count by result
ok_count = sum(1 for r in results_log if r.get("result_type") == "OK")
null_count = sum(1 for r in results_log if r.get("result_type") == "NULL_DATA")
err_count = sum(1 for r in results_log if r.get("result_type") == "EXCEPTION")
print(f"  Total: {len(results_log)} | ✅ OK: {ok_count} | ❌ NULL: {null_count} | 💥 ERROR: {err_count}")

# Save results
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corrected_test_results.json")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results_log, f, ensure_ascii=False, indent=2, default=str)
print(f"\n  Results saved to: {output_path}")
