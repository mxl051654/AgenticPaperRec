#!/usr/bin/env python3
"""Follow-up tests for anomalous parameter behaviors."""
import json
import os
import sys
import time
import requests

BASE_URL = os.environ.get("SEARCH_API_BASE_URL", "http://hyret.sticloud.cn")
API_KEY = os.environ.get("SEARCH_API_KEY", "sk-feiaENRuDb6eUP2a6393eedf55d6-6718-d070")
HEADERS = {"Content-Type": "application/json", "apikey": API_KEY}
SEARCH_PATH = "/api/v1/searchKnowledgeChunks"


def call_api(payload, label=""):
    url = BASE_URL.rstrip("/") + SEARCH_PATH
    try:
        r = requests.post(url, headers=HEADERS, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()
        results = data.get("data", {}).get("results") or []
        total = data.get("data", {}).get("total", 0)
        scores = [item.get("score", 0) for item in results]
        titles = [item.get("metadata", {}).get("title", "")[:50] for item in results]
        print(f"  [{label}] status=ok, total={total}, returned={len(results)}")
        if scores:
            print(f"    scores: {scores}")
        if titles:
            for i, t in enumerate(titles):
                print(f"    [{i+1}] {t}")
        return data
    except Exception as e:
        print(f"  [{label}] ERROR: {e}")
        return None


print("="*80)
print("FOLLOW-UP: Test different filter syntaxes")
print("="*80)

# Test various filter syntaxes
filter_tests = [
    ("f_eq_year", {"year": 2022}),
    ("f_eq_year_str", {"year": "2022"}),
    ("f_range_int", {"year": {"gte": 2022, "lte": 2024}}),
    ("f_range_str", {"year": {"gte": "2022", "lte": "2024"}}),
    ("f_metadata_year", {"metadata.year": {"gte": 2022}}),
    ("f_eq_kw", {"keywords": "深度学习"}),
    ("f_eq_journal", {"journal": "自动化学报"}),
    ("f_nested_year", {"$and": [{"year": {"gte": 2022}}]}),
]
for label, filt in filter_tests:
    print(f"\n  Filter: {json.dumps(filt, ensure_ascii=False)}")
    call_api({
        "query": "深度学习",
        "collection": "journal",
        "top_k": 3,
        "filters": filt,
    }, label)
    time.sleep(0.5)

print("\n" + "="*80)
print("FOLLOW-UP: Rerank with English queries across collections")
print("="*80)

for col in ["journal", "conference", "thesis"]:
    for rerank in [False, True]:
        call_api({
            "query": "deep learning",
            "collection": col,
            "top_k": 3,
            "enable_rerank": rerank,
            "retrieval_mode": "hybrid",
        }, f"{col}_rerank={rerank}")
        time.sleep(0.3)

print("\n" + "="*80)
print("FOLLOW-UP: Chinese queries with rerank (different queries)")
print("="*80)

cn_queries = [
    "深度学习",
    "注意力机制",
    "图像分类",
    "目标检测",
    "transformer",
]
for q in cn_queries:
    for rerank in [False, True]:
        call_api({
            "query": q,
            "collection": "journal",
            "top_k": 3,
            "enable_rerank": rerank,
        }, f"cn_{q[:10]}_rerank={rerank}")
        time.sleep(0.3)

print("\n" + "="*80)
print("FOLLOW-UP: retrieval_mode combinations with rerank")
print("="*80)

modes = ["hybrid", "dense", "sparse"]
for mode in modes:
    for rerank in [False, True]:
        call_api({
            "query": "neural network",
            "collection": "journal",
            "top_k": 3,
            "retrieval_mode": mode,
            "enable_rerank": rerank,
        }, f"{mode}_rerank={rerank}")
        time.sleep(0.3)

print("\n" + "="*80)
print("FOLLOW-UP: score_threshold with rerank enabled")
print("="*80)

for th in [0.0, 0.3, 0.5, 0.55]:
    call_api({
        "query": "large language model",
        "collection": "journal",
        "top_k": 10,
        "enable_rerank": True,
        "score_threshold": th,
    }, f"rerank_threshold={th}")
    time.sleep(0.3)

print("\n" + "="*80)
print("FOLLOW-UP: Score threshold without rerank (verify it's server-side)")
print("="*80)

# Test if score_threshold works when scores are very low (~0.016)
for th in [0.0, 0.01, 0.015, 0.016, 0.0165, 0.017, 0.02]:
    call_api({
        "query": "deep learning",
        "collection": "journal",
        "top_k": 10,
        "score_threshold": th,
    }, f"threshold={th}")
    time.sleep(0.3)

print("\n" + "="*80)
print("FOLLOW-UP: retrieval_config with very small values")
print("="*80)

for cfg in [1, 5, 10, 20, 30, 50]:
    call_api({
        "query": "graph neural network",
        "collection": "journal",
        "top_k": 5,
        "retrieval_config": cfg,
    }, f"config={cfg}")
    time.sleep(0.3)

print("\n" + "="*80)
print("FOLLOW-UP: Payload with extra/unknown fields")
print("="*80)

# Try to see if API returns error for unknown fields or just ignores them
call_api({
    "query": "test",
    "collection": "journal",
    "top_k": 3,
    "unknown_field": "test_value",
}, "unknown_field")
time.sleep(0.3)

# Test edge cases
print("\n" + "="*80)
print("FOLLOW-UP: Edge cases")
print("="*80)

edge_cases = [
    ("empty_query", {"query": "", "collection": "journal", "top_k": 3}),
    ("top_k_0", {"query": "AI", "collection": "journal", "top_k": 0}),
    ("top_k_100", {"query": "AI", "collection": "journal", "top_k": 100}),
    ("top_k_negative", {"query": "AI", "collection": "journal", "top_k": -1}),
    ("very_long_query", {"query": "deep learning " * 50, "collection": "journal", "top_k": 3}),
]
for label, payload in edge_cases:
    call_api(payload, label)
    time.sleep(0.3)
