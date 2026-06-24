#!/usr/bin/env python3
"""
Exhaustive failure-mode test for searchKnowledgeChunks API.
Tests all 6 known bugs with systematic variations to pinpoint root cause.
"""
import json
import os
import sys
import time
from datetime import datetime

import requests

BASE_URL = os.environ.get("SEARCH_API_BASE_URL", "http://hyret.sticloud.cn")
API_KEY = os.environ.get("SEARCH_API_KEY", "sk-feiaENRuDb6eUP2a6393eedf55d6-6718-d070")
HEADERS = {"Content-Type": "application/json", "apikey": API_KEY}
SEARCH_PATH = "/api/v1/searchKnowledgeChunks"
FETCH_PATH = "/api/paper/fetchPaperInfo"

results_log = []  # 全量结果记录


def call_api(payload, label, verbose=True):
    """Call API and return structured result."""
    url = BASE_URL.rstrip("/") + SEARCH_PATH
    entry = {
        "label": label,
        "payload": payload,
        "timestamp": datetime.now().isoformat(),
    }
    try:
        r = requests.post(url, headers=HEADERS, json=payload, timeout=60)
        entry["http_status"] = r.status_code
        entry["raw_body_keys"] = list(r.json().keys()) if r.text else []
        r.raise_for_status()
        body = r.json()
        entry["status"] = body.get("status")
        entry["code"] = body.get("code")
        entry["msg"] = body.get("msg", "")

        data = body.get("data")
        if data is None:
            entry["result_type"] = "NULL_DATA"
            entry["total"] = None
            entry["num_results"] = 0
            entry["scores"] = []
            if verbose:
                print(f"    [{label}] NULL_DATA | http={r.status_code} | raw_keys={entry['raw_body_keys']}")
                # Print the full response for null data debugging
                print(f"      raw_response: {json.dumps(body, ensure_ascii=False)[:300]}")
        else:
            results = data.get("results") or []
            entry["result_type"] = "OK"
            entry["total"] = data.get("total", 0)
            entry["num_results"] = len(results)
            entry["scores"] = [item.get("score", 0) for item in results]
            entry["first_title"] = (results[0].get("metadata") or {}).get("title", "")[:60] if results else ""
            if verbose:
                s = entry["scores"]
                print(f"    [{label}] OK | total={entry['total']} | returned={len(results)}" +
                      (f" | scores=[{min(s):.6f}..{max(s):.6f}]" if s else ""))
    except requests.HTTPError as e:
        entry["result_type"] = "HTTP_ERROR"
        entry["http_status"] = e.response.status_code if e.response else None
        entry["error_body"] = e.response.text[:500] if e.response else str(e)
        if verbose:
            print(f"    [{label}] HTTP_ERROR {entry['http_status']}: {entry['error_body'][:200]}")
    except Exception as e:
        entry["result_type"] = "EXCEPTION"
        entry["error"] = str(e)
        if verbose:
            print(f"    [{label}] EXCEPTION: {e}")

    results_log.append(entry)
    return entry


def section_header(title, bug_id):
    print(f"\n{'='*80}")
    print(f"  {bug_id}: {title}")
    print(f"{'='*80}")


# =====================================================================
#  BUG-1: retrieval_mode dense / sparse 返回 null
# =====================================================================
def test_bug1():
    section_header("retrieval_mode dense/sparse 返回 null", "BUG-1")

    base = {"query": "deep learning", "collection": "journal", "top_k": 3}

    # 1a. 逐一测试所有 mode
    print("\n  --- 1a. 三种 mode 基本对比 ---")
    for mode in ["hybrid", "dense", "sparse"]:
        call_api({**base, "retrieval_mode": mode}, f"1a_mode={mode}")
        time.sleep(0.3)

    # 1b. dense/sparse 配合不同 collection
    print("\n  --- 1b. dense 模式 + 不同 collection ---")
    for col in ["journal", "conference", "thesis", "report", "techupdates"]:
        call_api({"query": "neural network", "collection": col, "top_k": 3, "retrieval_mode": "dense"}, f"1b_dense_{col}")
        time.sleep(0.3)

    print("\n  --- 1c. sparse 模式 + 不同 collection ---")
    for col in ["journal", "conference", "thesis", "report", "techupdates"]:
        call_api({"query": "neural network", "collection": col, "top_k": 3, "retrieval_mode": "sparse"}, f"1c_sparse_{col}")
        time.sleep(0.3)

    # 1d. dense/sparse 配合中文查询
    print("\n  --- 1d. dense/sparse + 中文查询 ---")
    for mode in ["dense", "sparse"]:
        call_api({"query": "深度学习", "collection": "journal", "top_k": 3, "retrieval_mode": mode}, f"1d_{mode}_cn")
        time.sleep(0.3)

    # 1e. dense/sparse + enable_rerank
    print("\n  --- 1e. dense + rerank 组合 ---")
    for mode in ["dense", "sparse"]:
        for rerank in [False, True]:
            call_api({"query": "deep learning", "collection": "journal", "top_k": 3,
                       "retrieval_mode": mode, "enable_rerank": rerank}, f"1e_{mode}_rerank={rerank}")
            time.sleep(0.3)

    # 1f. 大小写测试
    print("\n  --- 1f. mode 值大小写/拼写变体 ---")
    for mode_val in ["Hybrid", "HYBRID", "Dense", "DENSE", "Sparse", "SPARSE", "hybrid ", " hybrid"]:
        call_api({"query": "AI", "collection": "journal", "top_k": 1, "retrieval_mode": mode_val},
                 f"1f_mode='{mode_val}'")
        time.sleep(0.3)

    # 1g. dense + 不同 retrieval_config
    print("\n  --- 1g. dense + 不同 retrieval_config ---")
    for cfg in [10, 50, 100, 500]:
        call_api({"query": "deep learning", "collection": "journal", "top_k": 3,
                   "retrieval_mode": "dense", "retrieval_config": cfg}, f"1g_dense_config={cfg}")
        time.sleep(0.3)


# =====================================================================
#  BUG-2: enable_rerank=True + 中文查询 返回 null
# =====================================================================
def test_bug2():
    section_header("enable_rerank=True + 中文查询 返回 null", "BUG-2")

    # 2a. 纯中文查询 rerank 测试
    print("\n  --- 2a. 纯中文查询 rerank 对比 ---")
    cn_queries = [
        "深度学习",
        "注意力机制",
        "图像分类",
        "目标检测",
        "神经网络",
        "自然语言处理",
        "强化学习",
        "生成对抗网络",
        "卷积神经网络",
        "大语言模型",
    ]
    for q in cn_queries:
        r1 = call_api({"query": q, "collection": "journal", "top_k": 3, "enable_rerank": False}, f"2a_{q[:4]}_no-rerank")
        r2 = call_api({"query": q, "collection": "journal", "top_k": 3, "enable_rerank": True}, f"2a_{q[:4]}_rerank")
        time.sleep(0.3)

    # 2b. 混合中英文查询
    print("\n  --- 2b. 混合中英文查询 rerank ---")
    mixed_queries = [
        "Transformer注意力机制",
        "deep learning深度学习",
        "CNN卷积神经网络",
        "GPT大语言模型",
        "ResNet残差网络",
        "BERT预训练模型",
        "YOLO目标检测",
    ]
    for q in mixed_queries:
        call_api({"query": q, "collection": "journal", "top_k": 3, "enable_rerank": False}, f"2b_{q[:8]}_no-rerank")
        call_api({"query": q, "collection": "journal", "top_k": 3, "enable_rerank": True}, f"2b_{q[:8]}_rerank")
        time.sleep(0.3)

    # 2c. 纯英文查询（对照组）
    print("\n  --- 2c. 纯英文查询 rerank（对照组）---")
    en_queries = ["deep learning", "attention mechanism", "image classification", "object detection"]
    for q in en_queries:
        call_api({"query": q, "collection": "journal", "top_k": 3, "enable_rerank": False}, f"2c_{q[:10]}_no-rerank")
        call_api({"query": q, "collection": "journal", "top_k": 3, "enable_rerank": True}, f"2c_{q[:10]}_rerank")
        time.sleep(0.3)

    # 2d. rerank + 不同 collection
    print("\n  --- 2d. 中文查询 + rerank + 不同 collection ---")
    for col in ["journal", "conference", "thesis", "report", "techupdates", "patent", "standard"]:
        call_api({"query": "深度学习", "collection": col, "top_k": 3, "enable_rerank": True}, f"2d_{col}_cn_rerank")
        time.sleep(0.3)

    # 2e. 英文查询 + rerank + 不同 collection（对照组）
    print("\n  --- 2e. 英文查询 + rerank + 不同 collection（对照组）---")
    for col in ["journal", "conference", "thesis", "report", "techupdates", "patent", "standard"]:
        call_api({"query": "deep learning", "collection": col, "top_k": 3, "enable_rerank": True}, f"2e_{col}_en_rerank")
        time.sleep(0.3)

    # 2f. 极短中文 vs 极短英文
    print("\n  --- 2f. 单字符/极短查询 rerank ---")
    for q in ["AI", "NLP", "CV", "学", "习", "模", "型"]:
        call_api({"query": q, "collection": "journal", "top_k": 3, "enable_rerank": True}, f"2f_q='{q}'_rerank")
        time.sleep(0.3)

    # 2g. 中文标点/特殊字符
    print("\n  --- 2g. 含中文标点的查询 rerank ---")
    for q in ["深度学习。", "注意力机制、自注意力", "大语言模型（LLM）"]:
        call_api({"query": q, "collection": "journal", "top_k": 3, "enable_rerank": True}, f"2g_q='{q[:6]}'_rerank")
        time.sleep(0.3)

    # 2h. 中文查询 + conference collection rerank（单独确认）
    print("\n  --- 2h. 中文 + conference + rerank 精确测试 ---")
    call_api({"query": "深度学习 神经网络", "collection": "conference", "top_k": 5, "enable_rerank": True}, "2h_cn_conf_rerank")


# =====================================================================
#  BUG-3: enable_rerank=True + thesis 集合
# =====================================================================
def test_bug3():
    section_header("enable_rerank=True + thesis 集合", "BUG-3")

    # 3a. 英文查询 + thesis + rerank
    print("\n  --- 3a. 英文 + thesis + rerank ---")
    en_queries = ["deep learning", "neural network", "machine learning", "computer vision"]
    for q in en_queries:
        call_api({"query": q, "collection": "thesis", "top_k": 3, "enable_rerank": False}, f"3a_{q[:10]}_no-rerank")
        call_api({"query": q, "collection": "thesis", "top_k": 3, "enable_rerank": True}, f"3a_{q[:10]}_rerank")
        time.sleep(0.3)

    # 3b. 中文查询 + thesis + rerank
    print("\n  --- 3b. 中文 + thesis + rerank ---")
    for q in ["深度学习", "图像处理"]:
        call_api({"query": q, "collection": "thesis", "top_k": 3, "enable_rerank": False}, f"3b_{q}_no-rerank")
        call_api({"query": q, "collection": "thesis", "top_k": 3, "enable_rerank": True}, f"3b_{q}_rerank")
        time.sleep(0.3)

    # 3c. thesis 不同的 top_k
    print("\n  --- 3c. thesis + rerank + 不同 top_k ---")
    for k in [1, 3, 5, 10]:
        call_api({"query": "neural network", "collection": "thesis", "top_k": k, "enable_rerank": True}, f"3c_thesis_topk={k}")
        time.sleep(0.3)

    # 3d. thesis 不同的 retrieval_config
    print("\n  --- 3d. thesis + rerank + 不同 retrieval_config ---")
    for cfg in [50, 100, 200, 500]:
        call_api({"query": "deep learning", "collection": "thesis", "top_k": 5,
                   "enable_rerank": True, "retrieval_config": cfg}, f"3d_thesis_config={cfg}")
        time.sleep(0.3)

    # 3e. 所有集合 + 英文 + rerank 对照
    print("\n  --- 3e. 全集合 + 英文 + rerank 对照 ---")
    for col in ["journal", "conference", "thesis", "report", "patent", "standard", "techupdates"]:
        call_api({"query": "deep learning neural network", "collection": col, "top_k": 3,
                   "enable_rerank": True}, f"3e_{col}_en_rerank")
        time.sleep(0.3)


# =====================================================================
#  BUG-4: score_threshold 无效
# =====================================================================
def test_bug4():
    section_header("score_threshold 无效", "BUG-4")

    # 4a. 无 rerank，精确阈值测试
    print("\n  --- 4a. 无 rerank：精确阈值扫描 ---")
    base_payload = {"query": "deep learning", "collection": "journal", "top_k": 10, "enable_rerank": False}

    # 先获取基线分数
    baseline = call_api(base_payload, "4a_baseline")
    if baseline["scores"]:
        scores = sorted(baseline["scores"])
        print(f"      基线分数（排序）: {[f'{s:.6f}' for s in scores]}")
        # 测试每个分数点附近
        test_thresholds = [0.0] + [s * 0.99 for s in scores] + [s * 1.01 for s in scores] + [scores[-1] + 0.001]
        test_thresholds = sorted(set(test_thresholds))
        for th in test_thresholds:
            call_api({**base_payload, "score_threshold": round(th, 8)}, f"4a_th={th:.6f}")
            time.sleep(0.2)

    # 4b. 有 rerank，阈值测试
    print("\n  --- 4b. 有 rerank：阈值扫描 ---")
    base_rerank = {"query": "deep learning", "collection": "journal", "top_k": 10, "enable_rerank": True}
    baseline_r = call_api(base_rerank, "4b_baseline_rerank")
    if baseline_r["scores"]:
        scores_r = sorted(baseline_r["scores"])
        print(f"      rerank 基线分数: {[f'{s:.4f}' for s in scores_r]}")
        for th in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
            call_api({**base_rerank, "score_threshold": th}, f"4b_rerank_th={th}")
            time.sleep(0.2)

    # 4c. 极端阈值
    print("\n  --- 4c. 极端阈值测试 ---")
    for th in [0.0, 0.999, 1.0, 1.5, 100.0, -1.0, -0.5]:
        call_api({**base_payload, "score_threshold": th}, f"4c_extreme_th={th}")
        time.sleep(0.2)

    # 4d. score_threshold 字符串类型
    print("\n  --- 4d. 阈值类型测试 ---")
    call_api({**base_payload, "score_threshold": "0.02"}, "4d_str_threshold")
    time.sleep(0.2)
    call_api({**base_payload, "score_threshold": 2}, "4d_int_threshold")  # int > 1
    time.sleep(0.2)

    # 4e. 阈值对中文查询
    print("\n  --- 4e. 中文查询 + 阈值 ---")
    cn_base = {"query": "深度学习", "collection": "journal", "top_k": 10, "enable_rerank": False}
    for th in [0.0, 0.02, 0.05, 0.1]:
        call_api({**cn_base, "score_threshold": th}, f"4e_cn_th={th}")
        time.sleep(0.2)


# =====================================================================
#  BUG-5: filters 无效
# =====================================================================
def test_bug5():
    section_header("filters 无效 — 穷举语法探测", "BUG-5")

    base = {"query": "深度学习", "collection": "journal", "top_k": 5}

    # 5a. 各种 year 过滤语法
    print("\n  --- 5a. year 字段过滤语法 ---")
    year_filters = [
        ("eq_int", {"year": 2022}),
        ("eq_str", {"year": "2022"}),
        ("gt_int", {"year": {"gt": 2022}}),
        ("gte_int", {"year": {"gte": 2022}}),
        ("lt_int", {"year": {"lt": 2024}}),
        ("lte_int", {"year": {"lte": 2024}}),
        ("range_int", {"year": {"gte": 2022, "lte": 2024}}),
        ("range_str", {"year": {"gte": "2022", "lte": "2024"}}),
        ("range_from_to", {"year": {"from": 2022, "to": 2024}}),
        ("range_min_max", {"year": {"min": 2022, "max": 2024}}),
        ("in_list", {"year": [2022, 2023, 2024]}),
        ("in_list_str", {"year": ["2022", "2023", "2024"]}),
        ("ne", {"year": {"ne": 2020}}),
        ("nin", {"year": {"nin": [2020, 2021]}}),
        ("exists", {"year": {"exists": True}}),
    ]
    for label, f in year_filters:
        call_api({**base, "filters": f}, f"5a_{label}")
        time.sleep(0.3)

    # 5b. metadata 字段过滤
    print("\n  --- 5b. metadata.* 前缀过滤 ---")
    meta_filters = [
        ("meta.year", {"metadata.year": {"gte": 2022}}),
        ("meta.journal", {"metadata.journal": "自动化学报"}),
        ("meta.kw_eq", {"metadata.keywords": "深度学习"}),
        ("meta.kw_in", {"metadata.keywords": {"in": ["深度学习"]}}),
        ("meta.doc_type", {"metadata.doc_type": "journal"}),
    ]
    for label, f in meta_filters:
        call_api({**base, "filters": f}, f"5b_{label}")
        time.sleep(0.3)

    # 5c. 顶层字段过滤
    print("\n  --- 5c. 顶层字段名过滤 ---")
    top_filters = [
        ("keywords_eq", {"keywords": "深度学习"}),
        ("journal_eq", {"journal": "自动化学报"}),
        ("doc_type_eq", {"doc_type": "journal"}),
        ("title_eq", {"title": "深度学习"}),
        ("authors_eq", {"authors": "马"}),
    ]
    for label, f in top_filters:
        call_api({**base, "filters": f}, f"5c_{label}")
        time.sleep(0.3)

    # 5d. 逻辑操作符
    print("\n  --- 5d. 逻辑操作符 ---")
    logic_filters = [
        ("and", {"$and": [{"year": {"gte": 2022}}]}),
        ("or", {"$or": [{"year": 2022}, {"year": 2023}]}),
        ("not", {"$not": {"year": 2020}}),
        ("and_multi", {"$and": [{"year": {"gte": 2022}}, {"doc_type": "journal"}]}),
    ]
    for label, f in logic_filters:
        call_api({**base, "filters": f}, f"5d_{label}")
        time.sleep(0.3)

    # 5e. Elasticsearch / MongoDB 风格
    print("\n  --- 5e. ES/Mongo 风格 ---")
    es_filters = [
        ("es_bool", {"bool": {"must": [{"range": {"year": {"gte": 2022}}}]}}),
        ("es_query", {"query": {"range": {"year": {"gte": 2022}}}}),
        ("es_filter", {"filter": {"range": {"year": {"gte": 2022}}}}),
        ("es_match", {"match": {"journal": "自动化学报"}}),
        ("mongo_year", {"year": {"$gte": 2022}}),
        ("empty_obj", {}),
        ("null_val", None),
    ]
    for label, f in es_filters:
        payload = {**base}
        if f is not None:
            payload["filters"] = f
        call_api(payload, f"5e_{label}")
        time.sleep(0.3)

    # 5f. 其他集合 + filter
    print("\n  --- 5f. conference + year filter ---")
    call_api({"query": "deep learning", "collection": "conference", "top_k": 5,
               "filters": {"year": {"gte": 2023}}}, "5f_conf_year")
    time.sleep(0.3)

    # 5g. report + year filter
    call_api({"query": "deep learning", "collection": "report", "top_k": 5,
               "filters": {"year": {"gte": 2023}}}, "5g_report_year")
    time.sleep(0.3)

    # 5h. 无 filter 对照组（确认基线正常）
    print("\n  --- 5h. 无 filter 对照组 ---")
    call_api(base, "5h_no_filter")


# =====================================================================
#  BUG-6: 未知字段 / payload 严格性
# =====================================================================
def test_bug6():
    section_header("未知字段导致返回 null", "BUG-6")

    base = {"query": "deep learning", "collection": "journal", "top_k": 3,
            "retrieval_mode": "hybrid", "enable_rerank": False, "score_threshold": 0.0, "retrieval_config": 200}

    # 6a. 标准字段（对照组）
    print("\n  --- 6a. 标准 payload（对照组）---")
    call_api(base, "6a_standard")

    # 6b. 添加各种额外字段
    print("\n  --- 6b. 添加单个额外字段 ---")
    extra_fields = [
        ("extra_foo", {"foo": "bar"}),
        ("extra_page", {"page": 1}),
        ("extra_offset", {"offset": 0}),
        ("extra_lang", {"language": "zh"}),
        ("extra_sort", {"sort": "relevance"}),
        ("extra_debug", {"debug": True}),
        ("extra_random", {"random_key": 12345}),
    ]
    for label, extra in extra_fields:
        call_api({**base, **extra}, f"6b_{label}")
        time.sleep(0.3)

    # 6c. 多个额外字段
    print("\n  --- 6c. 多个额外字段 ---")
    call_api({**base, "foo": "bar", "baz": 123}, "6c_multi_extra")
    time.sleep(0.3)

    # 6d. 字段名大小写
    print("\n  --- 6d. 字段名大小写 ---")
    call_api({**base, "Query": "deep learning"}, "6d_cap_Query")
    time.sleep(0.3)
    call_api({**base, "Collection": "journal"}, "6d_cap_Collection")
    time.sleep(0.3)
    call_api({**base, "Top_K": 3}, "6d_cap_TopK")
    time.sleep(0.3)
    call_api({**base, "TOP_K": 3}, "6d_upper_TOPK")
    time.sleep(0.3)

    # 6e. 缺少必填字段
    print("\n  --- 6e. 缺少必填字段 ---")
    call_api({"collection": "journal", "top_k": 3}, "6e_missing_query")
    time.sleep(0.3)
    call_api({"query": "AI", "top_k": 3}, "6e_missing_collection")
    time.sleep(0.3)
    call_api({"query": "AI", "collection": "journal"}, "6e_missing_topk")
    time.sleep(0.3)

    # 6f. 空值字段
    print("\n  --- 6f. 空值字段 ---")
    call_api({**base, "filters": {}}, "6f_empty_filters")
    time.sleep(0.3)
    call_api({**base, "filters": None}, "6f_null_filters")
    time.sleep(0.3)

    # 6g. 仅发送核心字段（无 retrieval_mode 等）
    print("\n  --- 6g. 最小 payload ---")
    call_api({"query": "AI", "collection": "journal"}, "6g_minimal")
    time.sleep(0.3)
    call_api({"query": "AI", "collection": "journal", "top_k": 3}, "6g_minimal_topk")


# =====================================================================
#  额外：交叉验证测试
# =====================================================================
def test_cross_validation():
    section_header("交叉验证：确认已知好路径 vs 所有坏路径", "XVAL")

    # 已知好的组合
    good_cases = [
        ("good_en_hybrid", {"query": "deep learning", "collection": "journal", "top_k": 3, "retrieval_mode": "hybrid"}),
        ("good_cn_hybrid", {"query": "深度学习", "collection": "journal", "top_k": 3, "retrieval_mode": "hybrid"}),
        ("good_en_rerank_journal", {"query": "deep learning", "collection": "journal", "top_k": 3, "enable_rerank": True}),
        ("good_en_rerank_conf", {"query": "deep learning", "collection": "conference", "top_k": 3, "enable_rerank": True}),
    ]
    print("\n  --- 已知好路径 ---")
    for label, p in good_cases:
        call_api(p, label)
        time.sleep(0.3)

    # 已知坏的组合
    bad_cases = [
        ("bad_dense", {"query": "deep learning", "collection": "journal", "top_k": 3, "retrieval_mode": "dense"}),
        ("bad_sparse", {"query": "deep learning", "collection": "journal", "top_k": 3, "retrieval_mode": "sparse"}),
        ("bad_cn_rerank", {"query": "深度学习", "collection": "journal", "top_k": 3, "enable_rerank": True}),
        ("bad_thesis_rerank", {"query": "deep learning", "collection": "thesis", "top_k": 3, "enable_rerank": True}),
        ("bad_filter_year", {"query": "deep learning", "collection": "journal", "top_k": 3, "filters": {"year": 2022}}),
    ]
    print("\n  --- 已知坏路径 ---")
    for label, p in bad_cases:
        call_api(p, label)
        time.sleep(0.3)


# =====================================================================
#  主函数
# =====================================================================
def main():
    print(f"{'='*80}")
    print(f"  FAILURE MODE EXHAUSTIVE TEST")
    print(f"  Time: {datetime.now().isoformat()}")
    print(f"  Base URL: {BASE_URL}")
    print(f"{'='*80}")

    test_bug1()
    test_bug2()
    test_bug3()
    test_bug4()
    test_bug5()
    test_bug6()
    test_cross_validation()

    # Save full results
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bug_test_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results_log, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n\nFull results saved to: {output_path}")
    print(f"Total test cases: {len(results_log)}")

    # Summary
    null_count = sum(1 for r in results_log if r.get("result_type") == "NULL_DATA")
    ok_count = sum(1 for r in results_log if r.get("result_type") == "OK")
    err_count = sum(1 for r in results_log if r.get("result_type") in ("HTTP_ERROR", "EXCEPTION"))
    print(f"\n  OK: {ok_count} | NULL_DATA: {null_count} | ERROR: {err_count}")


if __name__ == "__main__":
    main()
