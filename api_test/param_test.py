#!/usr/bin/env python3
"""Systematic parameter testing for searchKnowledgeChunks API."""
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import requests

BASE_URL = os.environ.get("SEARCH_API_BASE_URL", "http://hyret.sticloud.cn")
API_KEY = os.environ.get("SEARCH_API_KEY", "sk-feiaENRuDb6eUP2a6393eedf55d6-6718-d070")

HEADERS = {
    "Content-Type": "application/json",
    "apikey": API_KEY,
}

SEARCH_PATH = "/api/v1/searchKnowledgeChunks"
FETCH_PATH = "/api/paper/fetchPaperInfo"


def search_knowledge_chunks(
    query: str,
    collection: str = "journal",
    top_k: int = 5,
    retrieval_mode: str = "hybrid",
    filters: Optional[Dict[str, Any]] = None,
    score_threshold: float = 0.0,
    enable_rerank: bool = False,
    retrieval_config: int = 200,
) -> Dict[str, Any]:
    url = BASE_URL.rstrip("/") + SEARCH_PATH
    payload = {
        "query": query,
        "collection": collection,
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "score_threshold": score_threshold,
        "enable_rerank": enable_rerank,
        "retrieval_config": retrieval_config,
    }
    if filters is not None:
        payload["filters"] = filters

    response = requests.post(url, headers=HEADERS, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


def fetch_paper_info(collection: str, doc_id: str) -> Dict[str, Any]:
    url = BASE_URL.rstrip("/") + FETCH_PATH
    payload = {
        "collection": collection,
        "doc_id": doc_id,
    }
    response = requests.post(url, headers=HEADERS, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


def summarize_result(resp: Dict[str, Any]) -> Dict[str, Any]:
    """Extract key metrics from API response."""
    data = resp.get("data") or {}
    results = data.get("results") or []
    return {
        "total": data.get("total", 0),
        "num_returned": len(results),
        "scores": [r.get("score", 0) for r in results],
        "doc_ids": [r.get("doc_id", "") for r in results],
        "titles": [r.get("metadata", {}).get("title", "") for r in results],
        "keywords": [r.get("metadata", {}).get("keywords", []) for r in results],
        "content_preview": [r.get("content_text", "")[:120] for r in results],
    }


def print_comparison(label: str, summary: Dict[str, Any]):
    print(f"  [{label}] total={summary['total']}, returned={summary['num_returned']}")
    if summary["scores"]:
        print(f"    scores: min={min(summary['scores']):.6f}, max={max(summary['scores']):.6f}, avg={sum(summary['scores'])/len(summary['scores']):.6f}")
    for i, (title, kw, score) in enumerate(zip(summary["titles"], summary["keywords"], summary["scores"])):
        kw_str = ", ".join(kw[:3]) if kw else "N/A"
        print(f"    [{i+1}] score={score:.6f} | {title[:60] if title else '(no title)'} | kw: {kw_str}")


def run_test(name: str, **kwargs) -> Dict[str, Any]:
    """Run a single test and return summary."""
    try:
        resp = search_knowledge_chunks(**kwargs)
        summary = summarize_result(resp)
        return {"name": name, "params": kwargs, "summary": summary, "error": None}
    except Exception as e:
        return {"name": name, "params": kwargs, "summary": None, "error": str(e)}


# ========== TEST SUITES ==========

def test_query_variations():
    """Test 1: Different AI-domain queries."""
    print("\n" + "="*80)
    print("TEST 1: QUERY VARIATIONS (AI Domain)")
    print("="*80)

    queries = [
        # Broad queries
        ("broad_en", "deep learning"),
        ("broad_cn", "深度学习"),
        # Specific technical terms
        ("specific_transformer", "transformer attention mechanism"),
        ("specific_llm", "large language model GPT"),
        ("specific_diffusion", "diffusion model image generation"),
        # Chinese specific
        ("specific_cn_nlp", "自然语言处理 预训练模型"),
        ("specific_cn_cv", "计算机视觉 目标检测"),
        # Compound query
        ("compound_rl", "reinforcement learning reward shaping policy gradient"),
        ("compound_multimodal", "multimodal fusion vision language model"),
        # Abbreviation / entity
        ("abbr_gan", "GAN generative adversarial network"),
        ("abbr_rnn", "RNN LSTM sequence modeling"),
        # Very specific
        ("very_specific", "LoRA low-rank adaptation fine-tuning"),
    ]

    results = []
    for label, query in queries:
        r = run_test(label, query=query, collection="journal", top_k=3)
        results.append(r)
        if r["error"]:
            print(f"  [{label}] ERROR: {r['error']}")
        else:
            print_comparison(label, r["summary"])
        time.sleep(0.5)

    return results


def test_collection_types():
    """Test 2: Different collection types."""
    print("\n" + "="*80)
    print("TEST 2: COLLECTION TYPES")
    print("="*80)

    collections = ["journal", "conference", "thesis", "report", "patent", "standard", "techupdates"]
    query = "deep learning neural network"

    results = []
    for col in collections:
        r = run_test(f"collection_{col}", query=query, collection=col, top_k=3)
        results.append(r)
        if r["error"]:
            print(f"  [{col}] ERROR: {r['error']}")
        else:
            print_comparison(col, r["summary"])
        time.sleep(0.5)

    return results


def test_retrieval_modes():
    """Test 3: Different retrieval modes."""
    print("\n" + "="*80)
    print("TEST 3: RETRIEVAL MODES (hybrid vs dense vs sparse)")
    print("="*80)

    modes = ["hybrid", "dense", "sparse"]
    query = "transformer self-attention mechanism"

    results = []
    for mode in modes:
        r = run_test(f"mode_{mode}", query=query, collection="journal", top_k=5, retrieval_mode=mode)
        results.append(r)
        if r["error"]:
            print(f"  [{mode}] ERROR: {r['error']}")
        else:
            print_comparison(mode, r["summary"])
        time.sleep(0.5)

    # Also test with Chinese query
    print("\n  --- Chinese query comparison ---")
    cn_query = "注意力机制 深度学习"
    for mode in modes:
        r = run_test(f"cn_mode_{mode}", query=cn_query, collection="journal", top_k=5, retrieval_mode=mode)
        results.append(r)
        if r["error"]:
            print(f"  [{mode}] ERROR: {r['error']}")
        else:
            print_comparison(f"cn_{mode}", r["summary"])
        time.sleep(0.5)

    return results


def test_top_k_values():
    """Test 4: Different top_k values."""
    print("\n" + "="*80)
    print("TEST 4: TOP_K VALUES")
    print("="*80)

    top_k_values = [1, 3, 5, 10, 20]
    query = "reinforcement learning"

    results = []
    for k in top_k_values:
        r = run_test(f"topk_{k}", query=query, collection="journal", top_k=k)
        results.append(r)
        if r["error"]:
            print(f"  [top_k={k}] ERROR: {r['error']}")
        else:
            s = r["summary"]
            print(f"  [top_k={k}] total={s['total']}, returned={s['num_returned']}, "
                  f"score_range=[{min(s['scores']):.6f}, {max(s['scores']):.6f}]"
                  if s['scores'] else f"  [top_k={k}] total={s['total']}, returned=0")
        time.sleep(0.5)

    return results


def test_score_threshold():
    """Test 5: Different score thresholds."""
    print("\n" + "="*80)
    print("TEST 5: SCORE THRESHOLD")
    print("="*80)

    thresholds = [0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5]
    query = "transformer attention"

    results = []
    for th in thresholds:
        r = run_test(f"threshold_{th}", query=query, collection="journal", top_k=10, score_threshold=th)
        results.append(r)
        if r["error"]:
            print(f"  [threshold={th}] ERROR: {r['error']}")
        else:
            s = r["summary"]
            print(f"  [threshold={th}] total={s['total']}, returned={s['num_returned']}" +
                  (f", scores=[{min(s['scores']):.6f}, {max(s['scores']):.6f}]" if s['scores'] else ""))
        time.sleep(0.5)

    return results


def test_rerank():
    """Test 6: Rerank enabled vs disabled."""
    print("\n" + "="*80)
    print("TEST 6: ENABLE_RERANK")
    print("="*80)

    query = "large language model emergent abilities"

    results = []
    for rerank in [False, True]:
        r = run_test(f"rerank_{rerank}", query=query, collection="journal", top_k=5, enable_rerank=rerank)
        results.append(r)
        if r["error"]:
            print(f"  [rerank={rerank}] ERROR: {r['error']}")
        else:
            print_comparison(f"rerank={rerank}", r["summary"])
        time.sleep(0.5)

    # Test with Chinese query too
    print("\n  --- Chinese query comparison ---")
    cn_query = "大语言模型 涌现能力"
    for rerank in [False, True]:
        r = run_test(f"cn_rerank_{rerank}", query=cn_query, collection="journal", top_k=5, enable_rerank=rerank)
        results.append(r)
        if r["error"]:
            print(f"  [cn_rerank={rerank}] ERROR: {r['error']}")
        else:
            print_comparison(f"cn_rerank={rerank}", r["summary"])
        time.sleep(0.5)

    return results


def test_retrieval_config():
    """Test 7: Different retrieval_config values."""
    print("\n" + "="*80)
    print("TEST 7: RETRIEVAL_CONFIG")
    print("="*80)

    configs = [50, 100, 200, 300, 500]
    query = "graph neural network"

    results = []
    for cfg in configs:
        r = run_test(f"config_{cfg}", query=query, collection="journal", top_k=5, retrieval_config=cfg)
        results.append(r)
        if r["error"]:
            print(f"  [config={cfg}] ERROR: {r['error']}")
        else:
            print_comparison(f"config={cfg}", r["summary"])
        time.sleep(0.5)

    return results


def test_filters():
    """Test 8: Different filter conditions."""
    print("\n" + "="*80)
    print("TEST 8: FILTERS")
    print("="*80)

    query = "deep learning"
    filter_tests = [
        ("no_filter", None),
        ("year_2023", {"year": {"gte": 2023}}),
        ("year_2020_2022", {"year": {"gte": 2020, "lte": 2022}}),
        ("year_2024", {"year": {"gte": 2024}}),
    ]

    results = []
    for label, f in filter_tests:
        r = run_test(label, query=query, collection="journal", top_k=5, filters=f)
        results.append(r)
        if r["error"]:
            print(f"  [{label}] ERROR: {r['error']}")
        else:
            s = r["summary"]
            years = []
            for resp_result in (r.get("_raw_results") or []):
                pass
            print_comparison(label, s)
            # Print years from results
            if r["summary"]["num_returned"] > 0:
                try:
                    resp = search_knowledge_chunks(query=query, collection="journal", top_k=5, filters=f)
                    years_list = [item.get("metadata", {}).get("year", "?") for item in (resp.get("data", {}).get("results") or [])]
                    print(f"    years: {years_list}")
                except:
                    pass
        time.sleep(0.5)

    return results


def test_fetch_paper_info():
    """Test 9: fetchPaperInfo API."""
    print("\n" + "="*80)
    print("TEST 9: FETCH PAPER INFO (API 2)")
    print("="*80)

    # First search to get doc_ids
    try:
        resp = search_knowledge_chunks(query="transformer attention", collection="journal", top_k=3)
        results = resp.get("data", {}).get("results") or []
        if not results:
            print("  No results to fetch full text for.")
            return []

        doc_ids = list(set(r.get("doc_id") for r in results))
        print(f"  Found {len(doc_ids)} unique doc_ids to test")

        for doc_id in doc_ids[:3]:
            try:
                fetch_resp = fetch_paper_info("journal", doc_id)
                data = fetch_resp.get("data", {})
                full_text = data.get("full_text", "")
                print(f"\n  [doc_id={doc_id}]")
                print(f"    has_full_text: {bool(full_text)}")
                print(f"    full_text_length: {len(full_text)} chars")
                print(f"    doc_type: {data.get('doc_type', 'N/A')}")
                print(f"    first_200_chars: {full_text[:200]}...")
            except Exception as e:
                print(f"  [doc_id={doc_id}] ERROR: {e}")
            time.sleep(0.5)

        # Test with different collections
        for col in ["conference", "thesis"]:
            try:
                resp = search_knowledge_chunks(query="neural network", collection=col, top_k=1)
                results_col = resp.get("data", {}).get("results") or []
                if results_col:
                    doc_id = results_col[0].get("doc_id")
                    fetch_resp = fetch_paper_info(col, doc_id)
                    data = fetch_resp.get("data", {})
                    full_text = data.get("full_text", "")
                    print(f"\n  [{col} doc_id={doc_id}]")
                    print(f"    has_full_text: {bool(full_text)}")
                    print(f"    full_text_length: {len(full_text)} chars")
            except Exception as e:
                print(f"  [{col}] ERROR: {e}")
            time.sleep(0.5)

    except Exception as e:
        print(f"  ERROR: {e}")
        return []

    return []


def test_combined_optimal():
    """Test 10: Combined optimal parameter search for AI queries."""
    print("\n" + "="*80)
    print("TEST 10: COMBINED PARAMETER OPTIMIZATION")
    print("="*80)

    ai_queries = [
        "LLM reasoning chain-of-thought",
        "diffusion model denoising",
        "contrastive learning representation",
    ]

    configs = [
        ("baseline", {"retrieval_mode": "hybrid", "enable_rerank": False, "score_threshold": 0.0, "top_k": 5, "retrieval_config": 200}),
        ("dense_rerank", {"retrieval_mode": "dense", "enable_rerank": True, "score_threshold": 0.0, "top_k": 5, "retrieval_config": 200}),
        ("sparse_strict", {"retrieval_mode": "sparse", "enable_rerank": False, "score_threshold": 0.03, "top_k": 5, "retrieval_config": 200}),
        ("hybrid_rerank_strict", {"retrieval_mode": "hybrid", "enable_rerank": True, "score_threshold": 0.02, "top_k": 5, "retrieval_config": 300}),
    ]

    results = []
    for query in ai_queries:
        print(f"\n  Query: '{query}'")
        for label, cfg in configs:
            r = run_test(f"{query[:15]}_{label}", query=query, collection="journal", **cfg)
            results.append(r)
            if r["error"]:
                print(f"    [{label}] ERROR: {r['error']}")
            else:
                s = r["summary"]
                print(f"    [{label}] total={s['total']}, returned={s['num_returned']}, "
                      f"avg_score={sum(s['scores'])/max(len(s['scores']),1):.6f}" if s['scores'] else
                      f"    [{label}] total={s['total']}, returned=0")
            time.sleep(0.3)

    return results


def main():
    all_results = {}

    print("Starting systematic parameter testing for searchKnowledgeChunks API")
    print(f"Base URL: {BASE_URL}")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    all_results["query"] = test_query_variations()
    all_results["collection"] = test_collection_types()
    all_results["retrieval_mode"] = test_retrieval_modes()
    all_results["top_k"] = test_top_k_values()
    all_results["score_threshold"] = test_score_threshold()
    all_results["rerank"] = test_rerank()
    all_results["retrieval_config"] = test_retrieval_config()
    all_results["filters"] = test_filters()
    all_results["fetch_paper"] = test_fetch_paper_info()
    all_results["combined"] = test_combined_optimal()

    # Save raw results
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "param_test_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n\nRaw results saved to: {output_path}")

    # Print summary
    print("\n" + "="*80)
    print("PARAMETER ANALYSIS SUMMARY")
    print("="*80)

    for test_name, test_results in all_results.items():
        if not test_results:
            continue
        print(f"\n--- {test_name.upper()} ---")
        for r in test_results:
            if isinstance(r, dict) and r.get("summary"):
                s = r["summary"]
                print(f"  {r['name']}: total={s['total']}, returned={s['num_returned']}" +
                      (f", score_range=[{min(s['scores']):.4f},{max(s['scores']):.4f}]" if s['scores'] else ""))
            elif isinstance(r, dict) and r.get("error"):
                print(f"  {r['name']}: ERROR - {r['error'][:80]}")


if __name__ == "__main__":
    main()
