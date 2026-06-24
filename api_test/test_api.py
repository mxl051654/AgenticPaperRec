#!/usr/bin/env python3
import argparse
import json
import os
import sys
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
    collection: str,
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

    response = requests.post(url, headers=HEADERS, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def fetch_paper_info(collection: str, doc_id: str) -> Dict[str, Any]:
    url = BASE_URL.rstrip("/") + FETCH_PATH
    payload = {
        "collection": collection,
        "doc_id": doc_id,
    }
    response = requests.post(url, headers=HEADERS, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def parse_search_results(response: Dict[str, Any]) -> List[Dict[str, Any]]:
    results = []
    data = response.get("data") or {}
    hits = data.get("results") or []
    for item in hits:
        results.append(
            {
                "chunk_id": item.get("chunk_id"),
                "doc_id": item.get("doc_id"),
                "content_text": item.get("content_text"),
                "score": item.get("score"),
                "metadata": item.get("metadata"),
            }
        )
    return results


def print_search_results(results: List[Dict[str, Any]]) -> None:
    if not results:
        print("No search results returned.")
        return

    print("Search results:")
    for index, item in enumerate(results, start=1):
        print(f"\nResult {index}")
        print(f"  doc_id: {item['doc_id']}")
        print(f"  chunk_id: {item['chunk_id']}")
        print(f"  score: {item['score']}")
        print("  content_text:")
        print(item["content_text"][:1000] or "(empty)")
        print("  metadata:")
        print(json.dumps(item["metadata"], ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="测试检索接口和全文获取接口")
    parser.add_argument("--query", required=True, help="检索查询词")
    parser.add_argument("--collection", required=True, choices=["journal", "conference", "thesis", "report", "patent", "standard", "techupdates"], help="文献集合类型")
    parser.add_argument("--top_k", type=int, default=5, help="返回的片段数量")
    parser.add_argument("--doc_id", help="如果指定，则直接调用 fetchPaperInfo 获取全文")
    parser.add_argument("--save-markdown", default="full_text.md", help="将全文保存为 markdown 文件")
    parser.add_argument("--base-url", help="可选 API 基础地址，使用 SEARCH_API_BASE_URL 环境变量优先")
    args = parser.parse_args()

    global BASE_URL
    if args.base_url:
        BASE_URL = args.base_url

    if not API_KEY:
        print("ERROR: 必须通过环境变量 SEARCH_API_KEY 或脚本内默认值提供 apikey。")
        return 1

    try:
        if args.doc_id:
            print("跳过检索，直接调用 fetchPaperInfo")
            fetch_response = fetch_paper_info(args.collection, args.doc_id)
            print(json.dumps(fetch_response, ensure_ascii=False, indent=2))
            full_text = fetch_response.get("data", {}).get("full_text")
            if full_text:
                with open(args.save_markdown, "w", encoding="utf-8") as f:
                    f.write(full_text)
                print(f"已保存全文到 {args.save_markdown}")
            return 0

        print("调用 searchKnowledgeChunks 接口进行检索...")
        search_response = search_knowledge_chunks(
            query=args.query,
            collection=args.collection,
            top_k=args.top_k,
        )
        print(json.dumps(search_response, ensure_ascii=False, indent=2)[:10000])

        results = parse_search_results(search_response)
        print_search_results(results)

        if not results:
            return 0

        first_doc_id = results[0]["doc_id"]
        print(f"\n使用第一个结果的 doc_id={first_doc_id} 调用 fetchPaperInfo 获取全文")
        fetch_response = fetch_paper_info(args.collection, first_doc_id)
        print(json.dumps(fetch_response, ensure_ascii=False, indent=2)[:10000])

        full_text = fetch_response.get("data", {}).get("full_text")
        if full_text:
            with open(args.save_markdown, "w", encoding="utf-8") as f:
                f.write(full_text)
            print(f"已保存全文到 {args.save_markdown}")
        else:
            print("fetchPaperInfo 未返回 full_text 字段。")

    except requests.HTTPError as exc:
        print(f"HTTP error: {exc}")
        if exc.response is not None:
            print(exc.response.text)
        return 1
    except Exception as exc:
        print(f"执行出错: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
