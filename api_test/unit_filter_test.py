#!/usr/bin/env python3
"""单元测试：定位"智能体在土木工程中的应用"召回偏题的根因。

分两层独立测试：
  A. 检索层：直接调 search_batch，看 keywords 的 AND 约束是否生效 / 是否被 auto-relax 丢弃。
  B. 过滤层：给定一组"智能体+X(非土木)"候选，用 LLM filter 看它能否剔除，
            并对比「纯 query」vs「完整 task 作为主题」两种 prompt 构造的差异。
"""
import os
# Drop the SOCKS proxy before litellm/httpx build any client (vLLM is localhost).
for _k in ("all_proxy", "ALL_PROXY", "https_proxy", "HTTPS_PROXY",
           "http_proxy", "HTTP_PROXY"):
    os.environ.pop(_k, None)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import yaml
from paper_service.environment import PaperSearchEnvironment
from paper_service.model import StreamingLitellmModel

CFG = yaml.safe_load(Path("src/paper_service/config.yaml").read_text(encoding="utf-8"))
QUERY = "智能体在土木工程中的应用"


def drain(gen):
    """Drain query_stream, return final content text."""
    final = None
    try:
        while True:
            ev = next(gen)
    except StopIteration as e:
        final = e.value
    return (final or {}).get("content") or ""


# ── A. 检索层单测 ──────────────────────────────────────────────────────────
def test_recall():
    print("=" * 72)
    print("A. 检索单测 — query=智能体在土木工程中的应用, collection=journal")
    print("=" * 72)
    env = PaperSearchEnvironment(**CFG["environment"])
    cases = [
        ("无 keywords", None),
        ("keywords=[智能体, 土木工程]", ["智能体", "土木工程"]),
        ("keywords=[土木工程] (单约束)", ["土木工程"]),
    ]
    for label, kw in cases:
        args = {"queries": [QUERY], "collection": "journal", "top_k": 15,
                "retrieval_mode": "hybrid"}
        if kw:
            args["keywords"] = kw
        res = env.execute({"tool": "search_batch", "args": args})
        papers = res.get("papers", []) or []
        n_civil = sum(1 for p in papers
                      if "土木" in (p.get("title") or "")
                      or "civil" in (p.get("title") or "").lower()
                      or "建造" in (p.get("title") or "")
                      or "结构" in (p.get("title") or ""))
        print(f"\n[{label}] 召回 {len(papers)} 篇, 含土木/建造/结构 {n_civil} 篇:")
        for p in papers[:8]:
            t = (p.get("title") or "")[:52]
            print(f"   {p.get('score', 0):6.2f}  {t}")


# ── B. 过滤层单测 ──────────────────────────────────────────────────────────
def test_filter():
    print("\n" + "=" * 72)
    print("B. 过滤单测 — 候选含 6 篇「智能体+非土木」+ 2 篇相关对照")
    print("=" * 72)
    # 用户的 6 篇（全智能体、非土木）+ 2 篇相关对照
    candidates = [
        "Semantic Supervised Training for General Artificial Cognitive Agents (2021)",
        "基于智能体的石化智能工厂信息物理系统实现研究 (2021)",
        "基于智能体和元胞自动机的鱼道内鱼类行为模拟 (2021)",
        "智能体Petri网融合的多机器人-多任务协调框架 (2021)",
        "基于智能体的交叉口进口道机动车交通仿真模型研究 (2022)",
        "基于智能体的信控环形交叉口机动车交通仿真模型研究 (2022)",
        "智能建造虚拟仿真实验教学平台建设与探索 (2022)",        # 相关对照
        "物理引擎技术在土木工程中的应用研究综述 (2024)",          # 相关对照
    ]
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(candidates, 1))
    filter_tmpl = CFG["agent"]["filter_template"]
    model = StreamingLitellmModel(**CFG["model"])

    def run_filter(topic: str, label: str):
        user = (f"用户主题：{topic}\n\n"
                f"已累计保留的相关论文：0 篇。\n"
                f"本轮候选论文（仅标题+年份，共 {len(candidates)} 篇）：\n{numbered}\n\n"
                f"请按规则只输出一行 JSON。")
        msgs = [{"role": "system", "content": filter_tmpl},
                {"role": "user", "content": user}]
        out = drain(model.query_stream(msgs, _suppress_tools=True,
                                       max_tokens=CFG["agent"]["filter_max_tokens"]))
        print(f"\n[{label}]")
        print(f"  主题输入({len(topic)}字): {topic[:80]}...")
        print(f"  LLM 输出: {out.strip()[:300]}")

    # B1: 纯 query（理想的主题输入），重复看稳定性
    for i in range(3):
        run_filter(QUERY, f"B1 纯 query 作主题 (试{i + 1})")
    # B2: 完整 task（模拟 _build_task 的实际输入，含 TARGET/多样性等噪声）
    long_task = (QUERY + "\n[TARGET: recommend up to 10 STRICTLY relevant papers. Each round you tune "
                 "and run ONE search_batch for high-recall candidates; the system filters them by relevance "
                 "(title-level) and tells you the result + whether it's sufficient. If not sufficient, "
                 "search again with a genuinely different strategy (up to 6 rounds). NEVER pad with placeholders.]"
                 "\n检索多样性（强制）：每个 search_batch 的 queries 必须用全新的术语组合或检索角度，"
                 "严禁与之前任何一轮的查询重复；换 collection 不算新查询。")
    run_filter(long_task, "B2 完整 task 作主题（现状）")


def test_filter_real():
    """C. 真实召回 + filter 看标题+摘要（验证摘要能否修正概念误判）。"""
    print("\n" + "=" * 72)
    print("C. 真实召回 + filter（看标题+摘要片段）")
    print("=" * 72)
    env = PaperSearchEnvironment(**CFG["environment"])
    res = env.execute({"tool": "search_batch", "args": {
        "queries": [QUERY], "collection": "journal", "top_k": 15, "retrieval_mode": "hybrid"}})
    papers = (res.get("papers") or [])[:12]
    numbered = "\n".join(
        f"{i}. {p.get('title')} ({p.get('year') or '?'}) | "
        f"摘要: {(p.get('abstract') or '无')[:90]}"
        for i, p in enumerate(papers, 1))
    filter_tmpl = CFG["agent"]["filter_template"]
    model = StreamingLitellmModel(**CFG["model"])
    user = (f"用户主题：{QUERY}\n\n已累计保留的相关论文：0 篇。\n"
            f"本轮候选论文（标题+年份+摘要，共 {len(papers)} 篇）：\n{numbered}\n\n"
            f"请按规则只输出一行 JSON。")
    out = drain(model.query_stream(
        [{"role": "system", "content": filter_tmpl}, {"role": "user", "content": user}],
        _suppress_tools=True, max_tokens=CFG["agent"]["filter_max_tokens"]))
    print("召回候选:")
    for i, p in enumerate(papers, 1):
        tag = "✓土木" if ("土木" in (p.get("title") or "") or "建造" in (p.get("title") or "")
                          or "结构" in (p.get("title") or "") or "混凝土" in (p.get("title") or "")) else "?"
        print(f"  {i}. [{tag}] {(p.get('title') or '')[:48]}")
    print(f"\nLLM 输出: {out.strip()[:400]}")


if __name__ == "__main__":
    test_filter()
    test_filter_real()
