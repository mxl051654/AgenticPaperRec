#!/usr/bin/env python3
"""生成《个性化论文推荐 · 接口交接文档 v2》PDF。

用 reportlab 渲染三类对外 API（登录交互 / 用户偏好 / 推荐查询），
中文字体注册 Noto Sans CJK（Regular + Bold）。

运行: /data/mxl/anaconda3/envs/vllm/bin/python api_test/generate_api_pdf.py
输出: docs/个性化论文推荐接口交接文档_v2.pdf
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (HRFlowable, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle, Preformatted, KeepTogether)

OUT = Path(__file__).resolve().parent.parent / "docs" / "个性化论文推荐接口交接文档_v2.pdf"
# reportlab 不支持 Noto CJK 的 CFF(PostScript) 轮廓；用 TrueType(glyf) 的
# DroidSansFallback（无衬线、现代、中文完整）。系统无 CJK 粗体，Bold 复用同文件，
# 标题层级靠字号+颜色区分。
FONT_REG = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"

pdfmetrics.registerFont(TTFont("NotoSans", FONT_REG))
pdfmetrics.registerFont(TTFont("NotoSansBold", FONT_REG))  # 无真粗体

ACCENT = colors.HexColor("#1f6feb")
MUTED = colors.HexColor("#6e7781")
BG = colors.HexColor("#f6f8fa")
BORDER = colors.HexColor("#d0d7de")

ss = getSampleStyleSheet()
_H1 = ParagraphStyle("H1", fontName="NotoSansBold", fontSize=20, leading=26,
                     textColor=ACCENT, spaceBefore=10, spaceAfter=8)
_H2 = ParagraphStyle("H2", fontName="NotoSansBold", fontSize=14, leading=20,
                     textColor=colors.HexColor("#24292f"), spaceBefore=14, spaceAfter=6)
_H3 = ParagraphStyle("H3", fontName="NotoSansBold", fontSize=11.5, leading=16,
                     textColor=colors.HexColor("#24292f"), spaceBefore=8, spaceAfter=3)


def H1(t):
    return Paragraph(t, _H1)


def H2(t):
    return Paragraph(t, _H2)


def H3(t):
    return Paragraph(t, _H3)
BODY = ParagraphStyle("BODY", fontName="NotoSans", fontSize=9.5, leading=15,
                      textColor=colors.HexColor("#24292f"), spaceAfter=4)
SMALL = ParagraphStyle("SMALL", fontName="NotoSans", fontSize=8.5, leading=12,
                       textColor=MUTED)
CODE = ParagraphStyle("CODE", fontName="NotoSans", fontSize=8.2, leading=11.5,
                      textColor=colors.HexColor("#24292f"), backColor=BG,
                      borderPadding=5, leftIndent=2, rightIndent=2)
TH = ParagraphStyle("TH", fontName="NotoSansBold", fontSize=8.6, leading=11,
                    textColor=colors.white)
TD = ParagraphStyle("TD", fontName="NotoSans", fontSize=8.6, leading=11.5,
                    textColor=colors.HexColor("#24292f"))
TDMONO = ParagraphStyle("TDM", fontName="NotoSans", fontSize=8.2, leading=11,
                        textColor=colors.HexColor("#24292f"))


def code(text: str) -> Preformatted:
    return Preformatted(text, CODE)


def kvtable(rows: list[list[str]], widths=(34*mm, 22*mm, 16*mm, 96*mm)) -> Table:
    """字段表：字段 | 类型 | 必填 | 说明。"""
    head = [Paragraph(h, TH) for h in ("字段", "类型", "必填", "说明")]
    data = [head] + [[Paragraph(c, TDMONO if i < 2 else TD) for i, c in enumerate(r)] for r in rows]
    t = Table(data, colWidths=list(widths), repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    return t


def two_col(rows: list[list[str]], widths=(46*mm, 122*mm)) -> Table:
    """两列通用表。"""
    data = [[Paragraph(a, TDMONO), Paragraph(b, TD)] for a, b in rows]
    t = Table(data, colWidths=list(widths))
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, BG]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    return t


def hr() -> HRFlowable:
    return HRFlowable(width="100%", thickness=0.5, color=BORDER, spaceBefore=6, spaceAfter=6)


def build():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=A4,
                            leftMargin=16*mm, rightMargin=16*mm,
                            topMargin=16*mm, bottomMargin=16*mm,
                            title="个性化论文推荐 · 接口交接文档 v2", author="paper-service")
    story: list = []

    # ── 封面 ──
    story += [
        Spacer(1, 30*mm),
        Paragraph("个性化论文推荐", ParagraphStyle("T", fontName="NotoSansBold",
                 fontSize=28, leading=36, textColor=ACCENT, alignment=1)),
        Paragraph("接口交接文档 v2", ParagraphStyle("T2", fontName="NotoSansBold",
                 fontSize=18, leading=26, textColor=colors.HexColor("#24292f"), alignment=1)),
        Spacer(1, 12*mm),
        Paragraph("对外提供三类能力：用户登录交互 · 用户偏好 · 推荐查询（流式）",
                 ParagraphStyle("S", fontName="NotoSans", fontSize=11, leading=18,
                                textColor=MUTED, alignment=1)),
        Spacer(1, 20*mm),
        two_col([
            ["Base URL", "http://&lt;host&gt;:8001"],
            ["认证", "Authorization: Bearer &lt;token&gt;（注册/登录除外）"],
            ["请求体", "application/json；推荐接口为 SSE"],
            ["错误格式", '{"detail": "&lt;中文消息&gt;"}（统一）'],
            ["机器契约", "GET /openapi.json · GET /docs"],
        ], widths=(40*mm, 110*mm)),
        Spacer(1, 8*mm),
        Paragraph("原则：RESTful 直返数据（无 {code,data} 信封）；个性化/检索配置走偏好接口，不塞进 query。", SMALL),
        Spacer(1, 4*mm),
        Paragraph("部署侧见 READMEv2.md；本文件聚焦对外接口契约。", SMALL),
    ]

    # ── 0. 总览 ──
    story += [Spacer(1, 8*mm), H1("0 · 总览")]
    story += [Paragraph("所有端点均已声明 Pydantic response_model，OpenAPI 契约完整。三类能力：", BODY)]
    story += [two_col([
        ["(1) 用户登录交互", "register / login / me + 会话 CRUD（账号、多轮历史）"],
        ["(2) 用户偏好", "画像 + 检索/排序配置（检索模式·rerank·文献类型整合于此）"],
        ["(3) 推荐查询", "POST /recommend，SSE 流式，含完整推理工具调用链"],
    ])]
    story += [Spacer(1, 4*mm), H3("统一错误格式"), code('{"detail": "<中文可读消息>"}   // 422 另含 "errors" 数组')]
    story += [Paragraph("常见状态码：400 参数非法 · 401 未登录/令牌失效 · 404 资源不存在 · 409 用户名冲突 · 422 校验失败 · 5xx 服务异常。", BODY)]

    # ── 1. 登录交互 ──
    story += [H1("1 · 用户登录交互")]
    story += [H3("注册  POST /api/v1/auth/register  →  AuthResponse")]
    story += [kvtable([["username", "string", "是", "3–32 位字母/数字/下划线"],
                       ["password", "string", "是", "6–128 位"]])]
    story += [code('200  {"id": 7, "username": "alice", "token": "eyJ..."}\n409  {"detail": "用户名已存在"}')]
    story += [H3("登录  POST /api/v1/auth/login  →  AuthResponse")]
    story += [code('req  {"username": "alice", "password": "secret123"}\n200  {"id": 7, "username": "alice", "token": "eyJ..."}\n401  {"detail": "用户名或密码错误"}')]
    story += [H3("当前用户  GET /api/v1/auth/me  →  UserOut")]
    story += [code('{"id": 7, "username": "alice", "created_at": "2026-06-24T..."}')]
    story += [H3("会话（承载多轮历史）")]
    story += [two_col([
        ["GET /api/v1/sessions", "SessionOut[]　我的会话列表（新→旧）"],
        ["POST /api/v1/sessions", "SessionOut　建会话，body {title?}"],
        ["GET /api/v1/sessions/{id}", "SessionDetail　会话 + 完整消息历史"],
        ["PATCH /api/v1/sessions/{id}", "RenameResponse　改标题"],
        ["DELETE /api/v1/sessions/{id}", "OkResponse　删除"],
        ["POST /api/v1/sessions/{id}/summarize-title", "RenameResponse　LLM 重生成标题"],
    ])]
    story += [Spacer(1, 3*mm), code('SessionOut  {id, title, created_at, updated_at, msg_count}\n'
                                    'SessionDetail = SessionOut + messages: MessageOut[]\n'
                                    'MessageOut   {id, role, content, meta, created_at}')]

    # ── 2. 用户偏好 ──
    story += [H1("2 · 用户偏好（画像 + 检索/排序配置）")]
    story += [Paragraph("v2 关键：检索模式 / rerank / 文献类型三配置整合到此，推荐时内部读取注入，客户端无需每次传。", BODY)]
    story += [two_col([
        ["GET /api/v1/users/me/personalization", "PersonalizationDetailResponse"],
        ["PUT /api/v1/users/me/personalization", "ProfileResponse（部分更新）"],
        ["POST /api/v1/users/me/personalization/summarize?apply=true", "SummarizeProfileResponse"],
    ])]
    story += [H3("GET 响应 PersonalizationDetailResponse")]
    story += [code('{ "profile": {...}, "config": {...},\n  "defaults": {...},   // 默认值\n  "fields":  {...}    // 表单元数据（label/type/options）}')]
    story += [H3("PUT 请求（部分更新，未传保持原值）")]
    story += [code('req  {"config": {"retrieval_mode": "hybrid", "enable_rerank": false},\n       "profile": {"preferred_collection": "journal"}}\n'
                   '200  {"profile": {...}, "config": {...}}')]
    story += [H3("profile 字段")]
    story += [kvtable([
        ["research_interests / preferred_topics / preferred_methods / preferred_domains / preferred_venues / negative_preferences", "string[]", "—", "兴趣/主题/方法/领域/来源/排除项"],
        ["preferred_collection", "enum", "—", "*文献类型 journal|conference|thesis|report|patent|standard|techupdates（全程锁定）"],
        ["preferred_year_range", "{from,to}", "—", "偏好年份区间"],
        ["language", "enum", "—", "zh|en|both"],
        ["recommend_style", "enum", "—", "brief|standard|detailed"],
    ], widths=(60*mm, 18*mm, 12*mm, 78*mm))]
    story += [H3("config 字段")]
    story += [kvtable([
        ["use_dialogue_history / use_user_profile / query_rewrite", "bool", "—", "多轮/画像/改写开关"],
        ["preference_weight / relevance_weight / diversity_weight / freshness_weight", "float 0–1", "—", "排序权重"],
        ["retrieval_mode", "enum", "—", "*检索模式 keyword(BM25)|semantic|hybrid；空=自动"],
        ["enable_rerank", "bool", "—", "*召回后是否 rerank（+~7s/查询）"],
        ["deduplicate_by_doc_id / max_chunks_per_doc", "bool / int", "—", "去重聚合"],
        ["generate_recommend_reason / reason_granularity", "bool / enum", "—", "推荐理由开关与粒度"],
    ], widths=(64*mm, 22*mm, 12*mm, 70*mm))]

    # ── 3. 推荐查询 ──
    story += [H1("3 · 推荐 / 查询（SSE 流式）")]
    story += [Paragraph("POST /api/v1/recommend  →  text/event-stream（stream=true，默认）/ RecommendResponse（stream=false）", BODY)]
    story += [H3("请求（v2 精简）")]
    story += [kvtable([
        ["query", "string", "—", "主题，≤2000 字；空则按偏好画像推荐"],
        ["session_id", "string", "—", "传入则计入会话历史并注入画像/多轮上下文"],
        ["stream", "bool", "—", "默认 true"],
        ["top_n", "int", "—", "最终推荐篇数 1–30，默认 10"],
    ])]
    story += [Paragraph('v2 已移除（改由偏好读取，勿传）：collection / retrieval_mode / enable_rerank / year_filter / top_k / model_name。'
                       '匿名调用（不带 token）可用，但不持久化、不注入个性化。', SMALL)]
    story += [H3("非流式响应（stream=false）")]
    story += [code('{"status": "success", "answer": "已推荐论文：\\n- ...", "session_id": "d296..."}')]

    story += [H3("SSE 事件流（完整推理工具调用链，前端可直接渲染）")]
    story += [code('session_start → [ status(query_gen) → thinking* → tool_executing → tool_result\n'
                   '               → status(filter) → thinking* → filtered_papers ]×N → done\n'
                   '每行: data: <json>\\n\\n   结束: data: [DONE]\\n\\n')]
    story += [kvtable([
        ["session_start", "—", "session_id（会话开始）"],
        ["status", "phase·round·content", "阶段进度（“第2轮检索中…”）"],
        ["thinking", "content(增量)", "LLM 推理文本（检索策略/筛选理由），流式拼接"],
        ["tool_executing", "tool·args", "工具调用入参：queries/keywords/collection"],
        ["tool_result", "tool·output·returncode", "工具返回：命中论文摘要"],
        ["filtered_papers", "round·papers[]·evaluation", "本轮筛选+重排序结果"],
        ["done", "submission·exit_status", "结束"],
        ["error", "message", "流内错误"],
    ], widths=(34*mm, 36*mm, 98*mm))]
    story += [H3("filtered_papers.papers[]（已按相关度降序；前端 doc_id 去重）")]
    story += [code('{ "doc_id": "HY_A25D...", "title": "...", "authors": ["..."],\n'
                   '  "year": 2022, "source": "实验技术与管理", "abstract": "...", "score": 0.71 }')]
    story += [H3("filtered_papers.evaluation")]
    story += [code('{ "good": true, "sufficient": false,\n  "reason": "应用领域=土木工程；方法=智能体。已覆盖结构健康监测角度。" }')]
    story += [Paragraph("sufficient=true 时本轮后提前结束；否则继续下一轮（最多 6 轮）。前端渲染建议：每轮折叠块 = thinking→tool_executing→tool_result→filtered_papers。", SMALL)]

    # ── 4. 迁移要点 ──
    story += [H1("4 · v1 → v2 迁移要点")]
    story += [two_col([
        ["响应契约", "多数裸 dict、无 response_model → 全部声明 response_model"],
        ["会话归属校验", "各端点重复 inline → 统一 _own_session"],
        ["422 校验错误", "{detail:[…]} 数组 → 归一 {detail:中文} + errors"],
        ["检索三配置", "在 recommend 请求体 → 移到 PUT /personalization"],
        ["recommend 请求体", "7+ 字段 → 仅 query/session_id/stream/top_n"],
        ["文献类型偏好", "“首轮优先”常被轮换压制 → 全程锁定 collection"],
        ["filter 兜底", "判空按分数硬塞（曾引入垃圾）→ 去除，判空即跳过"],
        ["filter 判定", "标题严格 AND → 应用领域严格 + 方法宽松排序，看标题+摘要"],
    ], widths=(40*mm, 128*mm))]

    doc.build(story)
    print(f"是 已生成: {OUT}  ({OUT.stat().st_size//1024} KB)")


if __name__ == "__main__":
    build()
