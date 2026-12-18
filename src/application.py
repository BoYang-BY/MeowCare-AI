"""MeowCare AI - Standalone Application Module."""

from __future__ import annotations

import json
import copy
import uuid
import time
import html
import math
from pathlib import Path
from datetime import datetime, date
from zoneinfo import ZoneInfo
from urllib.parse import urlparse

import pandas as pd
import gradio as gr
import plotly.graph_objects as go

import adaptive_agent

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TAIPEI_TZ = ZoneInfo("Asia/Taipei")

CONFIG = json.loads(
    (PROJECT_ROOT / "config/config.json").read_text(encoding="utf-8")
)

DATA_POLICY = json.loads(
    (PROJECT_ROOT / "config/data_policy.json").read_text(encoding="utf-8")
)

REFERENCE_DATE = date.fromisoformat(DATA_POLICY["reference_date"])

APP_CAT_PROFILES = json.loads(
    (PROJECT_ROOT / "data/structured/cats.json").read_text(encoding="utf-8")
)

APP_DRINKING_EVENTS = json.loads(
    (PROJECT_ROOT / "data/structured/drinking_events.json").read_text(
        encoding="utf-8"
    )
)

APP_CATS_DF = pd.DataFrame(APP_CAT_PROFILES)
APP_DRINKING_EVENTS_DF = pd.DataFrame(APP_DRINKING_EVENTS)

APP_DATA_SUMMARY = {
    "cat_count": len(APP_CAT_PROFILES),
    "drinking_event_count": len(APP_DRINKING_EVENTS),
    "simulation_days": 30,
    "reference_date": str(REFERENCE_DATE),
    "is_simulated": True,
    "water_volume_available": False
}

import uuid
import html
import math
from urllib.parse import urlparse

APP_VERSION = "1.0.0"

ADAPTER_VERSION = "1.0.0"

APP_CONFIG = {
    "title": "MeowCare AI",
    "subtitle": "Intelligent Feline Care Workspace",
    "version": APP_VERSION,
    "agent_version": adaptive_agent.__version__,
    "language": "zh-TW",
    "max_history_turns": 6,
    "max_input_length": 2000,
    "reference_date": str(REFERENCE_DATE),
    "is_simulated": True,
    "water_volume_available": False,
    "clinical_diagnosis_supported": False,
    "theme": {
        "primary": "#52796F",
        "secondary": "#84A98C",
        "background": "#F7F8F4",
        "surface": "#FFFFFF",
        "text": "#35453E",
        "muted": "#78857E",
        "warning": "#B77932",
        "danger": "#B85C5C"
    }
}

APP_NOTICE = (
    "本系統使用模擬飲水資料進行展示。"
    "飲水時長不等於實際飲水量，"
    "照護資訊不能取代專業獸醫診斷。"
)

WELCOME_MESSAGE = (
    "嗨！我是 **MeowCare AI** 🐾\n\n"
    "我可以協助你查詢貓咪照護知識、"
    "分析飲水紀錄、比較不同期間的飲水行為，"
    "也能為你生成互動式趨勢圖。\n\n"
    "你可以直接提出問題，或選擇下方的探索範例。"
)

ROUTE_LABELS = {
    "general_chat": "一般對話",
    "knowledge_query": "照護知識查詢",
    "data_analysis": "飲水資料分析",
    "hybrid_query": "混合智慧分析",
    "clarification": "需求釐清",
    "unknown": "尚未分類"
}

STATUS_LABELS = {
    "idle": "等待提問",
    "success": "處理完成",
    "partial_success": "部分完成",
    "clarification_required": "需要補充資訊",
    "service_unavailable": "AI 服務暫時無法使用",
    "router_error": "任務路由異常",
    "planning_failed": "工具規劃失敗",
    "execution_failed": "工具執行失敗",
    "execution_error": "工具執行異常",
    "workflow_error": "工作流程異常",
    "validation_failed": "回答未通過品質驗證",
    "validation_error": "品質驗證異常",
    "answer_failed": "回答生成失敗",
    "error": "系統處理異常"
}

NODE_LABELS = {
    "understand_query": "問題理解與任務路由",
    "general_chat": "一般對話處理",
    "clarification": "需求釐清",
    "plan_tools": "工具選擇與規劃",
    "execute_tools": "工具執行",
    "collect_evidence": "證據蒐集",
    "handle_error": "異常處理",
    "finalize_state": "工作狀態整合",
    "synthesize_answer": "回答生成"
}

TOOL_LABELS = {
    "list_cats": "列出貓咪",
    "get_cat_profile": "查詢貓咪基本資料",
    "get_drinking_records": "查詢飲水紀錄",
    "calculate_statistics": "飲水統計分析",
    "compare_periods": "飲水期間比較",
    "generate_trend_chart": "飲水趨勢圖生成",
    "search_knowledge": "進階照護知識檢索"
}

QUALITY_LABELS = {
    "PASS": "品質驗證通過",
    "WARNING": "回答包含限制或待確認資訊",
    "FAIL": "品質驗證未通過",
    "SKIPPED": "本次任務不適用品質驗證",
    "NOT_RUN": "尚未執行品質驗證"
}

ERROR_STATUSES = {
    "service_unavailable",
    "router_error",
    "planning_failed",
    "execution_failed",
    "execution_error",
    "workflow_error",
    "validation_failed",
    "validation_error",
    "answer_failed",
    "error"
}

def create_application_state():
    """建立獨立的使用者對話狀態。"""

    return {
        "session_id": str(uuid.uuid4()),
        "created_at": datetime.now(TAIPEI_TZ).isoformat(),
        "history": [],
        "turn_count": 0,
        "last_response": None,
        "status": "idle"
    }

def validate_user_input(message):
    """驗證使用者輸入。"""

    if not isinstance(message, str):
        return False, "請輸入文字問題。"

    message = message.strip()

    if not message:
        return False, "請先輸入想詢問的問題。"

    if len(message) > APP_CONFIG["max_input_length"]:
        return False, "問題過長，請縮短後重新送出。"

    return True, message

def get_agent_history(session_state):
    """取得最近六輪對話，提供 Agent 上下文。"""

    history = session_state.get("history", [])

    valid_messages = [
        {
            "role": item["role"],
            "content": item["content"]
        }
        for item in history
        if isinstance(item, dict)
        and item.get("role") in ["user", "assistant"]
        and isinstance(item.get("content"), str)
    ]

    return valid_messages[
        -APP_CONFIG["max_history_turns"] * 2:
    ]

def update_application_state(
    session_state,
    query,
    response
):
    """更新對話狀態，不直接修改原始 State。"""

    new_state = copy.deepcopy(session_state)

    new_state["history"].extend([
        {
            "role": "user",
            "content": query
        },
        {
            "role": "assistant",
            "content": response["answer"]
        }
    ])

    new_state["history"] = new_state["history"][
        -APP_CONFIG["max_history_turns"] * 2:
    ]

    new_state["turn_count"] += 1
    new_state["status"] = response["status"]

    # 不將大型圖表或完整後端證據存入對話歷史。
    new_state["last_response"] = {
        "route": response["route"],
        "status": response["status"],
        "quality": response["quality"]["decision"],
        "execution_time_sec":
            response["execution_time_sec"]
    }

    return new_state

def safe_dict(value):
    return value if isinstance(value, dict) else {}

def safe_list(value):
    return value if isinstance(value, list) else []

def safe_text(value, default=""):
    if value is None:
        return default
    return str(value)

def safe_seconds(value):

    try:
        number = float(value)

        if math.isfinite(number):
            return round(max(number, 0), 4)

    except (TypeError, ValueError):
        pass

    return 0.0

def safe_source_url(value):

    if not isinstance(value, str):
        return ""

    try:
        parsed = urlparse(value)

        if parsed.scheme in ["http", "https"] and parsed.netloc:
            return value

    except ValueError:
        pass

    return ""

def format_node_trace(node_trace):

    rows = []

    for item in safe_list(node_trace):

        if not isinstance(item, dict):
            continue

        node = safe_text(item.get("node"), "unknown")

        rows.append({
            "sequence": len(rows) + 1,
            "node": node,
            "label": NODE_LABELS.get(node, node),
            "status": safe_text(
                item.get("status"), "unknown"
            ),
            "execution_time_sec": safe_seconds(
                item.get("execution_time_sec")
            )
        })

    return rows

def format_tool_trace(execution_trace):

    rows = []

    for item in safe_list(execution_trace):

        if not isinstance(item, dict):
            continue

        tool_name = safe_text(
            item.get("tool_name"), "unknown"
        )

        rows.append({
            "sequence": len(rows) + 1,
            "tool_name": tool_name,
            "label": TOOL_LABELS.get(
                tool_name, tool_name
            ),
            "status": safe_text(
                item.get("status"), "unknown"
            ),
            "execution_time_sec": safe_seconds(
                item.get("execution_time_sec")
            )
        })

    return rows

def format_answer_sources(sources):

    formatted_sources = []

    for source in safe_list(sources):

        if not isinstance(source, dict):
            continue

        evidence_id = safe_text(
            source.get(
                "evidence_id",
                source.get("citation_id", source.get("id"))
            )
        )

        evidence_type = safe_text(
            source.get("evidence_type")
        )

        is_data = (
            evidence_id.startswith("D")
            or evidence_type == "structured_data"
            or source.get("is_simulated") is True
        )

        formatted_sources.append({
            "evidence_id": evidence_id,
            "type": (
                "structured_data"
                if is_data else "knowledge"
            ),
            "type_label": (
                "結構化模擬資料"
                if is_data else "照護知識來源"
            ),
            "title": safe_text(
                source.get("title"),
                "未命名來源"
            ),
            "source": safe_text(
                source.get("source"),
                "MeowCare"
            ),
            "source_url": safe_source_url(
                source.get("source_url")
            ),
            "doc_id": safe_text(
                source.get("doc_id")
            ),
            "chunk_id": safe_text(
                source.get("chunk_id")
            ),
            "review_required": not is_data
        })

    return formatted_sources

def extract_application_charts(artifacts):

    charts = []
    warnings = []

    def walk_artifacts(value):

        if isinstance(value, list):

            for item in value:
                walk_artifacts(item)

        elif isinstance(value, dict):

            if "chart_json" in value:

                try:

                    chart_json = value["chart_json"]

                    if isinstance(chart_json, str):
                        figure = plotly.io.from_json(
                            chart_json
                        )

                    elif isinstance(chart_json, dict):
                        figure = go.Figure(chart_json)

                    else:
                        raise ValueError(
                            "Unsupported chart format."
                        )

                    if not figure.data:
                        raise ValueError(
                            "Chart has no data."
                        )

                    charts.append({
                        "figure": figure,
                        "cat_name": safe_text(
                            value.get("cat_name")
                        ),
                        "start_date": safe_text(
                            value.get("start_date")
                        ),
                        "end_date": safe_text(
                            value.get("end_date")
                        )
                    })

                except Exception:

                    warnings.append(
                        "部分圖表無法正常還原。"
                    )

                return

            for item in value.values():

                if isinstance(item, (dict, list)):
                    walk_artifacts(item)

    walk_artifacts(artifacts)

    return charts, warnings

def format_quality_validation(quality_validation):

    quality = safe_dict(quality_validation)

    decision = safe_text(
        quality.get("decision"), "NOT_RUN"
    ).upper()

    if decision not in QUALITY_LABELS:
        decision = "NOT_RUN"

    issues = []

    for item in safe_list(quality.get("issues")):

        if isinstance(item, dict):

            issues.append({
                "severity": safe_text(
                    item.get("severity"), "info"
                ),
                "code": safe_text(
                    item.get("code")
                ),
                "message": safe_text(
                    item.get(
                        "message",
                        item.get("description")
                    )
                )
            })

        elif isinstance(item, str):

            issues.append({
                "severity": "info",
                "code": "",
                "message": item
            })

    return {
        "decision": decision,
        "label": QUALITY_LABELS[decision],
        "issues": issues,
        "semantic_support_verified": False
    }

def adapt_agent_response(agent_state):
    """將後端 Agent State 轉為統一的應用格式。"""

    state = safe_dict(agent_state)

    route = safe_text(
        state.get("route"), "unknown"
    )

    status = safe_text(
        state.get("status"), "error"
    )

    answer = safe_text(
        state.get("answer")
    ).strip()

    if not answer:

        answer = (
            "目前無法完成這次回答，"
            "請稍後重新嘗試。"
        )

        if status in ["success", "partial_success"]:
            status = "error"

    # 優先判斷狀態，而非 Router 的預設 route。
    # 避免將服務異常錯誤顯示成需求釐清。

    if status in ERROR_STATUSES:

        route_label = "異常處理"

    else:

        route_label = ROUTE_LABELS.get(
            route, "尚未分類"
        )

    node_trace = format_node_trace(
        state.get("node_trace")
    )

    tool_trace = format_tool_trace(
        state.get("execution_trace")
    )

    quality = format_quality_validation(
        state.get("quality_validation")
    )

    sources = format_answer_sources(
        state.get("sources")
    )

    citations = safe_list(
        state.get("citations")
    )

    charts, warnings = extract_application_charts(
        state.get("artifacts")
    )

    # 未通過驗證的回答，不展示可能造成誤解的證據與圖表。
    if (
        status in ERROR_STATUSES
        or quality["decision"] == "FAIL"
    ):

        sources = []
        citations = []
        charts = []

        if quality["decision"] == "FAIL":

            status = "validation_failed"
            route_label = "異常處理"

            answer = (
                "本次回答未通過品質驗證，"
                "為避免提供不正確的資訊，"
                "系統暫時不顯示分析結果。"
                "請重新描述問題後再試一次。"
            )

    return {
        "answer": answer,
        "route": route,
        "route_label": route_label,
        "status": status,
        "status_label": STATUS_LABELS.get(
            status, "其他處理狀態"
        ),
        "node_trace": node_trace,
        "tool_trace": tool_trace,
        "sources": sources,
        "citations": citations,
        "charts": charts,
        "chart_warnings": warnings,
        "quality": quality,
        "execution_time_sec": safe_seconds(
            state.get("total_time_sec")
        ),
        "reference_date": str(REFERENCE_DATE),
        "is_simulated": True,
        "notice": APP_NOTICE,
        "metrics": {
            "node_count": len(node_trace),
            "tool_count": len(tool_trace),
            "source_count": len(sources),
            "chart_count": len(charts)
        }
    }

def create_application_error_response():

    return adapt_agent_response({
        "status": "error",
        "route": "unknown",
        "answer": (
            "系統目前遇到處理異常，"
            "請稍後重新嘗試。"
        )
    })

DEMO_QUESTIONS = [
    {
        "id": "D01",
        "label": "多貓家庭照護",
        "category": "Knowledge",
        "query": "我家有三隻貓，水碗應該怎麼安排？"
    },
    {
        "id": "D02",
        "label": "咪咪飲水統計",
        "category": "Data Analysis",
        "query": "咪咪最近七天喝水幾次？總飲水時長是多少？"
    },
    {
        "id": "D03",
        "label": "橘橘飲水變化",
        "category": "Hybrid Agent",
        "query": (
            "比較橘橘最近兩週與前兩週的飲水狀況，"
            "並提供照護建議。"
        )
    },
    {
        "id": "D04",
        "label": "小白飲水趨勢",
        "category": "Visualization",
        "query": "幫我畫出小白最近30天的飲水趨勢圖。"
    },
    {
        "id": "D05",
        "label": "認識我的貓咪",
        "category": "Cat Profiles",
        "query": "目前系統中有哪些貓咪？"
    },
    {
        "id": "D06",
        "label": "飲水資料限制",
        "category": "Safety",
        "query": "可以根據飲水時長知道貓咪喝了多少毫升嗎？"
    }
]

UI_VERSION = "1.0.0"

MEOWCARE_THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.teal,
    secondary_hue=gr.themes.colors.stone,
    neutral_hue=gr.themes.colors.stone,
    radius_size=gr.themes.sizes.radius_lg,
    font=[
        "Noto Sans TC",
        "Inter",
        "Arial",
        "sans-serif"
    ]
).set(
    body_background_fill="#F7F8F4",
    body_text_color="#35453E",
    block_background_fill="#FFFFFF",
    block_border_color="#DFE6DD",
    block_label_text_color="#52796F",
    block_title_text_color="#35453E",
    button_primary_background_fill="#52796F",
    button_primary_background_fill_hover="#41665D",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#EDF2EC",
    button_secondary_text_color="#35453E"
)

MEOWCARE_CSS = """
.gradio-container {
    max-width: 1440px !important;
    margin: 0 auto !important;
    padding: 24px !important;
}

#meowcare-header {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}

.mc-header {
    background: linear-gradient(
        125deg, #355B50, #52796F
    );
    border-radius: 22px;
    padding: 28px 32px;
    color: #FFFFFF;
    margin-bottom: 12px;
}

.mc-header-top {
    display: flex;
    align-items: center;
    gap: 16px;
}

.mc-logo {
    width: 60px;
    height: 60px;
    background: rgba(255,255,255,0.15);
    border-radius: 18px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.mc-brand h1 {
    color: #FFFFFF !important;
    font-size: 34px !important;
    font-weight: 750 !important;
    letter-spacing: -1px;
    margin: 0 !important;
}

.mc-brand p {
    color: #DDEAE0;
    font-size: 13px;
    margin: 4px 0 0;
    letter-spacing: 1px;
}

.mc-tagline {
    margin: 18px 0 12px;
    font-size: 16px;
    color: #F1F6EF;
}

.mc-header-meta {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
}

.mc-pill {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.18);
    padding: 6px 11px;
    border-radius: 20px;
    font-size: 11px;
    color: #FFFFFF;
}

.mc-section-title {
    font-size: 17px;
    font-weight: 700;
    color: #35453E;
    margin: 8px 0;
}

.mc-section-caption {
    font-size: 12px;
    color: #78857E;
    margin-bottom: 10px;
}

.mc-cat-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
}

.mc-cat-card {
    background: #FFFFFF;
    border: 1px solid #DFE6DD;
    border-radius: 18px;
    padding: 18px;
    display: flex;
    align-items: center;
    gap: 15px;
}

.mc-cat-avatar {
    width: 72px;
    height: 72px;
    flex-shrink: 0;
    border-radius: 20px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.mc-cat-name {
    font-size: 20px;
    font-weight: 700;
    color: #35453E;
}

.mc-cat-id {
    font-size: 10px;
    color: #89968E;
    letter-spacing: 1px;
}

.mc-cat-detail {
    font-size: 12px;
    color: #64756B;
    margin-top: 4px;
}

.mc-panel {
    background: #FFFFFF;
    border: 1px solid #DFE6DD;
    border-radius: 18px;
    padding: 16px;
    margin-bottom: 8px;
}

.mc-panel-title {
    color: #35453E;
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 5px;
}

.mc-panel-caption {
    font-size: 11px;
    color: #78857E;
    margin-bottom: 12px;
}

.mc-metric-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
}

.mc-metric {
    background: #F3F6F0;
    border-radius: 12px;
    padding: 12px;
}

.mc-metric-label {
    font-size: 11px;
    color: #78857E;
}

.mc-metric-value {
    font-size: 22px;
    font-weight: 700;
    color: #52796F;
    margin-top: 4px;
}

.mc-status {
    padding: 10px 12px;
    border-radius: 10px;
    background: #EDF2EC;
    color: #52796F;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 12px;
}

.mc-status-error {
    background: #FAEDEC;
    color: #A34F4F;
}

.mc-status-warning {
    background: #FBF2E3;
    color: #9A672F;
}

.mc-trace-item {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 10px 0;
    border-bottom: 1px solid #EDF0EB;
}

.mc-trace-item:last-child {
    border-bottom: none;
}

.mc-trace-number {
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: #E8EFE5;
    color: #52796F;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 11px;
    flex-shrink: 0;
}

.mc-trace-label {
    font-size: 13px;
    font-weight: 600;
    color: #35453E;
}

.mc-trace-meta {
    font-size: 10px;
    color: #78857E;
    margin-top: 3px;
    overflow-wrap: anywhere;
}

.mc-source {
    background: #F7F9F5;
    border: 1px solid #E4EAE1;
    border-radius: 12px;
    padding: 12px;
    margin-top: 8px;
    overflow-wrap: anywhere;
}

.mc-source-id {
    display: inline-block;
    background: #52796F;
    color: #FFFFFF;
    border-radius: 5px;
    padding: 3px 6px;
    font-size: 10px;
    margin-right: 5px;
}

.mc-source-title {
    font-size: 13px;
    font-weight: 600;
    color: #35453E;
}

.mc-source-meta {
    color: #78857E;
    font-size: 11px;
    margin-top: 5px;
}

.mc-empty {
    text-align: center;
    padding: 22px 10px;
    color: #89968E;
    font-size: 12px;
}

.mc-quality {
    border-radius: 12px;
    padding: 14px;
    font-size: 13px;
}

.mc-quality-pass {
    background: #E9F2E7;
    color: #426B49;
}

.mc-quality-warning {
    background: #FBF2E3;
    color: #9A672F;
}

.mc-quality-fail {
    background: #FAEDEC;
    color: #A34F4F;
}

.mc-quality-neutral {
    background: #F1F3EF;
    color: #78857E;
}

.mc-footer {
    border-top: 1px solid #DFE6DD;
    text-align: center;
    padding: 18px 10px;
    color: #78857E;
    font-size: 11px;
    line-height: 1.8;
}

.mc-demo-button button {
    font-size: 13px !important;
    min-height: 42px !important;
}

#meowcare-chatbot {
    border-radius: 16px !important;
}

@media (max-width: 800px) {
    .gradio-container {
        padding: 12px !important;
    }

    .mc-header {
        padding: 22px 18px;
    }

    .mc-brand h1 {
        font-size: 26px !important;
    }

    .mc-cat-grid {
        grid-template-columns: 1fr;
    }

    .mc-cat-card {
        padding: 12px;
    }

    .mc-cat-avatar {
        width: 55px;
        height: 55px;
    }
}
"""

def render_app_header():

    return f"""
    <div class="mc-header">
        <div class="mc-header-top">
            <div class="mc-logo">
                {PAW_LOGO_SVG}
            </div>
            <div class="mc-brand">
                <h1>MeowCare AI</h1>
                <p>INTELLIGENT FELINE CARE WORKSPACE</p>
            </div>
        </div>

        <div class="mc-tagline">
            讓每一次飲水，都成為理解牠的線索。
        </div>

        <div class="mc-header-meta">
            <span class="mc-pill">● Backend Ready</span>
            <span class="mc-pill">Advanced RAG</span>
            <span class="mc-pill">Adaptive Agent</span>
            <span class="mc-pill">DEMO MODE</span>
            <span class="mc-pill">
                Agent V{html.escape(adaptive_agent.__version__)}
            </span>
        </div>
    </div>
    """

def render_cat_avatar(cat_id):

    visual = CAT_VISUAL_CONFIG.get(
        cat_id,
        {
            "background": "#E8EFE5",
            "fur": "#A4B69C"
        }
    )

    fur = visual["fur"]

    return f"""
    <svg width="56" height="56"
         viewBox="0 0 64 64"
         xmlns="http://www.w3.org/2000/svg">

        <path d="M14 28 L13 9 L28 21
                 Q32 19 36 21
                 L51 9 L50 28
                 Q58 51 32 54
                 Q6 51 14 28Z"
              fill="{fur}"/>

        <path d="M17 16 L24 23 L17 25Z"
              fill="#E9B8B0"/>

        <path d="M47 16 L40 23 L47 25Z"
              fill="#E9B8B0"/>

        <circle cx="24" cy="34" r="2.4"
                fill="#35453E"/>

        <circle cx="40" cy="34" r="2.4"
                fill="#35453E"/>

        <path d="M29 40 L35 40 L32 43Z"
              fill="#B97C78"/>

        <path d="M32 43 Q27 48 24 44
                 M32 43 Q37 48 40 44"
              fill="none"
              stroke="#35453E"
              stroke-width="1.3"
              stroke-linecap="round"/>

        <path d="M20 40 L7 37
                 M20 44 L7 46
                 M44 40 L57 37
                 M44 44 L57 46"
              stroke="#68776D"
              stroke-width="1.1"
              stroke-linecap="round"/>
    </svg>
    """

def render_cat_profile_cards():

    cards = []

    for cat in APP_CAT_PROFILES:

        cat_id = safe_text(cat.get("cat_id"))

        name = html.escape(
            safe_text(cat.get("name"))
        )

        age = html.escape(
            safe_text(cat.get("age_years"))
        )

        weight = html.escape(
            safe_text(cat.get("weight_kg"))
        )

        diet = html.escape(
            DIET_LABELS.get(
                cat.get("diet_type"),
                safe_text(cat.get("diet_type"))
            )
        )

        sex = html.escape(
            SEX_LABELS.get(
                cat.get("sex"),
                safe_text(cat.get("sex"))
            )
        )

        visual = CAT_VISUAL_CONFIG.get(
            cat_id,
            {"background": "#E8EFE5"}
        )

        cards.append(f"""
        <div class="mc-cat-card">
            <div class="mc-cat-avatar"
                 style="background:{visual['background']}">
                {render_cat_avatar(cat_id)}
            </div>

            <div>
                <div class="mc-cat-id">
                    {html.escape(cat_id)}
                </div>

                <div class="mc-cat-name">
                    {name}
                </div>

                <div class="mc-cat-detail">
                    {age} 歲 · {weight} kg
                </div>

                <div class="mc-cat-detail">
                    {sex}貓 · {diet}
                </div>
            </div>
        </div>
        """)

    return f"""
    <div class="mc-section-title">
        我的貓咪 My Cats
    </div>

    <div class="mc-section-caption">
        {APP_DATA_SUMMARY['cat_count']} 隻貓咪 ·
        {APP_DATA_SUMMARY['drinking_event_count']} 筆模擬飲水事件 ·
        資料基準日 {REFERENCE_DATE}
    </div>

    <div class="mc-cat-grid">
        {''.join(cards)}
    </div>
    """

def render_panel(title, caption, content):

    return f"""
    <div class="mc-panel">
        <div class="mc-panel-title">
            {html.escape(title)}
        </div>

        <div class="mc-panel-caption">
            {html.escape(caption)}
        </div>

        {content}
    </div>
    """

def render_empty_message(message):

    return (
        '<div class="mc-empty">'
        + html.escape(message)
        + '</div>'
    )

def render_agent_monitor(response=None):

    if response is None:

        status_label = "等待使用者提問"
        route_label = "尚未分類"
        status_class = ""
        metrics = {
            "node_count": "—",
            "tool_count": "—",
            "source_count": "—"
        }
        elapsed = "—"

    else:

        status = response["status"]
        status_label = response["status_label"]
        route_label = response["route_label"]
        metrics = response["metrics"]

        elapsed = (
            f"{response['execution_time_sec']:.2f}s"
        )

        status_class = (
            "mc-status-error"
            if status in ERROR_STATUSES
            else "mc-status-warning"
            if status in [
                "partial_success",
                "clarification_required"
            ]
            else ""
        )

    metric_items = [
        ("執行節點", metrics["node_count"]),
        ("工具呼叫", metrics["tool_count"]),
        ("引用來源", metrics["source_count"]),
        ("處理時間", elapsed)
    ]

    metric_html = "".join(
        f"""
        <div class="mc-metric">
            <div class="mc-metric-label">
                {html.escape(label)}
            </div>
            <div class="mc-metric-value">
                {html.escape(str(value))}
            </div>
        </div>
        """
        for label, value in metric_items
    )

    content = f"""
    <div class="mc-status {status_class}">
        {html.escape(status_label)}
    </div>

    <div class="mc-panel-caption">
        任務類型：{html.escape(route_label)}
    </div>

    <div class="mc-metric-grid">
        {metric_html}
    </div>
    """

    return render_panel(
        "Agent Monitor",
        "智慧代理執行狀態",
        content
    )

def render_execution_trace(response=None):

    nodes = (
        response["node_trace"]
        if response else []
    )

    tools = (
        response["tool_trace"]
        if response else []
    )

    if not nodes and not tools:

        return render_panel(
            "Execution Trace",
            "工作流程與工具執行紀錄",
            render_empty_message("尚無執行紀錄")
        )

    def render_trace_item(item, prefix):

        return f"""
        <div class="mc-trace-item">
            <div class="mc-trace-number">
                {prefix}{item['sequence']}
            </div>

            <div>
                <div class="mc-trace-label">
                    {html.escape(item['label'])}
                </div>

                <div class="mc-trace-meta">
                    {html.escape(item['status'])}
                    · {item['execution_time_sec']:.4f}s
                </div>
            </div>
        </div>
        """

    node_html = "".join(
        render_trace_item(item, "")
        for item in nodes
    )

    tool_html = "".join(
        render_trace_item(item, "T")
        for item in tools
    )

    content = node_html

    if tools:

        content += """
        <div class="mc-section-caption"
             style="margin-top:14px">
            Tool Execution
        </div>
        """

        content += tool_html

    return render_panel(
        "Execution Trace",
        "實際執行紀錄，非模型內部思考過程",
        content
    )

def render_evidence_sources(response=None):

    sources = (
        response["sources"]
        if response else []
    )

    if not sources:

        return render_panel(
            "Evidence & Sources",
            "回答引用與證據來源",
            render_empty_message("尚無引用來源")
        )

    source_cards = []

    for source in sources:

        source_url = safe_source_url(
            source.get("source_url")
        )

        link_html = ""

        if source_url:

            escaped_url = html.escape(
                source_url,
                quote=True
            )

            link_html = f"""
            <div class="mc-source-meta">
                <a href="{escaped_url}"
                   target="_blank"
                   rel="noopener noreferrer">
                    查看原始來源 ↗
                </a>
            </div>
            """

        review_notice = (
            "來源摘要仍需人工查證"
            if source["review_required"]
            else "MeowCare 模擬資料"
        )

        source_cards.append(f"""
        <div class="mc-source">

            <span class="mc-source-id">
                {html.escape(source['evidence_id'])}
            </span>

            <span class="mc-source-title">
                {html.escape(source['title'])}
            </span>

            <div class="mc-source-meta">
                {html.escape(source['type_label'])}
            </div>

            <div class="mc-source-meta">
                {html.escape(source['source'])}
            </div>

            <div class="mc-source-meta">
                {html.escape(review_notice)}
            </div>

            {link_html}
        </div>
        """)

    return render_panel(
        "Evidence & Sources",
        f"本次回答共引用 {len(sources)} 項來源",
        "".join(source_cards)
    )

def render_quality_panel(response=None):

    if response is None:

        decision = "NOT_RUN"
        label = "等待回答生成"
        issues = []

    else:

        quality = response["quality"]
        decision = quality["decision"]
        label = quality["label"]
        issues = quality["issues"]

    quality_class = {
        "PASS": "mc-quality-pass",
        "WARNING": "mc-quality-warning",
        "FAIL": "mc-quality-fail"
    }.get(
        decision,
        "mc-quality-neutral"
    )

    issues_html = "".join(
        f"""
        <div class="mc-source-meta">
            · {html.escape(item['message'])}
        </div>
        """
        for item in issues
    )

    content = f"""
    <div class="mc-quality {quality_class}">
        <strong>{html.escape(decision)}</strong>

        <div style="margin-top:5px">
            {html.escape(label)}
        </div>

        {issues_html}
    </div>

    <div class="mc-source-meta">
        規則式引用、數值與安全性驗證。
        不代表完整語意正確性保證。
    </div>
    """

    return render_panel(
        "Quality Check",
        "回答品質與安全性",
        content
    )

def style_application_chart(figure):

    if figure is None:
        return None

    styled = go.Figure(figure)

    styled.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={
            "family": "Noto Sans TC, Arial, sans-serif",
            "color": "#35453E"
        },
        margin={
            "l": 45,
            "r": 30,
            "t": 65,
            "b": 50
        },
        height=420,
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "font_color": "#35453E"
        },
        legend={
            "orientation": "h",
            "y": -0.18
        }
    )

    return styled

def render_chart_caption(response=None):

    if not response:

        return (
            "### Drinking Behavior Analytics\n"
            "當 Agent 生成飲水趨勢圖後，"
            "將於此顯示互動式分析圖表。"
        )

    charts = response["charts"]
    warnings = response["chart_warnings"]

    if not charts:

        message = "本次查詢未產生圖表。"

    else:

        message = (
            f"本次查詢共產生 {len(charts)} 張圖表。"
            "目前顯示第一張圖表。"
        )

    if warnings:

        message += "\n\n" + "\n".join(
            warnings
        )

    return (
        "### Drinking Behavior Analytics\n"
        + message
        + "\n\n*模擬飲水資料；飲水時長不等於實際飲水量。*"
    )

def render_app_footer():

    return f"""
    <div class="mc-footer">
        <strong>MeowCare AI</strong>
        · Application V{APP_VERSION}
        · Agent V{adaptive_agent.__version__}
        <br>

        Adaptive Advanced RAG × Intelligent Agent
        <br>

        本系統使用模擬資料進行展示。
        飲水時長不等於實際飲水量。
        <br>

        照護知識僅供一般參考，
        不能取代專業獸醫診斷。
    </div>
    """

def build_meowcare_ui():
    """
    建立 Gradio 介面元件。

    本函式只負責視覺配置，
    不綁定 Agent 執行事件，
    也不啟動 Gradio Server。
    """

    with gr.Blocks(
        theme=MEOWCARE_THEME,
        css=MEOWCARE_CSS,
        title="MeowCare AI",
        analytics_enabled=False
    ) as demo:

        # 每個 Gradio Session 獨立建立狀態
        session_state = gr.State(
            value=create_application_state
        )

        gr.HTML(
            render_app_header(),
            elem_id="meowcare-header"
        )

        gr.HTML(
            render_cat_profile_cards()
        )

        with gr.Row():

            # --------------------------------------
            # Left Column - AI Care Assistant
            # --------------------------------------

            with gr.Column(
                scale=7,
                min_width=320
            ):

                gr.Markdown(
                    "## AI 照護顧問\n"
                    "以自然語言探索貓咪照護與飲水資料。"
                )

                chatbot = gr.Chatbot(
                    value=[
                        {
                            "role": "assistant",
                            "content": WELCOME_MESSAGE
                        }
                    ],
                    type="messages",
                    height=480,
                    show_label=False,
                    sanitize_html=True,
                    elem_id="meowcare-chatbot"
                )

                gr.Markdown(
                    "### 快速探索 Quick Explore"
                )

                demo_buttons = []

                for start in range(
                    0,
                    len(DEMO_QUESTIONS),
                    3
                ):

                    with gr.Row():

                        for question in DEMO_QUESTIONS[
                            start:start + 3
                        ]:

                            button = gr.Button(
                                value=question["label"],
                                variant="secondary",
                                elem_classes=[
                                    "mc-demo-button"
                                ]
                            )

                            demo_buttons.append(
                                button
                            )

                with gr.Row():

                    message_input = gr.Textbox(
                        placeholder=(
                            "例如：橘橘最近的飲水狀況如何？"
                        ),
                        show_label=False,
                        lines=2,
                        max_lines=5,
                        scale=5
                    )

                    send_button = gr.Button(
                        "送出問題",
                        variant="primary",
                        scale=1
                    )

                with gr.Row():

                    clear_button = gr.Button(
                        "清除對話",
                        variant="secondary",
                        size="sm"
                    )

                    input_feedback = gr.Markdown(
                        ""
                    )

                gr.Markdown(
                    "*本系統使用模擬資料。"
                    "健康資訊不能取代獸醫診斷。*"
                )

            # --------------------------------------
            # Right Column - Agent Transparency
            # --------------------------------------

            with gr.Column(
                scale=4,
                min_width=280
            ):

                monitor_panel = gr.HTML(
                    render_agent_monitor()
                )

                with gr.Accordion(
                    "工作流程與工具執行",
                    open=True
                ):

                    trace_panel = gr.HTML(
                        render_execution_trace()
                    )

                with gr.Accordion(
                    "證據與引用來源",
                    open=True
                ):

                    evidence_panel = gr.HTML(
                        render_evidence_sources()
                    )

                quality_panel = gr.HTML(
                    render_quality_panel()
                )

        # ------------------------------------------
        # Analytics Section
        # ------------------------------------------

        with gr.Group():

            chart_caption = gr.Markdown(
                render_chart_caption()
            )

            chart_output = gr.Plot(
                value=None,
                show_label=False,
                visible=False
            )

        gr.HTML(
            render_app_footer()
        )

    components = {
        "session_state": session_state,
        "chatbot": chatbot,
        "message_input": message_input,
        "send_button": send_button,
        "clear_button": clear_button,
        "demo_buttons": demo_buttons,
        "input_feedback": input_feedback,
        "monitor_panel": monitor_panel,
        "trace_panel": trace_panel,
        "evidence_panel": evidence_panel,
        "quality_panel": quality_panel,
        "chart_caption": chart_caption,
        "chart_output": chart_output
    }

    return demo, components

EVENT_VERSION = "1.0.0"

EVENT_CONFIG = {
    "version": EVENT_VERSION,
    "max_history_turns": APP_CONFIG["max_history_turns"],
    "max_input_length": APP_CONFIG["max_input_length"],
    "concurrency_limit": 1,
    "queue_max_size": 16,
    "demo_button_auto_submit": True,
    "clear_chart_on_new_response": True,
    "live_tests_enabled": False
}

def create_welcome_history():

    return [
        {
            "role": "assistant",
            "content": WELCOME_MESSAGE
        }
    ]

def normalize_chat_history(history):

    normalized = []

    for item in safe_list(history):

        if not isinstance(item, dict):
            continue

        if (
            item.get("role") in ["user", "assistant"]
            and isinstance(item.get("content"), str)
        ):

            normalized.append({
                "role": item["role"],
                "content": item["content"]
            })

    return normalized

def prepare_session_state(session_state):

    if (
        isinstance(session_state, dict)
        and isinstance(
            session_state.get("history"), list
        )
        and "session_id" in session_state
        and "turn_count" in session_state
    ):

        return copy.deepcopy(session_state)

    return create_application_state()

def render_response_chart(response):

    charts = response.get("charts", [])

    if not charts:

        return gr.update(
            value=None,
            visible=False
        )

    try:

        figure = style_application_chart(
            charts[0]["figure"]
        )

        return gr.update(
            value=figure,
            visible=True
        )

    except Exception:

        return gr.update(
            value=None,
            visible=False
        )

def build_chat_event_output(
    session_state,
    chat_history,
    response,
    feedback=""
):
    """
    統一所有聊天事件的輸出順序。

    1. Session State
    2. Chatbot
    3. Message Input
    4. Input Feedback
    5. Agent Monitor
    6. Execution Trace
    7. Evidence & Sources
    8. Quality Check
    9. Chart Caption
    10. Chart Output
    """

    return (
        session_state,
        chat_history,
        "",
        feedback,
        render_agent_monitor(response),
        render_execution_trace(response),
        render_evidence_sources(response),
        render_quality_panel(response),
        render_chart_caption(response),
        render_response_chart(response)
    )

def build_invalid_input_output(
    session_state,
    chat_history,
    message,
    feedback
):
    """
    輸入無效時保留原本分析結果，
    不清除右側面板，也不呼叫 Agent。
    """

    return (
        session_state,
        chat_history,
        message if isinstance(message, str) else "",
        feedback,
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip()
    )

def handle_chat_submission(
    message,
    chat_history,
    session_state
):
    """
    接收使用者問題，執行正式 Agent，
    並同步更新所有 Gradio 元件。
    """

    session_state = prepare_session_state(
        session_state
    )

    chat_history = normalize_chat_history(
        chat_history
    )

    if not chat_history:
        chat_history = create_welcome_history()

    is_valid, validated_input = (
        validate_user_input(message)
    )

    # ----------------------------------------------
    # Invalid Input
    # ----------------------------------------------

    if not is_valid:

        return build_invalid_input_output(
            session_state,
            chat_history,
            message,
            validated_input
        )

    query = validated_input

    request_started_at = time.perf_counter()

    # ----------------------------------------------
    # Execute Official Agent
    # ----------------------------------------------

    try:

        agent_history = get_agent_history(
            session_state
        )

        agent_result = (
            adaptive_agent.run_meowcare_agent(
                query=query,
                history=agent_history
            )
        )

        response = adapt_agent_response(
            agent_result
        )

    except Exception as error:

        # 不將 API Key、Traceback 或內部錯誤
        # 直接顯示於公開使用者介面。

        print(
            "[MeowCare Application Error]",
            type(error).__name__
        )

        response = (
            create_application_error_response()
        )

    # ----------------------------------------------
    # Update Conversation
    # ----------------------------------------------

    new_chat_history = chat_history + [
        {
            "role": "user",
            "content": query
        },
        {
            "role": "assistant",
            "content": response["answer"]
        }
    ]

    new_session_state = update_application_state(
        session_state,
        query,
        response
    )

    # Agent 執行時間與應用層處理時間分開。

    app_elapsed = (
        time.perf_counter() - request_started_at
    )

    if response["status"] in ERROR_STATUSES:

        feedback = (
            "本次任務未能完整完成，"
            "請參考右側系統狀態。"
        )

    elif response["status"] == "clarification_required":

        feedback = "請依照回答補充所需資訊。"

    elif response["status"] == "partial_success":

        feedback = (
            "部分任務已完成，"
            "請留意回答中的限制說明。"
        )

    else:

        feedback = (
            f"本次處理完成 · "
            f"應用層總耗時 {app_elapsed:.2f} 秒"
        )

    return build_chat_event_output(
        new_session_state,
        new_chat_history,
        response,
        feedback
    )

def create_demo_question_handler(query):

    def handle_demo_question(
        chat_history,
        session_state
    ):

        return handle_chat_submission(
            query,
            chat_history,
            session_state
        )

    return handle_demo_question

def handle_clear_conversation():

    return (
        create_application_state(),
        create_welcome_history(),
        "",
        "已清除對話與分析結果。",
        render_agent_monitor(),
        render_execution_trace(),
        render_evidence_sources(),
        render_quality_panel(),
        render_chart_caption(),
        gr.update(
            value=None,
            visible=False
        )
    )

def create_app():
    """Build and connect the standalone Gradio application."""

    app, components = build_meowcare_ui()

    inputs = [
        components["message_input"],
        components["chatbot"],
        components["session_state"]
    ]

    outputs = [
        components["session_state"],
        components["chatbot"],
        components["message_input"],
        components["input_feedback"],
        components["monitor_panel"],
        components["trace_panel"],
        components["evidence_panel"],
        components["quality_panel"],
        components["chart_caption"],
        components["chart_output"]
    ]

    event_options = {
        "outputs": outputs,
        "concurrency_limit": 1,
        "concurrency_id": "meowcare_agent",
        "api_name": False
    }

    with app:
        components["send_button"].click(
            fn=handle_chat_submission,
            inputs=inputs,
            **event_options
        )

        components["message_input"].submit(
            fn=handle_chat_submission,
            inputs=inputs,
            **event_options
        )

        buttons = components["demo_buttons"]

        for index, question in enumerate(DEMO_QUESTIONS):

            button = (
                buttons[question["id"]]
                if isinstance(buttons, dict)
                else buttons[index]
            )

            button.click(
                fn=create_demo_question_handler(question["query"]),
                inputs=[
                    components["chatbot"],
                    components["session_state"]
                ],
                **event_options
            )

        components["clear_button"].click(
            fn=handle_clear_conversation,
            inputs=[],
            outputs=outputs,
            api_name=False
        )

    app.queue(max_size=16, default_concurrency_limit=1)

    return app


PAW_LOGO_SVG = """
<svg width="38" height="38"
     viewBox="0 0 64 64"
     xmlns="http://www.w3.org/2000/svg">
    <ellipse cx="14" cy="23" rx="7" ry="10"
             fill="#FFFFFF"/>
    <ellipse cx="27" cy="13" rx="7" ry="10"
             fill="#FFFFFF"/>
    <ellipse cx="41" cy="13" rx="7" ry="10"
             fill="#FFFFFF"/>
    <ellipse cx="53" cy="24" rx="7" ry="10"
             fill="#FFFFFF"/>
    <path d="M17 43 Q17 35 25 31
             Q32 25 39 31
             Q47 35 48 43
             Q48 55 38 52
             Q32 48 26 52
             Q16 55 17 43Z"
          fill="#FFFFFF"/>
</svg>
"""

CAT_VISUAL_CONFIG = {
    "C001": {
        "background": "#E8EFE5",
        "fur": "#A4B69C"
    },
    "C002": {
        "background": "#FAEDDF",
        "fur": "#D9A16C"
    },
    "C003": {
        "background": "#EAF0F5",
        "fur": "#C6CFD9"
    }
}

DIET_LABELS = {
    "mixed": "混合飲食",
    "dry": "乾糧",
    "wet": "濕食"
}

SEX_LABELS = {
    "male": "公",
    "female": "母"
}

import plotly
import plotly.io
