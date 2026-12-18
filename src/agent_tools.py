
"""MeowCare AI - Agent Tools Runtime."""

import json
import time
import hashlib
import inspect
import copy
import uuid
import math
import sys
import re 

from pathlib import Path
from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo
from typing import Any, Optional, Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from plotly.subplots import make_subplots

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    StrictStr,
    StrictInt,
    StrictBool,
    ValidationError,
    create_model
)

import advanced_rag

__version__ = "1.0.0"

TAIPEI_TZ = ZoneInfo("Asia/Taipei")

AGENT_RUNTIME_READY = False

APPROVED_TOOLS = {}
TOOL_REGISTRY = {}


TOOL_DESCRIPTIONS = {'list_cats': '查詢系統內所有貓咪的名稱與識別代碼。', 'get_cat_profile': '查詢指定貓咪的年齡、體重、性別及飲食型態。', 'get_drinking_records': '查詢指定貓咪與日期期間的原始飲水事件。支援相對日期與明確日期，明細可能受到回傳筆數限制。', 'calculate_statistics': '使用完整原始飲水事件計算指定期間的統計數據，包含飲水次數、累積時長、每日平均及單次平均。', 'compare_periods': '比較指定貓咪的兩個等長期間，計算飲水行為指標的絕對變化及百分比變化。', 'generate_trend_chart': '產生指定貓咪的每日飲水次數與飲水時長趨勢圖，支援七日移動平均。', 'search_knowledge': '透過 Advanced RAG 檢索貓咪照護知識，回傳候選文件及來源，不直接生成回答。'}
PARAMETER_DESCRIPTIONS = {'cat_identifier': '貓咪名稱或 ID，例如橘橘或 C002。', 'start_date': '起始日期，YYYY-MM-DD 格式。', 'end_date': '結束日期，YYYY-MM-DD 格式，包含當天。', 'recent_days': '以模擬參考日期為基準的最近天數。', 'limit': '最多回傳的飲水事件明細筆數。', 'metric': '圖表指標：events、duration 或 both。', 'show_moving_average': '是否顯示七日移動平均。', 'query': '需要檢索的貓咪照護知識問題。', 'top_k': '最多回傳的候選知識文件數，介於 1 至 5。'}

class ToolInputError(ValueError):

    def __init__(self, status, message):

        super().__init__(message)
        self.status = status

def list_cats():
    """
    查詢系統內所有貓咪。
    """

    cats = [

        {
            "cat_id": cat["cat_id"],
            "name": cat["name"]
        }

        for cat in cat_profiles
    ]

    return create_tool_response(

        tool_name="list_cats",

        status="success",

        message=f"目前共有 {len(cats)} 隻貓咪。",

        data={
            "cat_count": len(cats),
            "cats": cats
        }
    )


def create_tool_response(
    tool_name,
    status,
    message,
    data=None,
    metadata=None
):
    """
    建立統一的 Agent Tool 回傳格式。
    """

    return {
        "tool_name": tool_name,
        "status": status,
        "message": message,
        "data": data,
        "metadata": {
            "is_simulated": True,
            "reference_date": REFERENCE_DATE.isoformat(),
            "timezone": "Asia/Taipei",
            **(metadata or {})
        }
    }


def get_cat_profile(cat_identifier):
    """
    依據貓咪名稱或 ID 查詢基本資料。
    """

    tool_name = "get_cat_profile"

    try:

        cat_id = resolve_cat_id(cat_identifier)

        profile = dict(CAT_LOOKUP[cat_id])

        return create_tool_response(

            tool_name=tool_name,

            status="success",

            message=f"已取得 {profile['name']} 的基本資料。",

            data=profile,

            metadata={
                "age_unit": "years",
                "weight_unit": "kg"
            }
        )

    except ToolInputError as error:

        return create_tool_response(
            tool_name,
            error.status,
            str(error)
        )


def resolve_cat_id(cat_identifier):
    """
    將貓咪名稱或 ID 轉換為正式 cat_id。
    """

    if (
        not isinstance(cat_identifier, str)
        or not cat_identifier.strip()
    ):

        raise ToolInputError(
            "invalid_input",
            "請提供有效的貓咪名稱或 ID。"
        )

    identifier = cat_identifier.strip()

    matches = [
        cat["cat_id"]

        for cat in cat_profiles

        if (
            cat["cat_id"].upper() == identifier.upper()
            or cat["name"] == identifier
        )
    ]

    if not matches:

        raise ToolInputError(
            "not_found",
            f"找不到貓咪：{identifier}。"
        )

    if len(matches) > 1:

        raise ToolInputError(
            "ambiguous_input",
            "找到多隻符合條件的貓咪，請提供唯一 ID。"
        )

    return matches[0]


def get_drinking_records(
    cat_identifier,
    start_date=None,
    end_date=None,
    recent_days=None,
    limit=20
):
    """
    查詢指定貓咪的飲水事件。

    支援：
    1. 指定起始日期與結束日期。
    2. 指定最近 N 天。
    3. 未指定日期時，預設最近 7 天。

    limit 僅限制回傳的事件明細數量，
    不影響實際查詢到的事件總數。
    """

    tool_name = "get_drinking_records"

    try:

        cat_id = resolve_cat_id(cat_identifier)

        if (
            type(limit) is not int
            or not 1 <= limit <= 100
        ):

            raise ToolInputError(
                "invalid_input",
                "limit 必須為 1 至 100 的整數。"
            )

        # 避免同時指定兩種日期查詢方式
        if recent_days is not None:

            if (
                start_date is not None
                or end_date is not None
            ):

                raise ToolInputError(
                    "invalid_input",
                    "請擇一使用日期範圍或最近天數。"
                )

            start, end = get_recent_date_range(
                recent_days
            )

        elif (
            start_date is None
            and end_date is None
        ):

            start, end = get_recent_date_range(7)

        elif (
            start_date is None
            or end_date is None
        ):

            raise ToolInputError(
                "invalid_input",
                "請同時提供起始日期與結束日期。"
            )

        else:

            start, end = validate_date_range(
                start_date,
                end_date
            )

        # 查詢完整期間的飲水事件
        events = filter_drinking_events(
            cat_id,
            start,
            end
        )

        total_events = len(events)

        # 最新紀錄優先，避免回傳過多資料給 LLM
        selected_events = (
            events
            .sort_values(
                ["timestamp", "event_id"],
                ascending=False
            )
            .head(limit)
        )

        records = [

            {
                "event_id": row.event_id,
                "cat_id": row.cat_id,
                "timestamp": row.timestamp.isoformat(),
                "duration_sec": float(row.duration_sec)
            }

            for row in selected_events.itertuples(
                index=False
            )
        ]

        cat_name = CAT_LOOKUP[cat_id]["name"]

        message = (
            f"{cat_name} 在 {start} 至 {end} "
            f"共有 {total_events} 筆飲水事件。"
        )

        if total_events == 0:

            message += "此期間未記錄到飲水事件。"

        elif total_events > len(records):

            message += (
                f"目前回傳最新 {len(records)} 筆明細。"
            )

        return create_tool_response(

            tool_name=tool_name,

            status="success",

            message=message,

            data={

                "cat_id": cat_id,
                "cat_name": cat_name,

                "start_date": start.isoformat(),
                "end_date": end.isoformat(),

                "period_days": (end - start).days + 1,

                "total_events": total_events,

                "returned_events": len(records),

                "is_truncated": (
                    total_events > len(records)
                ),

                "records": records
            },

            metadata={

                "duration_unit": "seconds",

                "monitoring_mode":
                    DATA_POLICY["monitoring_mode"],

                "water_volume_available": False,

                "record_order": "newest_first"
            }
        )

    except ToolInputError as error:

        return create_tool_response(
            tool_name,
            error.status,
            str(error)
        )


def filter_drinking_events(
    cat_id,
    start_date,
    end_date
):
    """
    共用飲水事件篩選函式。
    後續統計及圖表工具也會使用。
    """

    mask = (

        drinking_events_df["cat_id"].eq(cat_id)

        & drinking_events_df["date"].between(
            start_date,
            end_date
        )
    )

    return drinking_events_df.loc[mask].copy()


def get_recent_date_range(days):
    """
    以模擬參考日期計算最近 N 天。
    起始日與結束日皆包含。
    """

    if type(days) is not int or days <= 0:

        raise ToolInputError(
            "invalid_input",
            "查詢天數必須為正整數。"
        )

    if days > SIMULATION_DAYS:

        raise ToolInputError(
            "data_unavailable",
            f"目前僅有 {SIMULATION_DAYS} 天模擬資料。"
        )

    end = REFERENCE_DATE
    start = end - timedelta(days=days - 1)

    return validate_date_range(start, end)


def validate_date_range(start_date, end_date):
    """
    驗證日期順序及資料涵蓋範圍。
    """

    start = parse_query_date(start_date)
    end = parse_query_date(end_date)

    if start > end:

        raise ToolInputError(
            "invalid_input",
            "起始日期不得晚於結束日期。"
        )

    if (
        start < SIMULATION_START_DATE
        or end > SIMULATION_END_DATE
    ):

        raise ToolInputError(
            "data_unavailable",
            "查詢期間超出目前資料涵蓋範圍："
            f"{SIMULATION_START_DATE} 至 "
            f"{SIMULATION_END_DATE}。"
        )

    return start, end


def parse_query_date(value):
    """
    驗證 ISO 日期格式 YYYY-MM-DD。
    """

    if type(value) is date:

        return value

    if (
        not isinstance(value, str)
        or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)
    ):

        raise ToolInputError(
            "invalid_input",
            "日期格式必須為 YYYY-MM-DD。"
        )

    try:

        return date.fromisoformat(value)

    except ValueError:

        raise ToolInputError(
            "invalid_input",
            f"無效日期：{value}。"
        ) from None


def calculate_statistics(
    cat_identifier,
    start_date=None,
    end_date=None,
    recent_days=None
):
    """
    計算指定貓咪在特定期間的飲水統計。
    """

    tool_name = "calculate_statistics"

    try:

        cat_id = resolve_cat_id(cat_identifier)

        start, end = resolve_analysis_period(
            start_date=start_date,
            end_date=end_date,
            recent_days=recent_days
        )

        statistics = compute_period_statistics(
            cat_id,
            start,
            end
        )

        cat_name = CAT_LOOKUP[cat_id]["name"]

        return create_tool_response(

            tool_name=tool_name,

            status="success",

            message=(
                f"已完成 {cat_name} 在 "
                f"{start} 至 {end} 的飲水行為統計。"
            ),

            data={

                "cat_id": cat_id,

                "cat_name": cat_name,

                "start_date": start.isoformat(),

                "end_date": end.isoformat(),

                **format_statistics(statistics)
            },

            metadata={

                "duration_unit": "seconds",

                "event_unit": "events",

                "daily_event_cv_unit": "ratio",

                "standard_deviation_method":
                    "population_ddof_0",

                "monitoring_mode":
                    DATA_POLICY["monitoring_mode"],

                "water_volume_available": False,

                "calculation_source":
                    "raw_drinking_events"
            }
        )

    except ToolInputError as error:

        return create_tool_response(
            tool_name,
            error.status,
            str(error)
        )


def compute_period_statistics(
    cat_id,
    start_date,
    end_date
):
    """
    使用完整原始事件計算統計數據。
    不受 get_drinking_records 的 limit 影響。
    """

    events = filter_drinking_events(
        cat_id,
        start_date,
        end_date
    )

    daily = build_daily_summary(
        cat_id,
        start_date,
        end_date
    )

    period_days = len(daily)

    total_events = len(events)

    total_duration = float(
        events["duration_sec"].sum()
    )

    avg_daily_events = (
        total_events / period_days
    )

    avg_daily_duration = (
        total_duration / period_days
    )

    # 使用母體標準差，描述完整查詢期間
    daily_event_std = float(
        daily["event_count"].std(ddof=0)
    )

    daily_event_cv = (

        daily_event_std / avg_daily_events

        if avg_daily_events > 0

        else None
    )

    durations = events["duration_sec"]

    return {

        "period_days": period_days,

        "total_events": total_events,

        "total_duration_sec": total_duration,

        "avg_daily_events": avg_daily_events,

        "avg_daily_duration_sec": avg_daily_duration,

        "avg_event_duration_sec": (
            float(durations.mean())
            if total_events > 0 else None
        ),

        "median_event_duration_sec": (
            float(durations.median())
            if total_events > 0 else None
        ),

        "min_event_duration_sec": (
            float(durations.min())
            if total_events > 0 else None
        ),

        "max_event_duration_sec": (
            float(durations.max())
            if total_events > 0 else None
        ),

        "daily_event_std": daily_event_std,

        "daily_event_cv": daily_event_cv,

        "zero_event_days": int(
            daily["event_count"].eq(0).sum()
        )
    }


def build_daily_summary(
    cat_id,
    start_date,
    end_date
):
    """
    建立完整日期區間的每日飲水統計。

    有效監測期間內沒有事件的日期，
    事件數與累積時長補為 0。

    沒有事件時，單次平均時長維持 NaN，
    不將不存在的事件平均值視為 0。
    """

    start, end = validate_date_range(
        start_date,
        end_date
    )

    events = filter_drinking_events(
        cat_id,
        start,
        end
    )

    daily = (

        events.groupby("date")

        .agg(
            event_count=("event_id", "count"),
            total_duration_sec=("duration_sec", "sum"),
            mean_event_duration_sec=("duration_sec", "mean")
        )
    )

    complete_dates = pd.Index(

        pd.date_range(
            start=start,
            end=end,
            freq="D"
        ).date,

        name="date"
    )

    daily = daily.reindex(complete_dates)

    daily["event_count"] = (

        daily["event_count"]
        .fillna(0)
        .astype(int)
    )

    daily["total_duration_sec"] = (

        daily["total_duration_sec"]
        .fillna(0.0)
    )

    daily = daily.reset_index()

    daily["cat_id"] = cat_id

    return daily


def format_statistics(statistics):
    """
    僅在輸出階段進行數值四捨五入。
    """

    integer_fields = {
        "period_days",
        "total_events",
        "zero_event_days"
    }

    return {

        key: (

            int(value)

            if key in integer_fields

            else safe_number(
                value,
                digits=4 if key == "daily_event_cv" else 2
            )
        )

        for key, value in statistics.items()
    }


def safe_number(value, digits=2):
    """
    將數值轉換為 JSON 相容格式。

    NaN、Infinity 或不存在的數值回傳 None。
    """

    if value is None:

        return None

    value = float(value)

    if not np.isfinite(value):

        return None

    return round(value, digits)


def resolve_analysis_period(
    start_date=None,
    end_date=None,
    recent_days=None,
    default_days=7
):
    """
    統一處理統計工具的日期查詢方式。
    """

    if recent_days is not None:

        if start_date is not None or end_date is not None:

            raise ToolInputError(
                "invalid_input",
                "請擇一使用日期範圍或最近天數。"
            )

        return get_recent_date_range(recent_days)

    if start_date is None and end_date is None:

        return get_recent_date_range(default_days)

    if start_date is None or end_date is None:

        raise ToolInputError(
            "invalid_input",
            "請同時提供起始日期與結束日期。"
        )

    return validate_date_range(
        start_date,
        end_date
    )


def compare_periods(
    cat_identifier,
    recent_days=None,
    previous_start_date=None,
    previous_end_date=None,
    recent_start_date=None,
    recent_end_date=None
):
    """
    比較前期與近期的飲水行為。

    模式 A：
        最近 N 天 vs 前 N 天。

    模式 B：
        自訂兩個不重疊的日期區間。

    未指定期間時，預設比較最近 7 天與前 7 天。
    """

    tool_name = "compare_periods"

    try:

        cat_id = resolve_cat_id(cat_identifier)

        explicit_dates = [

            previous_start_date,

            previous_end_date,

            recent_start_date,

            recent_end_date
        ]

        has_explicit_dates = any(

            value is not None

            for value in explicit_dates
        )

        # 自訂日期模式
        if has_explicit_dates:

            if recent_days is not None:

                raise ToolInputError(
                    "invalid_input",
                    "請擇一使用相對期間或自訂日期。"
                )

            if not all(

                value is not None

                for value in explicit_dates
            ):

                raise ToolInputError(
                    "invalid_input",
                    "請完整提供兩個期間的起始與結束日期。"
                )

            previous_start, previous_end = (
                validate_date_range(
                    previous_start_date,
                    previous_end_date
                )
            )

            recent_start, recent_end = (
                validate_date_range(
                    recent_start_date,
                    recent_end_date
                )
            )

            comparison_mode = "explicit_periods"

        # 相對日期模式
        else:

            days = (

                7 if recent_days is None

                else recent_days
            )

            recent_start, recent_end = (
                get_recent_date_range(days)
            )

            previous_end = (
                recent_start - timedelta(days=1)
            )

            previous_start = (

                previous_end
                - timedelta(days=days - 1)
            )

            previous_start, previous_end = (
                validate_date_range(
                    previous_start,
                    previous_end
                )
            )

            comparison_mode = "adjacent_periods"

        # 避免日期重疊或前後順序錯誤
        if previous_end >= recent_start:

            raise ToolInputError(
                "invalid_input",
                "前期必須早於近期，且兩個期間不得重疊。"
            )

        # 以完整原始資料進行兩次統計
        previous_stats = compute_period_statistics(

            cat_id,

            previous_start,

            previous_end
        )

        recent_stats = compute_period_statistics(

            cat_id,

            recent_start,

            recent_end
        )

        comparison_metrics = [

            "avg_daily_events",

            "avg_daily_duration_sec",

            "avg_event_duration_sec"
        ]

        changes = {

            metric: calculate_metric_change(

                previous_stats[metric],

                recent_stats[metric]
            )

            for metric in comparison_metrics
        }

        equal_period_days = (

            previous_stats["period_days"]

            == recent_stats["period_days"]
        )

        cat_name = CAT_LOOKUP[cat_id]["name"]

        return create_tool_response(

            tool_name=tool_name,

            status="success",

            message=(
                f"已完成 {cat_name} 的前期與近期"
                "飲水行為比較。"
            ),

            data={

                "cat_id": cat_id,

                "cat_name": cat_name,

                "previous_period": {

                    "start_date":
                        previous_start.isoformat(),

                    "end_date":
                        previous_end.isoformat(),

                    **format_statistics(previous_stats)
                },

                "recent_period": {

                    "start_date":
                        recent_start.isoformat(),

                    "end_date":
                        recent_end.isoformat(),

                    **format_statistics(recent_stats)
                },

                "changes": changes
            },

            metadata={

                "comparison_mode": comparison_mode,

                "equal_period_days": equal_period_days,

                "comparison_basis":
                    "normalized_daily_and_per_event_metrics",

                "duration_unit": "seconds",

                "change_pct_unit": "percent",

                "monitoring_mode":
                    DATA_POLICY["monitoring_mode"],

                "water_volume_available": False,

                "clinical_interpretation": False,

                "calculation_source":
                    "raw_drinking_events"
            }
        )

    except ToolInputError as error:

        return create_tool_response(
            tool_name,
            error.status,
            str(error)
        )


def calculate_metric_change(previous, recent):
    """
    計算絕對差異、百分比變化及方向。
    """

    if previous is None or recent is None:

        return {

            "previous_value": safe_number(previous),

            "recent_value": safe_number(recent),

            "absolute_change": None,

            "change_pct": None,

            "direction": "unavailable",

            "change_pct_status": "metric_unavailable"
        }

    difference = recent - previous

    if np.isclose(
        difference,
        0.0,
        rtol=0,
        atol=1e-9
    ):

        direction = "unchanged"

    elif difference > 0:

        direction = "increased"

    else:

        direction = "decreased"

    change_pct = (

        difference / previous * 100

        if previous != 0

        else None
    )

    return {

        "previous_value": safe_number(previous),

        "recent_value": safe_number(recent),

        "absolute_change": safe_number(difference),

        "change_pct": safe_number(change_pct),

        "direction": direction,

        "change_pct_status": (
            "available"
            if previous != 0
            else "zero_baseline"
        )
    }


def generate_trend_chart(
    cat_identifier,
    start_date=None,
    end_date=None,
    recent_days=None,
    metric="both",
    show_moving_average=True
):
    """
    產生指定貓咪的飲水行為趨勢圖。

    預設期間：最近 30 天
    metric：events / duration / both
    """

    tool_name = "generate_trend_chart"

    try:

        cat_id = resolve_cat_id(cat_identifier)

        if metric not in (
            "events",
            "duration",
            "both"
        ):

            raise ToolInputError(
                "invalid_input",
                "metric 必須為 events、duration 或 both。"
            )

        if not isinstance(
            show_moving_average,
            bool
        ):

            raise ToolInputError(
                "invalid_input",
                "show_moving_average 必須為布林值。"
            )

        start, end = resolve_analysis_period(

            start_date=start_date,

            end_date=end_date,

            recent_days=recent_days,

            default_days=30
        )

        cat_name = CAT_LOOKUP[cat_id]["name"]

        daily = prepare_trend_data(
            cat_id,
            start,
            end
        )

        figure = build_trend_figure(

            daily=daily,

            cat_name=cat_name,

            metric=metric,

            show_moving_average=show_moving_average
        )

        # 將每日資料轉為 JSON 相容格式
        daily_records = [

            {

                "date": str(row["date"]),

                "event_count": int(
                    row["event_count"]
                ),

                "total_duration_sec": safe_number(
                    row["total_duration_sec"]
                ),

                "mean_event_duration_sec": safe_number(
                    row["mean_event_duration_sec"]
                ),

                "rolling_7d_events": safe_number(
                    row["rolling_7d_events"]
                ),

                "rolling_7d_duration_sec": safe_number(
                    row["rolling_7d_duration_sec"]
                )
            }

            for _, row in daily.iterrows()
        ]

        # 圖表不直接回傳 Figure 物件
        # 改為可序列化的 JSON
        figure_json = pio.to_json(figure)

        return create_tool_response(

            tool_name=tool_name,

            status="success",

            message=(
                f"已產生 {cat_name} 在 "
                f"{start} 至 {end} 的飲水行為趨勢圖。"
            ),

            data={

                "cat_id": cat_id,

                "cat_name": cat_name,

                "start_date": start.isoformat(),

                "end_date": end.isoformat(),

                "period_days": len(daily),

                "metric": metric,

                "show_moving_average":
                    show_moving_average,

                "total_events": int(
                    daily["event_count"].sum()
                ),

                "total_duration_sec": safe_number(
                    daily["total_duration_sec"].sum()
                ),

                "zero_event_days": int(
                    daily["event_count"].eq(0).sum()
                ),

                "daily_records": daily_records,

                "chart_json": figure_json
            },

            metadata={

                "chart_type": "plotly",

                "duration_unit": "seconds",

                "moving_average_window": 7,

                "moving_average_min_periods": 7,

                "monitoring_mode":
                    DATA_POLICY["monitoring_mode"],

                "water_volume_available": False,

                "calculation_source":
                    "raw_drinking_events"
            }
        )

    except ToolInputError as error:

        return create_tool_response(
            tool_name,
            error.status,
            str(error)
        )


def build_trend_figure(
    daily,
    cat_name,
    metric="both",
    show_moving_average=True
):
    """
    建立互動式飲水行為趨勢圖。
    """

    metric_settings = {

        "events": {
            "column": "event_count",
            "rolling": "rolling_7d_events",
            "title": "每日飲水次數",
            "unit": "次",
            "color": "#527C9E"
        },

        "duration": {
            "column": "total_duration_sec",
            "rolling": "rolling_7d_duration_sec",
            "title": "每日累積飲水時長",
            "unit": "秒",
            "color": "#65A99C"
        }
    }

    selected_metrics = (
        ["events", "duration"]
        if metric == "both"
        else [metric]
    )

    figure = make_subplots(

        rows=len(selected_metrics),

        cols=1,

        shared_xaxes=True,

        vertical_spacing=0.12,

        subplot_titles=[
            metric_settings[item]["title"]
            for item in selected_metrics
        ]
    )

    dates = daily["date"].astype(str).tolist()

    for row_index, item in enumerate(
        selected_metrics,
        start=1
    ):

        settings = metric_settings[item]

        values = daily[
            settings["column"]
        ].tolist()

        # 每日原始統計
        figure.add_trace(

            go.Bar(

                x=dates,

                y=values,

                name=settings["title"],

                marker_color=settings["color"],

                opacity=0.75,

                hovertemplate=(
                    "%{x}<br>"
                    "%{y:.2f} "
                    + settings["unit"]
                    + "<extra></extra>"
                )
            ),

            row=row_index,

            col=1
        )

        # 七日移動平均
        if show_moving_average:

            rolling_values = [

                safe_number(value)

                for value in daily[settings["rolling"]]
            ]

            figure.add_trace(

                go.Scatter(

                    x=dates,

                    y=rolling_values,

                    mode="lines+markers",

                    name=(
                        settings["title"]
                        + "｜7 日移動平均"
                    ),

                    line=dict(
                        color="#E09A55",
                        width=3
                    ),

                    marker=dict(size=4),

                    connectgaps=False,

                    hovertemplate=(
                        "%{x}<br>"
                        "7 日平均：%{y:.2f} "
                        + settings["unit"]
                        + "<extra></extra>"
                    )
                ),

                row=row_index,

                col=1
            )

        figure.update_yaxes(

            title_text=settings["unit"],

            rangemode="tozero",

            row=row_index,

            col=1
        )

    figure.update_xaxes(

        title_text="日期",

        row=len(selected_metrics),

        col=1
    )

    figure.update_layout(

        title=dict(

            text=(
                f"{cat_name}｜飲水行為趨勢"
                "<br><sup>"
                "MeowCare AI · 模擬資料 · "
                "飲水時長不等於實際飲水量"
                "</sup>"
            ),

            x=0.02
        ),

        template="plotly_white",

        height=680 if metric == "both" else 420,

        hovermode="x unified",

        bargap=0.25,

        legend=dict(

            orientation="h",

            yanchor="top",

            y=-0.15,

            xanchor="left",

            x=0
        ),

        margin=dict(
            l=60,
            r=30,
            t=110,
            b=110
        )
    )

    return figure


def prepare_trend_data(
    cat_id,
    start_date,
    end_date
):
    """
    重用每日統計函式，建立趨勢資料與移動平均。
    """

    daily = build_daily_summary(
        cat_id,
        start_date,
        end_date
    ).copy()

    daily = daily.sort_values("date").reset_index(drop=True)

    daily["rolling_7d_events"] = (
        daily["event_count"]
        .rolling(window=7, min_periods=7)
        .mean()
    )

    daily["rolling_7d_duration_sec"] = (
        daily["total_duration_sec"]
        .rolling(window=7, min_periods=7)
        .mean()
    )

    return daily


def search_knowledge(
    query,
    top_k=5
):
    """
    重用 Phase 2 Advanced RAG 檢索模組。

    僅檢索知識，不生成最終回答。
    """

    tool_name = "search_knowledge"

    try:

        if (
            not isinstance(query, str)
            or not query.strip()
        ):

            raise ToolInputError(
                "invalid_input",
                "知識查詢問題不得為空。"
            )

        if len(query.strip()) > 1000:

            raise ToolInputError(
                "invalid_input",
                "知識查詢問題不得超過 1000 字元。"
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= 5
        ):

            raise ToolInputError(
                "invalid_input",
                "top_k 必須為 1 至 5 的整數。"
            )

        query = query.strip()

        # 直接呼叫已初始化的 Advanced RAG
        retrieval_output = (
            advanced_rag.advanced_retrieve(query)
        )

        retrieved_results = (
            retrieval_output["results"][:top_k]
        )

        # 保留檢索內容及引用資訊
        knowledge_results = [

            {

                "chunk_id": item["chunk_id"],

                "doc_id": item["doc_id"],

                "title": item["title"],

                "category": item["category"],

                "content": item["content"],

                "source": item.get("source"),

                "source_url": item.get("source_url"),

                "final_rank": rank,

                "rerank_score": safe_number(
                    item.get("rerank_score"),
                    digits=6
                )
            }

            for rank, item in enumerate(
                retrieved_results,
                start=1
            )
        ]

        status = (
            "success"
            if knowledge_results
            else "insufficient_knowledge"
        )

        return create_tool_response(

            tool_name=tool_name,

            status=status,

            message=(
                f"已取得 {len(knowledge_results)} 筆"
                "候選知識文件。"
                if knowledge_results
                else "未取得候選知識文件。"
            ),

            data={

                "original_query": query,

                "rewritten_query":
                    retrieval_output["rewritten_query"],

                "rewrite_status":
                    retrieval_output["rewrite_status"],

                "requested_top_k": top_k,

                "retrieved_count":
                    len(knowledge_results),

                "knowledge_results":
                    knowledge_results,

                "execution_time":
                    retrieval_output["execution_time"]
            },

            metadata={

                "retrieval_method": "advanced_rag",

                "query_rewriting": True,

                "hybrid_retrieval": True,

                "multi_query_fusion": True,

                "reranking": True,

                "answer_generated": False,

                "evidence_sufficiency_verified": False,

                "source_review_required": True,

                "clinical_diagnosis_supported": False
            }
        )

    except ToolInputError as error:

        return create_tool_response(
            tool_name,
            error.status,
            str(error)
        )

    except Exception as error:

        return create_tool_response(

            tool_name=tool_name,

            status="execution_error",

            message="知識檢索暫時無法完成。",

            metadata={
                "error_type": type(error).__name__
            }
        )


def infer_parameter_type(parameter):
    """依既有工具參數建立嚴格型態限制。"""

    name = parameter.name
    default = parameter.default

    if isinstance(default, bool):
        field_type = StrictBool

    elif (
        isinstance(default, int)
        or name.endswith("_days")
        or name in ("days", "limit", "top_k")
    ):
        field_type = StrictInt

    else:
        field_type = StrictStr

    if default is None:
        field_type = field_type | None

    return field_type


def build_tool_schema(function):
    """根據工具函式簽名建立 Pydantic Model。"""

    signature = inspect.signature(function)
    fields = {}

    for name, parameter in signature.parameters.items():

        if parameter.kind not in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY
        ):
            raise TypeError(
                f"Unsupported parameter: {name}"
            )

        field_type = infer_parameter_type(parameter)

        default = (
            ...
            if parameter.default is inspect.Parameter.empty
            else parameter.default
        )

        description = PARAMETER_DESCRIPTIONS.get(
            name,
            "日期格式為 YYYY-MM-DD。"
            if "date" in name
            else f"工具參數：{name}"
        )

        fields[name] = (
            field_type,
            Field(
                default=default,
                description=description
            )
        )

    return create_model(

        f"{function.__name__}_Input",

        __config__=ConfigDict(
            extra="forbid",
            strict=True
        ),

        **fields
    )


def get_tool_specs():
    """產生 OpenAI-compatible Function Tool Schema。"""

    return [

        {
            "type": "function",

            "function": {

                "name": name,

                "description": entry["description"],

                "parameters": (
                    entry["input_model"]
                    .model_json_schema()
                )
            }
        }

        for name, entry in TOOL_REGISTRY.items()
    ]


def split_tool_output(tool_result):
    """將大型圖表資料與文字推論資料分開。"""

    llm_context = copy.deepcopy(tool_result)

    artifacts = {}

    if (
        tool_result["tool_name"]
        == "generate_trend_chart"

        and tool_result["status"] == "success"
    ):

        data = llm_context["data"]

        chart_json = data.pop("chart_json", None)

        daily_records = data.pop("daily_records", [])

        if chart_json is not None:

            artifacts["chart"] = {

                "type": "plotly",

                "chart_json": chart_json,

                "cat_name": data["cat_name"],

                "start_date": data["start_date"],

                "end_date": data["end_date"]
            }

        artifacts["daily_records"] = daily_records

        data["chart_available"] = (
            chart_json is not None
        )

    return llm_context, artifacts


def execute_tool(tool_name, arguments=None):
    """
    驗證並執行已註冊的工具。

    不執行任意程式碼。
    回傳 LLM Context、UI Artifacts 與執行紀錄。
    """

    start_time = time.perf_counter()

    call_id = str(uuid.uuid4())

    if arguments is None:
        arguments = {}

    try:

        if (
            not isinstance(tool_name, str)
            or tool_name not in TOOL_REGISTRY
        ):

            result = create_tool_response(

                str(tool_name),

                "unknown_tool",

                "此工具未註冊，禁止執行。"
            )

        elif not isinstance(arguments, dict):

            result = create_tool_response(

                tool_name,

                "invalid_input",

                "工具參數必須為 JSON Object。"
            )

        else:

            entry = TOOL_REGISTRY[tool_name]

            validated = (
                entry["input_model"]
                .model_validate(arguments)
            )

            clean_arguments = validated.model_dump()

            result = entry["function"](
                **clean_arguments
            )

    except ValidationError as error:

        result = create_tool_response(

            tool_name,

            "invalid_input",

            "工具參數驗證失敗。",

            metadata={

                "validation_errors": [

                    {
                        "field": ".".join(
                            map(str, item["loc"])
                        ),

                        "type": item["type"],

                        "message": item["msg"]
                    }

                    for item in error.errors()
                ]
            }
        )

    except Exception as error:

        result = create_tool_response(

            str(tool_name),

            "execution_error",

            "工具執行時發生錯誤。",

            metadata={
                "error_type": type(error).__name__
            }
        )

    llm_context, artifacts = split_tool_output(result)

    execution_time = round(
        time.perf_counter() - start_time,
        6
    )

    trace = {

        "call_id": call_id,

        "tool_name": str(tool_name),

        "status": result["status"],

        "execution_time_sec": execution_time,

        "executed_at": datetime.now(
            TAIPEI_TZ
        ).isoformat(),

        "artifact_types": list(artifacts.keys())
    }

    return {

        "tool_name": str(tool_name),

        "status": result["status"],

        "llm_context": llm_context,

        "artifacts": artifacts,

        "trace": trace
    }


def restore_trend_figure(tool_result):
    """
    將工具回傳的 JSON 還原為 Plotly Figure。
    供 Colab 或 Gradio 使用。
    """

    if tool_result["status"] != "success":

        return None

    chart_json = tool_result["data"].get(
        "chart_json"
    )

    if not chart_json:

        return None

    return pio.from_json(chart_json)


def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def calculate_file_hash(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):

            sha256.update(block)

    return sha256.hexdigest()


def load_agent_asset(asset_name):
    """
    僅載入 Agent 白名單允許的正式資料，
    並確認檔案路徑、角色及 SHA-256。
    """

    if asset_name not in AGENT_DATA_PATHS:

        raise PermissionError(
            f"Agent access denied: {asset_name}"
        )

    asset = manifest_lookup[asset_name]

    if asset["data_role"] != "application":

        raise PermissionError(
            f"Invalid data role: {asset_name}"
        )

    if "agent" not in asset["allowed_modules"]:

        raise PermissionError(
            f"Agent access denied: {asset_name}"
        )

    relative_path = AGENT_DATA_PATHS[asset_name]

    if relative_path != asset["relative_path"]:

        raise ValueError(
            f"Asset path mismatch: {asset_name}"
        )

    path = (
        PROJECT_ROOT / relative_path
    ).resolve()

    if not path.is_relative_to(
        PROJECT_ROOT.resolve()
    ):

        raise PermissionError(
            "Asset path is outside the project directory."
        )

    if not path.exists():

        raise FileNotFoundError(path)

    if calculate_file_hash(path) != asset["sha256"]:

        raise ValueError(
            f"Asset integrity check failed: {asset_name}"
        )

    return load_json(path)



def initialize_agent_tools(
    project_root,
    api_key,
    device="auto",
    initialize_rag=True,
    verbose=True
):

    global PROJECT_ROOT, CONFIG, RAG_CONFIG
    global MODULE_DATA_ACCESS, DATA_MANIFEST
    global AGENT_DATA_PATHS, manifest_lookup
    global DATA_POLICY, CAT_LOOKUP
    global cat_profiles, drinking_events
    global cats_df, drinking_events_df
    global SIMULATION_START_DATE, SIMULATION_END_DATE
    global REFERENCE_DATE, SIMULATION_DAYS
    global MIN_DURATION_SEC, MAX_DURATION_SEC
    global AGENT_RUNTIME_READY
    global APPROVED_TOOLS, TOOL_REGISTRY

    AGENT_RUNTIME_READY = False

    start_time = time.perf_counter()

    PROJECT_ROOT = Path(project_root).resolve()

    CONFIG = load_json(
        PROJECT_ROOT / "config/config.json"
    )

    RAG_CONFIG = load_json(
        PROJECT_ROOT / "config/rag_config.json"
    )

    MODULE_DATA_ACCESS = load_json(
        PROJECT_ROOT / "config/module_data_access.json"
    )

    DATA_MANIFEST = load_json(
        PROJECT_ROOT / "config/data_manifest.json"
    )

    AGENT_DATA_PATHS = MODULE_DATA_ACCESS["agent"]

    manifest_lookup = {
        asset["asset_name"]: asset
        for asset in DATA_MANIFEST["assets"]
    }

    cat_profiles = load_agent_asset("cat_profiles")

    drinking_events = load_agent_asset(
        "drinking_events"
    )

    DATA_POLICY = load_agent_asset("data_policy")

    cats_df = pd.DataFrame(cat_profiles)

    drinking_events_df = pd.DataFrame(
        drinking_events
    )

    drinking_events_df["timestamp"] = (
        pd.to_datetime(
            drinking_events_df["timestamp"],
            utc=True
        ).dt.tz_convert("Asia/Taipei")
    )

    drinking_events_df["date"] = (
        drinking_events_df["timestamp"].dt.date
    )

    drinking_events_df["duration_sec"] = (
        pd.to_numeric(
            drinking_events_df["duration_sec"],
            errors="raise"
        )
    )

    drinking_events_df = (
        drinking_events_df
        .sort_values(["timestamp", "cat_id"])
        .reset_index(drop=True)
    )

    CAT_LOOKUP = {
        cat["cat_id"]: cat
        for cat in cat_profiles
    }

    SIMULATION_START_DATE = date.fromisoformat(
        DATA_POLICY["simulation_start_date"]
    )

    SIMULATION_END_DATE = date.fromisoformat(
        DATA_POLICY["simulation_end_date"]
    )

    REFERENCE_DATE = date.fromisoformat(
        DATA_POLICY["reference_date"]
    )

    SIMULATION_DAYS = (
        SIMULATION_END_DATE
        - SIMULATION_START_DATE
    ).days + 1

    MIN_DURATION_SEC = CONFIG["simulation"][
        "min_duration_sec"
    ]

    MAX_DURATION_SEC = CONFIG["simulation"][
        "max_duration_sec"
    ]

    # Runtime Data Validation
    assert cats_df["cat_id"].is_unique

    assert drinking_events_df["event_id"].is_unique

    assert drinking_events_df["cat_id"].isin(
        CAT_LOOKUP
    ).all()

    assert drinking_events_df["timestamp"].notna().all()

    assert drinking_events_df["date"].between(
        SIMULATION_START_DATE,
        SIMULATION_END_DATE
    ).all()

    assert drinking_events_df["duration_sec"].between(
        MIN_DURATION_SEC,
        MAX_DURATION_SEC
    ).all()

    assert DATA_POLICY["is_simulated"] is True

    assert cats_df["is_simulated"].eq(True).all()

    assert drinking_events_df[
        "is_simulated"
    ].eq(True).all()

    assert DATA_POLICY["water_volume_available"] is False

    assert DATA_POLICY[
        "monitoring_mode"
    ] == "full_monitoring_assumption"

    assert REFERENCE_DATE == SIMULATION_END_DATE

    # Advanced RAG Runtime
    if initialize_rag:

        advanced_rag.initialize_rag(
            project_root=PROJECT_ROOT,
            api_key=api_key,
            device=device,
            verbose=verbose
        )

    if not advanced_rag.get_runtime_status()["initialized"]:

        raise RuntimeError(
            "Advanced RAG is not initialized."
        )

    APPROVED_TOOLS = {

        "list_cats": list_cats,

        "get_cat_profile": get_cat_profile,

        "get_drinking_records": get_drinking_records,

        "calculate_statistics": calculate_statistics,

        "compare_periods": compare_periods,

        "generate_trend_chart": generate_trend_chart,

        "search_knowledge": search_knowledge
    }

    TOOL_REGISTRY = {

        name: {

            "function": function,

            "description": TOOL_DESCRIPTIONS[name],

            "input_model": build_tool_schema(function)
        }

        for name, function in APPROVED_TOOLS.items()
    }

    AGENT_RUNTIME_READY = True

    runtime_info = {

        "module_version": __version__,

        "initialized": True,

        "registered_tools": len(TOOL_REGISTRY),

        "cats": len(cats_df),

        "drinking_events": len(drinking_events_df),

        "reference_date": REFERENCE_DATE.isoformat(),

        "is_simulated": True,

        "initialization_time_sec": round(
            time.perf_counter() - start_time,
            4
        )
    }

    if verbose:

        print("=" * 60)
        print("MeowCare AI - Agent Tools Initialized")
        print("=" * 60)

        for key, value in runtime_info.items():
            print(f"{key:25s}: {value}")

    return runtime_info
