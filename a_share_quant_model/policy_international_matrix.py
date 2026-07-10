from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


POLICY_REFERENCES = (
    "PBOC Monetary Policy Committee Q1 2026: liquidity, technology innovation, domestic demand support. "
    "https://www.pbc.gov.cn/goutongjiaoliu/113456/113469/2026033115531475919/index.html",
    "Federal Reserve monetary policy calendar and FOMC information. "
    "https://www.federalreserve.gov/monetarypolicy.htm",
)


def _read_csv(path: str | Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    file_path = Path(path)
    if not file_path.exists():
        return pd.DataFrame()
    return pd.read_csv(file_path)


def _fmt_pct(value: object) -> str:
    if pd.isna(value):
        return "-"
    return f"{float(value) * 100:.2f}%"


def _latest_as_of(*frames: pd.DataFrame) -> str:
    dates: list[pd.Timestamp] = []
    for frame in frames:
        if frame.empty:
            continue
        for column in ("date", "as_of"):
            if column in frame.columns:
                parsed = pd.to_datetime(frame[column], errors="coerce")
                if parsed.notna().any():
                    dates.append(parsed.max())
    if dates:
        return max(dates).strftime("%Y-%m-%d")
    return ""


def _market_context_text(context: pd.DataFrame) -> str:
    if context.empty:
        return "暂无国际联动快照"
    parts = []
    for _, row in context.iterrows():
        name = row.get("context_name", "国际指标")
        view = row.get("view", "未标注")
        parts.append(
            f"{name}{view}，1日{_fmt_pct(row.get('return_1d'))}，5日{_fmt_pct(row.get('return_5d'))}，20日{_fmt_pct(row.get('return_20d'))}"
        )
    return "；".join(parts)


def _policy_stance(theme: str) -> tuple[str, str]:
    if not theme or theme == "资金驱动/待政策确认":
        return "资金驱动，政策确认不足", "必须等待资金和价格继续确认，避免把短线脉冲误读为政策主线。"
    if any(keyword in theme for keyword in ("人工智能", "数字", "半导体", "通信", "算力", "高端制造", "机器人")):
        return "科技与新质生产力顺风", "可作为主题加权项，但仍需服从模型健康、资金流和止损纪律。"
    if any(keyword in theme for keyword in ("储能", "新能源", "电池", "资源安全")):
        return "能源转型与资源安全顺风", "关注价格兑现程度，避免在领涨股过热时追高。"
    if any(keyword in theme for keyword in ("内需", "消费", "地产")):
        return "内需托底相关", "更适合作为修复观察，不宜脱离量价确认。"
    return "结构性政策主题", "主题可解释资金偏好，但不能单独构成交易依据。"


def _sector_rows(
    frame: pd.DataFrame,
    *,
    layer: str,
    score_col: str,
    action: str,
    source_file: str,
    context_text: str,
    limit: int,
) -> list[dict[str, object]]:
    if frame.empty:
        return []
    rows = []
    sorted_frame = frame.sort_values(score_col, ascending=False).head(limit) if score_col in frame.columns else frame.head(limit)
    for _, row in sorted_frame.iterrows():
        theme = str(row.get("policy_theme", "资金驱动/待政策确认"))
        stance, risk_note = _policy_stance(theme)
        rows.append(
            {
                "layer": layer,
                "theme": theme,
                "item": row.get("name", ""),
                "stance": stance,
                "priority": "P1" if theme != "资金驱动/待政策确认" else "P2",
                "score": float(row.get(score_col, 0.0)) if pd.notna(row.get(score_col, None)) else 0.0,
                "model_prob_up": row.get("model_prob_up", ""),
                "net_inflow": row.get("net_inflow", ""),
                "leader": row.get("leader", ""),
                "market_evidence": row.get("view", row.get("risk_reason", "")),
                "policy_basis": theme,
                "international_basis": context_text,
                "risk_note": risk_note,
                "action": action,
                "source_files": source_file,
                "reference_urls": " | ".join(POLICY_REFERENCES),
            }
        )
    return rows


def build_policy_international_matrix(
    *,
    output_path: str | Path,
    industry_rebound_path: str | Path,
    concept_rebound_path: str | Path,
    industry_risk_path: str | Path,
    concept_risk_path: str | Path,
    market_context_path: str | Path | None = None,
    watchlist_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build an auditable policy/international context matrix from local artifacts.

    The matrix is explanatory and governance-oriented: it does not claim to predict
    policy events. It combines current local sector signals with explicit theme
    labels, international context snapshots, and risk notes.
    """

    industry_rebound = _read_csv(industry_rebound_path)
    concept_rebound = _read_csv(concept_rebound_path)
    industry_risk = _read_csv(industry_risk_path)
    concept_risk = _read_csv(concept_risk_path)
    context = _read_csv(market_context_path)
    watchlist = _read_csv(watchlist_path)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    as_of = _latest_as_of(context, watchlist)
    context_text = _market_context_text(context)

    rows: list[dict[str, object]] = [
        {
            "layer": "宏观政策",
            "theme": "适度宽松、扩大内需、科技创新、新质生产力",
            "item": "全局政策环境",
            "stance": "结构性顺风，但不等于全面风险偏好扩张",
            "priority": "P1",
            "score": 0.75,
            "model_prob_up": "",
            "net_inflow": "",
            "leader": "",
            "market_evidence": "以板块资金流、模型概率和数据健康门禁做二次确认。",
            "policy_basis": "货币政策保持支持，科技创新和扩大内需仍是结构性主线。",
            "international_basis": context_text,
            "risk_note": "政策主题只做解释和加权，不能替代模型健康与止损。",
            "action": "优先关注政策主题与资金流共振的方向，宽基偏谨慎时降低仓位。",
            "source_files": "sector_*;international_context_latest.csv;watchlist_stock_focus.csv",
            "reference_urls": " | ".join(POLICY_REFERENCES),
        },
        {
            "layer": "国际联动",
            "theme": "港股/国企指数/费城半导体/国际风险偏好",
            "item": "外部风险偏好",
            "stance": "重点股模块参考，宽基不直接加权",
            "priority": "P1",
            "score": 0.70,
            "model_prob_up": "",
            "net_inflow": "",
            "leader": "",
            "market_evidence": context_text,
            "policy_basis": "外部环境不替代国内政策，但会影响科技成长与风险偏好。",
            "international_basis": context_text,
            "risk_note": "海外半导体走强利好科技情绪，但波动也会放大回撤。",
            "action": "重点股票池保留国际联动解释，宽基仍看国内量价。",
            "source_files": "international_context_latest.csv;latest_signal_explanations.csv",
            "reference_urls": " | ".join(POLICY_REFERENCES),
        },
    ]

    rows.extend(
        _sector_rows(
            industry_rebound,
            layer="行业反弹候选",
            score_col="rebound_score",
            action="只在资金延续、模型确认且未触发高位风险时观察。",
            source_file="sector_industry_rebound_candidates.csv",
            context_text=context_text,
            limit=8,
        )
    )
    rows.extend(
        _sector_rows(
            concept_rebound,
            layer="概念反弹候选",
            score_col="rebound_score",
            action="概念弹性更高，优先等待量价二次确认。",
            source_file="sector_concept_rebound_candidates.csv",
            context_text=context_text,
            limit=8,
        )
    )
    rows.extend(
        _sector_rows(
            industry_risk,
            layer="行业高位风险",
            score_col="risk_score",
            action="控制追高，若资金背离或模型谨慎则只做风险观察。",
            source_file="sector_industry_high_risk.csv",
            context_text=context_text,
            limit=6,
        )
    )
    rows.extend(
        _sector_rows(
            concept_risk,
            layer="概念高位风险",
            score_col="risk_score",
            action="高弹性主题优先防回撤，不把领涨股过热当成新买点。",
            source_file="sector_concept_high_risk.csv",
            context_text=context_text,
            limit=6,
        )
    )

    frame = pd.DataFrame(rows)
    frame.insert(0, "generated_at", generated_at)
    frame.insert(1, "as_of", as_of)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    return frame
