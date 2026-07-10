from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd


OUTPUT_COLUMNS = [
    "generated_at",
    "as_of",
    "symbol",
    "stock_name",
    "signal_text",
    "prob_up",
    "threshold",
    "sector_theme",
    "policy_theme",
    "confirmation_score",
    "confirmation_label",
    "funding_alignment",
    "matched_industries",
    "matched_concepts",
    "best_industry",
    "best_concept",
    "industry_pct_change",
    "industry_net_inflow",
    "industry_model_prob_up",
    "concept_pct_change",
    "concept_net_inflow",
    "positive_match_count",
    "negative_match_count",
    "divergence_flags",
    "industry_flow_view",
    "concept_flow_view",
    "score_reason",
    "source_files",
    "note",
]


SYMBOL_THEME_ALIASES = {
    "002415": (
        "AI视觉",
        "安防",
        "智能物联",
        "数据要素",
        "人工智能",
        "机器视觉",
        "智慧城市",
        "计算机设备",
    ),
    "000988": (
        "光通信",
        "光模块",
        "CPO",
        "F5G",
        "铜缆高速连接",
        "算力",
        "激光",
        "通信设备",
    ),
    "300604": (
        "半导体",
        "半导体设备",
        "测试设备",
        "先进封装",
        "芯片",
        "国家大基金",
        "2026中报预增",
        "集成电路",
    ),
    "300223": (
        "存储芯片",
        "车规",
        "汽车芯片",
        "AIoT",
        "集成电路",
        "半导体",
        "芯片",
        "国产替代",
    ),
}

GENERIC_TOKENS = {
    "AI",
    "A股",
    "概念",
    "产业",
    "主题",
    "新质生产力",
    "国产替代",
}


def _read_csv(path: str | Path | None, *, dtype: dict[str, object] | None = None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    resolved = Path(path)
    if not resolved.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(resolved, dtype=dtype)
    except UnicodeDecodeError:
        return pd.read_csv(resolved, dtype=dtype, encoding="utf-8-sig")


def _normalize_symbol(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if "." in text and text.replace(".", "", 1).isdigit():
        text = text.split(".", 1)[0]
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits.zfill(6) if digits else text


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if pd.isna(number):
        return default
    return number


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _unique(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _theme_tokens(row: pd.Series) -> list[str]:
    symbol = _normalize_symbol(row.get("symbol"))
    text = f"{row.get('sector_theme', '')} {row.get('policy_theme', '')}"
    parts = re.split(r"[、,，;；/|｜\s]+", text)
    tokens = [part.strip() for part in parts if len(part.strip()) >= 2 and part.strip() not in GENERIC_TOKENS]
    tokens.extend(SYMBOL_THEME_ALIASES.get(symbol, ()))
    return _unique(tokens)


def _match_strength(name: object, tokens: Iterable[str]) -> float:
    name_text = str(name or "").strip()
    if not name_text:
        return 0.0
    best = 0.0
    for token in tokens:
        token_text = str(token or "").strip()
        if not token_text:
            continue
        if token_text == name_text:
            best = max(best, 1.0)
        elif token_text in name_text or name_text in token_text:
            best = max(best, 0.92)
        elif len(token_text) >= 4 and token_text[:4] in name_text:
            best = max(best, 0.62)
        elif len(token_text) >= 3 and token_text[:3] in name_text:
            best = max(best, 0.50)
        elif len(token_text) >= 2 and token_text[:2] in name_text:
            best = max(best, 0.35)
    return best


def _flow_strength(row: pd.Series, *, has_model: bool) -> float:
    pct_change = _as_float(row.get("pct_change"), 0.0)
    inflow = abs(_as_float(row.get("inflow"), 0.0))
    outflow = abs(_as_float(row.get("outflow"), 0.0))
    net_inflow = _as_float(row.get("net_inflow"), 0.0)
    turnover_base = max(inflow + outflow, 1.0)
    net_ratio = max(-1.0, min(1.0, net_inflow / turnover_base))

    pct_score = _clip((pct_change + 2.0) / 8.0)
    net_score = _clip((net_ratio + 0.08) / 0.20)
    model_score = 0.50
    if has_model:
        prob = _as_float(row.get("model_prob_up"), 0.50)
        threshold = _as_float(row.get("model_threshold"), 0.50)
        model_score = _clip((prob - threshold + 0.08) / 0.16)
    return _clip(0.48 * pct_score + 0.32 * net_score + 0.20 * model_score)


def _score_flow_table(flow: pd.DataFrame, tokens: list[str], *, has_model: bool) -> pd.DataFrame:
    if flow.empty or "name" not in flow.columns:
        return pd.DataFrame()
    data = flow.copy()
    data["_match_strength"] = data["name"].map(lambda value: _match_strength(value, tokens))
    data = data.loc[data["_match_strength"] > 0].copy()
    if data.empty:
        return data
    data["_flow_strength"] = data.apply(lambda row: _flow_strength(row, has_model=has_model), axis=1)
    data["_weighted_strength"] = data["_match_strength"] * data["_flow_strength"]
    return data.sort_values(["_weighted_strength", "pct_change", "net_inflow"], ascending=[False, False, False])


def _aggregate_score(matches: pd.DataFrame) -> float | None:
    if matches.empty:
        return None
    top = matches.head(5)
    weights = top["_match_strength"].astype(float)
    weight_sum = float(weights.sum())
    if weight_sum <= 0:
        return None
    return _clip(float((top["_flow_strength"].astype(float) * weights).sum() / weight_sum))


def _names(matches: pd.DataFrame) -> str:
    if matches.empty:
        return ""
    return "；".join(str(name) for name in matches.head(5)["name"].tolist())


def _count_positive(matches: pd.DataFrame) -> int:
    if matches.empty:
        return 0
    top = matches.head(5)
    return int(((top["pct_change"].astype(float) > 0) & (top["net_inflow"].astype(float) > 0)).sum())


def _count_negative(matches: pd.DataFrame) -> int:
    if matches.empty:
        return 0
    top = matches.head(5)
    return int(((top["pct_change"].astype(float) < 0) | (top["net_inflow"].astype(float) < 0)).sum())


def _label(score: float | None, has_evidence: bool) -> str:
    if not has_evidence or score is None:
        return "no_theme_match"
    if score >= 0.66:
        return "strong_confirmation"
    if score >= 0.56:
        return "moderate_confirmation"
    if score >= 0.44:
        return "mixed_confirmation"
    return "funding_divergence"


def _alignment(row: pd.Series, score: float | None, has_evidence: bool) -> str:
    if not has_evidence or score is None:
        return "unconfirmed"
    prob_up = _as_float(row.get("prob_up"), 0.0)
    threshold = _as_float(row.get("threshold"), 0.5)
    signal_text = str(row.get("signal_text", ""))
    long_bias = prob_up >= threshold or "偏多" in signal_text
    if long_bias and score >= 0.56:
        return "aligned_with_model"
    if long_bias and score < 0.44:
        return "diverges_from_model"
    if not long_bias and score >= 0.62:
        return "sector_stronger_than_model"
    return "mixed"


def _flow_view(best: pd.Series | None) -> str:
    if best is None or best.empty:
        return ""
    return "{name}: pct={pct:.2f}%, net={net:.2f}".format(
        name=best.get("name", ""),
        pct=_as_float(best.get("pct_change"), 0.0),
        net=_as_float(best.get("net_inflow"), 0.0),
    )


def _source_names(paths: Iterable[Path]) -> str:
    return ";".join(path.name for path in paths if path.exists())


def build_watchlist_sector_confirmation(
    *,
    output_path: str | Path,
    watchlist_path: str | Path | None = None,
    industry_flow_path: str | Path | None = None,
    concept_flow_path: str | Path | None = None,
    generated_at: str | None = None,
) -> pd.DataFrame:
    """Compare watchlist model signals with current industry/concept fund flow."""

    output = Path(output_path)
    base_dir = output.parent
    output.parent.mkdir(parents=True, exist_ok=True)

    watchlist_path = Path(watchlist_path or base_dir / "watchlist_stock_focus.csv")
    industry_flow_path = Path(industry_flow_path or base_dir / "sector_industry_fund_flow.csv")
    concept_flow_path = Path(concept_flow_path or base_dir / "sector_concept_fund_flow.csv")

    watchlist = _read_csv(watchlist_path, dtype={"symbol": str})
    industries = _read_csv(industry_flow_path)
    concepts = _read_csv(concept_flow_path)
    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    source_files = _source_names([watchlist_path, industry_flow_path, concept_flow_path])

    if watchlist.empty:
        result = pd.DataFrame(columns=OUTPUT_COLUMNS)
        result.to_csv(output, index=False, encoding="utf-8-sig")
        return result

    rows: list[dict[str, object]] = []
    watchlist = watchlist.copy()
    watchlist["symbol"] = watchlist["symbol"].map(_normalize_symbol)

    for _, row in watchlist.iterrows():
        tokens = _theme_tokens(row)
        industry_matches = _score_flow_table(industries, tokens, has_model="model_prob_up" in industries.columns)
        concept_matches = _score_flow_table(concepts, tokens, has_model=False)
        industry_score = _aggregate_score(industry_matches)
        concept_score = _aggregate_score(concept_matches)
        available_scores = [score for score in (industry_score, concept_score) if score is not None]
        has_evidence = bool(available_scores)
        if industry_score is not None and concept_score is not None:
            confirmation_score = _clip(0.52 * industry_score + 0.48 * concept_score)
        elif available_scores:
            confirmation_score = available_scores[0]
        else:
            confirmation_score = None

        positive_count = _count_positive(industry_matches) + _count_positive(concept_matches)
        negative_count = _count_negative(industry_matches) + _count_negative(concept_matches)
        divergence_flags: list[str] = []
        if negative_count > positive_count:
            divergence_flags.append("matched_theme_net_outflow_or_down")
        if confirmation_score is not None and confirmation_score < 0.44:
            divergence_flags.append("low_confirmation_score")
        alignment = _alignment(row, confirmation_score, has_evidence)
        if alignment == "diverges_from_model":
            divergence_flags.append("model_long_but_sector_weak")
        if not divergence_flags:
            divergence_flags.append("no_major_divergence")

        best_industry = industry_matches.iloc[0] if not industry_matches.empty else None
        best_concept = concept_matches.iloc[0] if not concept_matches.empty else None
        score_text = "industry={industry}, concept={concept}, positive={positive}, negative={negative}".format(
            industry=f"{industry_score:.2f}" if industry_score is not None else "na",
            concept=f"{concept_score:.2f}" if concept_score is not None else "na",
            positive=positive_count,
            negative=negative_count,
        )

        rows.append(
            {
                "generated_at": generated,
                "as_of": row.get("date", ""),
                "symbol": _normalize_symbol(row.get("symbol")),
                "stock_name": row.get("stock_name", ""),
                "signal_text": row.get("signal_text", ""),
                "prob_up": _as_float(row.get("prob_up"), 0.0),
                "threshold": _as_float(row.get("threshold"), 0.5),
                "sector_theme": row.get("sector_theme", ""),
                "policy_theme": row.get("policy_theme", ""),
                "confirmation_score": round(confirmation_score, 4) if confirmation_score is not None else 0.5,
                "confirmation_label": _label(confirmation_score, has_evidence),
                "funding_alignment": alignment,
                "matched_industries": _names(industry_matches),
                "matched_concepts": _names(concept_matches),
                "best_industry": "" if best_industry is None else best_industry.get("name", ""),
                "best_concept": "" if best_concept is None else best_concept.get("name", ""),
                "industry_pct_change": 0.0 if best_industry is None else _as_float(best_industry.get("pct_change"), 0.0),
                "industry_net_inflow": 0.0 if best_industry is None else _as_float(best_industry.get("net_inflow"), 0.0),
                "industry_model_prob_up": 0.0 if best_industry is None else _as_float(best_industry.get("model_prob_up"), 0.0),
                "concept_pct_change": 0.0 if best_concept is None else _as_float(best_concept.get("pct_change"), 0.0),
                "concept_net_inflow": 0.0 if best_concept is None else _as_float(best_concept.get("net_inflow"), 0.0),
                "positive_match_count": positive_count,
                "negative_match_count": negative_count,
                "divergence_flags": "；".join(divergence_flags),
                "industry_flow_view": _flow_view(best_industry),
                "concept_flow_view": _flow_view(best_concept),
                "score_reason": score_text,
                "source_files": source_files,
                "note": "Sector confirmation is a cross-check for model signals, not investment advice.",
            }
        )

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    result = result.sort_values(["confirmation_score", "positive_match_count"], ascending=[False, False]).reset_index(drop=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
