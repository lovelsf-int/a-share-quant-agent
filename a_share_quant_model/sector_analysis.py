from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


INDUSTRY_POLICY_KEYWORDS = {
    "半导体": "科技自立、AI算力、国产替代",
    "电子化学品": "半导体材料国产替代",
    "元件": "AI硬件、消费电子补库",
    "通信设备": "算力基础设施、卫星互联网",
    "软件开发": "人工智能、数字中国",
    "计算机设备": "信创、数据要素",
    "电池": "新能源车、储能",
    "能源金属": "电池材料、资源安全",
    "光伏设备": "新能源、出口链修复",
    "电网设备": "新型电力系统、特高压",
    "工程建设": "稳增长、基建投资",
    "房地产开发": "稳地产政策预期",
    "证券": "资本市场活跃度",
    "银行": "高股息、防御配置",
    "保险": "长端利率、权益市场修复",
    "军工电子": "国防信息化",
    "航天航空": "低空经济、军工景气",
    "创新药": "医药政策边际修复",
    "医疗服务": "老龄化、消费医疗",
}

CONCEPT_POLICY_KEYWORDS = {
    "中芯国际概念": "半导体国产化",
    "国家大基金持股": "国家产业基金、芯片自主",
    "存储芯片": "AI硬件、国产替代",
    "光刻机": "半导体设备瓶颈突破",
    "先进封装": "AI芯片封装链",
    "AI PC": "端侧AI、消费电子换机",
    "AI手机": "端侧AI、消费电子换机",
    "算力租赁": "AI算力需求",
    "数据要素": "数字经济",
    "低空经济": "新质生产力、交通装备",
    "机器人概念": "智能制造、人形机器人",
    "固态电池": "新能源车技术迭代",
    "储能": "新型电力系统",
    "商业航天": "航天产业链",
    "中特估": "央国企价值重估",
}


@dataclass
class SectorSnapshot:
    industries: pd.DataFrame
    concepts: pd.DataFrame
    industry_candidates: pd.DataFrame
    concept_candidates: pd.DataFrame
    high_risk_industries: pd.DataFrame
    high_risk_concepts: pd.DataFrame


def _load_akshare():
    try:
        import akshare as ak
    except ImportError as exc:  # pragma: no cover
        raise ImportError("AKShare is required for sector data. Install it with `pip install akshare`.") from exc
    return ak


def _normalize_flow_frame(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    rename_map = {
        "行业": "name",
        "行业指数": "index_value",
        "行业-涨跌幅": "pct_change",
        "流入资金": "inflow",
        "流出资金": "outflow",
        "净额": "net_inflow",
        "公司家数": "company_count",
        "领涨股": "leader",
        "领涨股-涨跌幅": "leader_pct_change",
        "当前价": "leader_price",
    }
    df = df.rename(columns=rename_map)
    numeric_cols = [
        "index_value",
        "pct_change",
        "inflow",
        "outflow",
        "net_inflow",
        "company_count",
        "leader_pct_change",
        "leader_price",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["name"] = df["name"].astype(str)
    return df


def fetch_fund_flow_snapshot() -> tuple[pd.DataFrame, pd.DataFrame]:
    ak = _load_akshare()
    industries = _normalize_flow_frame(ak.stock_fund_flow_industry(symbol="即时"))
    concepts = _normalize_flow_frame(ak.stock_fund_flow_concept(symbol="即时"))
    return industries, concepts


def _load_industry_model_latest(path: str | Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    source = Path(path)
    if not source.exists():
        return None

    df = pd.read_csv(source).copy()
    if df.empty:
        return None

    if "industry_name" in df.columns:
        df["name"] = df["industry_name"].astype(str)
    elif "symbol" in df.columns:
        df["name"] = df["symbol"].astype(str)
    else:
        return None

    rename_map = {
        "prob_up": "model_prob_up",
        "threshold": "model_threshold",
        "signal": "model_signal",
        "signal_text": "model_signal_text",
    }
    df = df.rename(columns=rename_map)
    keep = ["name", "model_prob_up", "model_threshold", "model_signal", "model_signal_text", "close"]
    available = [col for col in keep if col in df.columns]
    latest = df[available].copy()
    if "model_signal_text" not in latest.columns and "model_signal" in latest.columns:
        latest["model_signal_text"] = latest["model_signal"].map({1: "偏多", 0: "谨慎"}).fillna("中性")
    return latest.drop_duplicates(subset=["name"]).reset_index(drop=True)


def _merge_industry_model(df: pd.DataFrame, latest_model: pd.DataFrame | None) -> pd.DataFrame:
    if latest_model is None or latest_model.empty:
        return df.copy()
    out = df.copy()
    merged = out.merge(latest_model, on="name", how="left", suffixes=("", "_model"))
    return merged


def _score_rebound(df: pd.DataFrame, policy_keywords: dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    pct = out["pct_change"].fillna(0.0)
    net = out["net_inflow"].fillna(0.0)
    net_rank = net.rank(pct=True)
    pct_rank = pct.rank(pct=True)
    policy_bonus = out["name"].map(lambda name: 0.12 if name in policy_keywords else 0.0)
    model_rank = out.get("model_prob_up", pd.Series(0.5, index=out.index)).fillna(0.5).rank(pct=True)
    signal_bonus = out.get("model_signal", pd.Series(0.0, index=out.index)).fillna(0.0) * 0.05

    out["policy_theme"] = out["name"].map(policy_keywords).fillna("资金驱动/待政策确认")
    out["rebound_score"] = (0.42 * net_rank + 0.18 * pct_rank + 0.23 * model_rank + policy_bonus + signal_bonus).round(4)
    out["view"] = out.apply(_rebound_view, axis=1)
    return out.sort_values("rebound_score", ascending=False)


def _score_risk(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pct = out["pct_change"].fillna(0.0)
    net = out["net_inflow"].fillna(0.0)
    leader_pct = out["leader_pct_change"].fillna(0.0)
    pct_rank = pct.rank(pct=True)
    leader_rank = leader_pct.rank(pct=True)
    net_pressure = (-net).rank(pct=True)
    model_caution = 1.0 - out.get("model_prob_up", pd.Series(0.5, index=out.index)).fillna(0.5)
    model_caution_rank = model_caution.rank(pct=True)
    crowded_penalty = ((leader_pct >= 10.0) | ((pct >= 3.0) & (net <= 0.0))).astype(float) * 0.05

    out["risk_score"] = (
        0.28 * pct_rank
        + 0.18 * leader_rank
        + 0.19 * net_pressure
        + 0.25 * model_caution_rank
        + crowded_penalty
    ).round(4)
    out["risk_reason"] = out.apply(_risk_view, axis=1)
    return out.sort_values("risk_score", ascending=False)


def _rebound_view(row: pd.Series) -> str:
    notes: list[str] = []
    model_prob = row.get("model_prob_up")
    model_threshold = row.get("model_threshold", 0.5)
    if pd.notna(model_prob):
        if float(model_prob) >= float(model_threshold):
            notes.append("行业趋势模型偏多")
        else:
            notes.append("行业趋势模型未完全确认")

    if row.get("net_inflow", 0.0) > 0 and row.get("pct_change", 0.0) > 0:
        notes.append("资金净流入且价格同步走强")
    elif row.get("net_inflow", 0.0) > 0:
        notes.append("资金先行流入")
    else:
        notes.append("更多偏交易型反弹机会")

    return "，".join(notes)


def _risk_view(row: pd.Series) -> str:
    notes: list[str] = []
    if row.get("pct_change", 0.0) >= 5.0 and row.get("net_inflow", 0.0) <= 0.0:
        notes.append("涨幅较大但净流入不足")
    if row.get("leader_pct_change", 0.0) >= 10.0:
        notes.append("领涨股过热")

    model_prob = row.get("model_prob_up")
    model_threshold = row.get("model_threshold", 0.5)
    if pd.notna(model_prob) and float(model_prob) < float(model_threshold):
        notes.append("行业趋势模型概率偏低")

    if not notes:
        notes.append("涨幅靠前，短线追高性价比下降")
    return "，".join(notes)


def build_sector_snapshot(*, industry_prediction_path: str | Path | None = None) -> SectorSnapshot:
    industries, concepts = fetch_fund_flow_snapshot()
    return build_sector_snapshot_from_frames(
        industries,
        concepts,
        industry_prediction_path=industry_prediction_path,
    )


def build_sector_snapshot_from_frames(
    industries: pd.DataFrame,
    concepts: pd.DataFrame,
    *,
    industry_prediction_path: str | Path | None = None,
) -> SectorSnapshot:
    latest_industry_model = _load_industry_model_latest(industry_prediction_path)
    stale_model_cols = [
        "model_prob_up",
        "model_threshold",
        "model_signal",
        "model_signal_text",
        "model_prob_up_model",
        "model_threshold_model",
        "model_signal_model",
        "model_signal_text_model",
        "close",
        "close_model",
    ]
    base_industries = industries.drop(columns=[col for col in stale_model_cols if col in industries.columns], errors="ignore")
    enriched_industries = _merge_industry_model(base_industries, latest_industry_model)

    scored_industries = _score_rebound(enriched_industries, INDUSTRY_POLICY_KEYWORDS)
    scored_concepts = _score_rebound(concepts, CONCEPT_POLICY_KEYWORDS)
    risk_industries = _score_risk(enriched_industries)
    risk_concepts = _score_risk(concepts)

    return SectorSnapshot(
        industries=enriched_industries,
        concepts=concepts,
        industry_candidates=scored_industries.head(12).reset_index(drop=True),
        concept_candidates=scored_concepts.head(12).reset_index(drop=True),
        high_risk_industries=risk_industries.head(12).reset_index(drop=True),
        high_risk_concepts=risk_concepts.head(12).reset_index(drop=True),
    )


def save_sector_snapshot(
    output_dir: str | Path,
    *,
    industry_prediction_path: str | Path | None = None,
) -> SectorSnapshot:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    try:
        snapshot = build_sector_snapshot(industry_prediction_path=industry_prediction_path)
    except Exception:
        industry_cache = output / "sector_industry_fund_flow.csv"
        concept_cache = output / "sector_concept_fund_flow.csv"
        if not industry_cache.exists() or not concept_cache.exists():
            raise
        industries = pd.read_csv(industry_cache)
        concepts = pd.read_csv(concept_cache)
        snapshot = build_sector_snapshot_from_frames(
            industries,
            concepts,
            industry_prediction_path=industry_prediction_path,
        )
    snapshot.industries.to_csv(output / "sector_industry_fund_flow.csv", index=False, encoding="utf-8-sig")
    snapshot.concepts.to_csv(output / "sector_concept_fund_flow.csv", index=False, encoding="utf-8-sig")
    snapshot.industry_candidates.to_csv(output / "sector_industry_rebound_candidates.csv", index=False, encoding="utf-8-sig")
    snapshot.concept_candidates.to_csv(output / "sector_concept_rebound_candidates.csv", index=False, encoding="utf-8-sig")
    snapshot.high_risk_industries.to_csv(output / "sector_industry_high_risk.csv", index=False, encoding="utf-8-sig")
    snapshot.high_risk_concepts.to_csv(output / "sector_concept_high_risk.csv", index=False, encoding="utf-8-sig")
    return snapshot
