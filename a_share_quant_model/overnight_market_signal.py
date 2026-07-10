from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class OvernightMarketSignalArtifacts:
    path: Path
    frame: pd.DataFrame


def _as_float(value: object, default: float = float("nan")) -> float:
    try:
        return float(value) if pd.notna(value) else default
    except (TypeError, ValueError):
        return default


def _read_context(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        return pd.DataFrame()
    return pd.read_csv(source, encoding="utf-8-sig")


def _pick_primary_context(context: pd.DataFrame) -> dict[str, object]:
    if context.empty:
        return {}
    data = context.copy()
    data["_name"] = data.get("context_name", "").astype(str)
    priority_patterns = ("?????", "Philadelphia", "SOX", "???", "??????", "Nasdaq", "????")
    for pattern in priority_patterns:
        rows = data.loc[data["_name"].str.contains(pattern, case=False, na=False, regex=False)].copy()
        if not rows.empty:
            rows["_abs_return"] = pd.to_numeric(rows.get("return_1d"), errors="coerce").abs().fillna(0.0)
            return rows.sort_values("_abs_return", ascending=False).iloc[0].to_dict()
    data["_abs_return"] = pd.to_numeric(data.get("return_1d"), errors="coerce").abs().fillna(0.0)
    return data.sort_values("_abs_return", ascending=False).iloc[0].to_dict()


def _risk_from_return(return_1d: float, return_5d: float, drawdown_20d: float, vol_20d: float) -> tuple[str, int, str, str]:
    score = 35
    reasons: list[str] = []
    if pd.notna(return_1d):
        if return_1d <= -0.05:
            score += 45
            reasons.append(f"overnight semiconductor/global risk proxy fell {return_1d:.2%}")
        elif return_1d <= -0.03:
            score += 35
            reasons.append(f"overnight risk proxy fell {return_1d:.2%}")
        elif return_1d <= -0.015:
            score += 20
            reasons.append(f"overnight risk proxy weakened {return_1d:.2%}")
        elif return_1d >= 0.03:
            score -= 15
            reasons.append(f"overnight risk proxy rebounded {return_1d:.2%}")
    if pd.notna(return_5d) and return_5d < -0.03:
        score += 10
        reasons.append(f"5-day overseas pressure {return_5d:.2%}")
    if pd.notna(drawdown_20d) and drawdown_20d < -0.08:
        score += 10
        reasons.append(f"20-day drawdown {drawdown_20d:.2%}")
    if pd.notna(vol_20d) and vol_20d > 0.04:
        score += 5
        reasons.append(f"20-day volatility {vol_20d:.2%}")
    score = max(0, min(100, int(score)))
    if score >= 80:
        level = "high_external_risk"
        bias = "risk_off_for_a_share_growth"
        action = "tighten_tech_growth_gate"
    elif score >= 60:
        level = "elevated_external_risk"
        bias = "cautious_for_a_share_growth"
        action = "reduce_new_tech_growth_exposure"
    elif score <= 25:
        level = "supportive_external_risk"
        bias = "risk_on_reference"
        action = "allow_normal_gate_with_local_confirmation"
    else:
        level = "neutral_external_risk"
        bias = "mixed_external_reference"
        action = "keep_existing_gate"
    evidence = "; ".join(reasons) if reasons else "no strong overnight external move detected"
    return level, score, bias, action + ": " + evidence


def build_overnight_us_market_signal(
    *,
    output_path: str | Path,
    market_context_path: str | Path,
    generated_at: str | None = None,
) -> OvernightMarketSignalArtifacts:
    context = _read_context(market_context_path)
    row = _pick_primary_context(context)
    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not row:
        result = pd.DataFrame([
            {
                "generated_at": generated,
                "context_date": "",
                "primary_context": "",
                "return_1d": float("nan"),
                "return_5d": float("nan"),
                "return_20d": float("nan"),
                "vol_20d": float("nan"),
                "drawdown_20d": float("nan"),
                "external_risk_level": "unknown",
                "external_risk_score": 50,
                "overnight_bias": "external data unavailable",
                "suggested_gate_action": "keep_existing_gate_until_external_context_refreshes",
                "a_share_impact_view": "No overseas context row was available; do not infer US-market pressure.",
                "affected_themes": "semiconductor; CPO; HBM; PCB; optical modules; high-beta growth",
                "evidence": "international_context_latest.csv missing or empty",
            }
        ])
    else:
        r1 = _as_float(row.get("return_1d"))
        r5 = _as_float(row.get("return_5d"))
        r20 = _as_float(row.get("return_20d"))
        vol = _as_float(row.get("vol_20d"))
        dd = _as_float(row.get("drawdown_20d"))
        level, score, bias, action_note = _risk_from_return(r1, r5, dd, vol)
        context_name = str(row.get("context_name", "") or "")
        action, _, evidence = action_note.partition(": ")
        result = pd.DataFrame([
            {
                "generated_at": generated,
                "context_date": str(row.get("date", "") or ""),
                "primary_context": context_name,
                "return_1d": r1,
                "return_5d": r5,
                "return_20d": r20,
                "vol_20d": vol,
                "drawdown_20d": dd,
                "external_risk_level": level,
                "external_risk_score": score,
                "overnight_bias": bias,
                "suggested_gate_action": action,
                "a_share_impact_view": "Overseas semiconductor/risk proxy should tighten A-share tech-growth confirmation when risk is elevated.",
                "affected_themes": "semiconductor; CPO; HBM; PCB; optical modules; high-beta growth",
                "evidence": evidence,
            }
        ])
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return OvernightMarketSignalArtifacts(path=output, frame=result)
