from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from src.pattern_review_store import pattern_review_lookup
from src.text_preprocessing import clean_text


COMPARISON_WINDOWS = (30, 90, 180, 365)
UNSPECIFIED_CURRENCY = "Unspecified"


@dataclass(frozen=True)
class PatternFilters:
    line_of_business: list[str] = field(default_factory=list)
    country: list[str] = field(default_factory=list)
    claim_type: list[str] = field(default_factory=list)
    cause_of_loss: list[str] = field(default_factory=list)
    claim_status: list[str] = field(default_factory=list)
    currencies: list[str] = field(default_factory=list)
    loss_year_range: tuple[int | None, int | None] = (None, None)
    reserve_amount_range: tuple[float | None, float | None] = (None, None)
    paid_amount_range: tuple[float | None, float | None] = (None, None)
    min_pattern_size: int = 1
    description_search: str = ""
    pattern_search: str = ""
    review_status: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ComparisonWindow:
    days: int
    anchor_date: date
    recent_start: date
    previous_start: date
    previous_end: date
    minimum_claims: int
    recent_claim_count: int
    previous_claim_count: int
    viable: bool


@dataclass(frozen=True)
class TrendAnalysis:
    comparison: ComparisonWindow | None
    timeline: pd.DataFrame
    financial_timeline: pd.DataFrame
    signals: pd.DataFrame


def scope_artifact(artifact: dict[str, Any], scope_id: str) -> dict[str, Any]:
    scopes = artifact.get("scopes")
    if not isinstance(scopes, list):
        raise ValueError("Pattern artifact must contain a scopes list.")
    for scope in scopes:
        if clean_text(scope.get("scope_id")) == scope_id:
            return scope
    raise ValueError(f"Pattern artifact has no scope {scope_id!r}.")


def pattern_assignment_columns(scope: dict[str, Any]) -> dict[str, str]:
    scope_type = clean_text(scope.get("scope_type"))
    if scope_type not in {"portfolio", "line_of_business"}:
        raise ValueError(f"Unknown pattern scope type: {scope_type or '<empty>'}.")
    return {
        "pattern": "portfolio_pattern_id",
        "status": "portfolio_pattern_status",
        "membership": "portfolio_membership_strength",
        "anomaly": "portfolio_anomaly_score",
    }


def scope_claims(frame: pd.DataFrame, scope: dict[str, Any]) -> pd.DataFrame:
    scope_type = clean_text(scope.get("scope_type"))
    if scope_type == "portfolio":
        return frame.copy().reset_index(drop=True)
    if scope_type != "line_of_business":
        raise ValueError(f"Unknown pattern scope type: {scope_type or '<empty>'}.")
    if "line_of_business" not in frame:
        raise ValueError("Claims do not contain line_of_business for a line scope.")
    scope_value = clean_text(scope.get("scope_value"))
    if not scope_value:
        raise ValueError("Line-of-business scope has no scope_value.")
    return frame[
        frame["line_of_business"].fillna("").astype(str).str.strip() == scope_value
    ].copy().reset_index(drop=True)


def currency_financials(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "currency",
        "claim_count",
        "total_reserve",
        "total_paid",
        "total_incurred",
        "average_reserve",
        "average_paid",
        "median_severity",
        "largest_incurred",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)

    working = frame.copy()
    currency = working.get("currency", pd.Series("", index=working.index)).fillna("").astype(str).str.strip()
    working["currency"] = currency.mask(currency == "", UNSPECIFIED_CURRENCY)
    working["_reserve"] = _numeric_series(working, "reserve_amount")
    working["_paid"] = _numeric_series(working, "paid_amount")
    has_amount = working[["_reserve", "_paid"]].notna().any(axis=1)
    working["_incurred"] = working["_reserve"].fillna(0) + working["_paid"].fillna(0)
    working.loc[~has_amount, "_incurred"] = np.nan

    rows: list[dict[str, Any]] = []
    for currency_value, group in working.groupby("currency", sort=True):
        reserve = group["_reserve"]
        paid = group["_paid"]
        incurred = group["_incurred"]
        rows.append(
            {
                "currency": currency_value,
                "claim_count": int(len(group)),
                "total_reserve": float(reserve.sum()),
                "total_paid": float(paid.sum()),
                "total_incurred": float(incurred.sum()),
                "average_reserve": float(reserve.mean()) if reserve.notna().any() else 0.0,
                "average_paid": float(paid.mean()) if paid.notna().any() else 0.0,
                "median_severity": float(incurred.median()) if incurred.notna().any() else 0.0,
                "largest_incurred": float(incurred.max()) if incurred.notna().any() else 0.0,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def build_pattern_overview(
    frame: pd.DataFrame,
    scope: dict[str, Any],
    reviews: pd.DataFrame,
    *,
    model_key: str,
    build_id: str,
) -> pd.DataFrame:
    if clean_text(scope.get("status")) != "ready":
        return pd.DataFrame()
    columns = pattern_assignment_columns(scope)
    claims = scope_claims(frame, scope)
    if "pattern_build_id" in claims:
        claims = claims[claims["pattern_build_id"].fillna("").astype(str) == build_id]
    pattern_column = columns["pattern"]
    if claims.empty or pattern_column not in claims:
        return pd.DataFrame()

    info_by_id = {str(pattern["pattern_id"]): pattern for pattern in scope.get("patterns", [])}
    reviews_by_id = pattern_review_lookup(
        reviews,
        model_key=model_key,
        build_id=build_id,
        scope_id=clean_text(scope.get("scope_id")),
    )
    pattern_ids = claims[pattern_column].fillna("").astype(str).str.strip()
    stable_claims = claims[pattern_ids != ""].copy()
    stable_claims[pattern_column] = pattern_ids[pattern_ids != ""]
    if columns["status"] in stable_claims:
        stable_claims = stable_claims[
            ~stable_claims[columns["status"]].fillna("").astype(str).str.casefold().isin({"unclassified", "noise"})
        ]

    rows: list[dict[str, Any]] = []
    for pattern_id, pattern_claims in stable_claims.groupby(pattern_column, sort=True):
        info = info_by_id.get(str(pattern_id), {})
        review = reviews_by_id.get(str(pattern_id), {})
        terms = [clean_text(term) for term in info.get("distinctive_terms", []) if clean_text(term)]
        rows.append(
            {
                "scope_id": clean_text(scope.get("scope_id")),
                "pattern_id": str(pattern_id),
                "pattern_label": clean_text(info.get("label")) or f"Pattern {pattern_id}",
                "manual_label": clean_text(review.get("manual_label")),
                "display_label": clean_text(review.get("manual_label"))
                or clean_text(info.get("label"))
                or f"Pattern {pattern_id}",
                "review_status": clean_text(review.get("review_status")) or "unreviewed",
                "review_notes": clean_text(review.get("notes")),
                "distinctive_terms": terms,
                "top_terms": ", ".join(terms[:6]),
                "attribute_lift": info.get("attribute_lift", []),
                "explanation": clean_text(info.get("explanation")),
                "representative_claims": info.get("representative_claims", []),
                "borderline_claims": info.get("borderline_claims", []),
                **_pattern_metrics(pattern_claims, columns),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["pattern_size", "pattern_id"], ascending=[False, True]).reset_index(drop=True)


def apply_pattern_filters(
    frame: pd.DataFrame,
    overview: pd.DataFrame,
    scope: dict[str, Any],
    filters: PatternFilters,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = pattern_assignment_columns(scope)
    filtered = scope_claims(frame, scope)
    for column, values in [
        ("line_of_business", filters.line_of_business),
        ("country", filters.country),
        ("claim_type", filters.claim_type),
        ("cause_of_loss", filters.cause_of_loss),
        ("claim_status", filters.claim_status),
        ("currency", filters.currencies),
    ]:
        if values and column in filtered:
            filtered = filtered[filtered[column].isin(values)]
    filtered = _apply_range(filtered, "loss_year", filters.loss_year_range)
    filtered = _apply_range(filtered, "reserve_amount", filters.reserve_amount_range)
    filtered = _apply_range(filtered, "paid_amount", filters.paid_amount_range)

    if filters.description_search:
        query = filters.description_search.casefold()
        documents = filtered.get("document", pd.Series("", index=filtered.index)).fillna("").astype(str)
        filtered = filtered[documents.str.casefold().str.contains(query, regex=False)]

    pattern_column = columns["pattern"]
    if filtered.empty or pattern_column not in filtered or overview.empty:
        return filtered.iloc[0:0].reset_index(drop=True), overview.iloc[0:0].reset_index(drop=True)
    base = overview.set_index("pattern_id")
    pattern_ids = filtered[pattern_column].fillna("").astype(str).str.strip()
    filtered = filtered[pattern_ids != ""].copy()
    filtered[pattern_column] = pattern_ids[pattern_ids != ""]

    rows = []
    for pattern_id, claims in filtered.groupby(pattern_column, sort=True):
        if pattern_id not in base.index:
            continue
        row = base.loc[pattern_id].to_dict()
        row.update({"pattern_id": pattern_id, **_pattern_metrics(claims, columns)})
        rows.append(row)
    filtered_overview = pd.DataFrame(rows)
    if filtered_overview.empty:
        return filtered.iloc[0:0].reset_index(drop=True), overview.iloc[0:0].reset_index(drop=True)

    filtered_overview = filtered_overview[filtered_overview["pattern_size"] >= filters.min_pattern_size]
    if filters.pattern_search and not filtered_overview.empty:
        query = filters.pattern_search.casefold()
        haystack = (
            filtered_overview["pattern_label"].fillna("")
            + " "
            + filtered_overview["manual_label"].fillna("")
            + " "
            + filtered_overview["top_terms"].fillna("")
        ).str.casefold()
        filtered_overview = filtered_overview[haystack.str.contains(query, regex=False)]
    if filters.review_status and not filtered_overview.empty:
        filtered_overview = filtered_overview[filtered_overview["review_status"].isin(filters.review_status)]

    visible_ids = set(filtered_overview["pattern_id"].astype(str))
    filtered = filtered[filtered[pattern_column].astype(str).isin(visible_ids)]
    return filtered.reset_index(drop=True), filtered_overview.reset_index(drop=True)


def adaptive_trend_analysis(
    frame: pd.DataFrame,
    pattern_column: str,
    *,
    window_days: int | None = None,
) -> TrendAnalysis:
    if pattern_column not in frame:
        raise ValueError(f"Claims do not contain pattern assignment column {pattern_column!r}.")
    dated = _dated_claims(frame)
    comparison = _select_comparison_window(dated, window_days)
    timeline = _claim_timeline(dated, pattern_column)
    financial_timeline = _financial_timeline(dated, pattern_column)
    signals = _trend_signals(dated, pattern_column, comparison)
    return TrendAnalysis(
        comparison=comparison,
        timeline=timeline,
        financial_timeline=financial_timeline,
        signals=signals,
    )


def trend_analysis_payload(analysis: TrendAnalysis) -> dict[str, Any]:
    comparison = None
    if analysis.comparison is not None:
        comparison = {
            "window_days": analysis.comparison.days,
            "anchor_date": analysis.comparison.anchor_date.isoformat(),
            "recent_start": analysis.comparison.recent_start.isoformat(),
            "previous_start": analysis.comparison.previous_start.isoformat(),
            "previous_end": analysis.comparison.previous_end.isoformat(),
            "minimum_claims": analysis.comparison.minimum_claims,
            "recent_claim_count": analysis.comparison.recent_claim_count,
            "previous_claim_count": analysis.comparison.previous_claim_count,
            "viable": analysis.comparison.viable,
        }
    return {
        "comparison": comparison,
        "timeline": _json_records(analysis.timeline),
        "financial_timeline": _json_records(analysis.financial_timeline),
        "signals": _json_records(analysis.signals),
    }


def beta_binomial_increase_probability(
    recent_pattern_count: int,
    recent_total: int,
    previous_pattern_count: int,
    previous_total: int,
) -> float:
    counts = (recent_pattern_count, recent_total, previous_pattern_count, previous_total)
    if any(value < 0 for value in counts):
        raise ValueError("Beta-binomial counts cannot be negative.")
    if recent_pattern_count > recent_total or previous_pattern_count > previous_total:
        raise ValueError("Pattern counts cannot exceed window totals.")

    a = recent_pattern_count + 1
    b = recent_total - recent_pattern_count + 1
    c = previous_pattern_count + 1
    d = previous_total - previous_pattern_count + 1
    log_terms = [
        _log_beta(c + index, b + d)
        - math.log(b + index)
        - _log_beta(1 + index, b)
        - _log_beta(c, d)
        for index in range(a)
    ]
    maximum = max(log_terms)
    probability = math.exp(maximum) * sum(math.exp(term - maximum) for term in log_terms)
    return float(min(1.0, max(0.0, probability)))


def rank_unusual_claims(
    frame: pd.DataFrame,
    *,
    status_column: str,
    membership_column: str,
    anomaly_column: str,
    limit: int = 100,
) -> pd.DataFrame:
    if limit < 1:
        raise ValueError("Unusual-claim limit must be at least 1.")
    missing = [column for column in (status_column, membership_column, anomaly_column) if column not in frame]
    if missing:
        raise ValueError(f"Claims are missing unusualness columns: {', '.join(missing)}")
    if frame.empty:
        return frame.copy()

    result = frame.copy()
    statuses = result[status_column].fillna("").astype(str).str.casefold()
    result["is_unclassified"] = statuses.isin({"unclassified", "noise", "emerging"})
    assigned = statuses.isin({"assigned", "stable"})
    result[membership_column] = pd.to_numeric(result[membership_column], errors="coerce")
    result[anomaly_column] = pd.to_numeric(result[anomaly_column], errors="coerce")
    result["low_membership"] = assigned & result[membership_column].le(0.5).fillna(False)
    result["high_anomaly"] = assigned & result[anomaly_column].ge(0.9).fillna(False)
    result = result[result[["is_unclassified", "low_membership", "high_anomaly"]].any(axis=1)].copy()
    if result.empty:
        return result

    result["unusual_reason"] = np.select(
        [result["is_unclassified"], result["low_membership"], result["high_anomaly"]],
        ["Unclassified / emerging", "Low pattern membership", "High anomaly score"],
        default="",
    )
    result["_anomaly_sort"] = result[anomaly_column].fillna(-np.inf)
    result["_membership_sort"] = result[membership_column].fillna(np.inf)
    sort_columns = ["is_unclassified", "_anomaly_sort", "_membership_sort"]
    ascending = [False, False, True]
    if "claim_id" in result:
        sort_columns.append("claim_id")
        ascending.append(True)
    return (
        result.sort_values(sort_columns, ascending=ascending, kind="stable")
        .head(limit)
        .drop(columns=["_anomaly_sort", "_membership_sort"])
        .reset_index(drop=True)
    )


def _pattern_metrics(claims: pd.DataFrame, columns: dict[str, str]) -> dict[str, Any]:
    membership = _numeric_series(claims, columns["membership"])
    anomaly = _numeric_series(claims, columns["anomaly"])
    dates = pd.to_datetime(claims.get("loss_date"), errors="coerce") if "loss_date" in claims else pd.Series(dtype="datetime64[ns]")
    return {
        "pattern_size": int(len(claims)),
        "dominant_line_of_business": _dominant_value(claims, "line_of_business"),
        "dominant_claim_type": _dominant_value(claims, "claim_type"),
        "dominant_cause_of_loss": _dominant_value(claims, "cause_of_loss"),
        "dominant_country": _dominant_value(claims, "country"),
        "mean_membership_strength": float(membership.mean()) if membership.notna().any() else 0.0,
        "mean_anomaly_score": float(anomaly.mean()) if anomaly.notna().any() else 0.0,
        "first_loss_date": dates.min().date().isoformat() if dates.notna().any() else "",
        "last_loss_date": dates.max().date().isoformat() if dates.notna().any() else "",
        "currency_financials": currency_financials(claims).to_dict(orient="records"),
    }


def _select_comparison_window(dated: pd.DataFrame, window_days: int | None) -> ComparisonWindow | None:
    if window_days is not None and window_days not in COMPARISON_WINDOWS:
        allowed = ", ".join(str(days) for days in COMPARISON_WINDOWS)
        raise ValueError(f"Comparison window must be one of: {allowed} days.")
    if dated.empty:
        return None

    threshold = min(30, max(5, math.ceil(0.02 * len(dated))))
    candidates = (window_days,) if window_days is not None else COMPARISON_WINDOWS
    anchor = dated["_loss_date"].max().normalize()
    selected: ComparisonWindow | None = None
    for days in candidates:
        recent_start = anchor - pd.Timedelta(days=days - 1)
        previous_end = recent_start - pd.Timedelta(days=1)
        previous_start = previous_end - pd.Timedelta(days=days - 1)
        recent_count = int(dated["_loss_date"].between(recent_start, anchor).sum())
        previous_count = int(dated["_loss_date"].between(previous_start, previous_end).sum())
        selected = ComparisonWindow(
            days=days,
            anchor_date=anchor.date(),
            recent_start=recent_start.date(),
            previous_start=previous_start.date(),
            previous_end=previous_end.date(),
            minimum_claims=threshold,
            recent_claim_count=recent_count,
            previous_claim_count=previous_count,
            viable=recent_count >= threshold and previous_count >= threshold,
        )
        if selected.viable:
            return selected
    return selected if window_days is not None else None


def _trend_signals(
    dated: pd.DataFrame,
    pattern_column: str,
    comparison: ComparisonWindow | None,
) -> pd.DataFrame:
    columns = [
        "pattern_id",
        "recent_claim_count",
        "previous_claim_count",
        "recent_share",
        "previous_share",
        "share_change",
        "increase_probability",
        "is_rising",
        "is_emerging",
    ]
    if comparison is None or not comparison.viable:
        return pd.DataFrame(columns=columns)

    recent_start = pd.Timestamp(comparison.recent_start)
    anchor = pd.Timestamp(comparison.anchor_date)
    previous_start = pd.Timestamp(comparison.previous_start)
    previous_end = pd.Timestamp(comparison.previous_end)
    recent = dated[dated["_loss_date"].between(recent_start, anchor)]
    previous = dated[dated["_loss_date"].between(previous_start, previous_end)]
    recent_ids = recent[pattern_column].fillna("").astype(str).str.strip()
    previous_ids = previous[pattern_column].fillna("").astype(str).str.strip()
    pattern_ids = sorted(
        pattern_id
        for pattern_id in set(recent_ids) | set(previous_ids)
        if pattern_id and pattern_id.casefold() != "unclassified"
    )

    rows = []
    for pattern_id in pattern_ids:
        recent_count = int((recent_ids == pattern_id).sum())
        previous_count = int((previous_ids == pattern_id).sum())
        recent_share = recent_count / len(recent)
        previous_share = previous_count / len(previous)
        probability = beta_binomial_increase_probability(
            recent_count,
            len(recent),
            previous_count,
            len(previous),
        )
        rows.append(
            {
                "pattern_id": pattern_id,
                "recent_claim_count": recent_count,
                "previous_claim_count": previous_count,
                "recent_share": recent_share,
                "previous_share": previous_share,
                "share_change": recent_share - previous_share,
                "increase_probability": probability,
                "is_rising": recent_count >= 3 and recent_share > previous_share and probability >= 0.9,
                "is_emerging": recent_count >= 3 and previous_count == 0,
            }
        )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["is_emerging", "is_rising", "share_change", "pattern_id"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def _claim_timeline(dated: pd.DataFrame, pattern_column: str) -> pd.DataFrame:
    columns = ["period", "pattern_id", "claim_count", "total_claim_count", "claim_share"]
    if dated.empty:
        return pd.DataFrame(columns=columns)
    working = dated.copy()
    working["period"] = working["_loss_date"].dt.to_period("M").dt.to_timestamp()
    working["pattern_id"] = working[pattern_column].fillna("").astype(str).str.strip()
    totals = working.groupby("period").size().rename("total_claim_count")
    assigned = working[working["pattern_id"] != ""]
    if assigned.empty:
        return pd.DataFrame(columns=columns)
    result = assigned.groupby(["period", "pattern_id"]).size().rename("claim_count").reset_index()
    result = result.join(totals, on="period")
    result["claim_share"] = result["claim_count"] / result["total_claim_count"]
    return result[columns].sort_values(["period", "pattern_id"]).reset_index(drop=True)


def _financial_timeline(dated: pd.DataFrame, pattern_column: str) -> pd.DataFrame:
    columns = [
        "period",
        "pattern_id",
        "currency",
        "claim_count",
        "total_reserve",
        "total_paid",
        "median_severity",
    ]
    if dated.empty:
        return pd.DataFrame(columns=columns)
    working = dated.copy()
    working["period"] = working["_loss_date"].dt.to_period("M").dt.to_timestamp()
    working["pattern_id"] = working[pattern_column].fillna("").astype(str).str.strip()
    working = working[working["pattern_id"] != ""]
    if working.empty:
        return pd.DataFrame(columns=columns)
    currency = working.get("currency", pd.Series("", index=working.index)).fillna("").astype(str).str.strip()
    working["currency"] = currency.mask(currency == "", UNSPECIFIED_CURRENCY)
    working["_reserve"] = _numeric_series(working, "reserve_amount")
    working["_paid"] = _numeric_series(working, "paid_amount")
    has_amount = working[["_reserve", "_paid"]].notna().any(axis=1)
    working["_severity"] = working["_reserve"].fillna(0) + working["_paid"].fillna(0)
    working.loc[~has_amount, "_severity"] = np.nan

    result = (
        working.groupby(["period", "pattern_id", "currency"], sort=True)
        .agg(
            claim_count=("pattern_id", "size"),
            total_reserve=("_reserve", "sum"),
            total_paid=("_paid", "sum"),
            median_severity=("_severity", "median"),
        )
        .reset_index()
    )
    for column in ["total_reserve", "total_paid", "median_severity"]:
        result[column] = result[column].fillna(0).astype(float)
    return result[columns]


def _dated_claims(frame: pd.DataFrame) -> pd.DataFrame:
    if "loss_date" not in frame:
        return frame.iloc[0:0].assign(_loss_date=pd.Series(dtype="datetime64[ns]"))
    result = frame.copy()
    result["_loss_date"] = pd.to_datetime(result["loss_date"], errors="coerce")
    return result[result["_loss_date"].notna()].copy()


def _numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _dominant_value(frame: pd.DataFrame, column: str) -> str:
    if column not in frame:
        return ""
    values = frame[column].dropna().astype(str)
    return values.value_counts().index[0] if not values.empty else ""


def _apply_range(
    frame: pd.DataFrame,
    column: str,
    bounds: tuple[int | float | None, int | float | None],
) -> pd.DataFrame:
    lower, upper = bounds
    if column not in frame or (lower is None and upper is None):
        return frame
    values = pd.to_numeric(frame[column], errors="coerce")
    mask = pd.Series(True, index=frame.index)
    if lower is not None:
        mask &= values >= lower
    if upper is not None:
        mask &= values <= upper
    return frame[mask]


def _log_beta(left: int, right: int) -> float:
    return math.lgamma(left) + math.lgamma(right) - math.lgamma(left + right)


def _json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))
