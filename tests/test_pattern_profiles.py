from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from src.clustering import PATTERN_ARTIFACT_SCHEMA_VERSION
from src.pattern_profiles import (
    PatternFilters,
    adaptive_trend_analysis,
    apply_pattern_filters,
    beta_binomial_increase_probability,
    build_pattern_overview,
    currency_financials,
    pattern_assignment_columns,
    rank_unusual_claims,
    scope_artifact,
    scope_claims,
    trend_analysis_payload,
)


def test_scope_helpers_filter_portfolio_and_line_scopes() -> None:
    artifact = sample_artifact()
    claims = sample_claims()

    portfolio = scope_artifact(artifact, "portfolio")
    line = {
        "scope_id": "line:Property",
        "scope_type": "line_of_business",
        "scope_value": "Property",
    }

    assert pattern_assignment_columns(portfolio)["pattern"] == "portfolio_pattern_id"
    assert len(scope_claims(claims, portfolio)) == 4
    assert pattern_assignment_columns(line)["pattern"] == "portfolio_pattern_id"
    assert scope_claims(claims, line)["claim_id"].tolist() == ["C1", "C2", "C3"]
    with pytest.raises(ValueError, match="no scope"):
        scope_artifact(artifact, "line:Property")


def test_currency_financials_never_combines_currencies() -> None:
    result = currency_financials(sample_claims()).set_index("currency")

    assert result.loc["EUR", "claim_count"] == 3
    assert result.loc["EUR", "total_reserve"] == 600.0
    assert result.loc["USD", "total_reserve"] == 1000.0
    assert result.loc["EUR", "median_severity"] == 220.0


def test_pattern_overview_and_filters_recalculate_visible_metrics() -> None:
    claims = sample_claims()
    scope = scope_artifact(sample_artifact(), "portfolio")
    reviews = pd.DataFrame(
        [
            {
                "model_key": "model-a",
                "build_id": "build-1",
                "scope_id": "portfolio",
                "pattern_id": "p-water",
                "manual_label": "Escape of water",
                "review_status": "accepted",
                "notes": "Useful",
                "updated_at_utc": "2026-01-01T00:00:00Z",
            }
        ]
    )
    overview = build_pattern_overview(
        claims,
        scope,
        reviews,
        model_key="model-a",
        build_id="build-1",
    )
    filtered_claims, filtered_overview = apply_pattern_filters(
        claims,
        overview,
        scope,
        PatternFilters(
            claim_type=["Water"],
            reserve_amount_range=(0, 150),
            description_search="pipe",
            pattern_search="escape",
            review_status=["accepted"],
        ),
    )

    water = overview[overview["pattern_id"] == "p-water"].iloc[0]
    assert water["display_label"] == "Escape of water"
    assert water["pattern_size"] == 2
    assert water["currency_financials"][0]["currency"] == "EUR"
    assert filtered_claims["claim_id"].tolist() == ["C1"]
    assert filtered_overview.iloc[0]["pattern_size"] == 1


def test_adaptive_trends_choose_shortest_viable_window_and_flag_emergence() -> None:
    anchor = date(2026, 6, 30)
    rows = []
    for index in range(5):
        rows.append(
            {
                "claim_id": f"R{index}",
                "loss_date": anchor - timedelta(days=index),
                "portfolio_pattern_id": "p-new",
                "reserve_amount": 100,
                "paid_amount": 25,
                "currency": "EUR",
            }
        )
        rows.append(
            {
                "claim_id": f"P{index}",
                "loss_date": anchor - timedelta(days=30 + index),
                "portfolio_pattern_id": "p-old",
                "reserve_amount": 50,
                "paid_amount": 10,
                "currency": "USD",
            }
        )

    analysis = adaptive_trend_analysis(pd.DataFrame(rows), "portfolio_pattern_id")
    emerging = analysis.signals.set_index("pattern_id").loc["p-new"]

    assert analysis.comparison is not None
    assert analysis.comparison.days == 30
    assert analysis.comparison.viable
    assert emerging["is_emerging"] == True  # noqa: E712
    assert emerging["is_rising"] == True  # noqa: E712
    assert emerging["increase_probability"] >= 0.9
    assert set(analysis.financial_timeline["currency"]) == {"EUR", "USD"}
    assert analysis.timeline["claim_share"].between(0, 1).all()
    payload = trend_analysis_payload(analysis)
    assert payload["comparison"]["window_days"] == 30
    assert payload["comparison"]["anchor_date"] == "2026-06-30"
    assert payload["signals"][0]["is_emerging"] is True


def test_sparse_or_overridden_trends_suppress_rankings() -> None:
    claims = pd.DataFrame(
        [
            {"loss_date": "2026-01-01", "portfolio_pattern_id": "p1"},
            {"loss_date": "2025-01-01", "portfolio_pattern_id": "p1"},
        ]
    )

    automatic = adaptive_trend_analysis(claims, "portfolio_pattern_id")
    overridden = adaptive_trend_analysis(claims, "portfolio_pattern_id", window_days=90)

    assert automatic.comparison is None
    assert not automatic.timeline.empty
    assert automatic.signals.empty
    assert overridden.comparison is not None
    assert not overridden.comparison.viable
    assert overridden.signals.empty
    with pytest.raises(ValueError, match="must be one of"):
        adaptive_trend_analysis(claims, "portfolio_pattern_id", window_days=60)


def test_beta_binomial_probability_is_deterministic_and_validated() -> None:
    assert beta_binomial_increase_probability(0, 0, 0, 0) == pytest.approx(0.5)
    assert beta_binomial_increase_probability(5, 5, 0, 5) > 0.99
    assert beta_binomial_increase_probability(0, 5, 5, 5) < 0.01
    with pytest.raises(ValueError, match="cannot exceed"):
        beta_binomial_increase_probability(6, 5, 0, 5)


def test_unusual_claims_prioritize_noise_then_anomaly_and_membership() -> None:
    claims = pd.DataFrame(
        [
            {"claim_id": "C1", "status": "stable", "membership": 0.9, "anomaly": 0.2},
            {"claim_id": "C2", "status": "stable", "membership": 0.4, "anomaly": 0.7},
            {"claim_id": "C3", "status": "stable", "membership": 0.8, "anomaly": 0.95},
            {"claim_id": "C4", "status": "unclassified", "membership": 0.1, "anomaly": 0.5},
            {"claim_id": "C5", "status": "insufficient_data", "membership": 0.0, "anomaly": 0.0},
        ]
    )

    unusual = rank_unusual_claims(
        claims,
        status_column="status",
        membership_column="membership",
        anomaly_column="anomaly",
    )

    assert unusual["claim_id"].tolist() == ["C4", "C3", "C2"]
    assert unusual.iloc[0]["unusual_reason"] == "Unclassified / emerging"
    assert "C1" not in set(unusual["claim_id"])
    assert "C5" not in set(unusual["claim_id"])


def sample_claims() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "claim_id": "C1",
                "document": "Burst pipe flooded office",
                "line_of_business": "Property",
                "claim_type": "Water",
                "cause_of_loss": "Pipe",
                "country": "DE",
                "claim_status": "Open",
                "loss_date": "2026-01-10",
                "loss_year": 2026,
                "currency": "EUR",
                "reserve_amount": 100.0,
                "paid_amount": 20.0,
                "portfolio_pattern_id": "p-water",
                "portfolio_pattern_status": "stable",
                "portfolio_membership_strength": 0.9,
                "portfolio_anomaly_score": 0.1,
            },
            {
                "claim_id": "C2",
                "document": "Sprinkler water leak",
                "line_of_business": "Property",
                "claim_type": "Water",
                "cause_of_loss": "Leak",
                "country": "AT",
                "claim_status": "Closed",
                "loss_date": "2026-01-20",
                "loss_year": 2026,
                "currency": "EUR",
                "reserve_amount": 200.0,
                "paid_amount": 20.0,
                "portfolio_pattern_id": "p-water",
                "portfolio_pattern_status": "stable",
                "portfolio_membership_strength": 0.8,
                "portfolio_anomaly_score": 0.2,
            },
            {
                "claim_id": "C3",
                "document": "Electrical fire",
                "line_of_business": "Property",
                "claim_type": "Fire",
                "cause_of_loss": "Electrical",
                "country": "DE",
                "claim_status": "Open",
                "loss_date": "2026-02-01",
                "loss_year": 2026,
                "currency": "EUR",
                "reserve_amount": 300.0,
                "paid_amount": 50.0,
                "portfolio_pattern_id": "p-fire",
                "portfolio_pattern_status": "stable",
                "portfolio_membership_strength": 0.7,
                "portfolio_anomaly_score": 0.3,
            },
            {
                "claim_id": "C4",
                "document": "Injured visitor",
                "line_of_business": "Liability",
                "claim_type": "Injury",
                "cause_of_loss": "Slip",
                "country": "US",
                "claim_status": "Open",
                "loss_date": "2026-02-10",
                "loss_year": 2026,
                "currency": "USD",
                "reserve_amount": 1000.0,
                "paid_amount": 100.0,
                "portfolio_pattern_id": "",
                "portfolio_pattern_status": "unclassified",
                "portfolio_membership_strength": 0.0,
                "portfolio_anomaly_score": 1.0,
            },
        ]
    )


def sample_artifact() -> dict:
    return {
        "schema_version": PATTERN_ARTIFACT_SCHEMA_VERSION,
        "build_id": "build-1",
        "scopes": [
            {
                "scope_id": "portfolio",
                "scope_type": "portfolio",
                "status": "ready",
                "patterns": [
                    {
                        "pattern_id": "p-water",
                        "label": "Water losses",
                        "distinctive_terms": ["water", "pipe"],
                        "attribute_lift": [],
                        "explanation": "Water and pipe terms are distinctive.",
                    },
                    {
                        "pattern_id": "p-fire",
                        "label": "Fire losses",
                        "distinctive_terms": ["fire"],
                        "attribute_lift": [],
                        "explanation": "Fire is distinctive.",
                    },
                ],
            },
        ],
    }
