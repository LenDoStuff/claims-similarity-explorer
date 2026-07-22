import numpy as np
import pandas as pd

from app.pattern_page import (
    build_pattern_diagram_figure,
    convex_hull_points,
    selected_pattern_panel_html,
)


def test_pattern_diagram_labels_clusters_and_highlights_selection() -> None:
    points = pd.DataFrame(
        [
            {"claim_id": "W-1", "description": "Pipe leak", "x": 0.0, "y": 0.0, "pattern_id": "water", "membership_strength": 0.7},
            {"claim_id": "W-2", "description": "Burst pipe", "x": 0.3, "y": 0.1, "pattern_id": "water", "membership_strength": 0.8},
            {"claim_id": "W-3", "description": "Water escape", "x": 0.1, "y": 0.4, "pattern_id": "water", "membership_strength": 0.9},
            {"claim_id": "F-1", "description": "Kitchen fire", "x": 4.0, "y": 3.9, "pattern_id": "fire", "membership_strength": 0.75},
            {"claim_id": "F-2", "description": "Electrical fire", "x": 4.4, "y": 4.1, "pattern_id": "fire", "membership_strength": 0.9},
            {"claim_id": "F-3", "description": "Smoke loss", "x": 4.1, "y": 4.5, "pattern_id": "fire", "membership_strength": 1.0},
            {"claim_id": "U-1", "description": "Novel loss", "x": 2.0, "y": 2.0, "pattern_id": "", "membership_strength": 0.0},
        ]
    )
    overview = pd.DataFrame(
        [
            {"pattern_id": "water", "display_label": "Water leakage"},
            {"pattern_id": "fire", "display_label": "Fire losses"},
        ]
    )

    figure = build_pattern_diagram_figure(
        points,
        overview,
        "pattern_id",
        "fire",
        compact=True,
    )

    traces = {trace.name: trace for trace in figure.data}
    assert np.min(traces["Fire losses"].marker.size) > np.min(
        traces["Water leakage"].marker.size
    )
    assert np.min(traces["Fire losses"].marker.opacity) > np.max(
        traces["Water leakage"].marker.opacity
    )
    assert traces["Unclassified"].marker.symbol == "x"
    assert traces["Unclassified"].marker.color == "#8A96A8"
    assert traces["Fire losses outline"].fill == "toself"
    assert traces["Water leakage outline"].fill == "toself"
    assert len(figure.layout.shapes) == 0
    annotation_text = " ".join(annotation.text for annotation in figure.layout.annotations)
    assert "Water leakage" in annotation_text
    assert "Fire losses" in annotation_text
    assert "Unclassified" in annotation_text
    assert figure.layout.xaxis.title.text == "UMAP 1"
    assert figure.layout.yaxis.title.text == "UMAP 2"
    assert figure.layout.yaxis.scaleanchor == "x"
    assert figure.layout.dragmode == "zoom"
    assert figure.layout.height == 370


def test_convex_hull_is_closed_and_skips_collinear_points() -> None:
    hull = convex_hull_points(
        pd.Series([0.0, 1.0, 1.0, 0.0, 0.5]),
        pd.Series([0.0, 0.0, 1.0, 1.0, 0.5]),
    )

    assert len(hull) == 5
    assert hull[0] == hull[-1]
    assert convex_hull_points(
        pd.Series([0.0, 1.0, 2.0]),
        pd.Series([0.0, 0.0, 0.0]),
    ) == []


def test_selected_pattern_panel_keeps_financials_separate_by_currency() -> None:
    profile = {
        "display_label": "Pipe Leakage / Appliance Hose Failure / Water",
        "visible_size": 2,
        "visible_share": 0.2,
        "mean_membership_strength": 0.98,
        "dominant_claim_type": "Water Damage",
        "dominant_cause_of_loss": "Pipe Leakage",
        "distinctive_terms": ["water", "pipe"],
        "currency_financials": [
            {
                "currency": "EUR",
                "total_reserve": 100_000,
                "total_paid": 25_000,
                "reserve_share": 0.1,
                "paid_share": 0.05,
            },
            {
                "currency": "CHF",
                "total_reserve": 70_000,
                "total_paid": 10_000,
                "reserve_share": 0.2,
                "paid_share": 0.08,
            },
        ],
    }
    claims = pd.DataFrame(
        [
            {
                "claim_id": "C-1",
                "document": "Claim description: Pipe leaked into warehouse",
                "currency": "EUR",
                "reserve_amount": 100_000,
                "paid_amount": 25_000,
                "loss_date": "2026-01-10",
            }
        ]
    )

    html = selected_pattern_panel_html(profile, claims)

    assert "Pipe Leakage" in html
    assert "EUR" in html and "CHF" in html
    assert "100,000</b> reserve" in html
    assert "70,000</b> reserve" in html
    assert "Pipe leaked into warehouse" in html
