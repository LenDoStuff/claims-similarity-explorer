from __future__ import annotations

import pandas as pd

from app.search_page import result_card_html, result_description, score_details_html


def test_result_card_omits_empty_metadata_sections() -> None:
    row = pd.Series(
        {
            "claim_id": "1",
            "document": "Claim description: Pipe leak in building.",
            "final_score": 0.8,
        }
    )

    html = result_card_html(1, row)

    assert html.startswith('<div class="claim-result-card">')
    assert '<div class="claim-score-block">' in html
    assert '\n    <div class="claim-score-block">' not in html
    assert "claim-chip-row" not in html
    assert "claim-tile-row" not in html
    assert "Pipe leak in building." in html


def test_result_card_score_details_are_grid_without_duplicate_similarity() -> None:
    row = pd.Series(
        {
            "claim_id": "1",
            "document": "Claim description: Pipe leak in building.",
            "final_score": 0.915,
            "semantic_score": 0.879,
            "similarity": 0.879,
            "bm25_score": 1.0,
            "distance": 0.121,
        }
    )

    html = result_card_html(1, row)
    score_html = score_details_html(row)

    assert "claim-score-detail-grid" in html
    assert score_html.startswith('<div class="claim-score-details">')
    assert "\n" not in score_html
    assert "Semantic similarity" in html
    assert "BM25 normalized" in html
    assert "Chroma distance" in html
    assert "<span>|</span>" not in html
    assert "similarity 0.879" not in html


def test_result_description_falls_back_to_other_search_fields() -> None:
    row = pd.Series(
        {
            "document": "",
            "cause_of_loss": "Pipe leakage",
            "damaged_object": "Warehouse stock",
        }
    )

    assert result_description(row) == (
        "Cause of loss: Pipe leakage | Damaged object: Warehouse stock"
    )


def test_result_description_uses_only_description_from_embedding_document() -> None:
    row = pd.Series(
        {
            "document": (
                "Claim description: Pipe leak in building.\n"
                "Damaged object: Warehouse stock\n"
                "Cause of loss: Pipe leakage"
            )
        }
    )

    assert result_description(row) == "Pipe leak in building."
