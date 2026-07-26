from __future__ import annotations

import pandas as pd

from app.search_page import result_card_html, result_description, score_details_html


def test_result_card_renders_cortex_result_without_empty_metadata_sections() -> None:
    row = pd.Series(
        {
            "claim_id": "1",
            "claim_description": "Pipe leak in building.",
        }
    )

    html = result_card_html(1, row)

    assert html.startswith('<div class="claim-result-card">')
    assert "Managed retrieval" in html
    assert "Snowflake Cortex" in html
    assert "claim-chip-row" not in html
    assert "claim-tile-row" not in html
    assert "Pipe leak in building." in html


def test_result_card_renders_only_cortex_score_details() -> None:
    row = pd.Series(
        {
            "claim_id": "1",
            "claim_description": "Pipe leak in building.",
            "cortex_cosine_similarity": 0.879,
            "cortex_text_match": 1.4,
            "cortex_reranker_score": 0.915,
        }
    )

    html = result_card_html(1, row)
    score_html = score_details_html(row)

    assert "claim-score-detail-grid" in html
    assert score_html.startswith('<div class="claim-score-details">')
    assert "\n" not in score_html
    assert "Cortex cosine similarity" in html
    assert "Cortex text match" in html
    assert "Cortex reranker" in html


def test_result_description_falls_back_to_other_search_fields() -> None:
    row = pd.Series(
        {
            "claim_description": "",
            "cause_of_loss": "Pipe leakage",
            "damaged_object": "Warehouse stock",
        }
    )

    assert result_description(row) == (
        "Cause of loss: Pipe leakage | Damaged object: Warehouse stock"
    )
