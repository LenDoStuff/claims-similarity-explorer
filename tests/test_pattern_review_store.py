from __future__ import annotations

import json

import pytest

from src.pattern_review_store import (
    REVIEW_COLUMNS,
    load_pattern_reviews,
    pattern_review_lookup,
    save_pattern_review,
)


def test_pattern_reviews_are_keyed_by_model_build_scope_and_pattern(tmp_path) -> None:
    path = tmp_path / "pattern_reviews.json"
    assert load_pattern_reviews(path).columns.tolist() == REVIEW_COLUMNS

    save_pattern_review(
        path,
        model_key="model-a",
        build_id="build-1",
        scope_id="portfolio",
        pattern_id="p-water",
        manual_label=" Water escape ",
        review_status="accepted",
        notes=" Useful ",
    )
    save_pattern_review(
        path,
        model_key="model-a",
        build_id="build-1",
        scope_id="portfolio",
        pattern_id="p-water",
        manual_label="Water leakage",
        review_status="needs_split",
        notes="Two pipe types",
    )
    save_pattern_review(
        path,
        model_key="model-a",
        build_id="build-2",
        scope_id="portfolio",
        pattern_id="p-water",
        manual_label="New build label",
        review_status="accepted",
        notes="",
    )

    reviews = load_pattern_reviews(path)
    lookup = pattern_review_lookup(
        reviews,
        model_key="model-a",
        build_id="build-1",
        scope_id="portfolio",
    )
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == 1
    assert len(reviews) == 2
    assert lookup["p-water"]["manual_label"] == "Water leakage"
    assert lookup["p-water"]["review_status"] == "needs_split"


def test_pattern_review_rejects_invalid_status_and_empty_key(tmp_path) -> None:
    kwargs = {
        "model_key": "model-a",
        "build_id": "build-1",
        "scope_id": "portfolio",
        "pattern_id": "p1",
        "manual_label": "",
        "review_status": "done",
        "notes": "",
    }
    with pytest.raises(ValueError, match="Unknown review status"):
        save_pattern_review(tmp_path / "reviews.json", **kwargs)

    kwargs.update(review_status="accepted", pattern_id="")
    with pytest.raises(ValueError, match="cannot be empty"):
        save_pattern_review(tmp_path / "reviews.json", **kwargs)
