from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


REVIEW_STATUSES = ["unreviewed", "accepted", "needs_split", "needs_merge", "too_mixed", "not_useful"]
REVIEW_COLUMNS = [
    "model_key",
    "build_id",
    "scope_id",
    "pattern_id",
    "manual_label",
    "review_status",
    "notes",
    "updated_at_utc",
]


def load_pattern_reviews(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=REVIEW_COLUMNS)

    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("reviews", [])
    if not isinstance(rows, list):
        raise ValueError("Pattern review file must contain a reviews list.")
    if not rows:
        return pd.DataFrame(columns=REVIEW_COLUMNS)

    missing = [column for column in REVIEW_COLUMNS if any(column not in row for row in rows)]
    if missing:
        raise ValueError(f"Pattern review file is missing columns: {', '.join(missing)}")
    return pd.DataFrame(rows).reindex(columns=REVIEW_COLUMNS)


def save_pattern_review(
    path: Path,
    *,
    model_key: str,
    build_id: str,
    scope_id: str,
    pattern_id: str,
    manual_label: str,
    review_status: str,
    notes: str,
) -> None:
    if review_status not in REVIEW_STATUSES:
        raise ValueError(f"Unknown review status: {review_status}")
    key_values = {
        "model_key": model_key.strip(),
        "build_id": build_id.strip(),
        "scope_id": scope_id.strip(),
        "pattern_id": str(pattern_id).strip(),
    }
    missing = [key for key, value in key_values.items() if not value]
    if missing:
        raise ValueError(f"Pattern review key cannot be empty: {', '.join(missing)}")

    reviews = load_pattern_reviews(path).to_dict(orient="records")
    row = {
        **key_values,
        "manual_label": manual_label.strip(),
        "review_status": review_status,
        "notes": notes.strip(),
        "updated_at_utc": datetime.now(UTC).isoformat(),
    }
    reviews = [
        review
        for review in reviews
        if not all(review[key] == value for key, value in key_values.items())
    ]
    reviews.append(row)

    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"schema_version": 1, "reviews": reviews}
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    temporary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary_path.replace(path)


def pattern_review_lookup(
    reviews: pd.DataFrame,
    *,
    model_key: str,
    build_id: str,
    scope_id: str,
) -> dict[str, dict[str, Any]]:
    if reviews.empty:
        return {}
    missing = [column for column in REVIEW_COLUMNS if column not in reviews]
    if missing:
        raise ValueError(f"Pattern reviews are missing columns: {', '.join(missing)}")
    selected = reviews[
        (reviews["model_key"] == model_key)
        & (reviews["build_id"] == build_id)
        & (reviews["scope_id"] == scope_id)
    ]
    return {str(row["pattern_id"]): row.to_dict() for _, row in selected.iterrows()}
