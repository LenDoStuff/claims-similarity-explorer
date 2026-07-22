from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.clustering import (
    DEFAULT_PATTERN_FIELD_WEIGHTS,
    DEFAULT_RESOLUTION,
    DEFAULT_SEMANTIC_WEIGHT,
    PATTERN_ARTIFACT_SCHEMA_VERSION,
    PATTERN_RESOLUTIONS,
    PATTERN_TEXT_FIELDS,
    assign_patterns,
    build_pattern_map,
    build_pattern_scope,
    load_pattern_input,
    normalize_text_field_weights,
    pattern_field_texts,
)
from src.config import AppConfig, ModelConfig
from src.diagnostics import read_json
from src.indexing import stable_hash
from src.pattern_profiles import adaptive_trend_analysis, trend_analysis_payload
from src.text_preprocessing import clean_text


_BUILD_LOCKS: dict[str, threading.Lock] = {}
_BUILD_LOCKS_GUARD = threading.Lock()


@dataclass(frozen=True)
class PatternBuildResult:
    summary: dict[str, Any]
    pattern_map: dict[str, Any]
    summary_path: Path
    map_path: Path


def build_cluster_artifacts(
    config: AppConfig,
    model_config: ModelConfig,
    collection: Any,
    manifest: dict[str, Any],
    *,
    resolution: str = DEFAULT_RESOLUTION,
    scope_type: str = "portfolio",
    scope_value: str | None = None,
    min_cluster_size: int | None = None,
    min_samples: int | None = None,
    text_fields: tuple[str, ...] = PATTERN_TEXT_FIELDS,
    field_weights: dict[str, float] | None = None,
    semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
    force: bool = False,
) -> PatternBuildResult:
    index_hash = clean_text(manifest.get("index_hash"))
    if not index_hash:
        raise ValueError("The active index manifest has no index_hash.")

    analysis_config = pattern_analysis_config(
        resolution=resolution,
        scope_type=scope_type,
        scope_value=scope_value,
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        text_fields=text_fields,
        field_weights=field_weights,
        semantic_weight=semantic_weight,
    )
    summary_path = config.clusters_path_for_model(model_config.key)
    map_path = config.cluster_map_path_for_model(model_config.key)
    lock = _build_lock(summary_path)
    with lock:
        if not force:
            current = _current_result(
                summary_path,
                map_path,
                index_hash=index_hash,
                analysis_config=analysis_config,
                source_record_count=collection.count(),
            )
            if current is not None:
                return current
        return _build_cluster_artifacts(
            model_config,
            collection,
            manifest,
            analysis_config=analysis_config,
            summary_path=summary_path,
            map_path=map_path,
        )


def _build_cluster_artifacts(
    model_config: ModelConfig,
    collection: Any,
    manifest: dict[str, Any],
    *,
    analysis_config: dict[str, Any],
    summary_path: Path,
    map_path: Path,
) -> PatternBuildResult:
    index_hash = clean_text(manifest["index_hash"])
    all_ids, all_documents, all_metadatas = load_pattern_input(collection)
    if len(all_ids) < 3:
        raise ValueError("At least 3 indexed claims are required to discover patterns.")
    ids, documents, metadatas = scoped_pattern_input(
        all_ids,
        all_documents,
        all_metadatas,
        scope_type=analysis_config["scope_type"],
        scope_value=analysis_config["scope_value"],
    )
    if len(ids) < 3:
        scope_label = analysis_config["scope_value"] or "portfolio"
        raise ValueError(
            f"The selected scope {scope_label!r} has {len(ids)} claims; at least 3 are required."
        )
    field_texts = pattern_field_texts(
        documents,
        metadatas,
        tuple(analysis_config["text_fields"]),
    )
    semantic_embeddings = embed_pattern_fields(
        model_config,
        field_texts,
        semantic_weight=analysis_config["semantic_weight"],
    )

    scope_id = (
        "portfolio"
        if analysis_config["scope_type"] == "portfolio"
        else f"line:{analysis_config['scope_value']}"
    )
    analysis_scope, assignments, features = build_pattern_scope(
        ids,
        documents,
        metadatas,
        field_texts,
        semantic_embeddings,
        scope_id=scope_id,
        scope_type=analysis_config["scope_type"],
        scope_value=analysis_config["scope_value"],
        resolution=analysis_config["resolution"],
        field_weights=analysis_config["field_weights"],
        semantic_weight=analysis_config["semantic_weight"],
        min_cluster_size=analysis_config["min_cluster_size"],
        min_samples=analysis_config["min_samples"],
    )
    scopes = [analysis_scope]

    analytics_frame = _analytics_frame(
        ids,
        documents,
        metadatas,
        assignments,
    )
    for scope in scopes:
        _enrich_scope_analytics(scope, analytics_frame)

    pattern_map = build_pattern_map(
        ids,
        documents,
        features,
        assignments,
    )
    created_at = datetime.now(UTC).isoformat()
    feature_recipe = {
        "text_fields": analysis_config["text_fields"],
        "field_weights": analysis_config["field_weights"],
        "semantic_weight": analysis_config["semantic_weight"],
        "keyword_weight": analysis_config["keyword_weight"],
        "semantic_source": "fresh_field_embeddings",
        "keyword_representation": "word_tfidf_1_2_grams_svd_64",
    }
    build_id = stable_hash(
        {
            "index_hash": index_hash,
            "model_key": model_config.key,
            "analysis_config": analysis_config,
            "features": feature_recipe,
            "created_at_utc": created_at,
        }
    )[:16]
    shared_metadata = {
        "schema_version": PATTERN_ARTIFACT_SCHEMA_VERSION,
        "build_id": build_id,
        "index_hash": index_hash,
        "created_at_utc": created_at,
        "resolution": analysis_config["resolution"],
        "analysis_config": analysis_config,
        "features": feature_recipe,
    }
    summary = {
        **shared_metadata,
        "algorithm": "HDBSCAN",
        "source_record_count": len(all_ids),
        "record_count": len(ids),
        "scopes": scopes,
    }
    pattern_map.update(shared_metadata)

    staged_summary: Path | None = None
    staged_map: Path | None = None
    try:
        staged_summary = _stage_json(summary_path, summary)
        staged_map = _stage_json(map_path, pattern_map)
        assign_patterns(
            collection,
            ids,
            build_id=build_id,
            portfolio_assignments=assignments,
            clear_ids=all_ids,
        )
        os.replace(staged_summary, summary_path)
        os.replace(staged_map, map_path)
    finally:
        if staged_summary is not None:
            staged_summary.unlink(missing_ok=True)
        if staged_map is not None:
            staged_map.unlink(missing_ok=True)
    return PatternBuildResult(summary, pattern_map, summary_path, map_path)


def embed_pattern_fields(
    model_config: ModelConfig,
    field_texts: dict[str, list[str]],
    *,
    semantic_weight: float,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    if semantic_weight == 0:
        return {}
    from src.embeddings import load_embedding_model

    model = load_embedding_model(str(model_config.model_dir))
    result: dict[str, np.ndarray] = {}
    for field, texts in field_texts.items():
        embeddings = model.encode_passages(texts, batch_size=batch_size)
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or len(matrix) != len(texts):
            raise ValueError(f"Embedding output does not match selected field: {field}.")
        result[field] = matrix
    return result


def pattern_analysis_config(
    *,
    resolution: str = DEFAULT_RESOLUTION,
    scope_type: str = "portfolio",
    scope_value: str | None = None,
    min_cluster_size: int | None = None,
    min_samples: int | None = None,
    text_fields: tuple[str, ...] = PATTERN_TEXT_FIELDS,
    field_weights: dict[str, float] | None = None,
    semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
) -> dict[str, Any]:
    if resolution not in PATTERN_RESOLUTIONS:
        choices = ", ".join(PATTERN_RESOLUTIONS)
        raise ValueError(f"resolution must be one of: {choices}.")
    if scope_type not in {"portfolio", "line_of_business"}:
        raise ValueError("scope_type must be portfolio or line_of_business.")
    cleaned_scope_value = clean_text(scope_value)
    if scope_type == "line_of_business" and not cleaned_scope_value:
        raise ValueError("scope_value is required when clustering one line of business.")
    if scope_type == "portfolio" and cleaned_scope_value:
        raise ValueError("scope_value must be empty for portfolio clustering.")
    if min_cluster_size is not None and int(min_cluster_size) < 2:
        raise ValueError("min_cluster_size must be at least 2.")
    if min_samples is not None and int(min_samples) < 1:
        raise ValueError("min_samples must be at least 1.")
    requested_fields = tuple(dict.fromkeys(text_fields))
    unsupported = [field for field in requested_fields if field not in PATTERN_TEXT_FIELDS]
    if unsupported:
        raise ValueError(f"Unsupported pattern text field(s): {', '.join(unsupported)}")
    ordered_fields = tuple(field for field in PATTERN_TEXT_FIELDS if field in requested_fields)
    raw_weights = field_weights or DEFAULT_PATTERN_FIELD_WEIGHTS
    normalized_weights = normalize_text_field_weights(ordered_fields, raw_weights)
    normalized_semantic_weight = round(float(semantic_weight), 12)
    if not 0 <= normalized_semantic_weight <= 1:
        raise ValueError("semantic_weight must be between 0 and 1.")
    return {
        "scope_type": scope_type,
        "scope_value": cleaned_scope_value or None,
        "resolution": resolution,
        "min_cluster_size": (
            int(min_cluster_size) if min_cluster_size is not None else None
        ),
        "min_samples": int(min_samples) if min_samples is not None else None,
        "text_fields": list(ordered_fields),
        "field_weights": normalized_weights,
        "semantic_weight": normalized_semantic_weight,
        "keyword_weight": round(1 - normalized_semantic_weight, 12),
    }


def scoped_pattern_input(
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, Any]],
    *,
    scope_type: str,
    scope_value: str | None,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    if not (len(ids) == len(documents) == len(metadatas)):
        raise ValueError("Pattern scope inputs do not match.")
    if scope_type == "portfolio":
        return ids, documents, metadatas
    selected = [
        index
        for index, metadata in enumerate(metadatas)
        if clean_text(metadata.get("line_of_business")) == clean_text(scope_value)
    ]
    if not selected:
        raise ValueError(f"No indexed claims match line of business {scope_value!r}.")
    return (
        [ids[index] for index in selected],
        [documents[index] for index in selected],
        [metadatas[index] for index in selected],
    )


def _current_result(
    summary_path: Path,
    map_path: Path,
    *,
    index_hash: str,
    analysis_config: dict[str, Any],
    source_record_count: int,
) -> PatternBuildResult | None:
    try:
        summary = read_json(summary_path)
        pattern_map = read_json(map_path)
    except (OSError, json.JSONDecodeError):
        return None
    expected = {
        "schema_version": PATTERN_ARTIFACT_SCHEMA_VERSION,
        "index_hash": index_hash,
        "analysis_config": analysis_config,
    }
    if any(summary.get(key) != value for key, value in expected.items()):
        return None
    if any(pattern_map.get(key) != value for key, value in expected.items()):
        return None
    if summary.get("build_id") != pattern_map.get("build_id"):
        return None
    if int(summary.get("source_record_count") or 0) != source_record_count:
        return None
    return PatternBuildResult(summary, pattern_map, summary_path, map_path)


def _stage_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return temporary_path


def _build_lock(summary_path: Path) -> threading.Lock:
    key = str(summary_path.resolve())
    with _BUILD_LOCKS_GUARD:
        return _BUILD_LOCKS.setdefault(key, threading.Lock())


def _analytics_frame(
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, Any]],
    portfolio_assignments: list[dict[str, Any]],
) -> pd.DataFrame:
    rows = []
    for claim_id, document, metadata, portfolio in zip(
        ids,
        documents,
        metadatas,
        portfolio_assignments,
    ):
        row = dict(metadata)
        row.update(
            {
                "claim_id": claim_id,
                "document": document,
                **_assignment_columns("portfolio", portfolio),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _enrich_scope_analytics(scope: dict[str, Any], frame: pd.DataFrame) -> None:
    claims = frame
    pattern_column = "portfolio_pattern_id"
    payload = trend_analysis_payload(adaptive_trend_analysis(claims, pattern_column))
    scope["trends"] = payload
    comparison = payload["comparison"]
    window_days = comparison["window_days"] if comparison else None
    insights = []
    for signal in payload["signals"]:
        signal_type = (
            "emerging"
            if signal["is_emerging"]
            else "rising_share"
            if signal["is_rising"]
            else None
        )
        if signal_type is None:
            continue
        insights.append(
            {
                "pattern_id": signal["pattern_id"],
                "signal": signal_type,
                "recent_claim_count": signal["recent_claim_count"],
                "previous_claim_count": signal["previous_claim_count"],
                "recent_share": signal["recent_share"],
                "previous_share": signal["previous_share"],
                "share_change": signal["share_change"],
                "increase_probability": signal["increase_probability"],
                "window_days": window_days,
            }
        )
    scope["insights"] = insights


def _assignment_columns(prefix: str, assignment: dict[str, Any]) -> dict[str, Any]:
    return {
        f"{prefix}_pattern_id": clean_text(assignment.get("pattern_id")),
        f"{prefix}_pattern_status": clean_text(assignment.get("pattern_status")),
        f"{prefix}_membership_strength": float(assignment.get("membership_strength") or 0.0),
        f"{prefix}_anomaly_score": float(assignment.get("anomaly_score") or 0.0),
    }
