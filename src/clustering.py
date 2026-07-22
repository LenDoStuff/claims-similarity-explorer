from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import normalize

from src.chroma_store import fetch_all_records
from src.text_preprocessing import clean_text


PATTERN_ARTIFACT_SCHEMA_VERSION = 6
DEFAULT_RESOLUTION = "balanced"
PATTERN_RESOLUTIONS = ("broad", "balanced", "detailed")
DEFAULT_SEMANTIC_WEIGHT = 0.7
PATTERN_TEXT_FIELDS = ("claim_description", "damaged_object", "cause_of_loss")
PATTERN_TEXT_FIELD_LABELS = {
    "claim_description": "Claim description",
    "damaged_object": "Damaged object",
    "cause_of_loss": "Cause of loss",
}
DEFAULT_PATTERN_FIELD_WEIGHTS = {
    "claim_description": 0.6,
    "damaged_object": 0.2,
    "cause_of_loss": 0.2,
}
PATTERN_ATTRIBUTE_FIELDS = ("cause_of_loss", "damaged_object")
KEYWORD_MAX_FEATURES_PER_FIELD = 512
KEYWORD_SVD_COMPONENTS = 64
GERMAN_STOP_WORDS = {
    "aber",
    "als",
    "am",
    "an",
    "auch",
    "auf",
    "aus",
    "bei",
    "bin",
    "bis",
    "da",
    "das",
    "dem",
    "den",
    "der",
    "des",
    "die",
    "ein",
    "eine",
    "einem",
    "einen",
    "einer",
    "es",
    "für",
    "hat",
    "im",
    "in",
    "ist",
    "mit",
    "nach",
    "nicht",
    "oder",
    "sich",
    "und",
    "von",
    "war",
    "zu",
    "zum",
    "zur",
}
FIELD_STOP_WORDS = {
    "business",
    "cause",
    "claim",
    "country",
    "damage",
    "damaged",
    "description",
    "line",
    "loss",
    "object",
    "type",
    "anspruch",
    "beschreibung",
    "schaden",
    "schäden",
}
STOP_WORDS = set(ENGLISH_STOP_WORDS).union(GERMAN_STOP_WORDS).union(FIELD_STOP_WORDS)
TOKEN_RE = re.compile(r"[A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß-]{2,}")
EMBEDDING_FIELD_LABELS = [
    "Claim description",
    "Line of business",
    "Claim type",
    "Cause of loss",
    "Damaged object",
    "Country",
]
KEYWORD_FIELD_LABELS = ["Claim description", "Cause of loss", "Damaged object"]
FIELD_RE = re.compile(
    rf"(?P<label>{'|'.join(re.escape(label) for label in EMBEDDING_FIELD_LABELS)}):\s*"
    rf"(?P<value>.*?)(?=\s+(?:{'|'.join(re.escape(label) for label in EMBEDDING_FIELD_LABELS)}):|$)",
    re.IGNORECASE,
)


def load_pattern_input(
    collection: Any,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    data = fetch_all_records(collection)
    ids = [clean_text(value) for value in data.get("ids", [])]
    documents = list(data.get("documents", []))
    metadatas = [dict(value or {}) for value in data.get("metadatas", [])]
    if not (len(ids) == len(documents) == len(metadatas)):
        raise ValueError("Indexed claim ids, documents, and metadata do not match.")

    order = sorted(range(len(ids)), key=lambda index: ids[index])
    return (
        [ids[index] for index in order],
        [documents[index] for index in order],
        [metadatas[index] for index in order],
    )


def derive_hdbscan_parameters(
    record_count: int,
    resolution: str = DEFAULT_RESOLUTION,
    *,
    min_cluster_size: int | None = None,
    min_samples: int | None = None,
) -> dict[str, Any]:
    if record_count < 1:
        raise ValueError("At least one claim is required to derive pattern parameters.")
    if resolution not in PATTERN_RESOLUTIONS:
        choices = ", ".join(PATTERN_RESOLUTIONS)
        raise ValueError(f"resolution must be one of: {choices}.")

    root = math.sqrt(record_count)
    if resolution == "broad":
        derived_cluster_size = _clamp(round(root), 4, 100)
    elif resolution == "detailed":
        derived_cluster_size = _clamp(round(root / 3), 2, 25)
    else:
        derived_cluster_size = _clamp(round(root / 2), 3, 50)

    resolved_cluster_size = (
        int(min_cluster_size) if min_cluster_size is not None else derived_cluster_size
    )
    if resolved_cluster_size < 2:
        raise ValueError("min_cluster_size must be at least 2.")
    if min_cluster_size is not None and 2 * resolved_cluster_size > record_count:
        raise ValueError(
            "Manual min_cluster_size requires at least twice as many claims in the selected scope."
        )
    resolved_min_samples = (
        int(min_samples)
        if min_samples is not None
        else max(1, round(resolved_cluster_size / 2))
    )
    if not 1 <= resolved_min_samples < record_count:
        raise ValueError("min_samples must be at least 1 and smaller than the scoped claim count.")
    return {
        "resolution": resolution,
        "selection": (
            "manual"
            if min_cluster_size is not None or min_samples is not None
            else "preset"
        ),
        "min_cluster_size": resolved_cluster_size,
        "min_samples": resolved_min_samples,
        "metric": "euclidean",
        "cluster_selection_method": "eom",
        "allow_single_cluster": False,
    }


def normalize_text_field_weights(
    text_fields: tuple[str, ...],
    field_weights: dict[str, float],
) -> dict[str, float]:
    fields = tuple(dict.fromkeys(text_fields))
    if not fields:
        raise ValueError("Select at least one text field for pattern discovery.")
    unsupported = [field for field in fields if field not in PATTERN_TEXT_FIELDS]
    if unsupported:
        raise ValueError(f"Unsupported pattern text field(s): {', '.join(unsupported)}")
    weights = {field: float(field_weights.get(field, 0.0)) for field in fields}
    invalid = [field for field, weight in weights.items() if not np.isfinite(weight) or weight <= 0]
    if invalid:
        raise ValueError(f"Selected text field weights must be positive: {', '.join(invalid)}")
    total = sum(weights.values())
    return {field: round(weight / total, 12) for field, weight in weights.items()}


def pattern_field_texts(
    documents: list[str],
    metadatas: list[dict[str, Any]],
    text_fields: tuple[str, ...],
) -> dict[str, list[str]]:
    if len(documents) != len(metadatas):
        raise ValueError("Pattern documents and metadata counts do not match.")
    fields = tuple(dict.fromkeys(text_fields))
    unsupported = [field for field in fields if field not in PATTERN_TEXT_FIELDS]
    if unsupported:
        raise ValueError(f"Unsupported pattern text field(s): {', '.join(unsupported)}")
    values: dict[str, list[str]] = {}
    for field in fields:
        if field == "claim_description":
            field_values = [claim_description_from_document(document) for document in documents]
        else:
            field_values = [clean_text(metadata.get(field)) for metadata in metadatas]
        if not any(field_values):
            raise ValueError(f"Selected text field has no values in this scope: {field}.")
        values[field] = field_values
    return values


def build_hybrid_features(
    field_texts: dict[str, list[str]],
    semantic_embeddings: dict[str, np.ndarray],
    *,
    field_weights: dict[str, float],
    semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
) -> np.ndarray:
    if not 0 <= semantic_weight <= 1:
        raise ValueError("semantic_weight must be between 0 and 1.")
    fields = tuple(field_texts)
    normalized_weights = normalize_text_field_weights(fields, field_weights)
    record_counts = {len(values) for values in field_texts.values()}
    if len(record_counts) != 1 or not record_counts or next(iter(record_counts)) == 0:
        raise ValueError("Selected text fields must contain the same non-zero number of claims.")
    record_count = next(iter(record_counts))
    blocks: list[np.ndarray] = []

    if semantic_weight > 0:
        for field in fields:
            if field not in semantic_embeddings:
                raise ValueError(f"Semantic embeddings are missing for selected field: {field}.")
            semantic = np.asarray(semantic_embeddings[field], dtype=np.float32)
            if semantic.ndim != 2 or len(semantic) != record_count:
                raise ValueError(f"Semantic embeddings do not match selected field: {field}.")
            semantic = np.asarray(normalize(semantic), dtype=np.float32)
            missing = np.asarray([not clean_text(value) for value in field_texts[field]])
            semantic[missing] = 0.0
            blocks.append(
                math.sqrt(semantic_weight * normalized_weights[field]) * semantic
            )

    keyword_weight = 1 - semantic_weight
    if keyword_weight > 0:
        for field in fields:
            keyword = _tfidf_matrix(field_texts[field], field)
            blocks.append(
                math.sqrt(keyword_weight * normalized_weights[field]) * keyword
            )

    if not blocks:
        raise ValueError("At least one semantic or keyword feature block is required.")
    features = np.hstack(blocks).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Pattern features contain non-finite values.")
    return features


def _tfidf_matrix(texts: list[str], field: str) -> np.ndarray:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w[\w-]+\b",
        sublinear_tf=True,
        norm="l2",
        max_features=KEYWORD_MAX_FEATURES_PER_FIELD,
    )
    try:
        matrix = vectorizer.fit_transform([clean_text(text) for text in texts])
    except ValueError as exc:
        raise ValueError(f"Selected text field has no usable keyword terms: {field}.") from exc
    max_components = min(
        KEYWORD_SVD_COMPONENTS,
        matrix.shape[0] - 1,
        matrix.shape[1] - 1,
    )
    if matrix.shape[1] > KEYWORD_SVD_COMPONENTS and max_components >= 2:
        reduced = TruncatedSVD(
            n_components=max_components,
            algorithm="randomized",
            random_state=42,
        ).fit_transform(matrix)
        return np.asarray(normalize(reduced), dtype=np.float32)
    return np.asarray(matrix.toarray(), dtype=np.float32)


def discover_patterns(
    features: np.ndarray,
    *,
    min_cluster_size: int,
    min_samples: int,
) -> dict[str, Any]:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) < 2 * min_cluster_size:
        raise ValueError("Pattern discovery requires at least twice min_cluster_size claims.")
    if min_cluster_size < 2 or not 1 <= min_samples < len(matrix):
        raise ValueError("Invalid HDBSCAN min_cluster_size or min_samples.")
    if not np.isfinite(matrix).all():
        raise ValueError("Pattern features contain non-finite values.")

    model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
        allow_single_cluster=False,
        store_centers="medoid",
        copy=True,
        n_jobs=1,
    )
    labels = np.asarray(model.fit_predict(matrix), dtype=int)
    membership = np.asarray(model.probabilities_, dtype=np.float32)
    stable_labels = sorted(int(value) for value in np.unique(labels) if value >= 0)
    anomaly_scores = local_outlier_percentiles(matrix)

    if len(stable_labels) < 2:
        return {
            "labels": np.full(len(matrix), -1, dtype=int),
            "membership_strength": np.zeros(len(matrix), dtype=np.float32),
            "anomaly_score": anomaly_scores,
            "medoid_indices": {},
            "status": "no_stable_patterns",
        }

    medoid_indices: dict[int, int] = {}
    for medoid_position, label in enumerate(stable_labels):
        member_indices = np.flatnonzero(labels == label)
        distances = np.linalg.norm(matrix[member_indices] - model.medoids_[medoid_position], axis=1)
        medoid_indices[label] = int(member_indices[int(np.argmin(distances))])
    return {
        "labels": labels,
        "membership_strength": membership,
        "anomaly_score": anomaly_scores,
        "medoid_indices": medoid_indices,
        "status": "ready",
    }


def local_outlier_percentiles(features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) < 3:
        return np.zeros(len(matrix), dtype=np.float32)
    model = LocalOutlierFactor(
        n_neighbors=min(20, max(2, round(math.sqrt(len(matrix))))),
        metric="euclidean",
        contamination="auto",
        n_jobs=1,
    )
    model.fit_predict(matrix)
    raw_scores = -model.negative_outlier_factor_
    order = np.argsort(raw_scores, kind="mergesort")
    ranks = np.empty(len(matrix), dtype=np.float32)
    ranks[order] = np.arange(len(matrix), dtype=np.float32)
    return ranks / float(len(matrix) - 1)


def build_pattern_scope(
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, Any]],
    field_texts: dict[str, list[str]],
    semantic_embeddings: dict[str, np.ndarray],
    *,
    scope_id: str,
    scope_type: str,
    resolution: str = DEFAULT_RESOLUTION,
    field_weights: dict[str, float],
    semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
    scope_value: str | None = None,
    min_cluster_size: int | None = None,
    min_samples: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    if not (len(ids) == len(documents) == len(metadatas)):
        raise ValueError("Pattern scope inputs do not match.")
    if not ids:
        raise ValueError("A pattern scope cannot be empty.")

    fields = tuple(field_texts)
    normalized_weights = normalize_text_field_weights(fields, field_weights)
    features = build_hybrid_features(
        field_texts,
        semantic_embeddings,
        field_weights=normalized_weights,
        semantic_weight=semantic_weight,
    )
    parameters = derive_hdbscan_parameters(
        len(ids),
        resolution,
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
    )
    scope_base: dict[str, Any] = {
        "scope_id": scope_id,
        "scope_type": scope_type,
        "status": "insufficient_data",
        "record_count": len(ids),
        "features": {
            "text_fields": list(fields),
            "field_weights": normalized_weights,
            "semantic_weight": semantic_weight,
            "keyword_weight": round(1 - semantic_weight, 12),
            "keyword_representation": "word_tfidf_1_2_grams_svd_64",
        },
        "parameters": parameters,
        "metrics": _empty_scope_metrics(),
        "currency_financials": currency_financials(pd.DataFrame(metadatas)),
        "trends": {},
        "insights": [],
        "patterns": [],
    }
    if scope_value is not None:
        scope_base["scope_value"] = scope_value

    minimum_records = 2 * parameters["min_cluster_size"]
    if len(ids) < minimum_records:
        assignments = [_empty_assignment("insufficient_data") for _ in ids]
        return scope_base, assignments, features

    discovered = discover_patterns(
        features,
        min_cluster_size=parameters["min_cluster_size"],
        min_samples=parameters["min_samples"],
    )
    labels = discovered["labels"]
    membership = discovered["membership_strength"]
    anomalies = discovered["anomaly_score"]
    if discovered["status"] == "no_stable_patterns":
        assignments = [
            {
                "pattern_id": "",
                "pattern_status": "unclassified",
                "membership_strength": 0.0,
                "anomaly_score": float(anomaly),
            }
            for anomaly in anomalies
        ]
        scope_base["status"] = "no_stable_patterns"
        scope_base["metrics"] = {
            **_empty_scope_metrics(),
            "noise_count": len(ids),
        }
        return scope_base, assignments, features

    frame = _scope_frame(ids, documents, metadatas)
    selected_texts = [
        " ".join(field_texts[field][index] for field in fields if field_texts[field][index])
        for index in range(len(ids))
    ]
    corpus_tokens = [tokenize_keyword_text(text) for text in selected_texts]
    corpus_document_frequency = _document_frequency(corpus_tokens)
    patterns: list[dict[str, Any]] = []
    pattern_id_by_label: dict[int, str] = {}
    for label in sorted(discovered["medoid_indices"]):
        member_indices = np.flatnonzero(labels == label)
        medoid_index = discovered["medoid_indices"][label]
        medoid_claim_id = ids[medoid_index]
        pattern_id = f"{scope_id}::{medoid_claim_id}"
        pattern_id_by_label[label] = pattern_id
        terms = _rank_tfidf_terms(
            [corpus_tokens[index] for index in member_indices],
            document_frequency=corpus_document_frequency,
            total_documents=len(corpus_tokens),
            limit=10,
        )
        lift_fields = tuple(field for field in fields if field != "claim_description")
        lift = attribute_lift(frame.iloc[member_indices], frame, fields=lift_fields)
        label_text = pattern_label(terms, lift, pattern_id)
        medoid_distances = np.linalg.norm(features[member_indices] - features[medoid_index], axis=1)
        representative_order = member_indices[np.argsort(medoid_distances, kind="mergesort")[:3]]
        borderline_order = member_indices[
            np.lexsort((np.asarray(ids, dtype=object)[member_indices], membership[member_indices]))[:3]
        ]
        patterns.append(
            {
                "pattern_id": pattern_id,
                "medoid_claim_id": medoid_claim_id,
                "label": label_text,
                "size": int(len(member_indices)),
                "distinctive_terms": terms,
                "attribute_lift": lift,
                "explanation": pattern_explanation(terms, lift),
                "mean_membership_strength": float(np.mean(membership[member_indices])),
                "representative_claims": [
                    claim_surface(
                        index,
                        ids,
                        documents,
                        membership,
                        anomalies,
                        distance=float(np.linalg.norm(features[index] - features[medoid_index])),
                    )
                    for index in representative_order
                ],
                "borderline_claims": [
                    claim_surface(index, ids, documents, membership, anomalies)
                    for index in borderline_order
                ],
                "common_metadata": common_metadata(frame.iloc[member_indices]),
                "currency_financials": currency_financials(frame.iloc[member_indices]),
            }
        )

    assignments = []
    for label, strength, anomaly in zip(labels, membership, anomalies):
        if label < 0:
            assignments.append(
                {
                    "pattern_id": "",
                    "pattern_status": "unclassified",
                    "membership_strength": 0.0,
                    "anomaly_score": float(anomaly),
                }
            )
        else:
            assignments.append(
                {
                    "pattern_id": pattern_id_by_label[int(label)],
                    "pattern_status": "assigned",
                    "membership_strength": float(strength),
                    "anomaly_score": float(anomaly),
                }
            )

    assigned_mask = labels >= 0
    assigned_labels = labels[assigned_mask]
    assigned_count = int(assigned_mask.sum())
    noise_count = int((~assigned_mask).sum())
    scope_base.update(
        {
            "status": "ready",
            "metrics": {
                "pattern_count": len(patterns),
                "coverage": assigned_count / len(ids),
                "noise_count": noise_count,
                "silhouette_score": _silhouette(features[assigned_mask], assigned_labels),
                "mean_membership_strength": float(np.mean(membership[assigned_mask])),
            },
            "patterns": patterns,
        }
    )
    return scope_base, assignments, features


def build_pattern_map(
    ids: list[str],
    documents: list[str],
    portfolio_features: np.ndarray,
    portfolio_assignments: list[dict[str, Any]],
) -> dict[str, Any]:
    if not (
        len(ids)
        == len(documents)
        == len(portfolio_features)
        == len(portfolio_assignments)
    ):
        raise ValueError("Pattern map inputs do not match.")
    coordinates, method, n_neighbors = project_features_2d(portfolio_features)
    points = []
    for claim_id, document, coordinate, portfolio in zip(
        ids,
        documents,
        coordinates,
        portfolio_assignments,
    ):
        points.append(
            {
                "claim_id": clean_text(claim_id),
                "x": float(coordinate[0]),
                "y": float(coordinate[1]),
                "description": claim_description_from_document(document),
                **_prefixed_assignment("portfolio", portfolio),
            }
        )
    return {
        "projection": {
            "method": method,
            "feature_space": "weighted_text_semantic_keyword_hybrid",
            "metric": "euclidean",
            "random_state": 42,
            "n_neighbors": n_neighbors,
        },
        "points": points,
    }


def assign_patterns(
    collection: Any,
    ids: list[str],
    *,
    build_id: str,
    portfolio_assignments: list[dict[str, Any]],
    clear_ids: list[str] | None = None,
    batch_size: int = 500,
) -> None:
    if len(ids) != len(portfolio_assignments):
        raise ValueError("Pattern assignment values do not match the claim count.")
    assignment_by_id = dict(zip(ids, portfolio_assignments))
    target_ids = clear_ids if clear_ids is not None else ids
    if len(set(target_ids)) != len(target_ids):
        raise ValueError("Pattern assignment target ids must be unique.")
    if not set(ids).issubset(target_ids):
        raise ValueError("Assigned claim ids must be included in clear_ids.")
    obsolete_fields = {
        "cluster_id",
        "cluster_distance",
        "cluster_margin",
        "pattern_build_id",
        "portfolio_pattern_id",
        "portfolio_pattern_status",
        "portfolio_membership_strength",
        "portfolio_anomaly_score",
        "line_pattern_id",
        "line_pattern_status",
        "line_membership_strength",
        "line_anomaly_score",
    }
    for start in range(0, len(target_ids), batch_size):
        batch_ids = target_ids[start : start + batch_size]
        existing = collection.get(ids=batch_ids, include=["metadatas"])
        current_by_id = dict(
            zip(existing.get("ids", []), existing.get("metadatas", []))
        )
        merged = []
        for claim_id in batch_ids:
            metadata = {
                key: value
                for key, value in dict(current_by_id.get(claim_id) or {}).items()
                if key not in obsolete_fields
            }
            metadata.update(dict.fromkeys(obsolete_fields))
            assignment = assignment_by_id.get(claim_id)
            if assignment is not None:
                metadata.update(
                    {
                        "pattern_build_id": build_id,
                        **_prefixed_assignment("portfolio", assignment),
                    }
                )
            merged.append(metadata)
        collection.update(ids=batch_ids, metadatas=merged)


def project_features_2d(features: np.ndarray) -> tuple[np.ndarray, str, int]:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) < 3:
        raise ValueError("At least 3 claims are required to build a UMAP pattern map.")
    try:
        import umap
    except ImportError as exc:
        raise RuntimeError("Install umap-learn to build pattern map artifacts.") from exc

    n_neighbors = min(15, max(2, len(matrix) - 1))
    reducer = umap.UMAP(
        n_components=2,
        metric="euclidean",
        n_neighbors=n_neighbors,
        min_dist=0.1,
        init="random",
        random_state=42,
    )
    coordinates = reducer.fit_transform(matrix)
    return np.asarray(coordinates, dtype=np.float32), "UMAP", n_neighbors


def tfidf_terms(
    texts: list[str],
    *,
    corpus_texts: list[str] | None = None,
    limit: int = 10,
) -> list[str]:
    tokenized = [tokenize_keyword_text(text) for text in texts]
    corpus_tokens = [tokenize_keyword_text(text) for text in (corpus_texts or texts)]
    return _rank_tfidf_terms(
        tokenized,
        document_frequency=_document_frequency(corpus_tokens),
        total_documents=len(corpus_tokens),
        limit=limit,
    )


def _rank_tfidf_terms(
    tokenized_texts: list[list[str]],
    *,
    document_frequency: dict[str, int],
    total_documents: int,
    limit: int,
) -> list[str]:
    term_frequency = Counter(token for tokens in tokenized_texts for token in tokens)
    if not term_frequency:
        return []
    total_terms = sum(term_frequency.values())
    total_documents = max(1, total_documents)
    scored = [
        (
            term,
            (count / total_terms)
            * (math.log((1 + total_documents) / (1 + document_frequency[term])) + 1),
        )
        for term, count in term_frequency.items()
    ]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [term for term, _ in scored[:limit]]


def _document_frequency(tokenized_texts: list[list[str]]) -> dict[str, int]:
    result: defaultdict[str, int] = defaultdict(int)
    for tokens in tokenized_texts:
        for token in set(tokens):
            result[token] += 1
    return result


def attribute_lift(
    pattern_frame: pd.DataFrame,
    baseline_frame: pd.DataFrame,
    *,
    fields: tuple[str, ...] = PATTERN_ATTRIBUTE_FIELDS,
    limit: int = 8,
) -> list[dict[str, Any]]:
    results = []
    for field in fields:
        if field not in pattern_frame or field not in baseline_frame:
            continue
        pattern_values = pattern_frame[field].map(clean_text)
        baseline_values = baseline_frame[field].map(clean_text)
        for value, count in pattern_values[pattern_values.astype(bool)].value_counts().items():
            pattern_share = count / len(pattern_frame)
            baseline_share = float((baseline_values == value).mean())
            if baseline_share <= 0:
                continue
            results.append(
                {
                    "field": field,
                    "value": value,
                    "count": int(count),
                    "pattern_share": float(pattern_share),
                    "baseline_share": baseline_share,
                    "lift": float(pattern_share / baseline_share),
                }
            )
    results.sort(key=lambda item: (-item["lift"], -item["count"], item["field"], item["value"]))
    return results[:limit]


def pattern_label(
    terms: list[str],
    lift: list[dict[str, Any]],
    pattern_id: str,
) -> str:
    attributes = [
        item["value"]
        for item in lift
        if item["field"] == "damaged_object"
        and item["lift"] > 1
    ]
    components = list(dict.fromkeys(attributes))[:2]
    if terms:
        components.extend(term.title() for term in terms if term.casefold() not in {v.casefold() for v in components})
    components = components[:3]
    return " / ".join(components) if components else pattern_id


def pattern_explanation(terms: list[str], lift: list[dict[str, Any]]) -> str:
    evidence = []
    if terms:
        evidence.append(f"distinctive terms: {', '.join(terms[:4])}")
    if lift:
        evidence.append(
            "overrepresented attributes: "
            + ", ".join(
                f"{item['field']}={item['value']} ({item['lift']:.1f}×)"
                for item in lift[:3]
            )
        )
    return "Grouped by " + " and ".join(evidence) + "." if evidence else "Grouped by hybrid claim similarity."


def currency_financials(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    currencies = (
        frame["currency"].map(clean_text).replace("", "Unknown")
        if "currency" in frame
        else pd.Series("Unknown", index=frame.index)
    )
    reserve_source = frame.get("reserve_amount", pd.Series(0.0, index=frame.index))
    paid_source = frame.get("paid_amount", pd.Series(0.0, index=frame.index))
    reserve = pd.to_numeric(reserve_source, errors="coerce").fillna(0.0)
    paid = pd.to_numeric(paid_source, errors="coerce").fillna(0.0)
    financial_frame = pd.DataFrame(
        {"currency": currencies, "reserve": reserve, "paid": paid, "incurred": reserve + paid}
    )
    results = []
    for currency, values in financial_frame.groupby("currency", sort=True):
        results.append(
            {
                "currency": currency,
                "claim_count": int(len(values)),
                "total_reserve": float(values["reserve"].sum()),
                "total_paid": float(values["paid"].sum()),
                "total_incurred": float(values["incurred"].sum()),
                "median_reserve": float(values["reserve"].median()),
                "median_paid": float(values["paid"].median()),
                "median_severity": float(values["incurred"].median()),
            }
        )
    return results


def claim_surface(
    index: int,
    ids: list[str],
    documents: list[str],
    membership: np.ndarray,
    anomalies: np.ndarray,
    *,
    distance: float | None = None,
) -> dict[str, Any]:
    result = {
        "claim_id": ids[index],
        "description": claim_description_from_document(documents[index]),
        "membership_strength": float(membership[index]),
        "anomaly_score": float(anomalies[index]),
    }
    if distance is not None:
        result["medoid_distance"] = distance
    return result


def tokenize_keyword_text(text: str) -> list[str]:
    return [
        token
        for token in TOKEN_RE.findall(clean_text(text).casefold())
        if token not in STOP_WORDS
    ]


def keyword_text_from_document(document: Any) -> str:
    fields = embedding_document_fields(document)
    return " ".join(fields.get(label, "") for label in KEYWORD_FIELD_LABELS)


def claim_description_from_document(document: Any) -> str:
    return embedding_document_fields(document)["Claim description"]


def embedding_document_fields(document: Any) -> dict[str, str]:
    fields = {}
    for match in FIELD_RE.finditer(clean_text(document)):
        label = next(
            field_label
            for field_label in EMBEDDING_FIELD_LABELS
            if field_label.casefold() == match.group("label").casefold()
        )
        fields[label] = clean_text(match.group("value"))
    if not fields.get("Claim description"):
        raise ValueError("Embedding document is missing a labeled claim description.")
    return fields


def common_metadata(frame: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    fields = ["line_of_business", "claim_type", "cause_of_loss", "country", "claim_status", "loss_year"]
    result: dict[str, list[dict[str, Any]]] = {}
    for field in fields:
        if field not in frame:
            continue
        counts = frame[field].dropna().astype(str).value_counts().head(5)
        if not counts.empty:
            result[field] = [
                {"value": value, "count": int(count)}
                for value, count in counts.items()
            ]
    return result


def _scope_frame(
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, Any]],
) -> pd.DataFrame:
    rows = []
    for claim_id, document, metadata in zip(ids, documents, metadatas):
        row = dict(metadata)
        row.update({"claim_id": claim_id, "document": document})
        rows.append(row)
    return pd.DataFrame(rows)


def _silhouette(features: np.ndarray, labels: np.ndarray) -> float | None:
    unique = np.unique(labels)
    if len(unique) < 2 or len(features) <= len(unique):
        return None
    return float(silhouette_score(features, labels, metric="euclidean"))


def _empty_scope_metrics() -> dict[str, Any]:
    return {
        "pattern_count": 0,
        "coverage": 0.0,
        "noise_count": 0,
        "silhouette_score": None,
        "mean_membership_strength": 0.0,
    }


def _empty_assignment(status: str) -> dict[str, Any]:
    return {
        "pattern_id": "",
        "pattern_status": status,
        "membership_strength": 0.0,
        "anomaly_score": 0.0,
    }


def _prefixed_assignment(prefix: str, assignment: dict[str, Any]) -> dict[str, Any]:
    return {
        f"{prefix}_pattern_id": clean_text(assignment.get("pattern_id")),
        f"{prefix}_pattern_status": clean_text(assignment.get("pattern_status")),
        f"{prefix}_membership_strength": float(assignment.get("membership_strength") or 0.0),
        f"{prefix}_anomaly_score": float(assignment.get("anomaly_score") or 0.0),
    }


def _clamp(value: int, lower: int, upper: int) -> int:
    return min(upper, max(lower, value))
