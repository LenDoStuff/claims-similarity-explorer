from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.clustering import (
    PATTERN_TEXT_FIELDS,
    assign_patterns,
    attribute_lift,
    build_hybrid_features,
    build_pattern_map,
    build_pattern_scope,
    claim_description_from_document,
    derive_hdbscan_parameters,
    discover_patterns,
    keyword_text_from_document,
    local_outlier_percentiles,
    normalize_text_field_weights,
    pattern_field_texts,
    project_features_2d,
    tfidf_terms,
)


PATTERNS = (
    ("water", "Property", "Water Damage", "Pipe Leakage", "Warehouse inventory"),
    ("fire", "Property", "Fire", "Electrical Fault", "Production machinery"),
    ("machinery", "Property", "Machinery Breakdown", "Mechanical Failure", "Turbine"),
    ("cargo", "Marine", "Cargo Damage", "Vehicle Collision", "Transported goods"),
    ("liability", "Liability", "Public Liability", "Third Party Damage", "Customer property"),
    ("weather", "Motor", "Weather Damage", "Hailstorm", "Passenger vehicle"),
    ("construction", "Property", "Construction Damage", "Structural Failure", "Building"),
    ("injury", "Liability", "Bodily Injury", "Slip and Fall", "Person"),
)


def test_resolution_parameters_are_derived_without_a_cluster_count() -> None:
    balanced = derive_hdbscan_parameters(32)
    broad = derive_hdbscan_parameters(32, "broad")
    detailed = derive_hdbscan_parameters(32, "detailed")

    assert balanced["min_cluster_size"] == 3
    assert balanced["min_samples"] == 2
    assert broad["min_cluster_size"] == 6
    assert detailed["min_cluster_size"] == 2
    assert balanced["cluster_selection_method"] == "eom"
    assert balanced["allow_single_cluster"] is False
    manual = derive_hdbscan_parameters(
        32,
        min_cluster_size=7,
        min_samples=4,
    )
    assert manual["selection"] == "manual"
    assert manual["min_cluster_size"] == 7
    assert manual["min_samples"] == 4
    with pytest.raises(ValueError, match="resolution"):
        derive_hdbscan_parameters(32, "custom")
    with pytest.raises(ValueError, match="twice as many"):
        derive_hdbscan_parameters(10, min_cluster_size=6)


def test_hybrid_features_use_field_and_semantic_keyword_weights() -> None:
    embeddings = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    texts = {
        "claim_description": ["pipe leak", "pipe leak", "hail impact"],
        "damaged_object": ["warehouse stock", "warehouse stock", "vehicle roof"],
    }

    features = build_hybrid_features(
        texts,
        {field: embeddings for field in texts},
        field_weights={"claim_description": 0.75, "damaged_object": 0.25},
        semantic_weight=0.6,
    )

    semantic_width = embeddings.shape[1] * len(texts)
    assert np.linalg.norm(features[:, :semantic_width], axis=1) == pytest.approx(
        [np.sqrt(0.6)] * 3
    )
    assert np.linalg.norm(features[:, semantic_width:], axis=1) == pytest.approx(
        [np.sqrt(0.4)] * 3
    )
    assert np.linalg.norm(features, axis=1) == pytest.approx([1.0, 1.0, 1.0])
    assert np.linalg.norm(features[0] - features[1]) == pytest.approx(0.0)


def test_hybrid_features_validate_inputs() -> None:
    embeddings = np.eye(3, dtype=np.float32)
    texts = {"claim_description": ["water loss", "fire loss", "cargo loss"]}

    with pytest.raises(ValueError, match="semantic_weight"):
        build_hybrid_features(
            texts,
            {"claim_description": embeddings},
            field_weights={"claim_description": 1},
            semantic_weight=-0.1,
        )
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_text_field_weights(("country",), {"country": 1})
    with pytest.raises(ValueError, match="Select at least one"):
        normalize_text_field_weights((), {})
    with pytest.raises(ValueError, match="missing"):
        build_hybrid_features(
            texts,
            {},
            field_weights={"claim_description": 1},
            semantic_weight=1,
        )
    keyword_only = build_hybrid_features(
        texts,
        {},
        field_weights={"claim_description": 1},
        semantic_weight=0,
    )
    assert keyword_only.shape[0] == 3


def test_pattern_field_texts_treats_cause_and_damaged_object_as_free_text() -> None:
    documents = [labeled_document("Pipe split behind a wall", "Water", "Freeze")]
    metadatas = [{"damaged_object": "Copper supply pipe", "cause_of_loss": "Frozen pipe"}]

    fields = pattern_field_texts(documents, metadatas, PATTERN_TEXT_FIELDS)

    assert fields == {
        "claim_description": ["Pipe split behind a wall"],
        "damaged_object": ["Copper supply pipe"],
        "cause_of_loss": ["Frozen pipe"],
    }


def test_hdbscan_returns_membership_noise_medoids_and_anomaly_scores() -> None:
    features = np.asarray(
        [
            [0.00, 0.00],
            [0.02, 0.00],
            [0.00, 0.02],
            [1.00, 1.00],
            [1.02, 1.00],
            [1.00, 1.02],
            [4.00, 4.00],
        ],
        dtype=np.float32,
    )

    discovered = discover_patterns(features, min_cluster_size=3, min_samples=1)

    assert discovered["status"] == "ready"
    assert len(set(discovered["labels"]) - {-1}) == 2
    assert discovered["labels"][-1] == -1
    assert discovered["membership_strength"][-1] == 0
    assert set(discovered["medoid_indices"]) == set(discovered["labels"][:-1])
    assert discovered["anomaly_score"][-1] == pytest.approx(1.0)


def test_local_outlier_percentiles_rank_the_isolated_claim_highest() -> None:
    features = np.asarray([[0, 0], [0.01, 0], [0, 0.01], [0.02, 0], [9, 9]], dtype=np.float32)
    scores = local_outlier_percentiles(features)

    assert scores[-1] == pytest.approx(1.0)
    assert np.all((0 <= scores) & (scores <= 1))


def test_balanced_discovery_finds_eight_coherent_patterns_in_32_claims() -> None:
    ids, documents, metadatas, embeddings = coherent_claims()
    texts, semantic = hybrid_inputs(documents, metadatas, embeddings)

    scope, assignments, _ = build_pattern_scope(
        ids,
        documents,
        metadatas,
        texts,
        semantic,
        scope_id="portfolio",
        scope_type="portfolio",
        field_weights={field: 1 for field in PATTERN_TEXT_FIELDS},
    )

    assert scope["status"] == "ready"
    assert scope["metrics"]["pattern_count"] == 8
    assert scope["metrics"]["noise_count"] == 0
    assert scope["metrics"]["coverage"] == pytest.approx(1.0)
    assert sorted(pattern["size"] for pattern in scope["patterns"]) == [4] * 8
    assert 16 not in [pattern["size"] for pattern in scope["patterns"]]
    for group_index in range(8):
        pattern_ids = {
            assignments[index]["pattern_id"]
            for index in range(group_index * 4, group_index * 4 + 4)
        }
        assert len(pattern_ids) == 1


def test_pattern_ids_are_stable_for_sorted_claims_and_medoid_based() -> None:
    ids, documents, metadatas, embeddings = coherent_claims()
    texts, semantic = hybrid_inputs(documents, metadatas, embeddings)
    first, _, _ = build_pattern_scope(
        ids,
        documents,
        metadatas,
        texts,
        semantic,
        scope_id="portfolio",
        scope_type="portfolio",
        field_weights={field: 1 for field in PATTERN_TEXT_FIELDS},
    )
    second, _, _ = build_pattern_scope(
        ids,
        documents,
        metadatas,
        texts,
        semantic,
        scope_id="portfolio",
        scope_type="portfolio",
        field_weights={field: 1 for field in PATTERN_TEXT_FIELDS},
    )

    first_ids = [pattern["pattern_id"] for pattern in first["patterns"]]
    assert first_ids == [pattern["pattern_id"] for pattern in second["patterns"]]
    assert all(
        pattern["pattern_id"] == f"portfolio::{pattern['medoid_claim_id']}"
        for pattern in first["patterns"]
    )


def test_scope_reports_insufficient_data_instead_of_forcing_patterns() -> None:
    ids, documents, metadatas, embeddings = coherent_claims()
    texts, semantic = hybrid_inputs(documents[:5], metadatas[:5], embeddings[:5])

    scope, assignments, _ = build_pattern_scope(
        ids[:5],
        documents[:5],
        metadatas[:5],
        texts,
        semantic,
        scope_id="line:Property",
        scope_type="line_of_business",
        scope_value="Property",
        field_weights={field: 1 for field in PATTERN_TEXT_FIELDS},
    )

    assert scope["status"] == "insufficient_data"
    assert scope["patterns"] == []
    assert all(assignment["pattern_status"] == "insufficient_data" for assignment in assignments)


def test_scope_supports_a_description_only_semantic_recipe() -> None:
    ids, documents, _, embeddings = coherent_claims()
    empty_metadatas = [{} for _ in ids[:8]]
    texts = pattern_field_texts(documents[:8], empty_metadatas, ("claim_description",))

    scope, _, features = build_pattern_scope(
        ids[:8],
        documents[:8],
        empty_metadatas,
        texts,
        {"claim_description": embeddings[:8]},
        scope_id="portfolio",
        scope_type="portfolio",
        field_weights={"claim_description": 1},
        semantic_weight=1,
    )

    assert scope["features"]["semantic_weight"] == 1.0
    assert scope["features"]["keyword_weight"] == 0.0
    assert scope["features"]["text_fields"] == ["claim_description"]
    assert features.shape == embeddings[:8].shape


def test_scope_reports_when_hdbscan_finds_no_stable_recurring_patterns() -> None:
    ids = [f"C-{index}" for index in range(6)]
    documents = [labeled_document(f"Unique event {index}", "Other", "Other") for index in range(6)]
    metadatas = [metadata("Property", "Other", "Other", "Asset") for _ in ids]
    texts = pattern_field_texts(documents, metadatas, ("claim_description",))

    scope, assignments, _ = build_pattern_scope(
        ids,
        documents,
        metadatas,
        texts,
        {"claim_description": np.eye(6, dtype=np.float32)},
        scope_id="portfolio",
        scope_type="portfolio",
        field_weights={"claim_description": 1},
        semantic_weight=1,
    )

    assert scope["status"] == "no_stable_patterns"
    assert scope["metrics"]["noise_count"] == 6
    assert scope["patterns"] == []
    assert all(assignment["pattern_status"] == "unclassified" for assignment in assignments)
    assert all(assignment["pattern_id"] == "" for assignment in assignments)


def test_tfidf_terms_and_attribute_lift_explain_a_pattern() -> None:
    terms = tfidf_terms(
        ["burst pipe warehouse", "leaking pipe warehouse"],
        corpus_texts=[
            "burst pipe warehouse",
            "leaking pipe warehouse",
            "factory fire machinery",
            "cargo truck collision",
        ],
    )
    pattern = pd.DataFrame(
        [
            {"damaged_object": "Warehouse stock"},
            {"damaged_object": "Warehouse stock"},
        ]
    )
    baseline = pd.concat(
        [
            pattern,
            pd.DataFrame(
                [
                    {"damaged_object": "Machinery"},
                    {"damaged_object": "Transported goods"},
                ]
            ),
        ],
        ignore_index=True,
    )
    lift = attribute_lift(pattern, baseline)

    assert "pipe" in terms
    assert lift[0]["lift"] == pytest.approx(2.0)
    assert lift[0]["value"] == "Warehouse stock"


def test_pattern_map_contains_portfolio_assignments() -> None:
    ids, documents, metadatas, embeddings = coherent_claims()
    texts, semantic = hybrid_inputs(documents[:8], metadatas[:8], embeddings[:8])
    features = build_hybrid_features(
        texts,
        semantic,
        field_weights={field: 1 for field in PATTERN_TEXT_FIELDS},
    )
    portfolio = [assignment("portfolio::C-001") for _ in range(8)]
    result = build_pattern_map(ids[:8], documents[:8], features, portfolio)

    assert result["projection"]["method"] == "UMAP"
    assert result["projection"]["feature_space"] == "weighted_text_semantic_keyword_hybrid"
    assert result["projection"]["metric"] == "euclidean"
    assert len(result["points"]) == 8
    assert {
        "portfolio_pattern_id",
        "portfolio_pattern_status",
        "portfolio_membership_strength",
        "portfolio_anomaly_score",
    }.issubset(result["points"][0])
    assert "line_pattern_id" not in result["points"][0]


def test_umap_projection_supports_the_three_claim_ui_minimum() -> None:
    coordinates, method, n_neighbors = project_features_2d(np.eye(3, dtype=np.float32))

    assert coordinates.shape == (3, 2)
    assert method == "UMAP"
    assert n_neighbors == 2


def test_assign_patterns_replaces_legacy_cluster_metadata() -> None:
    collection = FakeCollection(
        {
            "C-001": {
                "claim_type": "Water",
                "cluster_id": 2,
                "cluster_distance": 0.2,
                "cluster_margin": 0.5,
            }
        }
    )

    assign_patterns(
        collection,
        ["C-001"],
        build_id="build-1",
        portfolio_assignments=[assignment("portfolio::C-001")],
    )

    stored = collection.metadatas["C-001"]
    assert stored["pattern_build_id"] == "build-1"
    assert stored["portfolio_pattern_status"] == "assigned"
    assert "line_pattern_id" not in stored
    assert not {"cluster_id", "cluster_distance", "cluster_margin"}.intersection(stored)


def test_assign_patterns_clears_claims_outside_the_active_scope() -> None:
    collection = FakeCollection(
        {
            "C-001": {"portfolio_pattern_id": "old-1", "pattern_build_id": "old"},
            "C-002": {"portfolio_pattern_id": "old-2", "pattern_build_id": "old"},
        }
    )

    assign_patterns(
        collection,
        ["C-001"],
        build_id="new",
        portfolio_assignments=[assignment("line:Property::C-001")],
        clear_ids=["C-001", "C-002"],
    )

    assert collection.metadatas["C-001"]["pattern_build_id"] == "new"
    assert "pattern_build_id" not in collection.metadatas["C-002"]
    assert "portfolio_pattern_id" not in collection.metadatas["C-002"]


def test_embedding_document_helpers_require_labeled_descriptions() -> None:
    document = labeled_document("Burst pipe damaged warehouse stock.", "Water", "Leak")
    assert claim_description_from_document(document) == "Burst pipe damaged warehouse stock."
    assert "Asset" in keyword_text_from_document(document)
    assert "Water" not in keyword_text_from_document(document)
    assert "Line of business" not in keyword_text_from_document(document)
    with pytest.raises(ValueError, match="labeled claim description"):
        claim_description_from_document("plain text")


def coherent_claims() -> tuple[list[str], list[str], list[dict[str, Any]], np.ndarray]:
    ids = []
    documents = []
    metadatas = []
    embeddings = []
    for group_index, (keyword, line, claim_type, cause, damaged_object) in enumerate(PATTERNS):
        for member_index in range(4):
            claim_id = f"C-{group_index * 4 + member_index + 1:03d}"
            ids.append(claim_id)
            documents.append(
                labeled_document(
                    f"{keyword} event {keyword} affected asset {member_index}",
                    claim_type,
                    cause,
                    line=line,
                    damaged_object=damaged_object,
                )
            )
            metadatas.append(
                {
                    **metadata(line, claim_type, cause, damaged_object),
                    "claim_id": claim_id,
                    "policy_type": f"{line} policy",
                    "country": "DE",
                    "currency": "EUR" if group_index != 3 else "USD",
                    "reserve_amount": 10_000 * (group_index + 1) + member_index,
                    "paid_amount": 1_000 * (group_index + 1),
                }
            )
            vector = np.zeros(len(PATTERNS) + 1, dtype=np.float32)
            vector[group_index] = 1.0
            vector[-1] = member_index * 0.002
            embeddings.append(vector)
    return ids, documents, metadatas, np.asarray(embeddings, dtype=np.float32)


def hybrid_inputs(
    documents: list[str],
    metadatas: list[dict[str, Any]],
    embeddings: np.ndarray,
) -> tuple[dict[str, list[str]], dict[str, np.ndarray]]:
    texts = pattern_field_texts(documents, metadatas, PATTERN_TEXT_FIELDS)
    return texts, {field: embeddings for field in PATTERN_TEXT_FIELDS}


def metadata(line: str, claim_type: str, cause: str, damaged_object: str) -> dict[str, str]:
    return {
        "line_of_business": line,
        "claim_type": claim_type,
        "cause_of_loss": cause,
        "damaged_object": damaged_object,
        "policy_type": f"{line} policy",
    }


def labeled_document(
    description: str,
    claim_type: str,
    cause: str,
    *,
    line: str = "Property",
    damaged_object: str = "Asset",
) -> str:
    return "\n".join(
        [
            f"Claim description: {description}",
            f"Line of business: {line}",
            f"Claim type: {claim_type}",
            f"Cause of loss: {cause}",
            f"Damaged object: {damaged_object}",
            "Country: DE",
        ]
    )


def assignment(pattern_id: str) -> dict[str, Any]:
    return {
        "pattern_id": pattern_id,
        "pattern_status": "assigned",
        "membership_strength": 0.9,
        "anomaly_score": 0.1,
    }


class FakeCollection:
    def __init__(self, metadatas: dict[str, dict[str, Any]]) -> None:
        self.metadatas = metadatas

    def get(self, *, ids: list[str], include: list[str]) -> dict[str, Any]:
        assert include == ["metadatas"]
        return {"ids": ids, "metadatas": [self.metadatas[claim_id] for claim_id in ids]}

    def update(self, *, ids: list[str], metadatas: list[dict[str, Any]]) -> None:
        for claim_id, update in zip(ids, metadatas):
            current = self.metadatas[claim_id]
            for key, value in update.items():
                if value is None:
                    current.pop(key, None)
                else:
                    current[key] = value
