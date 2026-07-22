from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.chroma_store import fetch_all_records, reset_collection
from src.cluster_build import (
    PatternBuildResult,
    build_cluster_artifacts,
    embed_pattern_fields,
    pattern_analysis_config,
    scoped_pattern_input,
)
from src.clustering import PATTERN_ARTIFACT_SCHEMA_VERSION
from src.config import AppConfig, ModelConfig


@pytest.fixture(autouse=True)
def fake_description_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    def embed(
        _model_config: ModelConfig,
        field_texts: dict[str, list[str]],
        **_kwargs: object,
    ) -> dict[str, np.ndarray]:
        result = {}
        for field, texts in field_texts.items():
            result[field] = np.asarray(
                [
                    [1.0, index * 0.001, 0.0]
                    if any(term in text.casefold() for term in ("burst", "warehouse", "pipe"))
                    else [0.0, index * 0.001, 1.0]
                    for index, text in enumerate(texts)
                ],
                dtype=np.float32,
            )
        return result

    monkeypatch.setattr("src.cluster_build.embed_pattern_fields", embed)


def test_build_pattern_artifacts_writes_schema_v6_weighted_text_recipe(
    tmp_path: Path,
) -> None:
    config, model_config, collection = prepared_collection(tmp_path)

    result = build_cluster_artifacts(
        config,
        model_config,
        collection,
        {"index_hash": "index-123", "collection_name": "claims_test"},
    )

    assert isinstance(result, PatternBuildResult)
    assert result.summary_path.exists()
    assert result.map_path.exists()
    assert result.summary["schema_version"] == PATTERN_ARTIFACT_SCHEMA_VERSION
    assert result.summary["algorithm"] == "HDBSCAN"
    assert result.summary["resolution"] == "balanced"
    assert result.summary["source_record_count"] == 8
    assert result.summary["analysis_config"] == {
        "scope_type": "portfolio",
        "scope_value": None,
        "resolution": "balanced",
        "min_cluster_size": None,
        "min_samples": None,
        "text_fields": ["claim_description", "damaged_object", "cause_of_loss"],
        "field_weights": {
            "claim_description": pytest.approx(0.6),
            "damaged_object": pytest.approx(0.2),
            "cause_of_loss": pytest.approx(0.2),
        },
        "semantic_weight": 0.7,
        "keyword_weight": pytest.approx(0.3),
    }
    assert result.summary["build_id"] == result.pattern_map["build_id"]
    assert result.summary["features"] == {
        "text_fields": ["claim_description", "damaged_object", "cause_of_loss"],
        "field_weights": {
            "claim_description": pytest.approx(0.6),
            "damaged_object": pytest.approx(0.2),
            "cause_of_loss": pytest.approx(0.2),
        },
        "semantic_weight": 0.7,
        "keyword_weight": pytest.approx(0.3),
        "semantic_source": "fresh_field_embeddings",
        "keyword_representation": "word_tfidf_1_2_grams_svd_64",
    }
    assert [scope["scope_id"] for scope in result.summary["scopes"]] == ["portfolio"]
    portfolio = result.summary["scopes"][0]
    assert portfolio["status"] == "ready"
    assert portfolio["metrics"]["pattern_count"] == 2
    assert portfolio["metrics"]["coverage"] == pytest.approx(1.0)
    assert portfolio["metrics"]["silhouette_score"] > 0
    assert portfolio["patterns"][0]["representative_claims"]
    assert portfolio["patterns"][0]["borderline_claims"]
    assert portfolio["patterns"][0]["attribute_lift"]
    assert portfolio["patterns"][0]["currency_financials"][0]["currency"] == "EUR"
    assert portfolio["trends"]["comparison"] is None
    assert portfolio["insights"] == []

    points = result.pattern_map["points"]
    assert result.pattern_map["projection"]["metric"] == "euclidean"
    assert len(points) == 8
    assert all(point["portfolio_pattern_status"] == "assigned" for point in points)
    assert all("line_pattern_status" not in point for point in points)

    stored = fetch_all_records(collection)
    for item in stored["metadatas"]:
        assert item["line_of_business"] in {"Property", "Engineering"}
        assert item["damaged_object"] in {"Warehouse stock", "Machinery"}
        assert item["pattern_build_id"] == result.summary["build_id"]
        assert item["portfolio_pattern_id"]
        assert item["portfolio_pattern_status"] == "assigned"
        assert item["portfolio_membership_strength"] >= 0
        assert item["portfolio_anomaly_score"] >= 0
        assert "line_pattern_id" not in item
        assert "cluster_id" not in item


def test_pattern_embedding_encodes_each_selected_text_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeEmbeddingModel:
        def encode_passages(self, texts: list[str], *, batch_size: int) -> np.ndarray:
            captured.setdefault("calls", []).append((texts, batch_size))
            return np.eye(len(texts), dtype=np.float32)

    monkeypatch.setattr(
        "src.embeddings.load_embedding_model",
        lambda _model_dir: FakeEmbeddingModel(),
    )
    field_texts = {
        "claim_description": ["Burst pipe flooded the archive", "Motor overheated"],
        "damaged_object": ["Archive records", "Drive motor"],
        "cause_of_loss": ["Pipe leakage", "Overheating"],
    }

    result = embed_pattern_fields(
        ModelConfig("test-model", "Test Model", tmp_path / "model"),
        field_texts,
        semantic_weight=0.7,
        batch_size=8,
    )

    assert captured["calls"] == [(texts, 8) for texts in field_texts.values()]
    assert set(result) == set(field_texts)
    assert all(matrix.shape == (2, 2) for matrix in result.values())


def test_current_build_is_reused_after_lock_recheck(tmp_path: Path) -> None:
    config, model_config, collection = prepared_collection(tmp_path)
    manifest = {"index_hash": "index-current", "collection_name": "claims_test"}
    first = build_cluster_artifacts(config, model_config, collection, manifest)
    summary_mtime = first.summary_path.stat().st_mtime_ns

    second = build_cluster_artifacts(config, model_config, collection, manifest)

    assert second.summary["build_id"] == first.summary["build_id"]
    assert second.summary_path.stat().st_mtime_ns == summary_mtime


def test_outdated_artifacts_are_rebuilt_without_compatibility(tmp_path: Path) -> None:
    config, model_config, collection = prepared_collection(tmp_path)
    summary_path = config.clusters_path_for_model(model_config.key)
    map_path = config.cluster_map_path_for_model(model_config.key)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps({"schema_version": 2, "index_hash": "index-old", "build_id": "old"}),
        encoding="utf-8",
    )
    map_path.write_text(
        json.dumps({"schema_version": 2, "index_hash": "index-old", "build_id": "old"}),
        encoding="utf-8",
    )

    result = build_cluster_artifacts(
        config,
        model_config,
        collection,
        {"index_hash": "index-old", "collection_name": "claims_test"},
    )

    assert result.summary["schema_version"] == PATTERN_ARTIFACT_SCHEMA_VERSION
    assert result.summary["build_id"] != "old"


def test_failed_computation_preserves_previous_artifacts_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, model_config, collection = prepared_collection(tmp_path)
    summary_path = config.clusters_path_for_model(model_config.key)
    map_path = config.cluster_map_path_for_model(model_config.key)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text('{"sentinel": "summary"}', encoding="utf-8")
    map_path.write_text('{"sentinel": "map"}', encoding="utf-8")
    before = fetch_all_records(collection)["metadatas"]

    def fail_map(*args: object, **kwargs: object) -> dict[str, object]:
        raise RuntimeError("projection failed")

    monkeypatch.setattr("src.cluster_build.build_pattern_map", fail_map)
    with pytest.raises(RuntimeError, match="projection failed"):
        build_cluster_artifacts(
            config,
            model_config,
            collection,
            {"index_hash": "index-failure", "collection_name": "claims_test"},
            force=True,
        )

    assert json.loads(summary_path.read_text(encoding="utf-8")) == {"sentinel": "summary"}
    assert json.loads(map_path.read_text(encoding="utf-8")) == {"sentinel": "map"}
    assert fetch_all_records(collection)["metadatas"] == before


def test_invalid_resolution_and_missing_manifest_hash_are_explicit(tmp_path: Path) -> None:
    config, model_config, collection = prepared_collection(tmp_path)
    with pytest.raises(ValueError, match="index_hash"):
        build_cluster_artifacts(config, model_config, collection, {})
    with pytest.raises(ValueError, match="resolution"):
        build_cluster_artifacts(
            config,
            model_config,
            collection,
            {"index_hash": "index-123"},
            resolution="custom",
        )
    with pytest.raises(ValueError, match="scope_value"):
        build_cluster_artifacts(
            config,
            model_config,
            collection,
            {"index_hash": "index-123"},
            scope_type="line_of_business",
        )


def test_line_scope_filters_before_embedding_and_clears_other_assignments(
    tmp_path: Path,
) -> None:
    config, model_config, collection = prepared_collection(tmp_path)
    manifest = {"index_hash": "index-scope", "collection_name": "claims_test"}
    build_cluster_artifacts(config, model_config, collection, manifest)

    result = build_cluster_artifacts(
        config,
        model_config,
        collection,
        manifest,
        scope_type="line_of_business",
        scope_value="Property",
        min_cluster_size=2,
        min_samples=1,
        force=True,
    )

    assert result.summary["analysis_config"] == {
        "scope_type": "line_of_business",
        "scope_value": "Property",
        "resolution": "balanced",
        "min_cluster_size": 2,
        "min_samples": 1,
        "text_fields": ["claim_description", "damaged_object", "cause_of_loss"],
        "field_weights": {
            "claim_description": pytest.approx(0.6),
            "damaged_object": pytest.approx(0.2),
            "cause_of_loss": pytest.approx(0.2),
        },
        "semantic_weight": 0.7,
        "keyword_weight": pytest.approx(0.3),
    }
    scope = result.summary["scopes"][0]
    assert scope["scope_id"] == "line:Property"
    assert scope["scope_type"] == "line_of_business"
    assert scope["scope_value"] == "Property"
    assert scope["record_count"] == 4
    assert scope["parameters"]["selection"] == "manual"
    assert len(result.pattern_map["points"]) == 4

    stored = fetch_all_records(collection)
    by_id = dict(zip(stored["ids"], stored["metadatas"]))
    assert all(by_id[f"C-{index:03d}"]["pattern_build_id"] == result.summary["build_id"] for index in range(1, 5))
    assert all("pattern_build_id" not in by_id[f"C-{index:03d}"] for index in range(5, 9))


def test_analysis_config_and_scope_validation_are_explicit() -> None:
    assert pattern_analysis_config(scope_type="portfolio")["scope_value"] is None
    weighted = pattern_analysis_config(
        text_fields=("cause_of_loss", "claim_description"),
        field_weights={"claim_description": 3, "cause_of_loss": 1},
        semantic_weight=0.4,
    )
    assert weighted["text_fields"] == ["claim_description", "cause_of_loss"]
    assert weighted["field_weights"] == {
        "claim_description": 0.75,
        "cause_of_loss": 0.25,
    }
    assert weighted["semantic_weight"] == 0.4
    assert weighted["keyword_weight"] == pytest.approx(0.6)
    with pytest.raises(ValueError, match="scope_type"):
        pattern_analysis_config(scope_type="country")
    with pytest.raises(ValueError, match="must be empty"):
        pattern_analysis_config(scope_type="portfolio", scope_value="Property")
    with pytest.raises(ValueError, match="Select at least one"):
        pattern_analysis_config(text_fields=())
    with pytest.raises(ValueError, match="semantic_weight"):
        pattern_analysis_config(semantic_weight=1.1)

    ids = ["1", "2"]
    documents = ["a", "b"]
    metadatas = [{"line_of_business": "Property"}, {"line_of_business": "Marine"}]
    selected_ids, _, _ = scoped_pattern_input(
        ids,
        documents,
        metadatas,
        scope_type="line_of_business",
        scope_value="Marine",
    )
    assert selected_ids == ["2"]


def prepared_collection(tmp_path: Path) -> tuple[AppConfig, ModelConfig, object]:
    config = AppConfig(
        chroma_dir=tmp_path / "chroma",
        artifacts_dir=tmp_path / "artifacts",
    )
    model_config = ModelConfig("test-model", "Test Model", tmp_path / "model")
    collection = reset_collection(config.chroma_dir, "claims_test")
    ids = [f"C-{index:03d}" for index in range(1, 9)]
    documents = []
    metadatas = []
    embeddings = []
    for index in range(8):
        water = index < 4
        claim_type = "Water Damage" if water else "Fire"
        cause = "Pipe Leakage" if water else "Electrical Fault"
        description = (
            f"Burst pipe flooded warehouse stock {index}"
            if water
            else f"Electrical factory fire damaged machinery {index}"
        )
        documents.append(labeled_document(description, claim_type, cause))
        metadatas.append(
            {
                "line_of_business": "Property" if water else "Engineering",
                "claim_type": claim_type,
                "cause_of_loss": cause,
                "damaged_object": "Warehouse stock" if water else "Machinery",
                "policy_type": "Industrial Property",
                "currency": "EUR",
                "reserve_amount": 10_000 + index,
                "paid_amount": 1_000 + index,
                "cluster_id": 99,
                "cluster_distance": 9.0,
                "cluster_margin": 0.0,
            }
        )
        embeddings.append(
            [1.0, index * 0.001, 0.0]
            if water
            else [0.0, index * 0.001, 1.0]
        )
    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    return config, model_config, collection


def labeled_document(description: str, claim_type: str, cause: str) -> str:
    return "\n".join(
        [
            f"Claim description: {description}",
            "Line of business: Property",
            f"Claim type: {claim_type}",
            f"Cause of loss: {cause}",
            "Damaged object: Asset",
            "Country: DE",
        ]
    )
