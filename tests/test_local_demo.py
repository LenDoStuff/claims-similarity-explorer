from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.build_clusters import parse_args, parse_field_weights
from scripts.run_local_demo import (
    DEMO_DATA_PATH,
    build_demo_index,
    build_demo_patterns,
    search_demo_index,
)
from src.chroma_store import fetch_all_records, get_collection
from src.clustering import PATTERN_ARTIFACT_SCHEMA_VERSION
from src.config import AppConfig, ModelConfig


def test_dummy_claim_table_is_large_and_diverse() -> None:
    claims = pd.read_csv(DEMO_DATA_PATH)

    assert len(claims) == 100
    assert claims["claim_description"].nunique() == 100
    assert claims["cause_of_loss"].nunique() >= 50
    assert claims["claim_type"].nunique() >= 12
    assert claims["line_of_business"].nunique() >= 7
    assert claims["currency"].nunique() == 4


class FakeEmbeddingModel:
    def encode_passages(self, texts: list[str], *, batch_size: int = 64) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.casefold()
            if any(term in lowered for term in ["water", "pipe", "sprinkler", "leaking"]):
                vectors.append([1.0, 0.0, 0.0])
            elif any(term in lowered for term in ["fire", "ransomware", "burglary"]):
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)

    def encode_queries(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        return np.asarray([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)


def test_local_demo_builds_and_searches_without_snowflake(monkeypatch, tmp_path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    config = AppConfig(
        chroma_dir=tmp_path / "chroma",
        artifacts_dir=tmp_path / "artifacts",
    )
    model_config = ModelConfig("test-model", "Test Model", model_dir)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Snowflake ingestion must not run in the local demo")

    monkeypatch.setattr("src.snowflake_io.load_claims_from_snowflake", fail_if_called)
    monkeypatch.setattr(
        "src.embeddings.load_embedding_model",
        lambda model_path: FakeEmbeddingModel(),
    )

    result = build_demo_index(DEMO_DATA_PATH, config, model_config)
    pattern_result = build_demo_patterns(
        config,
        model_config,
        result.collection_name,
        result.manifest,
    )
    matches = search_demo_index(
        config,
        model_config,
        result.collection_name,
        "leaking pipe water damage",
    )

    assert result.manifest["source"] == "local_csv"
    assert result.manifest["record_count"] == 100
    assert pattern_result.summary["schema_version"] == PATTERN_ARTIFACT_SCHEMA_VERSION
    assert pattern_result.summary["algorithm"] == "HDBSCAN"
    assert pattern_result.summary["resolution"] == "balanced"
    portfolio = next(
        scope
        for scope in pattern_result.summary["scopes"]
        if scope["scope_id"] == "portfolio"
    )
    assert portfolio["record_count"] == 100
    assert 0 <= portfolio["metrics"]["coverage"] <= 1
    assert portfolio["metrics"]["noise_count"] <= 100
    assert len(matches) == 5
    assert matches["claim_id"].notna().all()

    stored = fetch_all_records(get_collection(config.chroma_dir, result.collection_name))
    assert all(
        metadata["pattern_build_id"] == pattern_result.summary["build_id"]
        for metadata in stored["metadatas"]
    )
    assignment_fields = {
        "portfolio_pattern_id",
        "portfolio_pattern_status",
        "portfolio_membership_strength",
        "portfolio_anomaly_score",
    }
    assert all(assignment_fields <= metadata.keys() for metadata in stored["metadatas"])


def test_pattern_cli_uses_resolution_presets() -> None:
    assert parse_args([]).resolution == "balanced"
    assert parse_args(["--resolution", "broad"]).resolution == "broad"
    assert parse_args(["--resolution", "detailed"]).resolution == "detailed"
    scoped = parse_args(
        [
            "--line-of-business",
            "Property",
            "--min-cluster-size",
            "6",
            "--min-samples",
            "3",
        ]
    )
    assert scoped.line_of_business == "Property"
    assert scoped.min_cluster_size == 6
    assert scoped.min_samples == 3

    recipe = parse_args(
        [
            "--text-fields",
            "claim_description",
            "cause_of_loss",
            "--field-weight",
            "claim_description=3",
            "--field-weight",
            "cause_of_loss=1",
            "--semantic-weight",
            "0.4",
        ]
    )
    assert recipe.text_fields == ["claim_description", "cause_of_loss"]
    assert recipe.semantic_weight == 0.4
    assert parse_field_weights(recipe.field_weight, tuple(recipe.text_fields)) == {
        "claim_description": 3.0,
        "cause_of_loss": 1.0,
    }

    with pytest.raises(SystemExit):
        parse_args(["--clusters", "8"])
    with pytest.raises(SystemExit):
        parse_args(["--resolution", "custom"])
