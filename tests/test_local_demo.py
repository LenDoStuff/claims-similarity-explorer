from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.run_local_demo import (
    DEMO_DATA_PATH,
    build_demo_index,
    search_demo_index,
)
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
    matches = search_demo_index(
        config,
        model_config,
        result.collection_name,
        "leaking pipe water damage",
    )

    assert result.manifest["source"] == "local_csv"
    assert result.manifest["record_count"] == 100
    assert len(matches) == 5
    assert matches["claim_id"].notna().all()
