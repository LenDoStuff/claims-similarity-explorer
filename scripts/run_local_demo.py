from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.cluster_build import PatternBuildResult, build_cluster_artifacts
from src.chroma_store import get_collection
from src.clustering import DEFAULT_RESOLUTION
from src.config import PROJECT_ROOT, AppConfig, ModelConfig, get_embedding_model
from src.indexing import IndexBuildResult, build_index_from_frame
from src.similarity_search import SearchFilters, query_similar_claims


DEMO_DATA_PATH = PROJECT_ROOT / "data" / "dummy_claims.csv"
DEMO_DIR = PROJECT_ROOT / ".demo"
DEMO_QUERY = "water damage caused by a leaking pipe"


def build_demo_index(
    data_path: Path,
    config: AppConfig,
    model_config: ModelConfig,
) -> IndexBuildResult:
    frame = pd.read_csv(data_path)
    return build_index_from_frame(
        config,
        model_config,
        frame,
        source="local_csv",
        source_identity=str(data_path.resolve()),
    )


def search_demo_index(
    config: AppConfig,
    model_config: ModelConfig,
    collection_name: str,
    query: str,
) -> pd.DataFrame:
    from src.embeddings import load_embedding_model

    collection = get_collection(config.chroma_dir, collection_name)
    model = load_embedding_model(str(model_config.model_dir))
    query_embedding = model.encode_queries([query])
    return query_similar_claims(
        collection,
        query_embedding,
        filters=SearchFilters(),
        top_n=5,
    )


def build_demo_patterns(
    config: AppConfig,
    model_config: ModelConfig,
    collection_name: str,
    manifest: dict,
    *,
    resolution: str = DEFAULT_RESOLUTION,
) -> PatternBuildResult:
    collection = get_collection(config.chroma_dir, collection_name)
    return build_cluster_artifacts(
        config,
        model_config,
        collection,
        manifest,
        resolution=resolution,
    )


def main() -> None:
    config = AppConfig(
        chroma_dir=DEMO_DIR / "chroma_db",
        artifacts_dir=DEMO_DIR / "artifacts",
    )
    model_config = get_embedding_model(config.model_key)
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
        DEMO_QUERY,
    )
    portfolio = next(
        scope
        for scope in pattern_result.summary["scopes"]
        if scope["scope_id"] == "portfolio"
    )
    metrics = portfolio["metrics"]

    print(f"Index status: {result.status}")
    print(f"Indexed rows: {result.manifest['record_count']}")
    print(f"Portfolio status: {portfolio['status']}")
    print(f"Stable patterns: {metrics['pattern_count']}")
    print(f"Pattern coverage: {metrics['coverage']:.1%}")
    print(f"Unclassified claims: {metrics['noise_count']}")
    print(f"Local Chroma directory: {config.chroma_dir}")
    print(f"Query: {DEMO_QUERY}")
    print(
        matches[["claim_id", "claim_type", "country", "similarity", "document"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
