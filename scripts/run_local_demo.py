from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.chroma_store import get_collection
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


def main() -> None:
    config = AppConfig(
        chroma_dir=DEMO_DIR / "chroma_db",
        artifacts_dir=DEMO_DIR / "artifacts",
    )
    model_config = get_embedding_model(config.model_key)
    result = build_demo_index(DEMO_DATA_PATH, config, model_config)
    matches = search_demo_index(
        config,
        model_config,
        result.collection_name,
        DEMO_QUERY,
    )
    print(f"Index status: {result.status}")
    print(f"Indexed rows: {result.manifest['record_count']}")
    print(f"Local Chroma directory: {config.chroma_dir}")
    print(f"Query: {DEMO_QUERY}")
    print(
        matches[["claim_id", "claim_type", "country", "similarity", "document"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
