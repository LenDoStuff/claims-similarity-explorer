from __future__ import annotations

import argparse
from collections.abc import Sequence

from src.cluster_build import build_cluster_artifacts
from src.chroma_store import get_existing_collection
from src.clustering import (
    DEFAULT_PATTERN_FIELD_WEIGHTS,
    DEFAULT_RESOLUTION,
    DEFAULT_SEMANTIC_WEIGHT,
    PATTERN_RESOLUTIONS,
    PATTERN_TEXT_FIELDS,
)
from src.config import AppConfig, get_embedding_model
from src.diagnostics import read_json
from src.indexing import manifest_collection_name


def main() -> None:
    args = parse_args()

    config = AppConfig.from_app_config()
    model_config = get_embedding_model(args.model_key or config.model_key)
    manifest = read_json(config.index_manifest_path_for_model(model_config.key))
    collection_name = manifest_collection_name(manifest)
    if not collection_name:
        raise RuntimeError(
            f"No active hash-based index manifest collection is available for {model_config.key}. "
            "Use Index Setup or run `python -m scripts.build_chroma_index` first."
        )
    collection = get_existing_collection(config.chroma_dir, collection_name)
    if collection is None:
        raise RuntimeError(
            f"Active Chroma collection '{collection_name}' is missing. "
            "Use Index Setup or run `python -m scripts.build_chroma_index` first."
        )
    record_count = collection.count()
    if record_count == 0:
        raise RuntimeError(
            "No Chroma records with embeddings are available. "
            "Run `python -m scripts.build_chroma_index` first."
        )

    result = build_cluster_artifacts(
        config,
        model_config,
        collection,
        manifest,
        resolution=args.resolution,
        scope_type="line_of_business" if args.line_of_business else "portfolio",
        scope_value=args.line_of_business,
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        text_fields=tuple(args.text_fields),
        field_weights=parse_field_weights(args.field_weight, tuple(args.text_fields)),
        semantic_weight=args.semantic_weight,
    )
    scope = result.summary["scopes"][0]
    metrics = scope["metrics"]
    scope_label = scope.get("scope_value") or "full portfolio"
    print(
        f"Analyzed {result.summary['record_count']} of {record_count} claims in "
        f"{scope_label} at {args.resolution} resolution."
    )
    print(f"Scope status: {scope['status']}")
    print(f"Stable patterns: {int(metrics['pattern_count'])}")
    print(f"Pattern coverage: {float(metrics['coverage']):.1%}")
    print(f"Unclassified claims: {int(metrics['noise_count'])}")
    print(f"Wrote pattern summary to {result.summary_path}")
    print(f"Wrote pattern map to {result.map_path}")

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Discover recurring claims patterns from local ChromaDB."
    )
    parser.add_argument(
        "--line-of-business",
        default=None,
        help="Cluster only claims in this exact line of business.",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=None,
        help="Optional manual HDBSCAN minimum cluster size.",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=None,
        help="Optional manual HDBSCAN minimum samples.",
    )
    parser.add_argument(
        "--resolution",
        choices=PATTERN_RESOLUTIONS,
        default=DEFAULT_RESOLUTION,
        help="Pattern granularity preset. Defaults to balanced.",
    )
    parser.add_argument(
        "--text-fields",
        nargs="+",
        choices=PATTERN_TEXT_FIELDS,
        default=list(PATTERN_TEXT_FIELDS),
        help="Free-text fields included in semantic and keyword clustering.",
    )
    parser.add_argument(
        "--field-weight",
        action="append",
        default=[],
        metavar="FIELD=WEIGHT",
        help="Relative selected-field weight; repeat for multiple fields.",
    )
    parser.add_argument(
        "--semantic-weight",
        type=float,
        default=DEFAULT_SEMANTIC_WEIGHT,
        help="Semantic share from 0 to 1; the remainder is TF-IDF keyword weight.",
    )
    parser.add_argument("--model-key", default=None, help="Local embedding model folder name under models/embeddings.")
    return parser.parse_args(argv)


def parse_field_weights(values: list[str], text_fields: tuple[str, ...]) -> dict[str, float]:
    weights = {
        field: DEFAULT_PATTERN_FIELD_WEIGHTS[field]
        for field in text_fields
    }
    for value in values:
        field, separator, raw_weight = value.partition("=")
        if not separator or field not in text_fields:
            selected = ", ".join(text_fields)
            raise ValueError(f"--field-weight must use a selected field ({selected}): {value}")
        try:
            weights[field] = float(raw_weight)
        except ValueError as exc:
            raise ValueError(f"Invalid field weight: {value}") from exc
    return weights


if __name__ == "__main__":
    main()
