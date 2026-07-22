from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
import numpy as np
import pandas as pd
from chromadb.api.models.Collection import Collection
from chromadb.errors import NotFoundError


def get_chroma_client(chroma_dir: Path) -> chromadb.PersistentClient:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_dir))


def get_collection(chroma_dir: Path, collection_name: str) -> Collection:
    client = get_chroma_client(chroma_dir)
    return client.get_collection(name=collection_name)


def get_existing_collection(chroma_dir: Path, collection_name: str) -> Collection | None:
    if not chroma_dir.exists():
        return None
    client = get_chroma_client(chroma_dir)
    try:
        return client.get_collection(name=collection_name)
    except NotFoundError:
        return None


def reset_collection(chroma_dir: Path, collection_name: str) -> Collection:
    client = get_chroma_client(chroma_dir)
    try:
        client.delete_collection(collection_name)
    except NotFoundError:
        pass
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_records(
    collection: Collection,
    records: list[dict[str, Any]],
    embeddings: np.ndarray,
    *,
    batch_size: int = 500,
) -> None:
    if len(records) != len(embeddings):
        raise ValueError("Record and embedding counts do not match.")
    for start in range(0, len(records), batch_size):
        end = start + batch_size
        batch = records[start:end]
        collection.upsert(
            ids=[record["id"] for record in batch],
            documents=[record["document"] for record in batch],
            metadatas=[record["metadata"] for record in batch],
            embeddings=embeddings[start:end].tolist(),
        )


def fetch_all_records(collection: Collection) -> dict[str, Any]:
    return collection.get(include=["documents", "metadatas"])


def collection_to_frame(collection: Collection) -> pd.DataFrame:
    data = fetch_all_records(collection)
    rows: list[dict[str, Any]] = []
    for claim_id, document, metadata in zip(data.get("ids", []), data.get("documents", []), data.get("metadatas", [])):
        row = dict(metadata or {})
        row["claim_id"] = claim_id
        row["document"] = document
        rows.append(row)
    return pd.DataFrame(rows)
