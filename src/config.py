from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_EMBEDDING_MODELS_DIR = DEFAULT_MODELS_DIR / "embeddings"
DEFAULT_RERANKER_MODELS_DIR = DEFAULT_MODELS_DIR / "rerankers"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_db"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_APP_CONFIG_PATH = PROJECT_ROOT / "app_config.toml"
DEFAULT_DUMMY_DATA_PATH = PROJECT_ROOT / "data" / "dummy_claims.csv"
DEFAULT_COLLECTION_NAME = "claims"
DEFAULT_MODEL_KEY = "multilingual-e5-small"
DEFAULT_EMBEDDING_VERSION = "e5-v1"

COLUMN_MAPPING_FIELDS = [
    ("Claim ID", "claim_id", True),
    ("Claim description", "description", True),
    ("Line of business", "line_of_business", False),
    ("Claim type", "claim_type", False),
    ("Cause of loss", "cause_of_loss", False),
    ("Damaged object", "damaged_object", False),
    ("Country", "country", False),
    ("Claim status", "claim_status", False),
    ("Loss date", "loss_date", False),
    ("Reserve amount", "reserve_amount", False),
    ("Paid amount", "paid_amount", False),
    ("Currency", "currency", False),
    ("Policy type", "policy_type", False),
]


@dataclass(frozen=True)
class ModelConfig:
    key: str
    label: str
    model_dir: Path


@dataclass(frozen=True)
class CortexSearchConfig:
    enabled: bool = False
    database: str = ""
    schema: str = ""
    service: str = ""

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "CortexSearchConfig":
        enabled = values.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("cortex_search.enabled must be true or false")
        return cls(
            enabled=enabled,
            database=str(values.get("database", "")).strip(),
            schema=str(values.get("schema", "")).strip(),
            service=str(values.get("service", "")).strip(),
        )

    def validate(self) -> None:
        if not self.enabled:
            return
        missing = [
            f"cortex_search.{field}"
            for field in ("database", "schema", "service")
            if not getattr(self, field)
        ]
        if missing:
            raise ValueError(f"Required Cortex Search config value(s) cannot be blank: {', '.join(missing)}")


@dataclass(frozen=True)
class ColumnConfig:
    claim_id: str = "claim_id"
    description: str = "claim_description"
    line_of_business: str = "line_of_business"
    claim_type: str = "claim_type"
    cause_of_loss: str = "cause_of_loss"
    damaged_object: str = "damaged_object"
    country: str = "country"
    claim_status: str = "claim_status"
    loss_date: str = "loss_date"
    reserve_amount: str = "reserve_amount"
    paid_amount: str = "paid_amount"
    currency: str = "currency"
    policy_type: str = "policy_type"

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "ColumnConfig":
        defaults = cls()
        return cls(
            **{
                key: str(values.get(key, getattr(defaults, key))).strip()
                for _, key, _ in COLUMN_MAPPING_FIELDS
            }
        )

    def validate_required(self) -> None:
        missing = [
            key
            for _, key, required in COLUMN_MAPPING_FIELDS
            if required
            if not getattr(self, key)
        ]
        if missing:
            raise ValueError(f"Required column mapping(s) cannot be blank: {', '.join(f'columns.{key}' for key in missing)}")

    @property
    def selected_columns(self) -> list[str]:
        seen: set[str] = set()
        ordered = [getattr(self, key) for _, key, _ in COLUMN_MAPPING_FIELDS]
        return [col for col in ordered if col and not (col in seen or seen.add(col))]

    def mapping_rows(self) -> list[dict[str, str]]:
        rows = []
        for label, key, required in COLUMN_MAPPING_FIELDS:
            source_column = getattr(self, key)
            rows.append(
                {
                    "role": label,
                    "config_key": f"columns.{key}",
                    "source_column": source_column or "(skipped)",
                    "required": "yes" if required else "no",
                }
            )
        return rows


@dataclass(frozen=True)
class AppConfig:
    snowflake_table: str = ""
    snowflake_row_limit: int | None = None
    model_key: str = DEFAULT_MODEL_KEY
    columns: ColumnConfig = field(default_factory=ColumnConfig)
    chroma_dir: Path = DEFAULT_CHROMA_DIR
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    collection_name: str = DEFAULT_COLLECTION_NAME
    embedding_version: str = DEFAULT_EMBEDDING_VERSION
    cortex_search: CortexSearchConfig = field(default_factory=CortexSearchConfig)

    @classmethod
    def from_app_config(cls) -> "AppConfig":
        if not DEFAULT_APP_CONFIG_PATH.exists():
            raise RuntimeError(f"App config file was not found: {DEFAULT_APP_CONFIG_PATH}")
        with DEFAULT_APP_CONFIG_PATH.open("rb") as file:
            app_data = tomllib.load(file)
        snowflake = app_data.get("snowflake", {})
        columns = app_data.get("columns", {})
        cortex_search = app_data.get("cortex_search", {})
        if not all(isinstance(section, dict) for section in (snowflake, columns, cortex_search)):
            raise ValueError(
                "app_config.toml sections `snowflake`, `columns`, and `cortex_search` must be tables"
            )
        row_limit = None
        if snowflake.get("row_limit") not in (None, ""):
            row_limit = int(snowflake["row_limit"])
        return cls(
            snowflake_table=str(snowflake.get("table", "")).strip(),
            snowflake_row_limit=row_limit,
            columns=ColumnConfig.from_mapping(columns),
            cortex_search=CortexSearchConfig.from_mapping(cortex_search),
        )

    def validate_source(self) -> None:
        if not self.snowflake_table:
            raise ValueError("Required app config value cannot be blank: snowflake.table")
        if self.snowflake_row_limit is not None and self.snowflake_row_limit <= 0:
            raise ValueError("snowflake.row_limit must be a positive integer when set")
        self.columns.validate_required()

    def validate_cortex_search(self) -> None:
        self.validate_source()
        self.cortex_search.validate()

    def index_manifest_path_for_model(self, model_key: str) -> Path:
        return self.artifacts_dir / f"index_manifest_{model_storage_key(model_key)}.json"

    def clusters_path_for_model(self, model_key: str) -> Path:
        return self.artifacts_dir / f"clusters_{model_storage_key(model_key)}.json"

    def cluster_map_path_for_model(self, model_key: str) -> Path:
        return self.artifacts_dir / f"cluster_map_{model_storage_key(model_key)}.json"

    @property
    def pattern_reviews_path(self) -> Path:
        return self.artifacts_dir / "pattern_reviews.json"


def quote_identifier(identifier: str) -> str:
    escaped = identifier.replace('"', '""')
    return f'"{escaped}"'


def model_storage_key(model_key: str) -> str:
    storage_key = re.sub(r"[^0-9A-Za-z_-]+", "_", model_key).strip("_")
    return storage_key.replace("-", "_").lower()


def versioned_collection_name(base_collection_name: str, model_key: str, index_hash: str) -> str:
    return f"{base_collection_name}_{model_storage_key(model_key)}_{index_hash[:12]}"


def model_label_from_key(model_key: str) -> str:
    return model_key.replace("_", " ").replace("-", " ").title()


def discover_embedding_models(models_dir: Path | None = None) -> list[ModelConfig]:
    root = Path(models_dir) if models_dir else DEFAULT_EMBEDDING_MODELS_DIR.resolve()
    if not root.exists():
        return []
    models = []
    for path in sorted(root.iterdir(), key=lambda item: item.name.lower()):
        if path.is_dir() and not path.name.startswith("."):
            models.append(
                ModelConfig(
                    key=path.name,
                    label=model_label_from_key(path.name),
                    model_dir=path.resolve(),
                )
            )
    return models


def discover_reranker_models(models_dir: Path | None = None) -> list[ModelConfig]:
    root = Path(models_dir) if models_dir else DEFAULT_RERANKER_MODELS_DIR.resolve()
    if not root.exists():
        return []
    models = []
    for path in sorted(root.iterdir(), key=lambda item: item.name.lower()):
        if path.is_dir() and not path.name.startswith("."):
            models.append(
                ModelConfig(
                    key=path.name,
                    label=model_label_from_key(path.name),
                    model_dir=path.resolve(),
                )
            )
    return models


def get_embedding_model(key: str) -> ModelConfig:
    models = discover_embedding_models()
    for model in models:
        if model.key == key:
            return model
    available = ", ".join(model.key for model in models) or "none"
    raise ValueError(f"Unknown embedding model key '{key}'. Available keys: {available}")
