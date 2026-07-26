from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_APP_CONFIG_PATH = PROJECT_ROOT / "app_config.toml"

COLUMN_MAPPING_FIELDS = [
    ("Claim ID", "claim_id", True),
    ("Claim description", "description", True),
    ("Line of business", "line_of_business", False),
    ("Claim type", "claim_type", False),
    ("Cause of loss", "cause_of_loss", True),
    ("Damaged object", "damaged_object", True),
    ("Country", "country", False),
    ("Claim status", "claim_status", False),
    ("Loss date", "loss_date", False),
    ("Reserve amount", "reserve_amount", False),
    ("Paid amount", "paid_amount", False),
    ("Currency", "currency", False),
    ("Policy type", "policy_type", False),
]


@dataclass(frozen=True)
class CortexSearchConfig:
    database: str = ""
    schema: str = ""
    service: str = ""

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "CortexSearchConfig":
        return cls(
            database=str(values.get("database", "")).strip(),
            schema=str(values.get("schema", "")).strip(),
            service=str(values.get("service", "")).strip(),
        )

    def validate(self) -> None:
        missing = [
            f"cortex_search.{name}"
            for name in ("database", "schema", "service")
            if not getattr(self, name)
        ]
        if missing:
            raise ValueError(
                f"Required Cortex Search config value(s) cannot be blank: {', '.join(missing)}"
            )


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
            if required and not getattr(self, key)
        ]
        if missing:
            raise ValueError(
                "Required column mapping(s) cannot be blank: "
                + ", ".join(f"columns.{key}" for key in missing)
            )


@dataclass(frozen=True)
class AppConfig:
    snowflake_table: str = ""
    columns: ColumnConfig = field(default_factory=ColumnConfig)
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
        return cls(
            snowflake_table=str(snowflake.get("table", "")).strip(),
            columns=ColumnConfig.from_mapping(columns),
            cortex_search=CortexSearchConfig.from_mapping(cortex_search),
        )

    def validate_cortex_search(self) -> None:
        self.validate_source()
        self.cortex_search.validate()

    def validate_source(self) -> None:
        if not self.snowflake_table:
            raise ValueError("Required app config value cannot be blank: snowflake.table")
        self.columns.validate_required()


def quote_identifier(identifier: str) -> str:
    escaped = identifier.replace('"', '""')
    return f'"{escaped}"'
