# Claims Search

Streamlit application for searching insurance claims with Snowflake Cortex Search.

The application queries a configured Cortex Search service directly. It supports claim-description, damaged-object, and cause-of-loss search with Keyword, Semantic, and Hybrid modes plus Snowflake's managed reranker.

## Setup

Create an environment and install the project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

## Snowflake Connection

The application uses Snowpark's default Snowflake connection. Credentials are not stored in this repository.

On Windows, define the connection in:

```text
C:\Users\<username>\AppData\Local\Snowflake\connections.toml
```

For example:

```toml
[claims]
account = "my_account"
user = "my_user"
password = "my_password"
role = "CLAIMS_APP_ROLE"
warehouse = "CLAIMS_WH"
database = "CLAIMS_DB"
schema = "SEARCH"
```

Set the default connection in:

```text
C:\Users\<username>\AppData\Local\Snowflake\config.toml
```

```toml
default_connection_name = "claims"
```

## Application Configuration

Set the source table, Cortex Search service, and source-column mappings in `app_config.toml`:

```toml
[snowflake]
table = "CLAIMS"

[cortex_search]
database = "CLAIMS_DB"
schema = "SEARCH"
service = "CLAIMS_SERVICE"

[columns]
claim_id = "claim_id"
description = "claim_description"
line_of_business = "line_of_business"
claim_type = "claim_type"
cause_of_loss = "cause_of_loss"
damaged_object = "damaged_object"
country = "country"
claim_status = "claim_status"
loss_date = "loss_date"
reserve_amount = "reserve_amount"
paid_amount = "paid_amount"
currency = "currency"
policy_type = "policy_type"
```

`claim_id`, `description`, `damaged_object`, and `cause_of_loss` are required. Other mappings can be blank when the corresponding metadata is unavailable.

## Cortex Search Service

Run `notebooks/cortex_search_setup.ipynb` to create and validate the service. The notebook:

- creates text and vector indexes for claim description, damaged object, and cause of loss;
- defines `claim_id` as the primary key;
- grants the application role access to the service;
- validates REST, SQL preview, and Python API queries;
- prints the `[cortex_search]` configuration block for `app_config.toml`.

Creating and retaining a Cortex Search service incurs Snowflake embedding, refresh, serving, and storage costs.

The application role needs:

- `USAGE` on the service database and schema;
- `USAGE` on the Cortex Search service;
- `SELECT` on the source table for filter facets and existing-claim lookup.

## Run

```powershell
python -m streamlit run app/streamlit_app.py
```

The application provides:

- search by free text or existing claim ID;
- selectable claim description, damaged object, or cause of loss search;
- Keyword, Semantic, and Hybrid retrieval;
- optional Snowflake managed reranking;
- categorical and numeric filters;
- result cards with claim metadata and available Cortex score components.

## Tests

```powershell
python -m pytest
```
