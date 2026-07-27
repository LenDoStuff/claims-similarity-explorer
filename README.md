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

## Local Snowflake Connection

The application uses Streamlit's Snowflake connection. Credentials are not stored in this repository.

For local development, create `.streamlit/secrets.toml`:

```toml
[connections.snowflake]
account = "my_account"
user = "my_user"
password = "my_password"
role = "CLAIMS_APP_ROLE"
warehouse = "CLAIMS_WH"
database = "CLAIMS_DB"
schema = "SEARCH"
```

In Streamlit in Snowflake, `st.connection("snowflake")` uses the app's managed Snowflake session, so no credentials or Cortex endpoint are required in the deployed container.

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

These mappings are the single source of truth for source SQL and Cortex Search column, index, primary-key, and filter names. The application does not infer missing column names. After changing a mapping, recreate the Cortex Search service with the setup notebook so its indexed columns match the configuration.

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

## Run Locally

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

## Deploy to Streamlit in Snowflake

The repository includes `snowflake.yml` for the Python 3.11 container runtime. Install Snowflake CLI 3.14 or later and configure a connection whose role, database, and schema should own the Streamlit app. No Dockerfile, keyring, Cortex endpoint, or Snowflake credentials inside the deployed container are required.

Before deployment, fill in the Cortex Search service and column mappings in `app_config.toml`. The service must expose the configured columns:

```toml
[cortex_search]
database = "CLAIMS_DB"
schema = "SEARCH"
service = "CLAIMS_SERVICE"
```

The deployment requires three existing Snowflake resources:

- `STREAMLIT_QUERY_WAREHOUSE`: warehouse used for the app's Snowflake queries;
- `STREAMLIT_COMPUTE_POOL`: compute pool that runs the container;
- `STREAMLIT_PYPI_EAI`: external access integration that lets the container install the dependencies from `pyproject.toml` through PyPI.

`STREAMLIT_PYPI_EAI` is the name of a Snowflake object, not an API key, endpoint, or secret. An account administrator can create it once using Snowflake's managed PyPI network rule:

```sql
USE ROLE ACCOUNTADMIN;

CREATE OR REPLACE EXTERNAL ACCESS INTEGRATION PYPI_ACCESS_INTEGRATION
  ALLOWED_NETWORK_RULES = (SNOWFLAKE.EXTERNAL_ACCESS.PYPI_RULE)
  ENABLED = TRUE;

GRANT USAGE ON INTEGRATION PYPI_ACCESS_INTEGRATION
  TO ROLE YOUR_STREAMLIT_DEPLOYMENT_ROLE;
```

Set the account-specific resource names before deploying:

```powershell
$env:STREAMLIT_QUERY_WAREHOUSE = "CLAIMS_APP_WH"
$env:STREAMLIT_COMPUTE_POOL = "STREAMLIT_COMPUTE_POOL"
$env:STREAMLIT_PYPI_EAI = "PYPI_ACCESS_INTEGRATION"
```

These environment variables are read locally by Snowflake CLI to resolve `snowflake.yml`; they are not application credentials. The deployment role needs `CREATE STREAMLIT` on the target schema and `USAGE` on the target database, schema, query warehouse, compute pool, and PyPI external access integration. The app owner role also needs the Cortex Search and source-table privileges listed above.

Deploy from the repository root:

```powershell
snow streamlit deploy claims_search --replace --prune --open
```

The PyPI integration is used only to install dependencies. At runtime, the application obtains its managed Snowflake session with `st.connection("snowflake").session()`. If the app later needs credentials for an external API, store them as Snowflake secret objects and expose them through `st.secrets`; do not deploy `.streamlit/secrets.toml` or add `keyring`.

## Tests

```powershell
python -m pytest
```
