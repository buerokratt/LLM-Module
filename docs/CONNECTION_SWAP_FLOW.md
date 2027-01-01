# LLM Connection Swapping Flow

## Overview

LLM connections use a **UUID-based Vault path** design where environment swaps are **pure database operations** with zero Vault I/O. Each connection stores its credentials in Vault once at a fixed path (`secret/llm/connections/{platform}/{vault_uuid}`), and switching which connection is "production" vs "testing" only updates the `environment` column in PostgreSQL.

## Architecture Diagram

```mermaid
flowchart TD
    subgraph GUI["GUI (React)"]
        A[User clicks Swap/Edit]
    end

    subgraph Ruuter["Ruuter Private DSL"]
        B[POST /llm-connections/edit]
        C[Demote old production → testing]
        D[Clear LLM cache]
        E[Promote connection → production]
    end

    subgraph Resql["Resql (PostgreSQL)"]
        F[(rag_search.llm_connections)]
    end

    subgraph LLM["LLM Orchestration Service"]
        G[POST /cache/clear]
        H[ConnectionIdFetcher]
        I[POST /orchestrate/stream]
        J[_initialize_llm_manager]
        K[ConfigurationLoader]
        L[SecretResolver]
    end

    subgraph Vault["HashiCorp Vault"]
        M[secret/llm/connections/platform/uuid]
        N[secret/embeddings/connections/platform/uuid]
    end

    A --> B
    B --> C
    C --> F
    C --> D
    D --> G
    G --> H
    B --> E
    E --> F

    I --> J
    J --> H
    H --> F
    J --> K
    K --> L
    L --> M
    L --> N
```

## Database Schema

```sql
-- Table: rag_search.llm_connections
CREATE TABLE rag_search.llm_connections (
    id              SERIAL PRIMARY KEY,
    vault_uuid      UUID NOT NULL DEFAULT gen_random_uuid() UNIQUE,
    connection_name TEXT,
    llm_platform    TEXT,       -- e.g., "azure_openai", "aws_bedrock"
    llm_model       TEXT,
    embedding_platform TEXT,
    embedding_model TEXT,
    environment     TEXT,       -- "production" or "testing"
    connection_status TEXT,     -- "active" or "inactive"
    -- ... budget fields, timestamps, etc.
);
```

**Key point:** `vault_uuid` is immutable and assigned at row creation. The `environment` column is the only thing that changes during a swap.

## Vault Path Structure

```
secret/
├── llm/
│   └── connections/
│       ├── azure_openai/
│       │   ├── <vault_uuid_1>    ← credentials for connection 1
│       │   └── <vault_uuid_2>    ← credentials for connection 2
│       └── aws_bedrock/
│           └── <vault_uuid_3>
└── embeddings/
    └── connections/
        ├── azure_openai/
        │   └── <vault_uuid_1>
        └── aws_bedrock/
            └── <vault_uuid_3>
```

Environment is **NOT** part of the Vault path. This is the core design decision — it means swapping environments never touches Vault.

## Connection Swap Flow (Step by Step)

### 1. User Initiates Swap (GUI → Ruuter)

The user edits a "testing" connection and changes its environment to "production" via the GUI. This triggers `POST /llm-connections/edit`.

### 2. Ruuter Orchestrates the Swap (`edit.yml`)

```yaml
# Step 1: Check if promoting testing → production
check_deployment_environment:
  condition: environment == "production" && existing.environment == "testing"
  next: get_existing_production_connection

# Step 2: Find current production connection
get_existing_production_connection:
  call: Resql → get-production-connection
  next: update_existing_production_to_testing

# Step 3: Demote current production to testing (DB only)
update_production_connection:
  call: Resql → update-llm-connection-environment
  body: { connection_id: <old_prod_id>, environment: "testing" }
  next: clear_llm_cache

# Step 4: Invalidate LLM service cache
clear_llm_cache:
  call: POST http://llm-orchestration-service:8100/cache/clear
  next: update_llm_connection

# Step 5: Update the edited connection to production (DB only)
update_llm_connection:
  call: Resql → update-llm-connection
  body: { connection_id: <new_prod_id>, environment: "production", ... }
```

**Total Vault operations: 0** — only PostgreSQL updates and a cache invalidation.

### 3. Cache Invalidation (`POST /cache/clear`)

The LLM orchestration service caches `vault_uuid` and `connection_id` in memory (via `ConnectionIdFetcher`), and keeps one loaded `LLMManager` per connection. Without invalidation, it would keep using the old production connection.

```python
# src/llm_orchestration_service_api.py
@app.post("/cache/clear")
async def clear_connection_cache():
    fetcher = get_connection_id_fetcher()
    fetcher.clear_cache()  # Clears all cached connection_id + vault_uuid entries
    LLMManager.clear_instances()  # Drops loaded connections; next use reloads them
    return {"status": "ok"}
```

### 4. Next Request Resolves New Connection

On the next `/orchestrate/stream` request:

```
Request arrives → _initialize_llm_manager(environment="production", connection_id=None)
    ↓
ConnectionIdFetcher.fetch_vault_uuid_sync("production")
    ↓ (cache is empty after clear)
POST Resql → get-production-connection → returns new production row with vaultUuid
    ↓
vault_uuid cached in memory for subsequent requests
    ↓
ConfigurationLoader(environment="production", connection_id=<vault_uuid>)
    ↓
SecretResolver._build_vault_path() → "llm/connections/{provider}/{vault_uuid}"
    ↓
VaultAgentClient.get_secret() → fetches credentials from Vault
    ↓
LLM initialized with new credentials
```

## Connection Resolution Chain

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI (/orchestrate/stream)
    participant OrcSvc as OrchestrationService
    participant Fetcher as ConnectionIdFetcher
    participant Resql as Resql (PostgreSQL)
    participant Loader as ConfigurationLoader
    participant Resolver as SecretResolver
    participant Vault as HashiCorp Vault

    Client->>API: POST /orchestrate/stream
    API->>OrcSvc: orchestrate(request)
    OrcSvc->>OrcSvc: _initialize_llm_manager("production", None)

    Note over OrcSvc,Fetcher: Auto-resolve vault_uuid for production
    OrcSvc->>Fetcher: fetch_vault_uuid_sync("production")
    alt Cache hit
        Fetcher-->>OrcSvc: cached vault_uuid
    else Cache miss
        Fetcher->>Resql: POST /get-production-connection
        Resql-->>Fetcher: [{id, vaultUuid, llmPlatform, ...}]
        Note over Fetcher: Resql converts snake_case → camelCase
        Fetcher-->>OrcSvc: vault_uuid (cached for next time)
    end

    OrcSvc->>Loader: load(environment, connection_id=vault_uuid)
    Loader->>Resolver: get_secret_for_model(provider, env, "", vault_uuid)
    Resolver->>Resolver: _build_vault_path → "llm/connections/{provider}/{vault_uuid}"
    Resolver->>Vault: GET secret/llm/connections/{provider}/{vault_uuid}
    Vault-->>Resolver: {api_key, endpoint, model, ...}
    Resolver-->>Loader: AzureOpenAISecret / AWSBedrockSecret
    Loader-->>OrcSvc: config with resolved secrets
    OrcSvc-->>API: LLM response (streamed)
```

## Where Cache Clear is Triggered

| Operation | File | Triggers `/cache/clear`? |
|-----------|------|--------------------------|
| Add new production connection (demotes existing) | `add.yml` | Yes. Not used by the GUI: it always creates connections as testing and promotes them via `edit.yml` (see [Adding a New Connection](#adding-a-new-connection-vault-write)) |
| Edit connection to promote testing → production | `edit.yml` | Yes |
| Delete a connection | `delete.yml` | Yes |
| Store credentials in Vault (create, or edit with a re-entered API key) | `store_secrets_in_vault.sh` (CronManager) | Yes, after the Vault write |
| Edit without environment change or new credentials | `edit.yml` | No (only DB fields change; the loaded model and credentials stay valid) |

The CronManager script clears the cache only after the secrets are written, so the next request reloads the connection with the new credentials. Clearing it from `edit.yml` instead would race with the asynchronous Vault write.

## Caching Behavior

### ConnectionIdFetcher Cache (In-Memory)

```python
# Cache keys:
#   "production_connection_id" → int (DB row ID)
#   "production_vault_uuid"    → str (UUID for Vault path)
#   "testing_connection_id"    → int
#   "testing_vault_uuid"       → str

_connection_cache: Dict[str, int | str] = {}
```

- **Populated on:** First request after service start or cache clear
- **Cleared by:** `POST /cache/clear` (called by Ruuter after swap)
- **Thread-safe:** Uses `threading.Lock`

### LLMManager Instances (Per Connection)

```python
# src/llm_orchestrator_config/llm_manager.py
# Key: (environment, vault_uuid) → LLMManager with that connection's providers
_instances: Dict[Tuple[str, str], LLMManager] = {}
```

- **Populated on:** First request for a connection. `LLMManager(environment, connection_id)` returns that connection's instance; without a `connection_id`, the environment's current connection is resolved from the database.
- **Cleared by:** `POST /cache/clear` (`LLMManager.clear_instances()`). Requests already running keep the manager they hold.
- **Per request:** each orchestration request runs in `request_llm_scope()`. Once its components are built, `activate_for_request()` makes the request's LM the DSPy model for the rest of the request, including input/output guardrails and streaming. `use_task_local()` also prefers it, so components created once (for example the tool classifier) use the current request's connection.
- **Reloaded credentials:** each instance has its own `ConfigurationLoader` and `SecretResolver`, so a reloaded connection reads its credentials from Vault again.

### SecretResolver Cache (TTL-Based)

```python
# Cache key: vault_path string → CachedSecret (data + expires_at)
# TTL: 5 minutes (configurable)
_cache: Dict[str, CachedSecret] = {}
```

- **Populated on:** Successful Vault read
- **Evicted after:** 5-minute TTL
- **Background refresh:** Expired entries are refreshed asynchronously
- **Not cleared by `/cache/clear`** — each `LLMManager` has its own resolver, so dropping the managers also drops their cached secrets

### Why Two Caches?

1. **ConnectionIdFetcher cache** — Avoids repeated DB calls to resolve which connection is currently "production". Cleared instantly on swap.
2. **SecretResolver cache** — Avoids repeated Vault reads for the same credentials. Not cleared on swap because the vault_uuid changes, so the new path is a cache miss anyway.

## Testing vs Production Connection Resolution

| Aspect | Production | Testing |
|--------|-----------|---------|
| `connection_id` in request | Optional (auto-resolved from DB) | Required (must be provided) |
| DB lookup | `get-production-connection` SQL | Not needed (UUID in request) |
| Vault path | `llm/connections/{provider}/{auto_resolved_uuid}` | `llm/connections/{provider}/{provided_uuid}` |
| Caching | Cached in ConnectionIdFetcher | Not cached (provided per-request) |

## Adding a New Connection (Vault Write)

Vault is only written to during **connection creation** (and when credentials are changed on edit), not during swaps.

The GUI (`createLLMConnection()` in `GUI/src/services/llmConnections.ts`) runs the steps below as separate requests. The connection is always created as **testing** and only promoted to production after its credentials are stored, so a failed create never leaves a connection without credentials or demotes the current production connection.

```mermaid
sequenceDiagram
    participant GUI
    participant Ruuter
    participant Resql as Resql (DB)
    participant CronMgr as CronManager
    participant OrcSvc as LLM Orchestration Service
    participant Vault

    GUI->>Ruuter: POST /llm-connections/check-embedding (temporary secret, test embedding)
    Note over GUI: Refused → nothing is created (see Embedding Model Check below)
    GUI->>Ruuter: POST /llm-connections/add (environment = testing)
    Ruuter->>Resql: INSERT into llm_connections (generates vault_uuid)
    Resql-->>Ruuter: {id, vaultUuid, ...}
    Ruuter-->>GUI: {id, vaultUuid}

    GUI->>Vault: GET public key (via vault-agent-gui)
    Note over GUI: Encrypt credentials (RSA-OAEP)

    GUI->>Ruuter: POST /vault/secret/create {vaultUuid, platform, encrypted credentials}
    Ruuter->>CronMgr: execute store_in_vault/store_secrets {credentials, writeId} (asynchronous)
    CronMgr->>CronMgr: decrypt, build_vault_path → "secret/llm/connections/{platform}/{vaultUuid}"
    CronMgr->>Vault: Write credentials + write_id to path
    Ruuter->>OrcSvc: POST /vault/verify-stored {vault_uuid, write_id, platforms}
    OrcSvc->>Vault: Poll until the secrets carry write_id (max. 40 s)
    OrcSvc-->>Ruuter: {stored, missing}
    Ruuter-->>GUI: 200 if stored, otherwise 500

    alt Public key, encryption or /vault/secret/create failed
        GUI->>Ruuter: POST /vault/secret/delete (a partly stored secret)
        GUI->>Ruuter: POST /llm-connections/delete {connection_id}
        Note over GUI: Show error, nothing is created
    else Production was chosen
        GUI->>Ruuter: POST /llm-connections/edit (environment = production)
        Note over Ruuter: Demote old production, clear cache (see swap flow above)
    end
```

If the promotion to production fails, the connection stays as testing (with its credentials stored) and the GUI tells the user to switch it to production via edit.

When an **edit** enters new keys, the GUI stores them only after `/llm-connections/edit` has returned. If that store request fails, the GUI says "The connection was saved, but its new keys could not be stored. Enter the keys again and save." instead of reporting success.

### Confirming the Vault write

CronManager runs `store_secrets` asynchronously and does not report the script's exit code. `/vault/secret/create` therefore creates a `writeId` per request, the script saves it as `write_id` in each secret, and the LLM orchestration service (`POST /vault/verify-stored`) waits until the LLM and the embedding secret both carry it. Checking only that a secret exists would not be enough: on an edit the previous one is still there.

- **200** means the credentials of this request are in Vault. It does not mean the provider accepts them.
- **500** means they could not be confirmed within 40 seconds. The reason is in the CronManager log. A temporary secret (embedding check) is deleted, except when the call to CronManager or the orchestration service times out or cannot connect: Ruuter then stops with an empty 500 and the secret can stay in Vault. The secrets of a saved connection are left alone.
- CronManager's own status is ignored, because it can answer 500 for a job that did start (when two stores overlap).
- A failed script is only noticed when the wait ends, so the error takes about 40 seconds to appear. Proxies in front of Ruuter private must allow at least 45 seconds.
- After a failed edit, Vault can hold one new and one old secret until the keys are entered again.
- If the script finishes after the wait (e.g. its first run, which installs Python packages), a secret can be left behind in Vault for a connection that was rolled back.
- The CronManager script, the Ruuter DSL and the orchestration service must be deployed together. With an older script no `write_id` is stored and every store is reported as failed.

## Embedding Model Check and Re-index on Save

All connections share one knowledge base, so every save that can change the embedding model behind a connection is checked against it (create, an edit of the embedding platform/model/deployment/endpoint, a promotion to production, re-activation). A testing connection with another model than the knowledge base is refused with the reason; a production connection may switch model and the knowledge base is then fully re-indexed with it. Details, including the real-model check and the rule that a saved key is never sent to a new endpoint host: [Vector Indexer: Locked Embedding Model](../src/vector_indexer/vector_indexer_integration.md#-locked-embedding-model).

When a save makes a re-index necessary, it starts right away instead of at the next hourly sync:

| Save | Who starts the re-index |
|------|-------------------------|
| `add` with environment = production, `update-status` (re-activation) | Ruuter, right after the save |
| `edit` that keeps every saved credential (e.g. a promotion) | Ruuter (`edit.yml`), right after the save |
| `edit` with new keys or another platform | The GUI, via `POST /llm-connections/start-reindex`, once the new keys are stored in Vault. `edit.yml` does not, since the indexer would still find the old secret. |

`start-reindex` only starts the job when `GET /knowledge-base/status` still reports `reindex_required`. If none of these fire, the hourly `data/update` sync checks the same status and starts it.

## Key Design Decisions

1. **No environment in Vault paths** — Swapping is instantaneous (DB UPDATE only), no secret migration needed.
2. **UUID generated by PostgreSQL** — `gen_random_uuid()` DEFAULT ensures it's assigned atomically at INSERT.
3. **Cache invalidation via HTTP** — Ruuter calls `/cache/clear` after any swap to ensure the orchestration service picks up the new production connection on the next request.
4. **Resql auto-converts snake_case to camelCase** — `vault_uuid` in PostgreSQL becomes `vaultUuid` in all JSON responses. All DSL/code must use `vaultUuid`.
5. **Graceful degradation** — If Vault is unavailable, `SecretResolver` falls back to last-known-good cached credentials.

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| Old connection still used after swap | Cache not cleared | Verify `clear_llm_cache` step fires in Ruuter DSL; manually call `POST /cache/clear` |
| `vault_uuid` is null in Ruuter | Using `vault_uuid` instead of `vaultUuid` | Resql converts to camelCase — always use `vaultUuid` in DSL |
| "No production connection found" | DB has no row with `environment = 'production'` | Create a production connection via GUI |
| Vault secret not found | Vault path mismatch | Verify CronManager `store_secrets_in_vault.sh` used same `vaultUuid` as DB |
| Stale credentials after 5+ minutes | SecretResolver TTL expired but Vault is down | Check Vault connectivity; fallback cache serves last-known-good |
