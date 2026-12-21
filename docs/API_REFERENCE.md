# API Reference

This document is the consolidated HTTP API reference for the LLM Module. It covers the **LLM
Connections** management endpoints, the **Inference Results** storage/retrieval endpoints, and the
chatbot **Inquiry** endpoint exposed to the LLM Orchestration Service.

> Routing note: the public-facing paths below are served through the Ruuter API gateway
> (`ruuter-private` / `ruuter-public`), which proxies to the LLM Orchestration Service. See
> [ARCHITECTURE.md](./ARCHITECTURE.md) for how requests flow through the system.

## Contents

- [LLM Connections API](#llm-connections-api-endpoints)
- [Inference Results API](#inference-results-api-endpoints)

---

## LLM Connections API Endpoints

### Base URL
```
/ruuter-private/llm/connections
```

---

## 1. Create LLM Connection

### Endpoint
```http
POST /ruuter-private/llm/connections/create
```

### Request Body
```json
{
  "llmPlatform": "OpenAI",
  "llmModel": "GPT-4o",
  "embeddingPlatform": "azure",
  "embeddingModel": "text-embedding-3-large",
  "monthlyBudget": 1000.00,
  "deploymentEnvironment": "Testing",
  // Azure credentials (optional)
  "deploymentName": "my-deployment",
  "targetUri": "https://my-endpoint.azure.com",
  "apiKey": "azure-api-key",
  // AWS Bedrock credentials (optional)
  "secretKey": "aws-secret-key",
  "accessKey": "aws-access-key",
  // Embedding model credentials (optional)
  "embeddingModelApiKey": "embedding-api-key"
}
```

### Response (201 Created)
```json
{
  "id": 1,
  "llmPlatform": "OpenAI",
  "llmModel": "GPT-4o",
  "embeddingPlatform": "azure",
  "embeddingModel": "text-embedding-3-large",
  "monthlyBudget": 1000.00,
  "usedBudget": 0.00,
  "deploymentEnvironment": "Testing",
  "status": "active",
  "createdAt": "2025-09-02T10:15:30.000Z",
  // Azure credentials (if provided)
  "deploymentName": "my-deployment",
  "targetUri": "https://my-endpoint.azure.com",
  "apiKey": "azure-api-key",
  // AWS Bedrock credentials (if provided)  
  "secretKey": "aws-secret-key",
  "accessKey": "aws-access-key",
  // Embedding model credentials (if provided)
  "embeddingModelApiKey": "embedding-api-key"
}
```

---

## 2. Update LLM Connection

### Endpoint
```http
POST /ruuter-private/llm/connections/update
```

### Request Body
```json
{
  "connectionId": 1,
  "llmPlatform": "Azure AI",
  "llmModel": "GPT-4o-mini",
  "embeddingPlatform": "azure",
  "embeddingModel": "text-embedding-3-large",
  "monthlyBudget": 2000.00,
  "deploymentEnvironment": "Production",
  // Azure credentials (optional)
  "deploymentName": "updated-deployment",
  "targetUri": "https://updated-endpoint.azure.com",
  "apiKey": "updated-azure-api-key",
  // AWS Bedrock credentials (optional)
  "secretKey": "updated-aws-secret-key",
  "accessKey": "updated-aws-access-key",
  // Embedding model credentials (optional)
  "embeddingModelApiKey": "updated-embedding-api-key"
}
```

### Response (200 OK)
```json
{
  "id": 1,
  "llmPlatform": "Azure AI",
  "llmModel": "GPT-4o-mini",
  "embeddingPlatform": "azure",
  "embeddingModel": "text-embedding-3-large",
  "monthlyBudget": 2000.00,
  "usedBudget": 150.75,
  "deploymentEnvironment": "Production",
  "status": "active",
  "createdAt": "2025-09-02T10:15:30.000Z",
  // Azure credentials (if provided)
  "deploymentName": "updated-deployment",
  "targetUri": "https://updated-endpoint.azure.com",
  "apiKey": "updated-azure-api-key",
  // AWS Bedrock credentials (if provided)  
  "secretKey": "updated-aws-secret-key",
  "accessKey": "updated-aws-access-key",
  // Embedding model credentials (if provided)
  "embeddingModelApiKey": "updated-embedding-api-key"
}
```

---

## 3. Get LLM Connections (Paginated List)

### Endpoint
```http
POST /ruuter-private/rag-search/llm-connections/list
```

### Request Body
```json
{
  "page": 1,
  "page_size": 10,
  "sorting": "created_at desc"
}
```

### Request Parameters
| Parameter | Type | Required | Description | Default |
|-----------|------|----------|-------------|---------|
| `page` | number | No | Page number (1-based) | 1 |
| `page_size` | number | No | Number of items per page | 10 |
| `sorting` | string | No | Sorting criteria | "created_at desc" |

### Sorting Options
- `llm_platform asc/desc`
- `llm_model asc/desc`
- `embedding_platform asc/desc`
- `embedding_model asc/desc`
- `monthly_budget asc/desc`
- `environment asc/desc`
- `status asc/desc`
- `created_at asc/desc`
- `updated_at asc/desc`

### Response (200 OK)
```json
[
  {
    "id": 1,
    "llmPlatform": "OpenAI",
    "llmModel": "GPT-4o",
    "embeddingPlatform": "OpenAI",
    "embeddingModel": "text-embedding-3-small",
    "monthlyBudget": 1000.00,
    "environment": "Testing",
    "status": "active",
    "createdAt": "2025-09-02T10:15:30.000Z",
    "updatedAt": "2025-09-02T10:15:30.000Z",
    "totalPages": 3
  },
  {
    "id": 2,
    "llmPlatform": "Azure AI",
    "llmModel": "GPT-4o-mini",
    "embeddingPlatform": "Azure AI",
    "embeddingModel": "Ada-200-1",
    "monthlyBudget": 2000.00,
    "environment": "Production",
    "status": "active",
    "createdAt": "2025-09-02T09:30:15.000Z",
    "updatedAt": "2025-09-02T11:00:00.000Z",
    "totalPages": 3
  }
]
```

---

## 4. Get Single LLM Connection

### Endpoint
```http
POST /ruuter-private/rag-search/llm-connections/get
```

### Request Body
```json
{
  "connection_id": 1
}
```

### Response (200 OK)
```json
{
  "id": 1,
  "llmPlatform": "OpenAI",
  "llmModel": "GPT-4o",
  "embeddingPlatform": "azure",
  "embeddingModel": "text-embedding-3-large",
  "monthlyBudget": 1000.00,
  "environment": "Testing",
  "status": "active",
  "createdAt": "2025-09-02T10:15:30.000Z",
  "updatedAt": "2025-09-02T10:15:30.000Z"
}
```

### Response (404 Not Found)
```json
"error: connection not found"
```

---

## 5. Add New LLM Connection

### Endpoint
```http
POST /ruuter-private/rag-search/llm-connections/add
```

### Request Body
```json
{
  "llm_platform": "OpenAI",
  "llm_model": "GPT-4o",
  "embedding_platform": "azure",
  "embedding_model": "text-embedding-3-large",
  "monthly_budget": 1000.00,
  "environment": "Testing"
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `llm_platform` | string | Yes | LLM platform (e.g., "Azure AI", "OpenAI") |
| `llm_model` | string | Yes | LLM model (e.g., "GPT-4o") |
| `embedding_platform` | string | Yes | Embedding platform |
| `embedding_model` | string | Yes | Embedding model |
| `monthly_budget` | number | Yes | Monthly budget amount |
| `environment` | string | Yes | "Testing" or "Production" |
| `target_environment` | string | No | Environment the connection is promoted to right after this save. The GUI saves a new production connection as testing first and sends `"production"` here, so the embedding check applies the production rules. |

The embedding platform/model is checked against the knowledge base before the connection is saved (see [Embedding Model Check Responses](#embedding-model-check-responses)). A production connection with another approved model than the knowledge base is saved and starts a full re-index.

### Response (200 OK)
```json
{
  "id": 3,
  "llm_platform": "OpenAI",
  "llm_model": "GPT-4o",
  "embedding_platform": "azure",
  "embedding_model": "text-embedding-3-large",
  "monthly_budget": 1000.00,
  "environment": "Testing",
  "status": "active",
  "created_at": "2025-09-02T12:00:00.000Z",
  "updated_at": "2025-09-02T12:00:00.000Z"
}
```

### Response (400 Bad Request)
```json
"error: environment must be 'Testing' or 'Production'"
```

### Embedding Model Check Responses
`add`, `edit` and `update-status` (re-activation) return these when the
embedding model check refuses the save or cannot run. Nothing is saved in either
case.

**400 Bad Request: embedding model not allowed**
```json
{
  "allowed": false,
  "code": "model_mismatch",
  "detail": "different_model",
  "required_model": "text-embedding-3-large",
  "requested_model": "amazon.titan-embed-text-v2:0",
  "reason": "Must be text-embedding-3-large (azure, 3072 dimensions), the knowledge base's embedding model.",
  "locked_by": "knowledge_base",
  "locked_models": [
    {"platform": "azure", "embedding_model": "text-embedding-3-large", "vector_dimensions": 3072, "point_count": 781}
  ],
  "reindex_required": false,
  "mismatched_connections": []
}
```

| Field | Values |
|-------|--------|
| `code` | `model_mismatch` (wrong platform/model or wrong deployment), `test_embedding_failed` (no working test embedding with the credentials) |
| `detail` | `different_model`, `wrong_deployment` (the test embedding has another vector size than the approved model), `endpoint_host_changed` (a saved key would be sent to another endpoint host; enter the key again) |
| `locked_by` | `knowledge_base` (embeddings exist), `connection` (knowledge base still empty; must match the other active connection) |
| `reindex_required` | `true` on an *allowed* production save that switches the knowledge base's model (re-index starts) |

**500: the check could not run**
```json
{
  "allowed": false,
  "check_unavailable": true,
  "reason": "The embedding model could not be checked against the knowledge base. Please try again later."
}
```

---

## 6. Update LLM Connection

### Endpoint
```http
POST /ruuter-private/rag-search/llm-connections/edit
```

### Request Body
```json
{
  "connection_id": 1,
  "llm_platform": "Azure AI",
  "llm_model": "GPT-4o-mini",
  "embedding_platform": "azure",
  "embedding_model": "text-embedding-3-large",
  "monthly_budget": 2000.00,
  "environment": "Production"
}
```

The embedding model check runs when the embedding platform, model, deployment name or endpoint changes, or when a testing connection is promoted to production (responses: [Embedding Model Check Responses](#embedding-model-check-responses)). Other edits (name, budget) are not checked. When the embedding keys are unchanged, the saved credentials are tested with the new deployment/endpoint, which must stay on the saved endpoint's host.

If the save requires a re-index, `edit` starts it right away only when every saved credential is kept; otherwise the client starts it with [Start Knowledge Base Re-index](#17-start-knowledge-base-re-index) after storing the new keys in Vault.

### Response (200 OK)
```json
{
  "id": 1,
  "llm_platform": "Azure AI",
  "llm_model": "GPT-4o-mini",
  "embedding_platform": "azure",
  "embedding_model": "text-embedding-3-large",
  "monthly_budget": 2000.00,
  "environment": "Production",
  "status": "active",
  "created_at": "2025-09-02T10:15:30.000Z",
  "updated_at": "2025-09-02T12:30:00.000Z"
}
```

### Response (404 Not Found)
```json
"error: connection not found"
```

---

## 7. Delete LLM Connection

### Endpoint
```http
POST /ruuter-private/rag-search/llm-connections/delete
```

### Request Body
```json
{
  "connection_id": 1
}
```

### Response (200 OK)
```json
"LLM connection deleted successfully"
```

### Response (404 Not Found)
```json
"error: connection not found"
```

---

## 4. List All LLM Connections

### Endpoint
```http
GET /ruuter-private/llm/connections/list
```

### Query Parameters (Optional for filtering)
| Parameter | Type | Description |
|-----------|------|-------------|
| `llmPlatform` | `string` | Filter by LLM platform |
| `llmModel` | `string` | Filter by LLM model |
| `deploymentEnvironment` | `string` | Filter by environment (Testing / Production) |
| `pageNumber` | `number` | Page number (1-based) |
| `pageSize` | `number` | Number of items per page |
| `sortBy` | `string` | Field to sort by |
| `sortOrder` | `string` | Sort order: 'asc' or 'desc' |

### Example Request
```http
GET /ruuter-private/llm/connections/list?llmPlatform=OpenAI&deploymentEnvironment=Testing&model=GPT4
```

---

## 5. Get Production LLM Connection (with filters)

### Endpoint
```http
GET /ruuter-private/llm/connections/production
```

### Query Parameters (Optional for filtering)
| Parameter | Type | Description |
|-----------|------|-------------|
| `llmPlatform` | `string` | Filter by LLM platform |
| `llmModel` | `string` | Filter by LLM model |
| `embeddingPlatform` | `string` | Filter by embedding platform |
| `embeddingModel` | `string` | Filter by embedding model |
| `connectionStatus` | `string` | Filter by connection status |
| `sortBy` | `string` | Field to sort by |
| `sortOrder` | `string` | Sort order: 'asc' or 'desc' |

### Example Request
```http
GET /ruuter-private/llm/connections/production?llmPlatform=OpenAI&connectionStatus=active
```

### Response (200 OK)
```json
[
  {
    "id": 1,
    "llmPlatform": "OpenAI",
    "llmModel": "GPT-4o",
    "embeddingPlatform": "OpenAI",
    "embeddingModel": "text-embedding-3-small",
    "monthlyBudget": 1000.00,
    "deploymentEnvironment": "Testing",
    "status": "active",
    "createdAt": "2025-09-02T10:15:30.000Z",
    "updatedAt": "2025-09-02T10:15:30.000Z"
  }
]
```

---

## 5. Get Single LLM Connection

### Endpoint
```http
GET /ruuter-private/llm/connections/overview
```

### Response (200 OK)
```json
{
  "id": 1,
  "llmPlatform": "OpenAI",
  "llmModel": "GPT-4o",
  "embeddingPlatform": "azure",
  "embeddingModel": "text-embedding-3-large",
  "monthlyBudget": 1000.00,
  "deploymentEnvironment": "Testing",
  "status": "active",
  "createdAt": "2025-09-02T10:15:30.000Z",
  "updatedAt": "2025-09-02T10:15:30.000Z"
}
```

---

## 6. Check if LLM Connection Exists

### Endpoint
```http
POST /ruuter-private/rag-search/llm-connections/exists
```

### Request Body
```json
{ "connection_id": 1 }
```

### Response (200 OK)
```json
"true"
```
or
```json
"false"
```

---

## 7. Update LLM Connection Status

### Endpoint
```http
POST /ruuter-private/rag-search/llm-connections/update-status
```

### Request Body
```json
{
  "connection_id": 1,
  "connection_status": "inactive"
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `connection_id` | number | Yes | LLM connection ID |
| `connection_status` | string | Yes | `"active"` or `"inactive"` |

Re-activating an inactive connection runs the embedding model check with its saved credentials (responses: [Embedding Model Check Responses](#embedding-model-check-responses)). A production connection with another model than the knowledge base is re-activated and starts a full re-index.

### Response (200 OK)
Returns the updated connection object.

### Response (400 Bad Request)
```json
"error: connection_status must be 'active' or 'inactive'"
```

### Response (404 Not Found)
```json
"error: connection not found"
```

---

## 8. List LLM Connections — GET (Paginated, with Filters)

### Endpoint
```http
GET /ruuter-private/rag-search/llm-connections/list
```

### Query Parameters
| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `pageNumber` | number | No | `1` | Page number (1-based) |
| `pageSize` | number | No | `10` | Items per page (1–100) |
| `sortBy` | string | No | `"created_at"` | Field to sort by |
| `sortOrder` | string | No | `"desc"` | `"asc"` or `"desc"` |
| `llmPlatform` | string | No | `""` | Filter by LLM platform |
| `llmModel` | string | No | `""` | Filter by LLM model |
| `environment` | string | No | `""` | Filter by environment |

### Example Request
```http
GET /ruuter-private/rag-search/llm-connections/list?pageNumber=1&pageSize=10&llmPlatform=OpenAI
```

### Response (200 OK)
```json
[
  {
    "id": 1,
    "llmPlatform": "OpenAI",
    "llmModel": "GPT-4o",
    "embeddingPlatform": "OpenAI",
    "embeddingModel": "text-embedding-3-small",
    "monthlyBudget": 1000.00,
    "environment": "Testing",
    "status": "active",
    "createdAt": "2025-09-02T10:15:30.000Z",
    "updatedAt": "2025-09-02T10:15:30.000Z",
    "totalPages": 3
  }
]
```

### Response (400 Bad Request)
```json
"Page number must be greater than 0"
```

---

## 9. List All LLM Connections — GET (Paginated, with Filters)

### Endpoint
```http
GET /ruuter-private/rag-search/llm-connections/all
```

Same as endpoint 8 above but queries all connections regardless of status. Accepts the same query parameters.

---

## 10. Get Production LLM Connection — GET (with Filters)

### Endpoint
```http
GET /ruuter-private/rag-search/llm-connections/production
```

### Query Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `llmPlatform` | string | No | Filter by LLM platform |
| `llmModel` | string | No | Filter by LLM model |
| `embeddingPlatform` | string | No | Filter by embedding platform |
| `embeddingModel` | string | No | Filter by embedding model |
| `connectionStatus` | string | No | Filter by connection status |
| `sortBy` | string | No | Field to sort by (default: `"created_at"`) |
| `sortOrder` | string | No | `"asc"` or `"desc"` (default: `"desc"`) |

### Example Request
```http
GET /ruuter-private/rag-search/llm-connections/production?connectionStatus=active
```

### Response (200 OK)
```json
[
  {
    "id": 1,
    "llmPlatform": "OpenAI",
    "llmModel": "GPT-4o",
    "embeddingPlatform": "OpenAI",
    "embeddingModel": "text-embedding-3-small",
    "monthlyBudget": 1000.00,
    "environment": "Production",
    "status": "active",
    "createdAt": "2025-09-02T10:15:30.000Z",
    "updatedAt": "2025-09-02T10:15:30.000Z"
  }
]
```

---

## 11. Update Used Budget for a Connection

### Endpoint
```http
POST /ruuter-private/rag-search/llm-connections/cost/update
```

Adds `usage` to the connection's current `used_budget`. If `disconnectOnBudgetExceed` is set and the stop threshold is reached, the connection is automatically deactivated.

`used_budget` covers everything the connection spends, against one set of warn/stop thresholds: its chat requests (LLM calls and query embeddings) and its indexing (context generation and embeddings for the vector indexer, the API tool indexer and service enrichment). The LLM orchestration service charges these itself. It refuses chat requests with a connection past its stop threshold, and answers indexing calls (`/generate-context`, `/embeddings`) with HTTP 402; the vector indexer then stops its run (exit code 7), see [Exit Codes and Retries](../src/vector_indexer/vector_indexer_integration.md). `used_budget` keeps two decimals, so a single charge under half a cent (e.g. one short query embedding) does not add to it.

### Request Body
```json
{
  "connection_id": 1,
  "usage": 12.50
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `connection_id` | number | Yes | LLM connection ID |
| `usage` | number | Yes | Amount to add to `used_budget` (≥ 0) |

### Response (200 OK) — within budget
```json
{
  "data": { "id": 1, "usedBudget": 162.50, "monthlyBudget": 1000.00 },
  "budgetExceeded": false,
  "message": "Used budget updated successfully",
  "operationSuccess": true,
  "statusCode": 200
}
```

### Response (200 OK) — budget exceeded, connection deactivated
```json
{
  "data": { "id": 1, "usedBudget": 1005.00, "status": "inactive" },
  "budgetExceeded": true,
  "message": "Used budget updated successfully. Connection deactivated due to budget threshold exceeded.",
  "operationSuccess": true,
  "statusCode": 200
}
```

### Response (400 Bad Request)
```json
"error: connection_id and usage (>= 0) are required"
```

### Response (404 Not Found)
```json
"error: connection not found"
```

---

## 12. Check Budget Usage

### Endpoint
```http
POST /ruuter-private/rag-search/llm-connections/usage/check
```

Returns whether the connection's budget is within the stop threshold, exceeded (not disconnected), or exceeded with disconnection.

### Request Body
```json
{ "connection_id": 1 }
```

### Response (200 OK) — within budget
```json
{
  "isBudgetExceed": false,
  "isLLMConnectionDisconnected": false
}
```

### Response (200 OK) — exceeded, not disconnected
```json
{
  "isBudgetExceed": true,
  "isLLMConnectionDisconnected": false
}
```

### Response (200 OK) — exceeded and disconnected
```json
{
  "isBudgetExceed": true,
  "isLLMConnectionDisconnected": true
}
```

### Response (404 Not Found)
```json
"Connection not found"
```

---

## 13. Check Budget Thresholds for Production Connection

### Endpoint
```http
GET /ruuter-private/rag-search/llm-connections/cost/check
```

Returns warn/stop threshold status for the active production connection.

### Response (200 OK)
```json
{
  "data": {
    "id": 1,
    "monthlyBudget": 1000.00,
    "usedBudget": 620.00,
    "warnBudgetThreshold": 70,
    "stopBudgetThreshold": 90
  },
  "used_budget_percentage": 62.0,
  "exceeded_stop_budget": false,
  "exceeded_warn_budget": false
}
```

### Response (404 Not Found)
```json
"No production LLM connection found"
```

---

## 14. Reset Used Budget for All Connections

### Endpoint
```http
POST /ruuter-private/rag-search/internal/llm-connections/budget/reset
```

Resets `used_budget` to `0` for all LLM connections. Called by CronManager's monthly `budget_reset.sh` job, with `CRONMANAGER_SERVICE_KEY`. The job exits `1` on any status other than 200, or when Ruuter does not answer within its timeout.

**Access:** service key (`internal/.guard`, deny by default); see [Internal Service Endpoints](#internal-service-endpoints-llm-orchestration-service-and-cronmanager). Was on Ruuter.public without a guard.

### Request Body
None required.

### Response (200 OK)
```json
{
  "message": "Used budget reset to 0 successfully for all connections",
  "totalConnections": "5",
  "operationSuccess": true,
  "statusCode": 200
}
```

### Response (500 Internal Server Error)
```json
"error: failed to reset used budget"
```

---

## 15. Check Embedding Model

### Endpoint
```http
POST /ruuter-private/rag-search/llm-connections/check-embedding
```

Checks a connection's embedding model against the model that built the knowledge base, with a real test embedding, before anything is saved. The GUI calls it before every create, every edit of embedding settings and every re-activation.

### Request Body
```json
{
  "embedding_platform": "azure",
  "embedding_model": "text-embedding-3-large",
  "vault_uuid": "<temporary-vault-uuid>",
  "llm_platform": "azure",
  "llm_model": "gpt-4.1",
  "embedding_deployment_name": "text-embedding-3-large",
  "embedding_target_uri": "https://<resource>.openai.azure.com/openai/deployments/text-embedding-3-large/embeddings?api-version=2023-05-15",
  "deployment_environment": "testing"
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `embedding_platform` | string | Yes | `azure` or `aws` |
| `embedding_model` | string | Yes | Embedding model from the form |
| `vault_uuid` | string | No | New credentials stored as a **temporary** Vault secret under a fresh id; tested and then deleted. Must not be the id of a saved connection (400). |
| `llm_platform`, `llm_model` | string | With `vault_uuid` | Needed to delete the temporary secret |
| `existing_vault_uuid` | string | No | A saved connection's Vault id, when its key is kept; tested, never deleted. Its endpoint may only change within the saved host, over `https`. |
| `embedding_deployment_name`, `embedding_target_uri` | string | No | Azure deployment and endpoint to test |
| `exclude_connection_id` | number | No | Connection being edited; not compared with itself |
| `deployment_environment` | string | No | `production` may switch the knowledge base's model (re-index); empty means testing rules |

### Response (200 OK)
The check result, with the fields described in [Embedding Model Check Responses](#embedding-model-check-responses): `allowed: true` (with `reindex_required: true` for a production model switch) or `allowed: false` with `code`, `detail` and `reason`.

### Response (500)
`{ "allowed": false, "check_unavailable": true, "reason": "..." }`: the check could not run; the client must not save.

---

## 16. Get Knowledge Base Embedding Model

### Endpoint
```http
GET /ruuter-private/rag-search/llm-connections/knowledge-base-embedding-model
```

The embedding model(s) that built the knowledge base, read from the knowledge base itself (each stored chunk records its model and vector size). The connection form shows it above the embedding fields.

### Response (200 OK)
```json
{
  "locked": true,
  "models": [
    {"platform": "azure", "embedding_model": "text-embedding-3-large", "vector_dimensions": 3072, "point_count": 781}
  ]
}
```
`locked: false` with an empty `models` list means nothing is indexed yet: any approved model may be used, and the first index locks it.

### Response (500)
`"error: the knowledge base could not be read"`

---

## 17. Start Knowledge Base Re-index

### Endpoint
```http
POST /ruuter-private/rag-search/llm-connections/start-reindex
```

Starts the knowledge base re-index now, if one is required. The GUI calls it after it has stored the new keys of an edited production connection in Vault: `edit` does not start the re-index itself in that case, because the indexer would still find the old secret. It is only a shortcut; the hourly `data/update` sync checks the same status and starts it anyway.

### Request Body
None required.

### Response (200 OK)
```json
{ "started": true }
```
`started: false` when no re-index is required, or the status could not be read or the job not started (the hourly sync retries).

---
# Inference Results API Endpoints

## Base URL
```
/ruuter-private/inference/results
```

---

## 1. Store Test Inference Result

### Endpoint
```http
POST /ruuter-private/inference/results/test/store
```

### Request Body
```json
{
  "llm_connection_id": 1,
  "user_question": "What are the benefits of using LLMs?",
  "final_answer": "LLMs can improve productivity by summarizing large documents, enabling Q&A, and enhancing automation."
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `llm_connection_id` | number | Yes | ID of the LLM connection |
| `user_question` | string | Yes | User's raw question/input |
| `final_answer` | string | Yes | LLM's final generated answer |

### Response (200 OK)
```json
{
  "data": {
    "id": 10,
    "llm_connection_id": 1,
    "chat_id": null,
    "user_question": "What are the benefits of using LLMs?",
    "refined_questions": null,
    "conversation_history": null,
    "ranked_chunks": null,
    "embedding_scores": null,
    "final_answer": "LLMs can improve productivity by summarizing large documents, enabling Q&A, and enhancing automation.",
    "environment": "testing",
    "created_at": "2025-09-25T12:15:00.000Z"
  },
  "operationSuccess": true,
  "statusCode": 200
}
```

### Response (400 Bad Request)
```json
{
  "data": "[]",
  "operationSuccess": false,
  "statusCode": 400
}
```

### Response (404 Not Found)
```json
"error: LLM connection not found"
```

---

## 2. Store Production Inference Result

### Endpoint
```http
POST /ruuter-private/inference/results/production/store
```

### Request Body
```json
{
  "chat_id": "chat-12345",
  "user_question": "What are the benefits of using LLMs?",
  "refined_questions": [
    "How do LLMs improve productivity?",
    "What are practical use cases of LLMs?"
  ],
  "conversation_history": [
    { "role": "user", "content": "Hello" },
    { "role": "assistant", "content": "Hi! How can I help you?" }
  ],
  "ranked_chunks": [
    { "id": "chunk_1", "content": "LLMs help in summarization", "rank": 1 },
    { "id": "chunk_2", "content": "They improve Q&A systems", "rank": 2 }
  ],
  "embedding_scores": [0.92, 0.85, 0.78],
  "final_answer": "LLMs can improve productivity by summarizing large documents, enabling Q&A, and enhancing automation."
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `chat_id` | string | No | Optional chat session ID |
| `user_question` | string | Yes | User's raw question/input |
| `refined_questions` | object | No | List of refined questions (LLM-generated) |
| `conversation_history` | object | No | Prior messages array of {role, content} |
| `ranked_chunks` | object | No | Retrieved chunks ranked with metadata |
| `embedding_scores` | object | No | Distance scores for each chunk |
| `final_answer` | string | Yes | LLM's final generated answer |

### Response (200 OK)
```json
{
  "data": {
    "id": 15,
    "llm_connection_id": null,
    "chat_id": "chat-12345",
    "user_question": "What are the benefits of using LLMs?",
    "refined_questions": [
      "How do LLMs improve productivity?",
      "What are practical use cases of LLMs?"
    ],
    "conversation_history": [
      { "role": "user", "content": "Hello" },
      { "role": "assistant", "content": "Hi! How can I help you?" }
    ],
    "ranked_chunks": [
      { "id": "chunk_1", "content": "LLMs help in summarization", "rank": 1 },
      { "id": "chunk_2", "content": "They improve Q&A systems", "rank": 2 }
    ],
    "embedding_scores": [0.92, 0.85, 0.78],
    "final_answer": "LLMs can improve productivity by summarizing large documents, enabling Q&A, and enhancing automation.",
    "environment": "production",
    "created_at": "2025-09-25T12:15:00.000Z"
  },
  "operationSuccess": true,
  "statusCode": 200
}
```

### Response (400 Bad Request)
```json
{
  "data": "[]",
  "operationSuccess": false,
  "statusCode": 400
}
```

---

## 3. View/get Inference Result

### Endpoint
```http
POST /ruuter-private/inference/results/test/store
```

### Request Body
```json
{
  "llmConnectionId": 1,
  "userQuestion": "What are the benefits of using LLMs?",
  "finalAnswer": "LLMs can improve productivity by summarizing large documents, enabling Q&A, and enhancing automation."
}
```

### Response (201 Created)
```json
{
  "data": {
    "id": 15,
    "llmConnectionId": 1,
    "userQuestion": "What are the benefits of using LLMs?",
    "finalAnswer": "LLMs can improve productivity by summarizing large documents, enabling Q&A, and enhancing automation.",
    "environment": "testing",
    "createdAt": "2025-09-25T10:15:30.000Z"
  },
  "operationSuccess": true,
  "statusCode": 200
}
```

## 4. Inquiry from chatbot to llm orchestration service

### Endpoint
```http
POST /ruuter-private/inference/results/production/store
```

### Request Body
```json
{
  "llmConnectionId": 1,
  "chatId": "chat-session-12345",
  "userQuestion": "What are the benefits of using LLMs?",
  "refinedQuestions": [
    "How do LLMs improve productivity?",
    "What are practical use cases of LLMs?"
  ],
  "conversationHistory": [
    { "role": "user", "content": "Hello" },
    { "role": "assistant", "content": "Hi! How can I help you?" }
  ],
  "rankedChunks": [
    { "id": "chunk_1", "content": "LLMs help in summarization", "rank": 1 },
    { "id": "chunk_2", "content": "They improve Q&A systems", "rank": 2 }
  ],
  "embeddingScores": {
    "chunk_1": 0.92,
    "chunk_2": 0.85
  },
  "finalAnswer": "LLMs can improve productivity by summarizing large documents, enabling Q&A, and enhancing automation."
}
```

### Response (201 Created)
```json
{
  "id": 20,
  "llmConnectionId": 1,
  "chatId": "chat-session-12345",
  "userQuestion": "What are the benefits of using LLMs?",
  "refinedQuestions": [
    "How do LLMs improve productivity?",
    "What are practical use cases of LLMs?"
  ],
  "conversationHistory": [
    { "role": "user", "content": "Hello" },
    { "role": "assistant", "content": "Hi! How can I help you?" }
  ],
  "rankedChunks": [
    { "id": "chunk_1", "content": "LLMs help in summarization", "rank": 1 },
    { "id": "chunk_2", "content": "They improve Q&A systems", "rank": 2 }
  ],
  "embeddingScores": {
    "chunk_1": 0.92,
    "chunk_2": 0.85
  },
  "finalAnswer": "LLMs can improve productivity by summarizing large documents, enabling Q&A, and enhancing automation.",
  "environment": "production",
  "createdAt": "2025-09-25T10:15:30.000Z"
}
```

---

## 5. Production Inference

### Endpoint
```http
POST /ruuter-private/rag-search/inference/production
```

Validates the production connection's budget then proxies the request to the LLM Orchestration Service.

### Request Body
```json
{
  "chatId": "chat-session-123",
  "message": "What are the benefits of using LLMs?",
  "authorId": "user-456",
  "conversationHistory": [
    { "role": "user", "content": "Hello" },
    { "role": "assistant", "content": "Hi! How can I help you?" }
  ],
  "url": "https://example.com/context"
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `chatId` | string | Yes | Chat session ID |
| `message` | string | Yes | User message |
| `authorId` | string | Yes | Author ID |
| `conversationHistory` | array | No | Prior `{role, content}` messages |
| `url` | string | No | URL reference |

### Response (200 OK)
Proxied response from the LLM Orchestration Service.

### Response (400 Bad Request) — connection disconnected due to budget
```json
{
  "chatId": "chat-session-123",
  "content": "The LLM connection is currently unavailable. Your request couldn't be processed. Please retry shortly.",
  "status": 400
}
```

### Response (404 Not Found)
```json
"No production connection found"
```

---

## 6. Test Inference

### Endpoint
```http
POST /ruuter-private/rag-search/inference/test
```

Validates a specific connection's budget then calls the LLM Orchestration Service `/test` endpoint.

### Request Body
```json
{
  "connectionId": "1",
  "message": "What are the benefits of using LLMs?"
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `connectionId` | string | Yes | Connection ID to test against |
| `message` | string | Yes | User message |

### Response (200 OK)
Proxied response from the LLM Orchestration Service `/test` endpoint.

### Response (400 Bad Request) — connection disconnected due to budget
```json
{
  "connectionId": "1",
  "content": "The LLM connection is currently unavailable. Your request couldn't be processed. Please retry shortly.",
  "status": 400
}
```

### Response (404 Not Found)
```json
"No test connection found"
```

---

## 7. View Inference Result (Mock)

### Endpoint
```http
POST /ruuter-private/rag-search/inference/results/view
```

Returns a mock inference response for testing purposes.

### Request Body
```json
{
  "llmConnectionId": 1,
  "message": "What services are available?"
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `llmConnectionId` | number | Yes | LLM connection ID |
| `message` | string | Yes | User message/question |

### Response (200 OK)
```json
{
  "chatId": 10,
  "llmServiceActive": true,
  "questionOutOfLlmScope": true,
  "content": "Random answer with citations\n  - https://gov.ee/sample1,\n  - https://gov.ee/sample1"
}
```

### Response (400 Bad Request)
```json
"llmConnectionId and message are required"
```

---

## 8. Store Inference Result (Service-to-service)

### Endpoint
```http
POST /ruuter-private/rag-search/internal/inference/results/store
```

Service-to-service variant of the inference result store, called by the LLM orchestration service (`src/utils/production_store.py`) with `LLM_ORCHESTRATOR_SERVICE_KEY`. Accepts the same fields as the private store endpoints, plus `environment` and `vault_uuid`.

**Access:** service key (`internal/.guard`, deny by default); see [Internal Service Endpoints](#internal-service-endpoints-llm-orchestration-service-and-cronmanager). Was on Ruuter.public without a guard.

### Request Body
```json
{
  "user_question": "What are the benefits of using LLMs?",
  "final_answer": "LLMs can improve productivity...",
  "chat_id": "chat-12345",
  "environment": "production",
  "vault_uuid": "<connection-vault-uuid>",
  "refined_questions": ["How do LLMs improve productivity?"],
  "conversation_history": [{ "role": "user", "content": "Hello" }],
  "ranked_chunks": [{ "id": "chunk_1", "content": "...", "rank": 1 }],
  "embedding_scores": [0.92, 0.85]
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `user_question` | string | Yes | User's raw question/input |
| `final_answer` | string | Yes | LLM's final generated answer |
| `chat_id` | string | No | Chat session ID |
| `environment` | string | No | Environment identifier |
| `vault_uuid` | string | No | Vault UUID for the LLM connection |
| `refined_questions` | object | No | List of refined questions |
| `conversation_history` | object | No | Prior `{role, content}` messages |
| `ranked_chunks` | object | No | Retrieved chunks ranked with metadata |
| `embedding_scores` | object | No | Distance scores for each chunk |

### Response (200 OK)
```json
{
  "data": { "id": 20, "user_question": "...", "final_answer": "...", "environment": "production" },
  "operationSuccess": true,
  "statusCode": 200
}
```

### Response (400 Bad Request)
```json
{
  "data": "[]",
  "operationSuccess": false,
  "statusCode": 400
}
```

---

# LLM Platforms & Models API Endpoints

## Base URL
```
/ruuter-private/rag-search
```

---

## 1. Get LLM Platforms

### Endpoint
```http
GET /ruuter-private/rag-search/llm/platforms
```

Returns all active LLM platforms.

### Response (200 OK)
```json
[
  { "id": 1, "value": "openai", "label": "OpenAI" },
  { "id": 2, "value": "azure", "label": "Azure AI" },
  { "id": 3, "value": "aws", "label": "AWS Bedrock" }
]
```

---

## 2. Get LLM Models by Platform

### Endpoint
```http
GET /ruuter-private/rag-search/llm/models
```

### Query Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `platform_key` | string | Yes | Platform key to filter models (e.g. `"openai"`) |

### Example Request
```http
GET /ruuter-private/rag-search/llm/models?platform_key=openai
```

### Response (200 OK)
```json
[
  { "id": 1, "value": "gpt-4o", "label": "GPT-4o", "platform_id": 1, "platform_key": "openai", "platform_name": "OpenAI" },
  { "id": 2, "value": "gpt-4o-mini", "label": "GPT-4o-mini", "platform_id": 1, "platform_key": "openai", "platform_name": "OpenAI" }
]
```

---

## 3. Get All LLM Models

### Endpoint
```http
GET /ruuter-private/rag-search/llm/models-list
```

Returns all LLM models with no platform filter.

### Response (200 OK)
```json
[
  { "id": 1, "platform_id": 1, "value": "gpt-4o", "label": "GPT-4o" },
  { "id": 2, "platform_id": 1, "value": "gpt-4o-mini", "label": "GPT-4o-mini" }
]
```

---

## 4. Get Embedding Platforms

### Endpoint
```http
GET /ruuter-private/rag-search/embedding/platforms
```

Returns all active embedding platforms.

### Response (200 OK)
```json
[
  { "id": 1, "value": "openai", "label": "OpenAI" },
  { "id": 2, "value": "azure", "label": "Azure AI" }
]
```

---

## 5. Get Embedding Models by Platform

### Endpoint
```http
GET /ruuter-private/rag-search/embedding/models
```

### Query Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `embedding_platform_key` | string | Yes | Platform key to filter models |

### Example Request
```http
GET /ruuter-private/rag-search/embedding/models?embedding_platform_key=openai
```

### Response (200 OK)
```json
[
  { "id": 1, "value": "text-embedding-3-small", "label": "text-embedding-3-small", "platform_id": 1, "platform_key": "openai", "platform_name": "OpenAI" },
  { "id": 2, "value": "text-embedding-ada-002", "label": "text-embedding-ada-002", "platform_id": 1, "platform_key": "openai", "platform_name": "OpenAI" }
]
```

---

# Prompt Configuration API Endpoints

## Base URL
```
/ruuter-private/rag-search/prompt-configuration
```

---

## 1. Get Prompt Configuration

### Endpoint
```http
GET /ruuter-private/rag-search/prompt-configuration/get
```

Returns the active custom prompt configuration. Returns an empty array if none is configured.

### Response (200 OK)
```json
[
  {
    "id": 1,
    "prompt": "You are a helpful assistant for government services...",
    "created_at": "2025-09-02T10:15:30.000Z",
    "updated_at": "2025-09-02T12:30:00.000Z"
  }
]
```

---

## 2. Save Prompt Configuration

### Endpoint
```http
POST /ruuter-private/rag-search/prompt-configuration/save
```

Upserts the prompt configuration (inserts if none exists, updates otherwise). Also triggers an LLM cache refresh.

### Request Body
```json
{
  "prompt": "You are a helpful assistant for government services. Answer questions accurately and concisely."
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `prompt` | string | Yes | Prompt text to save |

### Response (200 OK)
Returns the saved prompt configuration object.

```json
{
  "id": 1,
  "prompt": "You are a helpful assistant for government services. Answer questions accurately and concisely.",
  "updated_at": "2025-09-25T12:00:00.000Z"
}
```

---

# Vault Secrets API Endpoints

## Base URL
```
/ruuter-private/rag-search/vault/secret
```

---

## 1. Create Vault Secret

### Endpoint
```http
POST /ruuter-private/rag-search/vault/secret/create
```

Stores LLM connection credentials in Vault via CronManager. Supported platforms: `"aws"`, `"azure"`.

### Request Body (AWS)
```json
{
  "vaultUuid": "<connection-vault-uuid>",
  "llmPlatform": "aws",
  "llmModel": ["claude-3-sonnet"],
  "secretKey": "aws-secret-key",
  "accessKey": "aws-access-key",
  "embeddingModel": "amazon.titan-embed-text-v1",
  "embeddingPlatform": "aws",
  "embeddingAccessKey": "embed-access-key",
  "embeddingSecretKey": "embed-secret-key",
  "deploymentEnvironment": "Production"
}
```

### Request Body (Azure)
```json
{
  "vaultUuid": "<connection-vault-uuid>",
  "llmPlatform": "azure",
  "llmModel": ["gpt-4o"],
  "deploymentName": "my-deployment",
  "targetUrl": "https://my-endpoint.azure.com",
  "apiKey": "azure-api-key",
  "embeddingModel": "text-embedding-ada-002",
  "embeddingPlatform": "azure",
  "embeddingDeploymentName": "embed-deployment",
  "embeddingTargetUri": "https://embed-endpoint.azure.com",
  "embeddingAzureApiKey": "embed-azure-api-key",
  "deploymentEnvironment": "Production"
}
```

### Request Parameters
| Parameter | Type | Platform | Description |
|-----------|------|----------|-------------|
| `vaultUuid` | string | Both | Stable UUID for the vault path |
| `llmPlatform` | string | Both | `"aws"` or `"azure"` |
| `llmModel` | array | Both | LLM model identifier(s) |
| `deploymentEnvironment` | string | Both | Deployment environment |
| `embeddingModel` | string | Both | Embedding model identifier |
| `embeddingPlatform` | string | Both | Embedding platform |
| `secretKey` | string | AWS | AWS secret key |
| `accessKey` | string | AWS | AWS access key |
| `embeddingAccessKey` | string | AWS | Embedding AWS access key |
| `embeddingSecretKey` | string | AWS | Embedding AWS secret key |
| `deploymentName` | string | Azure | Azure deployment name |
| `targetUrl` | string | Azure | Azure endpoint URL |
| `apiKey` | string | Azure | Azure API key |
| `embeddingDeploymentName` | string | Azure | Embedding Azure deployment name |
| `embeddingTargetUri` | string | Azure | Embedding Azure endpoint URI |
| `embeddingAzureApiKey` | string | Azure | Embedding Azure API key |

### Response (200 OK) — AWS
```json
"Executed cron manager successfully to store aws secrets"
```

### Response (200 OK) — Azure
```json
"Executed cron manager successfully to store azure secrets"
```

### Response (400 Bad Request)
```json
{
  "message": "Platform not supported",
  "operationSuccessful": false,
  "statusCode": 400
}
```

---

## 2. Delete Vault Secret

### Endpoint
```http
POST /ruuter-private/rag-search/vault/secret/delete
```

Removes LLM connection credentials from Vault via CronManager.

### Request Body
```json
{
  "vaultUuid": "<connection-vault-uuid>",
  "llmPlatform": "azure",
  "llmModel": "gpt-4o",
  "embeddingModel": "text-embedding-ada-002",
  "embeddingPlatform": "azure",
  "deploymentEnvironment": "Production"
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `vaultUuid` | string | Yes | Vault UUID of the connection |
| `llmPlatform` | string | Yes | LLM platform |
| `llmModel` | string | Yes | LLM model identifier |
| `embeddingModel` | string | Yes | Embedding model identifier |
| `embeddingPlatform` | string | Yes | Embedding platform |
| `deploymentEnvironment` | string | Yes | Deployment environment |

### Response (200 OK)
```json
"Executed cron manager successfully to delete secrets from vault"
```

### Response (404 Not Found)
```json
{
  "message": "Connection not found with the provided vaultUuid",
  "operationSuccessful": false,
  "statusCode": 404
}
```

---

# Data Sync & Services API Endpoints

## Base URL
```
/ruuter-private/rag-search/internal
```

**Access:** service key (`internal/.guard`, deny by default); see [Internal Service Endpoints](#internal-service-endpoints-llm-orchestration-service-and-cronmanager). Was on Ruuter.public without a guard.

---

## 1. Get Services (for Intent Detection)

### Endpoint
```http
POST /ruuter-private/rag-search/internal/services/get-services
```

Returns all active services if the count is ≤ 10. If count > 10, signals the caller to use semantic search instead. Called by the LLM orchestration service's service workflow with `LLM_ORCHESTRATOR_SERVICE_KEY`. Request body: `{}`.

### Response (200 OK) — ≤ 10 services
```json
{
  "use_semantic_search": false,
  "service_count": 5,
  "services": [
    { "id": "svc-1", "name": "Pension Application", "description": "..." }
  ]
}
```

### Response (200 OK) — > 10 services
```json
{
  "use_semantic_search": true,
  "service_count": 23,
  "message": "Service count exceeds threshold - use semantic search"
}
```

### Response (500 Internal Server Error)
Either Resql query failed. The caller logs `Service discovery failed` and skips service routing for that message.
```json
"error: failed to fetch services"
```

---

## 2. Resync Data from KB

### Endpoint
```http
POST /ruuter-private/rag-search/internal/data/update
```

The hourly sync, called by CronManager's `agency_data_resync.sh` with `CRONMANAGER_SERVICE_KEY`. Fetches the latest agency data from CKB (`GET [#CKB_RUUTER_INTERNAL]/client/data/import`, called directly; there is no separate `ckb/agency-data-import` endpoint any more) and starts the vector indexer via CronManager when the CKB data hash has changed, when no hash is stored yet, or when `GET /knowledge-base/status` (orchestration service) reports `reindex_required` (the production connection's embedding model differs from the knowledge base's).

This endpoint does **not** store the new hash. `vector_indexer_pipeline.sh` stores it only after the indexer finished successfully, so a failed, skipped (no LLM connection, another run in progress, connection inactive or over its budget) or interrupted run is retried by the next sync. The indexer never re-indexes everything because change detection failed (it indexes nothing, exit code 5), and it retries the same CKB data at most 3 times, then once a day (exit code 6); see [Exit Codes and Retries](../src/vector_indexer/vector_indexer_integration.md). The indexer uses the production connection if one exists, otherwise the testing connection.

### Request Body
None required.

### Response (200 OK) — sync initiated
```json
{
  "message": "Data synchronization initiated successfully",
  "operationSuccessful": true
}
```

"Initiated" means the indexer was started; whether it succeeded shows in the CronManager logs and in whether the hash was stored.

### Response (200 OK) — already up to date
```json
{
  "success": true,
  "message": "No sync required - data is up to date"
}
```

### Response (200 OK) — CKB has no content
CKB answered but returned no agency data (or none with a dataset URL). Nothing is indexed and the stored hash is left as it is.
```json
{
  "success": true,
  "message": "CKB returned no content - nothing to index"
}
```

### Response (400 Bad Request) — CKB error
```json
{
  "message": "CKB service returned an error - data synchronization aborted",
  "operationSuccessful": false,
  "error": "CKB_ERROR"
}
```

### Response (400 Bad Request) — CKB not reachable
```json
{
  "message": "Failed to fetch data from CKB - data synchronization failed",
  "operationSuccessful": false,
  "error": "CKB_IMPORT_FAILED"
}
```

### Response (400 Bad Request) — re-indexing trigger failed
Returned when the CronManager call that starts the vector indexer failed (no status code, or status ≥ 400). The hash is not stored, so the next sync retries.
```json
{
  "message": "Vector indexer trigger failed - reindexing did not start",
  "operationSuccessful": false,
  "error": "CRON_MANAGER_TRIGGER_FAILED"
}
```

---

## 3. Trigger API Tool Endpoint Indexing

### Endpoint
```http
POST /ruuter-private/rag-search/api-tools/index
```

Queues an API tool endpoint for vector indexing in Qdrant via CronManager (async).

Called by the Service Module through **ruuter-private** (no auth: the folder's own `.guard` allows all requests, overriding the cookie + TIM check in `POST/.guard`).

### Request Body
```json
{
  "endpointId": "ep-001",
  "serviceId": "svc-1",
  "name": "Get Pension Status",
  "description": "Retrieve the current pension application status for a citizen",
  "method": "GET",
  "url": "https://api.example.com/pension/status",
  "visibility": "public",
  "params": [
    { "name": "nationalId", "type": "string", "required": true }
  ]
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `endpointId` | string | Yes | Unique endpoint identifier |
| `name` | string | Yes | Endpoint name |
| `description` | string | Yes | Endpoint description |
| `url` | string | Yes | API URL |
| `serviceId` | string | No | Parent service ID |
| `method` | string | No | HTTP method (default: `"GET"`) |
| `visibility` | string | No | `"public"` or `"private"` (default: `"public"`) |
| `type` | string | No | Endpoint type (default: `"custom_endpoint"`) |
| `params` | array | No | List of parameters |
| `attemptNo` | number | No | Service Module attempt number (`0` is valid). When set, the job result is sent back to the Service Module (see section 5) |

### Response (200 OK)
```json
{
  "success": true,
  "endpoint_id": "ep-001",
  "message": "API Tool indexing job queued successfully. Processing asynchronously."
}
```

### Response (400 Bad Request)
```json
{
  "success": false,
  "error": "MISSING_REQUIRED_FIELDS",
  "message": "endpointId, name, description, and url are required"
}
```

### Response (500 Internal Server Error)
```json
{
  "success": false,
  "error": "INDEXING_QUEUE_FAILED",
  "message": "Failed to queue indexing job. CronManager may be unavailable."
}
```

---

## 4. Enrich and Index Service

### Endpoint
```http
POST /ruuter-private/rag-search/services/enrich
```

Queues a service for enrichment and Qdrant indexing via CronManager (async).

Called by the Service Module through **ruuter-private** (no auth: the folder's own `.guard` allows all requests, overriding the cookie + TIM check in `POST/.guard`).

### Request Body
```json
{
  "service_id": "svc-001",
  "name": "Pension Application",
  "description": "Submit a new pension application for eligible citizens",
  "examples": ["How do I apply for pension?", "Pension eligibility requirements"],
  "entities": ["nationalId", "dateOfBirth"],
  "ruuter_type": "POST",
  "current_state": "active",
  "is_common": false
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `service_id` | string | Yes | Unique service identifier |
| `name` | string | Yes | Service name |
| `description` | string | Yes | Service description |
| `examples` | array | No | Example user queries |
| `entities` | array | No | Expected entity names |
| `ruuter_type` | string | No | HTTP method (default: `"GET"`) |
| `current_state` | string | No | `"active"`, `"inactive"`, or `"draft"` (default: `"draft"`) |
| `is_common` | boolean | No | Whether this is a common service (default: `false`) |
| `attemptNo` | number | No | Service Module attempt number (`0` is valid). When set, the job result is sent back to the Service Module (see section 5) |

### Response (200 OK)
```json
{
  "success": true,
  "service_id": "svc-001",
  "message": "Service enrichment job queued successfully. Processing asynchronously."
}
```

### Response (400 Bad Request)
```json
{
  "success": false,
  "error": "MISSING_REQUIRED_FIELDS",
  "message": "service_id, name, and description are required"
}
```

### Response (500 Internal Server Error)
```json
{
  "success": false,
  "error": "ENRICHMENT_QUEUE_FAILED",
  "message": "Failed to queue enrichment job. CronManager may be unavailable."
}
```

---
---

## 5. Indexing Result Callback

### Endpoint
```http
POST /ruuter-private/rag-search/indexing/callback
```

Called by the CronManager jobs (`api_tool_indexer.sh`, `service_enrichment.sh`) when a job started with an `attemptNo` finishes. It validates the result and forwards it to the Service Module (`POST /services/llm/index-callback`). One endpoint for both entity types.

Served by **ruuter-private** (no auth: the folder's own `.guard` allows all requests, because the scripts have no user cookie). The script retries a `5xx` response 3 times (`curl --retry 3`).

### Request Body
```json
{
  "entityType": "ENDPOINT",
  "entityId": "ep-001",
  "attemptNo": 1,
  "status": "FAILED",
  "failureReason": "Failed at EMBEDDING: RuntimeError: 503 Service Unavailable"
}
```

### Request Parameters
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `entityType` | string | Yes | `"ENDPOINT"` (API tool indexing) or `"SERVICE"` (service enrichment) |
| `entityId` | string | Yes | Endpoint ID or service ID |
| `attemptNo` | number | Yes | The `attemptNo` from the indexing request (`0` is valid) |
| `status` | string | Yes | `"SUCCESS"` or `"FAILED"` |
| `failureReason` | string | When `FAILED` | `Failed at <STEP>: <error>` (`ENRICHING`, `EMBEDDING`, `QDRANT_DELETE`, `QDRANT_UPSERT`), or the reason the script stopped. Not forwarded for `SUCCESS` |

### Nonce (call to the Service Module)
The Service Module's `llm/.guard` accepts calls without a user cookie only when they carry a one-time `x-ruuter-nonce` header. Before forwarding, the DSL creates a nonce with Resql `get-new-nonce` (inserts into `request_nonces`, valid for 1 day) and sends it in that header. The Service Module consumes it with `use-nonce`, so each nonce works once; a new one is created on every call, so retries work. RAG and the Service Module must use the same database for `request_nonces`.

Calls **into** RAG (`api-tools/index`, `services/enrich`, `indexing/callback`) need no nonce: ruuter-private is only reachable inside the stack.

**Where `request_nonces` comes from**

RAG does not create this table. It is created by the Buerokratt-Chatbot migration `DSL/Liquibase/changelog/20250211084322-add-request-nonces.sql` in the shared BYK database, and the Service Module uses the same table. In the BYK stack nothing extra is needed.

**Local testing**

- **Indexing without `attemptNo`**: no callback is sent, so no nonce is needed.
- **Indexing with `attemptNo`, no Service Module running**: indexing works; the callback then fails (no table or no receiver), the script retries and logs it. The job result is not affected.
- **Callback to the real Service Module, separate local databases**: the Service Module only accepts nonces from its own database. Temporarily point the `get_new_nonce` step in `indexing/callback.yml` to `http://sm-resql:8087/services/get-new-nonce` and restart ruuter-private. **Do not commit this change.** If both modules use one database, no change is needed.
- **Callback to a mock Service Module**: create the table in RAG's local database (same definition as the Chatbot migration):
  ```sql
  CREATE TABLE IF NOT EXISTS request_nonces(
          nonce varchar(36) DEFAULT (gen_random_uuid()),
          created_at TIMESTAMP WITH TIME ZONE DEFAULT (now()),
          valid_until TIMESTAMP WITH TIME ZONE,
          used_at TIMESTAMP );
  ```

### Response (200 OK)
Returned when the Service Module answered `2xx`.
```json
{
  "success": true
}
```

### Response (400 Bad Request)
Not retried.
```json
{
  "success": false,
  "error": "INVALID_CALLBACK",
  "message": "status must be SUCCESS or FAILED"
}
```

### Response (500 Internal Server Error)
Returned when the nonce cannot be created or the Service Module is unreachable or answers non-`2xx`. Ruuter aborts the flow and returns an empty `500`; the script retries, then logs the failure in CronManager.

---

## 6. Get Active LLM Connections

### Endpoint
```http
POST /ruuter-private/rag-search/internal/llm-connections/active
```

Service-to-service route (`DSL/Ruuter.private/rag-search/POST/internal/`). Returns the active production and testing LLM connections (Resql `get-active-llm-connections`, one statement), so services never call Resql directly. Used by:
- the vector indexer (`main_indexer.py`), to index with production, else testing (#586);
- the orchestration service's embedding model check and `GET /knowledge-base/status` (#587, #588), to compare the other active connections.

Both parse the answer with `src/vector_indexer/active_connections.py`, which rejects any row it cannot read (no `id`, `vaultUuid` or known `environment`, or two rows for one environment) instead of skipping it, so a broken answer is never taken for "no connection".

**Access:** service key, deny by default (`internal/.guard`). Each calling service has its own key: CronManager's vector indexer (`CRONMANAGER_SERVICE_KEY`) and the LLM orchestration service (`LLM_ORCHESTRATOR_SERVICE_KEY`). Keys are lines in `constants.ini`, supplied in each environment by a DevOps-managed Kubernetes Secret; the `constants.ini` in git has no key lines. A service reads its own key with `get_constant()` and sends it in the `x-ruuter-service-key` header, never in the URL; Ruuter private compares it with the `[#...]` constants. A request without a valid key gets `401` and no data. The route still returns only the six columns below (no budgets or other settings).

### Request Headers
| Header | Required | Description |
|--------|----------|-------------|
| `x-ruuter-service-key` | Yes | Service key of the calling service |

### Request Body
```json
{}
```

### Response (200 OK)
At most one row per environment (the newest active one); an environment without an active connection has no row, and no connection at all is `[]`.
```json
[
  {
    "id": 7,
    "vaultUuid": "<production-connection-vault-uuid>",
    "connectionName": "Production Azure",
    "environment": "production",
    "embeddingPlatform": "azure",
    "embeddingModel": "text-embedding-3-large"
  },
  {
    "id": 8,
    "vaultUuid": "<testing-connection-vault-uuid>",
    "connectionName": "Test Azure",
    "environment": "testing",
    "embeddingPlatform": "azure",
    "embeddingModel": "text-embedding-3-large"
  }
]
```

### Response (401 Unauthorized)
No `x-ruuter-service-key` header, an empty one, an unsubstituted `[#...]` placeholder, or a key that is not one of the configured keys. Callers treat this like a `500`: "unknown", never "no connection".
```json
"unauthorized"
```

### Response (500 Internal Server Error)
Resql could not be read. Callers treat this as "unknown", never as "no connection": the indexer exits 1 (retried on the next sync) and the orchestration service answers `503` to the embedding check and `/knowledge-base/status`. When Resql is unreachable, Ruuter aborts the flow and the `500` has an empty body; when Resql answers with an error, the body is:
```json
{
  "message": "Could not read the active LLM connections",
  "operationSuccessful": false,
  "error": "CONNECTION_LOOKUP_FAILED"
}
```

---

## Internal Service Endpoints (LLM orchestration service and CronManager)

The endpoints in sections 7–12 replace the direct Resql calls the services used to make. Each one is a thin DSL in `DSL/Ruuter.private/rag-search/POST/internal/` that checks the request body and runs one Resql query. Callers:
- the **LLM orchestration service**: `src/utils/connection_id_fetcher.py`, `src/utils/budget_tracker.py`, `src/tool_classifier/discoverable_services.py`;
- **CronManager**: `DSL/CronManager/script/vector_indexer_pipeline.sh`.

These endpoints, once on Ruuter.public without a guard, are in `internal/` too and use the same access rules: `llm-connections/prompts/get`, `services/get-services` and `inference/results/store` (LLM orchestration service), and `llm-connections/budget/reset` and `data/update` (CronManager). See their sections above.

**Access:** the same as section 6. `internal/.guard` denies by default and needs a valid `x-ruuter-service-key` header. The LLM orchestration service sends `LLM_ORCHESTRATOR_SERVICE_KEY`, built in `src/utils/ruuter_internal.py`. CronManager sends `CRONMANAGER_SERVICE_KEY`, loaded by `load_constants.sh`. If a key is missing from `constants.ini`, the service logs one error and every internal call gets `401`. The key goes in the header only. It must never appear in the URL or in logs.

**Response format:** Ruuter wraps every response body as `{"response": <value>}`. The examples below show `<value>`, as in section 6. Field names are camelCase.

**Bad input** returns `400` before Resql is called. **A Resql failure** returns `500` with an `"error: ..."` string. Callers check the body as well as the status code: a `200` without a row list counts as a failed call, not as "no rows".

---

## 7. Get LLM Connection by Environment

### Endpoint
```http
POST /ruuter-private/rag-search/internal/llm-connections/by-environment
```
Returns the newest active connection of one environment. Resql: `get-production-connection` / `get-testing-connection`. The LLM orchestration service uses it to find the connection id and `vaultUuid`.

### Request Body
```json
{ "environment": "production" }
```
`environment` must be `production` or `testing`. Anything else returns `400`.

### Response (200 OK)
One row, or `[]` when the environment has no active connection.
```json
[
  {
    "id": 23,
    "vaultUuid": "<vault-uuid>",
    "connectionName": "Production Azure",
    "usedBudget": 12.5,
    "monthlyBudget": 500.0,
    "warnBudgetThreshold": 80,
    "stopBudgetThreshold": 100,
    "environment": "production",
    "connectionStatus": "active",
    "createdAt": "2026-12-08T12:07:09.834+00:00",
    "llmPlatform": "azure",
    "llmModel": "gpt-4.1",
    "embeddingPlatform": "azure",
    "embeddingModel": "text-embedding-3-large",
    "budgetStatus": "within_budget"
  }
]
```
`budgetStatus` is `within_budget`, `close_to_exceed` or `over_budget`. On `401`, `500` or an empty result, the caller gets no connection.

---

## 8. Get LLM Connection Budget Status

### Endpoint
```http
POST /ruuter-private/rag-search/internal/llm-connections/budget-status
```
Returns a connection's status and budget settings. Resql: `get-connection-budget-status`; deleted connections are excluded. The pre-request budget gate (`src/orchestration/cost_budget.py`) calls it before each chat. The gate blocks the chat if the connection isn't `active`, or if `usedBudget` has reached `stopBudgetThreshold` % of `monthlyBudget`.

### Request Body
```json
{ "vault_uuid": "<vault-uuid>" }
```
Without `vault_uuid`, the endpoint returns `400`.

### Response (200 OK)
```json
[
  {
    "id": 23,
    "vaultUuid": "<vault-uuid>",
    "connectionName": "Production Azure",
    "connectionStatus": "active",
    "usedBudget": 12.5,
    "monthlyBudget": 500.0,
    "warnBudgetThreshold": 80,
    "stopBudgetThreshold": 100,
    "disconnectOnBudgetExceed": false,
    "environment": "production"
  }
]
```
If the call fails or returns no row, the gate lets the chat through, as it did before this endpoint existed.

---

## 9. Add Usage to an LLM Connection's Budget

### Endpoint
```http
POST /ruuter-private/rag-search/internal/llm-connections/budget/update
```
Adds the cost of a request to `used_budget`. Resql: `update-llm-connection-used-budget`. `budget_tracker.py` calls it after each request.

### Request Body
```json
{ "vault_uuid": "<vault-uuid>", "usage": 0.0028 }
```
`usage` must be a number, 0 or more. Without `vault_uuid`, or with a negative or non-numeric `usage`, the endpoint returns `400`. `used_budget` is stored with 2 decimal places, so very small costs may round to `0`.

### Response (200 OK)
The updated row, or `[]` when no connection has this `vault_uuid`:
```json
[
  {
    "vaultUuid": "<vault-uuid>",
    "connectionName": "Production Azure",
    "monthlyBudget": 500.0,
    "usedBudget": 12.51,
    "remainingBudget": 487.49,
    "warnBudgetThreshold": 80,
    "stopBudgetThreshold": 100,
    "disconnectOnBudgetExceed": true,
    "connectionStatus": "active",
    "budgetExceeded": false
  }
]
```
When `budgetExceeded` and `disconnectOnBudgetExceed` are both `true`, `budget_tracker.py` calls section 10.

---

## 10. Deactivate an LLM Connection (Budget Exceeded)

### Endpoint
```http
POST /ruuter-private/rag-search/internal/llm-connections/budget/deactivate
```
Sets the connection's status to `inactive`. Resql: `deactivate-llm-connection-budget-exceed`. Only `budget_tracker.py` calls it.

### Request Body
```json
{ "vault_uuid": "<vault-uuid>" }
```
Without `vault_uuid`, the endpoint returns `400`.

### Response (200 OK)
```json
[
  {
    "vaultUuid": "<vault-uuid>",
    "connectionName": "Production Azure",
    "connectionStatus": "inactive",
    "usedBudget": 500.0,
    "stopBudgetThreshold": 100,
    "disconnectOnBudgetExceed": true
  }
]
```

---

## 11. Get Discoverable Service IDs

### Endpoint
```http
POST /ruuter-private/rag-search/internal/services/discoverable-ids
```
Returns the ids of services that are active, discoverable and not deleted. Resql: `get-discoverable-service-ids`. The tool classifier uses it to filter service search results.

### Request Body
```json
{}
```

### Response (200 OK)
```json
[ { "serviceId": "<service-id>" } ]
```
If the call fails, the classifier uses an empty set, so no service is offered. The behaviour is the same as when Resql was called directly.

---

## 12. Update Agency Data Hash

### Endpoint
```http
POST /ruuter-private/rag-search/internal/agency/update-hash
```
Saves the agency's data hash and data URL. Resql: `update-agency-hash`. CronManager's `vector_indexer_pipeline.sh` calls it **only after a fully successful indexing run**. After a failed run, the hash isn't saved, so the next data sync tries again.

### Request Body
```json
{ "id": "1", "newAgencyDataHash": "<hash>", "dataUrl": "<signed-url>" }
```
Without `id` or `newAgencyDataHash`, the endpoint returns `400`. `dataUrl` is a presigned URL, so the script never logs the request or the response.

### Response (200 OK)
The updated row, or `[]` when no agency has this `id`:
```json
[
  {
    "id": "1",
    "agencyDataHash": "<hash>",
    "dataUrl": "<signed-url>",
    "updatedAt": "2026-12-10T11:11:19.466+00:00"
  }
]
```
The script logs `[HASH] Agency data hash updated to ...` only when the response holds a non-empty row list. Otherwise (no row list, or `[]` because no agency has this `id`) it logs a failure, and the next sync re-runs the indexer.
