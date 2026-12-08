"""The active LLM connections, as Ruuter's ``internal/llm-connections/active``
returns them.

Shared by the vector indexer (cron-manager, imported as
``vector_indexer.active_connections``) and the LLM orchestration service
(imported as ``src.vector_indexer.active_connections``), so it must stay a leaf
module: standard library only, no imports from this package.

Services never call Resql for this: the Ruuter route reads Resql
(``get-active-llm-connections``) and answers
``{"response": [{"id", "vaultUuid", "connectionName", "environment",
"embeddingPlatform", "embeddingModel"}, ...]}`` with at most one row per
environment.

The route is service-to-service (Ruuter private's ``internal/``, guarded by
``internal/.guard``): each caller sends its own key (``CRONMANAGER_SERVICE_KEY``
or ``LLM_ORCHESTRATOR_SERVICE_KEY`` in constants.ini) in the
``x-ruuter-service-key`` header.

The parser is strict on purpose. A row it cannot read raises ``ValueError``
instead of being skipped: skipping would make a broken answer look like "no
connection", so the indexer would skip its run and the embedding model check
would pass without comparing the other connections.
"""

from dataclasses import dataclass
from typing import Dict, List

# Also the indexer's priority: production when it exists, otherwise testing.
ENVIRONMENTS = ("production", "testing")

# Header that carries the caller's key to Ruuter's internal/ routes. A header,
# never the URL; the key itself is never logged.
SERVICE_KEY_HEADER = "x-ruuter-service-key"


@dataclass(frozen=True)
class ActiveConnection:
    """One active connection's identity and embedding settings."""

    connection_id: int
    vault_uuid: str
    connection_name: str
    environment: str
    embedding_platform: str
    embedding_model: str


def _required_text(row: Dict[str, object], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"connection row without {key}")
    return value


def _connection_from_row(row: object) -> ActiveConnection:
    if not isinstance(row, dict):
        raise ValueError(f"connection row is not an object: {type(row).__name__}")

    raw_id = row.get("id")
    # bool is an int subclass; True/False is not an id
    if isinstance(raw_id, bool) or not isinstance(raw_id, (int, str)):
        raise ValueError("connection row without a valid id")
    try:
        connection_id = int(raw_id)
    except ValueError as e:
        raise ValueError(f"connection row with invalid id {raw_id!r}") from e

    environment = _required_text(row, "environment")
    if environment not in ENVIRONMENTS:
        raise ValueError(f"connection row with unexpected environment {environment!r}")

    return ActiveConnection(
        connection_id=connection_id,
        vault_uuid=_required_text(row, "vaultUuid"),
        connection_name=str(row.get("connectionName") or ""),
        environment=environment,
        embedding_platform=str(row.get("embeddingPlatform") or ""),
        embedding_model=str(row.get("embeddingModel") or ""),
    )


def parse_active_connections(payload: object) -> Dict[str, ActiveConnection]:
    """The active connection per environment; an environment without one is absent.

    Accepts Ruuter's ``{"response": [...]}`` wrapper or the bare list.

    Raises:
        ValueError: The answer is not a list of readable connection rows, or
            holds two connections for one environment.
    """
    rows: object = payload
    if isinstance(payload, dict):
        if "response" not in payload:
            raise ValueError("llm-connections/active answer without 'response'")
        rows = payload["response"]
    if not isinstance(rows, list):
        raise ValueError(
            f"llm-connections/active answer is not a list: {type(rows).__name__}"
        )

    connections: Dict[str, ActiveConnection] = {}
    for row in rows:
        connection = _connection_from_row(row)
        if connection.environment in connections:
            raise ValueError(
                f"more than one active {connection.environment} connection"
            )
        connections[connection.environment] = connection
    return connections


def connections_in_priority_order(
    connections: Dict[str, ActiveConnection],
) -> List[ActiveConnection]:
    """The connections in ENVIRONMENTS order (production first)."""
    return [connections[env] for env in ENVIRONMENTS if env in connections]
