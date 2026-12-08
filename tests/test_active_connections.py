"""The shared parser of Ruuter's llm-connections/active answer.

Used by the vector indexer and the orchestration service. It must never turn a
broken answer into "no connection": that would skip indexing and let the
embedding model check pass without comparing the other connections.
"""

from typing import Any, Dict

import pytest

from src.vector_indexer.active_connections import (
    ENVIRONMENTS,
    ActiveConnection,
    connections_in_priority_order,
    parse_active_connections,
)


def _row(env: str, conn_id: Any = 1, **overrides: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "id": conn_id,
        "vaultUuid": f"uuid-{conn_id}",
        "connectionName": f"{env} connection",
        "environment": env,
        "embeddingPlatform": "azure",
        "embeddingModel": "text-embedding-3-large",
    }
    row.update(overrides)
    return row


def test_production_is_first_in_priority() -> None:
    assert ENVIRONMENTS == ("production", "testing")


def test_parses_both_environments() -> None:
    connections = parse_active_connections(
        {"response": [_row("testing", 4), _row("production", 3)]}
    )

    assert connections == {
        "production": ActiveConnection(
            3,
            "uuid-3",
            "production connection",
            "production",
            "azure",
            "text-embedding-3-large",
        ),
        "testing": ActiveConnection(
            4,
            "uuid-4",
            "testing connection",
            "testing",
            "azure",
            "text-embedding-3-large",
        ),
    }
    assert [c.environment for c in connections_in_priority_order(connections)] == [
        "production",
        "testing",
    ]


@pytest.mark.parametrize("payload", [{"response": []}, []])
def test_no_rows_means_no_connection(payload: Any) -> None:
    assert parse_active_connections(payload) == {}


def test_bare_list_is_accepted() -> None:
    assert set(parse_active_connections([_row("testing")])) == {"testing"}


def test_string_id_is_converted() -> None:
    assert (
        parse_active_connections([_row("testing", "12")])["testing"].connection_id == 12
    )


def test_missing_optional_fields_become_empty() -> None:
    row = _row("testing")
    del row["connectionName"], row["embeddingPlatform"], row["embeddingModel"]

    connection = parse_active_connections([row])["testing"]

    assert (connection.connection_name, connection.embedding_platform) == ("", "")


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "Internal Server Error",
        {"response": None},
        {"response": "Internal Server Error"},
        {"response": {"production": [], "testing": []}},  # not a list
        {"message": "no response key"},
        {"response": ["garbage"]},
        {"response": [None]},
        {"response": [_row("production", id=None)]},
        {"response": [_row("production", id=True)]},
        {"response": [_row("production", id="abc")]},
        {"response": [_row("production", id=1.5)]},
        {"response": [_row("production", vaultUuid=None)]},
        {"response": [_row("production", vaultUuid="  ")]},
        {"response": [_row("production", environment=None)]},
        {"response": [_row("production", environment="development")]},
        {"response": [_row("production", 1), _row("production", 2)]},
    ],
)
def test_unreadable_answer_raises(payload: Any) -> None:
    with pytest.raises(ValueError):
        parse_active_connections(payload)
