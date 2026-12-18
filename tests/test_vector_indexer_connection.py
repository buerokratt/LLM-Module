"""Unit tests for issue #805: index with whichever LLM connection exists.

Covers:
- resolve_indexing_connection(): production only / testing only / both
  (production wins) / neither / Ruuter error / malformed answers; the
  connections are read through Ruuter's llm-connections/active, never Resql
- main(): no connection -> exit 4 without processing; a resolved connection is
  written to the indexer config before processing; lookup error -> exit 1
- _process_single_document(): a document with dropped chunks keeps its stored
  chunks but fails, so it is not marked processed and is retried next sync

Ruuter is replaced by an httpx.MockTransport; nothing touches the network.
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

# The indexer imports its sibling packages top-level (e.g. `diff_identifier`),
# as cron-manager's PYTHONPATH includes /app/src/vector_indexer. Mirror that,
# appended rather than first: src/vector_indexer/models.py would otherwise
# shadow the src/models package for every test that runs after this one.
sys.path.append(str(Path(__file__).resolve().parent.parent / "src" / "vector_indexer"))

from src import constants_loader  # noqa: E402
from vector_indexer import main_indexer  # noqa: E402
from vector_indexer.main_indexer import (  # noqa: E402
    EXIT_NO_LLM_CONNECTION,
    ConnectionLookupError,
    IndexingConnection,
    resolve_indexing_connection,
)

ACTIVE_CONNECTIONS_URL = (
    "http://ruuter-private:8088/rag-search/internal/llm-connections/active"
)
TEST_SERVICE_KEY = "unit-test-cron-manager-ruuter-service-key"


@pytest.fixture(autouse=True)
def service_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """CronManager's Ruuter key, a constants.ini line in the container."""
    monkeypatch.setitem(
        constants_loader._CONSTANTS, "CRONMANAGER_SERVICE_KEY", TEST_SERVICE_KEY
    )


def _row(
    environment: str,
    vault_uuid: str,
    connection_id: int = 1,
    embedding_model: str = "text-embedding-3-large",
) -> Dict[str, Any]:
    """A row as get-active-llm-connections returns it (camelCase via Resql)."""
    return {
        "id": connection_id,
        "vaultUuid": vault_uuid,
        "connectionName": f"{environment} connection",
        "environment": environment,
        "embeddingPlatform": "azure",
        "embeddingModel": embedding_model,
    }


@pytest.fixture
def ruuter(monkeypatch: pytest.MonkeyPatch):
    """Route the resolver's httpx client to a fake Ruuter llm-connections/active.

    Returns a function that sets the answer (the rows, or the whole JSON body
    with ``body``, or raw text with ``content``, or an exception to raise with
    ``error``) and gives back the list of URLs that were called, in order.
    """

    def configure(
        *rows: Dict[str, Any],
        status_code: int = 200,
        body: Any = None,
        content: Optional[bytes] = None,
        error: Optional[Exception] = None,
    ) -> List[str]:
        calls: List[str] = []
        # Ruuter wraps every answer in {"response": ...}
        answer: Any = {"response": list(rows)} if body is None else body

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(str(request.url))
            if error is not None:
                raise error
            if content is not None:
                return httpx.Response(status_code, content=content)
            return httpx.Response(status_code, json=answer)

        real_client = httpx.AsyncClient
        monkeypatch.setattr(
            main_indexer.httpx,
            "AsyncClient",
            lambda **kwargs: real_client(
                transport=httpx.MockTransport(handler), **kwargs
            ),
        )
        return calls

    return configure


# ---------------------------------------------------------------------------
# resolve_indexing_connection
# ---------------------------------------------------------------------------


class TestResolveIndexingConnection:
    @pytest.mark.asyncio
    async def test_production_only_uses_production(self, ruuter) -> None:
        calls = ruuter(_row("production", "prod-uuid"))

        connection = await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL)

        assert connection == IndexingConnection(
            "production", "prod-uuid", "text-embedding-3-large", "azure"
        )
        # One call to Ruuter, nothing to Resql
        assert calls == [ACTIVE_CONNECTIONS_URL]

    @pytest.mark.asyncio
    async def test_sends_the_service_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """internal/.guard needs this service's key in x-ruuter-service-key."""
        sent: List[Optional[str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(request.headers.get("x-ruuter-service-key"))
            # Never in the URL
            assert TEST_SERVICE_KEY not in str(request.url)
            return httpx.Response(200, json={"response": []})

        real_client = httpx.AsyncClient
        monkeypatch.setattr(
            main_indexer.httpx,
            "AsyncClient",
            lambda **kwargs: real_client(
                transport=httpx.MockTransport(handler), **kwargs
            ),
        )

        assert await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL) is None
        assert sent == [TEST_SERVICE_KEY]

    @pytest.mark.asyncio
    async def test_missing_service_key_raises_lookup_error(
        self, ruuter, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No key is an error, never "no connection" and never a keyless call."""
        calls = ruuter(_row("production", "prod-uuid"))
        monkeypatch.delitem(constants_loader._CONSTANTS, "CRONMANAGER_SERVICE_KEY")

        with pytest.raises(ConnectionLookupError, match="CRONMANAGER_SERVICE_KEY"):
            await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL)
        assert calls == []

    @pytest.mark.asyncio
    async def test_refused_service_key_raises_lookup_error(self, ruuter) -> None:
        """internal/.guard refusing the key (401) is not "no connection"."""
        ruuter(status_code=401, body={"response": "unauthorized"})

        with pytest.raises(ConnectionLookupError, match="401"):
            await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL)

    @pytest.mark.asyncio
    async def test_testing_only_uses_testing(self, ruuter) -> None:
        ruuter(_row("testing", "test-uuid"))

        connection = await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL)

        assert connection is not None
        assert connection.environment == "testing"
        assert connection.vault_uuid == "test-uuid"

    @pytest.mark.asyncio
    async def test_both_prefers_production(self, ruuter) -> None:
        # Row order does not matter: production wins
        ruuter(_row("testing", "test-uuid", 2), _row("production", "prod-uuid", 1))

        connection = await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL)

        assert connection is not None
        assert connection.environment == "production"
        assert connection.vault_uuid == "prod-uuid"

    @pytest.mark.asyncio
    async def test_neither_returns_none(self, ruuter) -> None:
        ruuter()

        assert await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL) is None

    @pytest.mark.asyncio
    async def test_unwrapped_answer_is_accepted(self, ruuter) -> None:
        ruuter(body=[_row("production", "prod-uuid")])

        connection = await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL)

        assert connection is not None
        assert connection.vault_uuid == "prod-uuid"

    @pytest.mark.asyncio
    async def test_ruuter_error_raises_lookup_error(self, ruuter) -> None:
        ruuter(status_code=500, content=b"")

        with pytest.raises(ConnectionLookupError, match="active LLM connections"):
            await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL)

    @pytest.mark.asyncio
    async def test_ruuter_unreachable_raises_lookup_error(self, ruuter) -> None:
        ruuter(error=httpx.ConnectError("Name or service not known"))

        with pytest.raises(ConnectionLookupError, match="Name or service"):
            await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL)

    @pytest.mark.asyncio
    async def test_timeout_without_message_still_names_the_error(self, ruuter) -> None:
        ruuter(error=httpx.ReadTimeout(""))

        with pytest.raises(ConnectionLookupError, match="ReadTimeout"):
            await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL)

    @pytest.mark.asyncio
    async def test_non_json_answer_raises_lookup_error(self, ruuter) -> None:
        ruuter(content=b"<html>Bad gateway</html>")

        with pytest.raises(ConnectionLookupError):
            await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body",
        [
            {"response": "Internal Server Error"},
            {"response": None},
            {"message": "no response key"},
            # A row that cannot be read is never skipped as "no connection"
            {"response": ["garbage"]},
            {"response": [{**_row("production", "prod-uuid"), "id": None}]},
            {"response": [{**_row("production", "prod-uuid"), "vaultUuid": None}]},
            {"response": [{**_row("production", "prod-uuid"), "environment": "dev"}]},
            {"response": [_row("production", "a", 1), _row("production", "b", 2)]},
        ],
    )
    async def test_malformed_answer_raises_lookup_error(self, ruuter, body) -> None:
        """A broken answer must fail the run (exit 1), not skip it as exit 4."""
        ruuter(body=body)

        with pytest.raises(ConnectionLookupError):
            await resolve_indexing_connection(ACTIVE_CONNECTIONS_URL)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def _fake_indexer(failed_documents: int = 0) -> MagicMock:
    """A VectorIndexer stand-in with a real-looking config object."""
    indexer = MagicMock()
    indexer.config = SimpleNamespace(
        active_connections_url=ACTIVE_CONNECTIONS_URL,
        environment="production",
        connection_id=None,
    )
    indexer.run_health_check = AsyncMock(return_value=True)
    indexer.process_all_documents = AsyncMock(
        return_value=SimpleNamespace(documents_failed=failed_documents)
    )
    indexer.cleanup = AsyncMock()
    indexer.api_client = SimpleNamespace(
        check_budget=AsyncMock(return_value="ok"), budget_exceeded=False
    )
    return indexer


async def _run_main(
    indexer: MagicMock, resolver: AsyncMock, reindex_plan: Any = None
) -> int:
    qdrant_manager = MagicMock()
    qdrant_manager.__aenter__ = AsyncMock(return_value=qdrant_manager)
    qdrant_manager.__aexit__ = AsyncMock(return_value=None)
    with (
        patch.object(main_indexer, "VectorIndexer", return_value=indexer),
        patch.object(main_indexer, "resolve_indexing_connection", resolver),
        patch.object(main_indexer, "QdrantManager", return_value=qdrant_manager),
        patch.object(
            main_indexer, "plan_reindex", AsyncMock(return_value=reindex_plan)
        ),
        patch.object(main_indexer, "_acquire_indexer_lock", return_value=MagicMock()),
        patch.object(main_indexer, "fcntl", MagicMock()),
        patch("sys.argv", ["main_indexer.py", "--signed-url", "http://x/data.zip"]),
    ):
        return await main_indexer.main()


class TestMainConnectionHandling:
    @pytest.mark.asyncio
    async def test_no_connection_exits_4_without_processing(self) -> None:
        indexer = _fake_indexer()

        exit_code = await _run_main(indexer, AsyncMock(return_value=None))

        assert exit_code == EXIT_NO_LLM_CONNECTION == 4
        indexer.process_all_documents.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_testing_connection_is_used_for_processing(self) -> None:
        indexer = _fake_indexer()
        seen: Dict[str, Any] = {}

        async def capture_config(**_kwargs: Any) -> SimpleNamespace:
            seen["environment"] = indexer.config.environment
            seen["connection_id"] = indexer.config.connection_id
            return SimpleNamespace(documents_failed=0)

        indexer.process_all_documents = AsyncMock(side_effect=capture_config)
        resolver = AsyncMock(
            return_value=IndexingConnection("testing", "test-uuid", "model")
        )

        exit_code = await _run_main(indexer, resolver)

        assert exit_code == 0
        assert seen == {"environment": "testing", "connection_id": "test-uuid"}

    @pytest.mark.asyncio
    async def test_lookup_error_exits_1_without_processing(self) -> None:
        indexer = _fake_indexer()

        exit_code = await _run_main(
            indexer, AsyncMock(side_effect=ConnectionLookupError("down"))
        )

        assert exit_code == 1
        indexer.process_all_documents.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_failed_documents_still_exit_2(self) -> None:
        indexer = _fake_indexer(failed_documents=1)
        resolver = AsyncMock(
            return_value=IndexingConnection("production", "prod-uuid", "model")
        )

        assert await _run_main(indexer, resolver) == 2


# ---------------------------------------------------------------------------
# _process_single_document: dropped chunks
# ---------------------------------------------------------------------------


def _document_processor(chunks: List[Any], failed_chunks: int) -> SimpleNamespace:
    """Bare stand-in for VectorIndexer ``self`` used by _process_single_document."""
    document = SimpleNamespace(document_hash="doc-hash")
    return SimpleNamespace(
        document_loader=SimpleNamespace(load_document=lambda _info: document),
        contextual_processor=SimpleNamespace(
            process_document=AsyncMock(return_value=(chunks, failed_chunks))
        ),
        error_logger=MagicMock(),
        api_client=SimpleNamespace(budget_exceeded=False),
    )


class TestDroppedChunks:
    @pytest.mark.asyncio
    async def test_dropped_chunk_fails_document_but_keeps_stored_chunks(
        self,
    ) -> None:
        import asyncio

        stub = _document_processor(chunks=["c0", "c2"], failed_chunks=1)
        qdrant = SimpleNamespace(store_chunks=AsyncMock())

        with pytest.raises(RuntimeError, match="1 of 3 chunks failed"):
            await main_indexer.VectorIndexer._process_single_document(
                stub,  # type: ignore[arg-type]
                SimpleNamespace(document_hash="doc-hash"),  # type: ignore[arg-type]
                qdrant,  # type: ignore[arg-type]
                asyncio.Semaphore(1),
            )

        qdrant.store_chunks.assert_awaited_once_with(["c0", "c2"])

    @pytest.mark.asyncio
    async def test_complete_document_succeeds(self) -> None:
        import asyncio

        stub = _document_processor(chunks=["c0", "c1"], failed_chunks=0)
        qdrant = SimpleNamespace(store_chunks=AsyncMock())

        result = await main_indexer.VectorIndexer._process_single_document(
            stub,  # type: ignore[arg-type]
            SimpleNamespace(document_hash="doc-hash"),  # type: ignore[arg-type]
            qdrant,  # type: ignore[arg-type]
            asyncio.Semaphore(1),
        )

        assert result == (2, "doc-hash", 0)
