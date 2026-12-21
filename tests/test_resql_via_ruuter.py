"""Unit tests for the LLM module's Resql access through Ruuter internal services.

The orchestration service no longer calls Resql directly: ConnectionIdFetcher,
BudgetTracker and the tool classifier's discoverable-services filter call
ruuter-private's POST/internal/ DSLs, which return the Resql rows wrapped as
{"response": [...]}. Every call must send the service key in the
x-ruuter-service-key header (POST/internal/.guard answers 401 without it). A 200
without a row list ({"response": null}) must be treated as a failure, never as
"no rows" or a successful update.

HTTP is mocked; nothing here needs a running stack.
"""

from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.llm_orchestrator_config.llm_ochestrator_constants import (
    RAG_SEARCH_RUUTER_INTERNAL,
    RAG_SEARCH_RUUTER_PRIVATE,
)
from src.utils.budget_tracker import BudgetTracker
from src.utils.connection_id_fetcher import ConnectionIdFetcher
from src.utils import ruuter_internal
from src.utils.ruuter_internal import (
    SERVICE_KEY_HEADER,
    extract_ruuter_rows,
    ruuter_internal_headers,
)

VAULT_UUID = "0b7a3c52-6a8e-4c43-9a51-2f0e7a1d9c11"
CONNECTION_ROW = {"id": 7, "vaultUuid": VAULT_UUID, "connectionStatus": "active"}
TEST_SERVICE_KEY = "unit-test-service-key"
KEY_HEADERS = {SERVICE_KEY_HEADER: TEST_SERVICE_KEY}


@pytest.fixture(autouse=True)
def _service_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure LLM_ORCHESTRATOR_SERVICE_KEY for every test."""
    monkeypatch.setattr(
        ruuter_internal,
        "get_optional_constant",
        lambda name, default="": (
            TEST_SERVICE_KEY if name == "LLM_ORCHESTRATOR_SERVICE_KEY" else default
        ),
    )


def _response(status: int, body: Any) -> MagicMock:
    """A requests/httpx-style response with a status code and JSON body."""
    response = MagicMock()
    response.status_code = status
    response.json.return_value = body
    response.text = str(body)
    return response


class TestExtractRuuterRows:
    def test_unwraps_ruuter_envelope(self) -> None:
        assert extract_ruuter_rows({"response": [CONNECTION_ROW]}) == [CONNECTION_ROW]

    def test_empty_row_list_is_kept(self) -> None:
        assert extract_ruuter_rows({"response": []}) == []

    def test_null_response_is_none(self) -> None:
        # A DSL that produced nothing; must not be read as "no rows"
        assert extract_ruuter_rows({"response": None}) is None

    def test_missing_or_non_list_body_is_none(self) -> None:
        assert extract_ruuter_rows(None) is None
        assert extract_ruuter_rows({"response": "error: failed"}) is None
        assert extract_ruuter_rows({"error": "boom"}) is None

    def test_bare_row_list_is_accepted(self) -> None:
        assert extract_ruuter_rows([CONNECTION_ROW]) == [CONNECTION_ROW]

    def test_non_dict_rows_are_dropped(self) -> None:
        assert extract_ruuter_rows({"response": [CONNECTION_ROW, "x", 3]}) == [
            CONNECTION_ROW
        ]


def test_internal_base_is_under_ruuter_private() -> None:
    assert RAG_SEARCH_RUUTER_INTERNAL == f"{RAG_SEARCH_RUUTER_PRIVATE}/internal"


class TestServiceKeyHeaders:
    def test_key_is_sent_in_the_service_key_header(self) -> None:
        assert ruuter_internal_headers() == {"x-ruuter-service-key": TEST_SERVICE_KEY}

    def test_missing_key_sends_no_header_and_logs_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            ruuter_internal, "get_optional_constant", lambda name, default="": ""
        )
        monkeypatch.setattr(ruuter_internal, "_missing_key_logged", False)
        logger = MagicMock()
        monkeypatch.setattr(ruuter_internal, "logger", logger)

        assert ruuter_internal_headers() == {}
        assert ruuter_internal_headers() == {}
        logger.error.assert_called_once()
        assert TEST_SERVICE_KEY not in logger.error.call_args.args[0]


class TestConnectionIdFetcherSync:
    def _post(self, body: Any, status: int = 200):
        return patch(
            "src.utils.connection_id_fetcher.requests.post",
            return_value=_response(status, body),
        )

    def test_connection_id_goes_through_ruuter(self) -> None:
        fetcher = ConnectionIdFetcher()
        with self._post({"response": [CONNECTION_ROW]}) as post:
            assert fetcher.fetch_connection_id_sync("production") == 7

        post.assert_called_once()
        url = post.call_args.args[0]
        assert url == f"{RAG_SEARCH_RUUTER_INTERNAL}/llm-connections/by-environment"
        assert post.call_args.kwargs["json"] == {"environment": "production"}
        assert post.call_args.kwargs["headers"] == KEY_HEADERS
        assert TEST_SERVICE_KEY not in url

    def test_connection_id_rejected_key_is_none(self) -> None:
        # POST/internal/.guard answers 401 for a missing or wrong key
        fetcher = ConnectionIdFetcher()
        with self._post({"response": "unauthorized"}, status=401):
            assert fetcher.fetch_connection_id_sync("production") is None

    def test_connection_id_refused_call_is_none_and_not_cached(self) -> None:
        fetcher = ConnectionIdFetcher()
        with self._post({"response": None}):
            assert fetcher.fetch_connection_id_sync("testing") is None
        # A later successful call must still hit Ruuter (nothing was cached)
        with self._post({"response": [CONNECTION_ROW]}) as post:
            assert fetcher.fetch_connection_id_sync("testing") == 7
        post.assert_called_once()

    def test_connection_id_no_active_connection(self) -> None:
        fetcher = ConnectionIdFetcher()
        with self._post({"response": []}):
            assert fetcher.fetch_connection_id_sync("production") is None

    def test_connection_id_http_error(self) -> None:
        fetcher = ConnectionIdFetcher()
        with self._post("error: failed to fetch connection", status=500):
            assert fetcher.fetch_connection_id_sync("production") is None

    def test_vault_uuid_goes_through_ruuter(self) -> None:
        fetcher = ConnectionIdFetcher()
        with self._post({"response": [CONNECTION_ROW]}) as post:
            assert fetcher.fetch_vault_uuid_sync("production") == VAULT_UUID

        assert post.call_args.args[0].endswith(
            "/internal/llm-connections/by-environment"
        )
        assert post.call_args.kwargs["json"] == {"environment": "production"}
        assert post.call_args.kwargs["headers"] == KEY_HEADERS

    def test_vault_uuid_refused_call_is_none(self) -> None:
        fetcher = ConnectionIdFetcher()
        with self._post({"response": None}):
            assert fetcher.fetch_vault_uuid_sync("production") is None

    def test_budget_status_goes_through_ruuter(self) -> None:
        fetcher = ConnectionIdFetcher()
        with self._post({"response": [CONNECTION_ROW]}) as post:
            assert fetcher.fetch_connection_budget_status_sync(VAULT_UUID) == (
                CONNECTION_ROW
            )

        url = post.call_args.args[0]
        assert url == f"{RAG_SEARCH_RUUTER_INTERNAL}/llm-connections/budget-status"
        assert post.call_args.kwargs["json"] == {"vault_uuid": VAULT_UUID}
        assert post.call_args.kwargs["headers"] == KEY_HEADERS

    @pytest.mark.parametrize("body", [{"response": None}, {"response": []}])
    def test_budget_status_refused_or_unknown_is_none(self, body: Any) -> None:
        fetcher = ConnectionIdFetcher()
        with self._post(body):
            assert fetcher.fetch_connection_budget_status_sync(VAULT_UUID) is None


def _aiohttp_session(status: int, body: Any) -> MagicMock:
    """A mock aiohttp.ClientSession class whose post() yields one response."""
    response = MagicMock()
    response.status = status
    response.json = AsyncMock(return_value=body)
    response.text = AsyncMock(return_value=str(body))

    post_ctx = MagicMock()
    post_ctx.__aenter__ = AsyncMock(return_value=response)
    post_ctx.__aexit__ = AsyncMock(return_value=False)

    session = MagicMock()
    session.post = MagicMock(return_value=post_ctx)

    session_ctx = MagicMock()
    session_ctx.__aenter__ = AsyncMock(return_value=session)
    session_ctx.__aexit__ = AsyncMock(return_value=False)

    session_cls = MagicMock(return_value=session_ctx)
    session_cls.session = session
    return session_cls


class TestConnectionIdFetcherAsync:
    @pytest.mark.asyncio
    async def test_connection_id_goes_through_ruuter(self) -> None:
        fetcher = ConnectionIdFetcher()
        session_cls = _aiohttp_session(200, {"response": [CONNECTION_ROW]})
        with patch(
            "src.utils.connection_id_fetcher.aiohttp.ClientSession", session_cls
        ):
            assert await fetcher.fetch_connection_id_async("production") == 7

        call = session_cls.session.post.call_args
        assert call.args[0] == (
            f"{RAG_SEARCH_RUUTER_INTERNAL}/llm-connections/by-environment"
        )
        assert call.kwargs["json"] == {"environment": "production"}
        assert call.kwargs["headers"] == KEY_HEADERS

    @pytest.mark.asyncio
    async def test_connection_id_refused_call_is_none(self) -> None:
        fetcher = ConnectionIdFetcher()
        session_cls = _aiohttp_session(200, {"response": None})
        with patch(
            "src.utils.connection_id_fetcher.aiohttp.ClientSession", session_cls
        ):
            assert await fetcher.fetch_connection_id_async("production") is None


class TestBudgetTracker:
    def _post(self, *responses: MagicMock):
        return patch(
            "src.utils.budget_tracker.requests.post", side_effect=list(responses)
        )

    def test_update_goes_through_ruuter(self) -> None:
        row = {"vaultUuid": VAULT_UUID, "budgetExceeded": False}
        with self._post(_response(200, {"response": [row]})) as post:
            result = BudgetTracker().update_budget(VAULT_UUID, 0.25)

        assert result == {"success": True, "data": row, "budget_exceeded": False}
        url = post.call_args.args[0]
        assert url == f"{RAG_SEARCH_RUUTER_INTERNAL}/llm-connections/budget/update"
        assert post.call_args.kwargs["json"] == {
            "vault_uuid": VAULT_UUID,
            "usage": 0.25,
        }
        assert post.call_args.kwargs["headers"] == KEY_HEADERS

    def test_update_rejected_key_is_failure(self) -> None:
        with self._post(_response(401, {"response": "unauthorized"})) as post:
            result = BudgetTracker().update_budget(VAULT_UUID, 0.25)

        assert result["success"] is False
        assert result["reason"] == "api_error"
        assert result["status_code"] == 401
        post.assert_called_once()  # no deactivate attempt

    def test_update_refused_call_is_failure(self) -> None:
        with self._post(_response(200, {"response": None})) as post:
            result = BudgetTracker().update_budget(VAULT_UUID, 0.25)

        assert result["success"] is False
        assert result["reason"] == "empty_response"
        post.assert_called_once()  # no deactivate attempt

    def test_update_http_error_is_failure(self) -> None:
        with self._post(_response(500, "error: failed to update used budget")):
            result = BudgetTracker().update_budget(VAULT_UUID, 0.25)

        assert result["success"] is False
        assert result["reason"] == "api_error"

    def test_exceeded_with_disconnect_deactivates_through_ruuter(self) -> None:
        row = {
            "vaultUuid": VAULT_UUID,
            "budgetExceeded": True,
            "disconnectOnBudgetExceed": True,
        }
        update = _response(200, {"response": [row]})
        deactivate = _response(200, {"response": [{"connectionStatus": "inactive"}]})
        with (
            self._post(update, deactivate) as post,
            patch(
                "src.utils.connection_id_fetcher.get_connection_id_fetcher"
            ) as get_fetcher,
        ):
            result = BudgetTracker().update_budget(VAULT_UUID, 5.0)

        assert result["budget_exceeded"] is True
        assert post.call_count == 2
        deactivate_call = post.call_args_list[1]
        assert deactivate_call.args[0] == (
            f"{RAG_SEARCH_RUUTER_INTERNAL}/llm-connections/budget/deactivate"
        )
        assert deactivate_call.kwargs["json"] == {"vault_uuid": VAULT_UUID}
        assert deactivate_call.kwargs["headers"] == KEY_HEADERS
        get_fetcher.return_value.clear_cache.assert_called_once()

    def test_exceeded_without_disconnect_does_not_deactivate(self) -> None:
        row = {"budgetExceeded": True, "disconnectOnBudgetExceed": False}
        with self._post(_response(200, {"response": [row]})) as post:
            BudgetTracker().update_budget(VAULT_UUID, 5.0)

        post.assert_called_once()


def _httpx_client(response: Optional[MagicMock] = None) -> MagicMock:
    """A mock httpx.AsyncClient class whose post() returns the given response."""
    client = MagicMock()
    client.post = AsyncMock(return_value=response)
    client_ctx = MagicMock()
    client_ctx.__aenter__ = AsyncMock(return_value=client)
    client_ctx.__aexit__ = AsyncMock(return_value=False)
    client_cls = MagicMock(return_value=client_ctx)
    client_cls.client = client
    return client_cls


class TestDiscoverableServices:
    @pytest.mark.asyncio
    async def test_ids_go_through_ruuter(self) -> None:
        from tool_classifier import discoverable_services

        body = {"response": [{"serviceId": "svc-1"}, {"serviceId": 42}, {"other": 1}]}
        client_cls = _httpx_client(_response(200, body))
        with patch.object(discoverable_services.httpx, "AsyncClient", client_cls):
            ids = await discoverable_services.fetch_discoverable_service_ids()

        assert ids == {"svc-1", "42"}
        call = client_cls.client.post.call_args
        assert call.args[0] == f"{RAG_SEARCH_RUUTER_INTERNAL}/services/discoverable-ids"
        assert call.kwargs["json"] == {}
        assert call.kwargs["headers"] == KEY_HEADERS

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status, body",
        [
            (200, {"response": None}),
            (401, {"response": "unauthorized"}),
            (500, "error: failed"),
        ],
    )
    async def test_refused_or_failed_call_is_empty_set(
        self, status: int, body: Any
    ) -> None:
        from tool_classifier import discoverable_services

        client_cls = _httpx_client(_response(status, body))
        with patch.object(discoverable_services.httpx, "AsyncClient", client_cls):
            assert await discoverable_services.fetch_discoverable_service_ids() == set()


# The calls below used Ruuter.public (no guard) before; they now go to
# ruuter-private's POST/internal/ DSLs with the service key, like the Resql
# calls above.


class TestPromptConfigLoader:
    def _post(self, *responses: MagicMock):
        return patch(
            "src.utils.prompt_config_loader.requests.post", side_effect=list(responses)
        )

    def test_prompt_goes_through_ruuter_internal(self) -> None:
        from src.llm_orchestrator_config.llm_ochestrator_constants import (
            RUUTER_PROMPT_CONFIG_ENDPOINT,
        )
        from src.utils.prompt_config_loader import PromptConfigurationLoader

        assert RUUTER_PROMPT_CONFIG_ENDPOINT == (
            f"{RAG_SEARCH_RUUTER_INTERNAL}/llm-connections/prompts/get"
        )
        loader = PromptConfigurationLoader(RUUTER_PROMPT_CONFIG_ENDPOINT, max_retries=1)
        with self._post(
            _response(200, {"response": {"prompt": " Be brief. "}})
        ) as post:
            assert loader.get_custom_instructions() == "Be brief."

        url = post.call_args.args[0]
        assert url == RUUTER_PROMPT_CONFIG_ENDPOINT
        assert TEST_SERVICE_KEY not in url
        headers = post.call_args.kwargs["headers"]
        assert headers[SERVICE_KEY_HEADER] == TEST_SERVICE_KEY
        assert headers["Content-Type"] == "application/json"

    def test_rejected_key_gives_empty_prompt(self) -> None:
        from src.utils.prompt_config_loader import PromptConfigurationLoader

        loader = PromptConfigurationLoader(
            f"{RAG_SEARCH_RUUTER_INTERNAL}/llm-connections/prompts/get", max_retries=1
        )
        with self._post(_response(401, {"response": "unauthorized"})):
            assert loader.get_custom_instructions() == ""


class TestProductionStore:
    STORED = {"id": 1, "chat_id": "chat-1"}

    def _store_args(self) -> dict[str, Any]:
        return {
            "chat_id": "chat-1",
            "user_question": "q",
            "refined_questions": ["q"],
            "conversation_history": [],
            "ranked_chunks": [],
            "embedding_scores": [],
            "final_answer": "a",
            "environment": "production",
            "vault_uuid": VAULT_UUID,
        }

    def test_store_goes_through_ruuter_internal(self) -> None:
        from src.utils.production_store import ProductionInferenceStore

        body = {"response": {"data": self.STORED, "operationSuccess": True}}
        with patch(
            "src.utils.production_store.requests.post",
            return_value=_response(200, body),
        ) as post:
            result = ProductionInferenceStore().store_inference_result(
                **self._store_args()
            )

        assert result["success"] is True
        url = post.call_args.args[0]
        assert url == f"{RAG_SEARCH_RUUTER_INTERNAL}/inference/results/store"
        assert TEST_SERVICE_KEY not in url
        assert post.call_args.kwargs["headers"] == KEY_HEADERS

    def test_store_rejected_key_is_failure(self) -> None:
        from src.utils.production_store import ProductionInferenceStore

        with patch(
            "src.utils.production_store.requests.post",
            return_value=_response(401, {"response": "unauthorized"}),
        ):
            result = ProductionInferenceStore().store_inference_result(
                **self._store_args()
            )

        assert result["success"] is False

    @pytest.mark.asyncio
    async def test_async_store_goes_through_ruuter_internal(self) -> None:
        from src.utils.production_store import ProductionInferenceStore

        session_cls = _aiohttp_session(
            200, {"response": {"data": self.STORED, "operationSuccess": True}}
        )
        with patch("src.utils.production_store.aiohttp.ClientSession", session_cls):
            result = await ProductionInferenceStore().store_inference_result_async(
                **self._store_args()
            )

        assert result["success"] is True
        call = session_cls.session.post.call_args
        assert call.args[0] == f"{RAG_SEARCH_RUUTER_INTERNAL}/inference/results/store"
        assert call.kwargs["headers"] == KEY_HEADERS


class TestServiceDiscovery:
    @pytest.mark.asyncio
    async def test_services_go_through_ruuter_internal(self) -> None:
        from tool_classifier.workflows import service_workflow

        body = {"response": {"use_semantic_search": False, "services": []}}
        client_cls = _httpx_client(_response(200, body))
        client_cls.client.post.return_value.raise_for_status = MagicMock()
        with patch.object(service_workflow.httpx, "AsyncClient", client_cls):
            data = (
                await service_workflow.ServiceWorkflowExecutor._call_service_discovery(
                    MagicMock(), "chat-1"
                )
            )

        assert data == body
        call = client_cls.client.post.call_args
        assert call.args[0] == f"{RAG_SEARCH_RUUTER_INTERNAL}/services/get-services"
        assert call.kwargs["json"] == {}
        assert call.kwargs["headers"] == KEY_HEADERS

    @pytest.mark.asyncio
    async def test_failed_discovery_is_none(self) -> None:
        # internal/services/get-services answers 500 when a Resql call fails
        import httpx

        from tool_classifier.workflows import service_workflow

        response = _response(500, "error: failed to fetch services")
        response.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "500", request=MagicMock(), response=response
            )
        )
        client_cls = _httpx_client(response)
        with patch.object(service_workflow.httpx, "AsyncClient", client_cls):
            data = (
                await service_workflow.ServiceWorkflowExecutor._call_service_discovery(
                    MagicMock(), "chat-1"
                )
            )

        assert data is None
