"""Indexing spends from the connection's budget, and stops when it runs out.

The 26-27 November 2026 loop spent ~233 million gpt-4.1 input tokens on context
generation, none of it counted against any budget. Context generation and
embeddings now count against the indexing connection's budget (the same one,
with the same stop threshold, as its chat requests), and the indexer endpoints
refuse a connection that is inactive or over budget with 402, which stops the
indexer's whole run.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx
import pytest
from fastapi import HTTPException

# Like cron-manager's PYTHONPATH (for `diff_identifier`); appended so that
# src/vector_indexer/models.py does not shadow the src/models package.
sys.path.append(str(Path(__file__).resolve().parent.parent / "src" / "vector_indexer"))

from src.llm_orchestrator_config import context_manager as cm  # noqa: E402
from src.orchestration.cost_budget import (  # noqa: E402
    BudgetState,
    connection_budget_state,
    validate_connection_before_processing,
)
from vector_indexer.api_client import (  # noqa: E402
    BudgetExceededError,
    LLMOrchestrationAPIClient,
)


def _status(**overrides: Any) -> Dict[str, Any]:
    row = {
        "connectionStatus": "active",
        "usedBudget": 10.0,
        "monthlyBudget": 100.0,
        "stopBudgetThreshold": 90,
    }
    row.update(overrides)
    return row


@pytest.fixture
def budget_row(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """What get-connection-budget-status answers; set "row" to change it."""
    answer: Dict[str, Any] = {"row": _status()}

    def fetch(vault_uuid: str) -> Optional[Dict[str, Any]]:
        if isinstance(answer["row"], Exception):
            raise answer["row"]
        return answer["row"]

    from src.utils import connection_id_fetcher

    monkeypatch.setattr(
        connection_id_fetcher,
        "get_connection_id_fetcher",
        lambda: SimpleNamespace(fetch_connection_budget_status_sync=fetch),
    )
    return answer


# Budget state


@pytest.mark.parametrize(
    "row, expected",
    [
        (_status(), BudgetState.OK),
        (_status(connectionStatus="inactive"), BudgetState.INACTIVE),
        (_status(usedBudget=90.0), BudgetState.OVER_BUDGET),
        (_status(usedBudget=500.0, stopBudgetThreshold=0), BudgetState.OK),
        (None, BudgetState.UNKNOWN),
        (RuntimeError("resql down"), BudgetState.UNKNOWN),
    ],
)
def test_budget_state(
    budget_row: Dict[str, Any], row: Any, expected: BudgetState
) -> None:
    budget_row["row"] = row

    assert connection_budget_state("conn", "production") is expected


def test_chat_gate_still_lets_an_unreadable_budget_through(
    budget_row: Dict[str, Any],
) -> None:
    budget_row["row"] = None

    assert validate_connection_before_processing("conn", "production") == (True, None)


def test_chat_gate_still_blocks_over_budget(budget_row: Dict[str, Any]) -> None:
    budget_row["row"] = _status(usedBudget=95.0)

    allowed, message = validate_connection_before_processing("conn", "production")

    assert allowed is False and message


# Context generation is charged


class FakeTracker:
    def __init__(self) -> None:
        self.charged: List[Any] = []

    def update_budget(self, vault_uuid: str, usage_cost: float) -> Dict[str, Any]:
        self.charged.append((vault_uuid, usage_cost))
        return {"success": True}


def _context_manager(
    monkeypatch: pytest.MonkeyPatch, vault_uuid: Optional[str] = "conn"
) -> Any:
    tracker = FakeTracker()
    monkeypatch.setattr(cm, "get_budget_tracker", lambda: tracker)
    manager = cm.ContextGenerationManager.__new__(cm.ContextGenerationManager)
    manager.llm_manager = SimpleNamespace(connection_id=vault_uuid)
    return manager, tracker


def test_context_generation_is_charged_to_the_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, tracker = _context_manager(monkeypatch)

    manager._charge_connection_budget(
        [{"cost": 0.0184, "usage": {"prompt_tokens": 9000}, "model": "azure/gpt-4.1"}]
    )

    assert tracker.charged == [("conn", pytest.approx(0.0184))]


@pytest.mark.parametrize(
    "history, vault_uuid",
    [
        ([{"cost": None, "usage": {}, "model": "azure/gpt-4.1"}], "conn"),
        (  # DSPy cache hit: the entry keeps the original call's cost
            [
                {
                    "cost": 0.02,
                    "usage": {},
                    "model": "azure/gpt-4.1",
                    "response": SimpleNamespace(cache_hit=True),
                }
            ],
            "conn",
        ),
        ([{"cost": 0.02, "usage": {}, "model": "azure/gpt-4.1"}], None),
    ],
)
def test_nothing_is_charged_without_a_cost_or_a_connection(
    monkeypatch: pytest.MonkeyPatch, history: List[Dict[str, Any]], vault_uuid: Any
) -> None:
    manager, tracker = _context_manager(monkeypatch, vault_uuid)

    manager._charge_connection_budget(history)

    assert tracker.charged == []


def test_a_failing_context_call_is_still_charged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    import dspy

    manager, tracker = _context_manager(monkeypatch)
    manager.llm_manager.ensure_global_config = lambda: None
    manager.llm_manager.use_task_local = contextlib.nullcontext

    class PaidThenFailed:
        """An adapter fallback that raises after one LM response was paid."""

        def __init__(self, _signature: Any) -> None:
            self.history: List[Dict[str, Any]] = []

        def __call__(self, **_kwargs: Any) -> Any:
            self.history.append(
                {"cost": 0.03, "usage": {}, "model": "azure/gpt-4.1", "response": None}
            )
            raise ValueError("could not parse the response")

    monkeypatch.setattr(dspy, "Predict", PaidThenFailed)
    monkeypatch.setattr(cm, "is_reasoning_lm", lambda _lm: False)

    with pytest.raises(ValueError):
        manager._call_llm_for_context("prompt", "gpt-4.1", 100, 0.0)

    assert tracker.charged == [("conn", pytest.approx(0.03))]


# The indexer endpoints refuse a connection that cannot spend

POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-indexer")


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Any:
    import llm_orchestration_service_api as api_module

    monkeypatch.setattr(
        api_module,
        "get_connection_id_fetcher",
        lambda: SimpleNamespace(fetch_vault_uuid_sync=lambda env: "prod-conn"),
    )
    monkeypatch.setattr(api_module, "_indexing_budget_states", {})
    return api_module


def _set_state(
    monkeypatch: pytest.MonkeyPatch, api: Any, state: BudgetState
) -> List[str]:
    seen: List[str] = []

    def state_of(vault_uuid: str, environment: str) -> BudgetState:
        seen.append(vault_uuid)
        return state

    monkeypatch.setattr(api, "connection_budget_state", state_of)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [BudgetState.OVER_BUDGET, BudgetState.INACTIVE])
async def test_indexer_call_is_refused_with_402(
    monkeypatch: pytest.MonkeyPatch, api: Any, state: BudgetState
) -> None:
    _set_state(monkeypatch, api, state)

    with pytest.raises(HTTPException) as refused:
        await api._require_indexing_budget("testing", "conn", POOL)

    assert refused.value.status_code == 402
    assert refused.value.detail["budget_state"] == state.value


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [BudgetState.OK, BudgetState.UNKNOWN])
async def test_indexer_call_goes_through(
    monkeypatch: pytest.MonkeyPatch, api: Any, state: BudgetState
) -> None:
    _set_state(monkeypatch, api, state)

    await api._require_indexing_budget("testing", "conn", POOL)


@pytest.mark.asyncio
async def test_without_connection_id_the_environment_connection_is_checked(
    monkeypatch: pytest.MonkeyPatch, api: Any
) -> None:
    seen = _set_state(monkeypatch, api, BudgetState.OK)

    await api._require_indexing_budget("production", None, POOL)

    assert seen == ["prod-conn"]


@pytest.mark.asyncio
async def test_lookups_run_on_the_indexer_pool_not_the_default_one(
    monkeypatch: pytest.MonkeyPatch, api: Any
) -> None:
    import threading

    threads: List[str] = []

    def state_of(vault_uuid: str, environment: str) -> BudgetState:
        threads.append(threading.current_thread().name)
        return BudgetState.OK

    monkeypatch.setattr(api, "connection_budget_state", state_of)

    await api._require_indexing_budget("testing", "conn", POOL)

    assert threads and threads[0].startswith("test-indexer")


@pytest.mark.asyncio
async def test_state_is_reused_for_a_while_then_read_again(
    monkeypatch: pytest.MonkeyPatch, api: Any
) -> None:
    seen = _set_state(monkeypatch, api, BudgetState.OK)
    now = [1000.0]
    monkeypatch.setattr(api.time, "monotonic", lambda: now[0])

    await api._require_indexing_budget("testing", "conn", POOL)
    await api._require_indexing_budget("testing", "conn", POOL)
    assert seen == ["conn"]  # one Resql read for both calls

    now[0] += api.INDEXING_BUDGET_STATE_CACHE_SECONDS
    _set_state(monkeypatch, api, BudgetState.OVER_BUDGET)
    with pytest.raises(HTTPException):
        await api._require_indexing_budget("testing", "conn", POOL)


@pytest.mark.asyncio
async def test_budget_check_before_a_run_is_never_cached(
    monkeypatch: pytest.MonkeyPatch, api: Any
) -> None:
    from models.request_models import IndexingBudgetCheckRequest

    seen = _set_state(monkeypatch, api, BudgetState.OK)
    await api._require_indexing_budget("testing", "conn", POOL)

    await api.check_indexing_budget(
        IndexingBudgetCheckRequest(environment="testing", connection_id="conn")
    )

    assert seen == ["conn", "conn"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state, allowed",
    [
        (BudgetState.OK, True),
        (BudgetState.OVER_BUDGET, False),
        (BudgetState.UNKNOWN, False),  # before a run, unknown is not allowed
    ],
)
async def test_budget_check_endpoint(
    monkeypatch: pytest.MonkeyPatch, api: Any, state: BudgetState, allowed: bool
) -> None:
    from models.request_models import IndexingBudgetCheckRequest

    _set_state(monkeypatch, api, state)

    result = await api.check_indexing_budget(
        IndexingBudgetCheckRequest(environment="testing", connection_id="conn")
    )

    assert result == {"allowed": allowed, "budget_state": state.value}


# The indexer stops its whole run on 402


def _client(handler: Any) -> LLMOrchestrationAPIClient:
    config = SimpleNamespace(
        api_timeout=5,
        api_base_url="http://llm-orchestration-service:8100",
        environment="production",
        connection_id="conn",
        max_retries=3,
        retry_delay_base=0,
        context_max_tokens=100,
        embedding_batch_size=10,
        context_batch_size=5,
        max_concurrent_chunks_per_doc=5,
    )
    client = LLMOrchestrationAPIClient(config)  # type: ignore[arg-type]
    client.session = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


@pytest.mark.asyncio
async def test_402_stops_without_retrying_and_stops_later_calls() -> None:
    requests: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        return httpx.Response(402, json={"detail": {"budget_state": "over_budget"}})

    client = _client(handler)

    with pytest.raises(BudgetExceededError):
        await client._generate_context_with_retry("document", "chunk")
    with pytest.raises(BudgetExceededError):
        await client.create_embeddings_batch(["text"])

    assert requests == ["/generate-context"]  # one request, no retries
    assert client.budget_exceeded is True


@pytest.mark.asyncio
async def test_a_document_stops_after_its_first_refused_batch() -> None:
    requests: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        return httpx.Response(402, json={"detail": {"budget_state": "over_budget"}})

    client = _client(handler)  # 5 chunks per batch

    contexts = await client.generate_context_batch("document", ["chunk"] * 12)

    assert len(contexts) == 12
    assert all(isinstance(c, BudgetExceededError) for c in contexts)
    assert len(requests) <= 5  # the later batches are not sent


@pytest.mark.asyncio
async def test_service_enrichment_and_api_tool_indexer_do_not_retry_402() -> None:
    from intent_data_enrichment.api_client import (
        ConnectionBudgetExceededError,
        LLMAPIClient,
    )

    requests: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        return httpx.Response(402)

    client = LLMAPIClient(api_base_url="http://llm.test", retry_delay_base=0)
    client.session = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    with pytest.raises(ConnectionBudgetExceededError, match="over its budget"):
        await client.create_embedding("text")

    assert requests == ["/embeddings"]


@pytest.mark.asyncio
async def test_other_errors_are_still_retried() -> None:
    requests: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        if len(requests) < 3:
            return httpx.Response(500)
        return httpx.Response(200, json={"context": "situated"})

    client = _client(handler)

    assert await client._generate_context_with_retry("document", "chunk") == "situated"
    assert client.budget_exceeded is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response, expected",
    [
        (httpx.Response(200, json={"allowed": True, "budget_state": "ok"}), "ok"),
        (
            httpx.Response(200, json={"allowed": False, "budget_state": "inactive"}),
            "inactive",
        ),
        (httpx.Response(500), "unknown"),
    ],
)
async def test_check_budget(response: httpx.Response, expected: str) -> None:
    client = _client(lambda request: response)

    assert await client.check_budget() == expected
