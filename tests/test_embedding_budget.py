"""Embedding costs count against the connection's budget, like its LLM costs.

A connection has one monthly budget with warn/stop thresholds for both its LLM
and its embedding model. These tests cover pricing the embedding calls and
charging them: with the request's own budget update inside a request, and
right away outside one (the indexers' /embeddings calls).
"""

import asyncio
import json
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest
from litellm.cost_calculator import cost_per_token

from src.llm_orchestrator_config import embedding_manager as em
from src.orchestration import cost_budget
from src.utils import embedding_usage
from src.utils.embedding_usage import (
    embedding_usage_scope,
    record_embedding_usage,
    take_request_embedding_usage,
)


class FakeBudgetTracker:
    def __init__(self) -> None:
        self.charged: List[Tuple[str, float]] = []
        self.request_updates: List[Tuple[Optional[str], Dict[str, Any]]] = []

    def update_budget(self, vault_uuid: str, usage_cost: float) -> Dict[str, Any]:
        self.charged.append((vault_uuid, usage_cost))
        return {"success": True, "budget_exceeded": False}

    def update_budget_from_costs(
        self, vault_uuid: Optional[str], costs_metric: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        self.request_updates.append((vault_uuid, costs_metric))
        return {"success": True, "budget_exceeded": False}


class FakeCache:
    """Stands in for dspy.cache, so tests do not touch the on-disk cache."""

    def __init__(self) -> None:
        self.entries: Dict[str, Any] = {}

    @staticmethod
    def _key(request: Dict[str, Any], ignored: List[str]) -> str:
        kept = {k: v for k, v in request.items() if k not in ignored}
        return json.dumps(kept, sort_keys=True)

    def get(self, request: Dict[str, Any], ignored: List[str]) -> Any:
        return self.entries.get(self._key(request, ignored))

    def put(self, request: Dict[str, Any], value: Any, ignored: List[str]) -> None:
        self.entries[self._key(request, ignored)] = value


@pytest.fixture
def tracker(monkeypatch: pytest.MonkeyPatch) -> FakeBudgetTracker:
    fake = FakeBudgetTracker()
    monkeypatch.setattr(embedding_usage, "get_budget_tracker", lambda: fake)
    monkeypatch.setattr(cost_budget, "get_budget_tracker", lambda: fake)
    return fake


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> List[List[str]]:
    """Fake litellm.embedding: 3-dim vectors, 10 billed tokens per text."""
    calls: List[List[str]] = []

    def embedding(model: str, input: List[str], **kwargs: Any) -> Any:
        calls.append(list(input))
        return SimpleNamespace(
            data=[{"embedding": [0.1, 0.2, 0.3]} for _ in input],
            usage=SimpleNamespace(prompt_tokens=10 * len(input)),
        )

    monkeypatch.setattr(em.litellm, "embedding", embedding)
    monkeypatch.setattr(em.dspy, "cache", FakeCache())
    return calls


def _manager() -> em.EmbeddingManager:
    class FakeLoader:
        def resolve_embedding_model(self, environment: str, connection_id: str):
            return "azure_openai", "text-embedding-3-large"

        def get_embedding_provider_config(self, *args: Any) -> Dict[str, Any]:
            return {
                "endpoint": "https://res.openai.azure.com/",
                "deployment_name": "client-chosen-name",
                "api_key": "key",
                "api_version": "2024-02-01",
            }

    manager = em.EmbeddingManager.__new__(em.EmbeddingManager)
    manager.config_loader = FakeLoader()
    manager.embedders = {}
    manager._log_embedding_failure = lambda *args, **kwargs: None
    return manager


def _price(tokens: int) -> float:
    input_cost, _ = cost_per_token(
        model="azure/text-embedding-3-large",
        prompt_tokens=tokens,
        completion_tokens=0,
        call_type="embedding",
    )
    return float(input_cost)


# Pricing the provider call


def test_embedding_call_is_charged_at_the_model_price_not_the_deployment_name(
    tracker: FakeBudgetTracker, provider: List[List[str]]
) -> None:
    result = _manager().create_embeddings(
        ["a", "b"], environment="production", connection_id="conn-a"
    )

    assert len(result["embeddings"]) == 2
    assert tracker.charged == [("conn-a", pytest.approx(_price(20)))]


def test_cached_embeddings_are_not_charged_again(
    tracker: FakeBudgetTracker, provider: List[List[str]]
) -> None:
    manager = _manager()
    manager.create_embeddings(["same"], connection_id="conn-a")
    manager.create_embeddings(["same"], connection_id="conn-a")

    assert len(provider) == 1  # second call served from cache
    assert len(tracker.charged) == 1


def test_another_endpoint_does_not_get_cached_vectors(
    tracker: FakeBudgetTracker, provider: List[List[str]]
) -> None:
    # Same deployment name on two Azure resources may be two different models.
    def embed(endpoint: str) -> None:
        em._embed_batch(
            "azure/same-name", ["text"], True, {"api_base": endpoint, "api_key": "k"}
        )

    embed("https://one.openai.azure.com/")
    embed("https://two.openai.azure.com/")

    assert len(provider) == 2


def test_a_response_without_usage_is_charged_on_an_estimate(
    monkeypatch: pytest.MonkeyPatch, tracker: FakeBudgetTracker
) -> None:
    monkeypatch.setattr(em.dspy, "cache", FakeCache())
    monkeypatch.setattr(
        em.litellm,
        "embedding",
        lambda model, input, **kwargs: SimpleNamespace(
            data=[{"embedding": [0.0]} for _ in input], usage=None
        ),
    )

    _manager().create_embeddings(["x" * 400], connection_id="conn-a")

    assert tracker.charged == [("conn-a", pytest.approx(_price(100)))]


def test_production_embeddings_are_charged_to_the_resolved_connection(
    monkeypatch: pytest.MonkeyPatch,
    tracker: FakeBudgetTracker,
    provider: List[List[str]],
) -> None:
    from src.utils import connection_id_fetcher

    fetcher = SimpleNamespace(fetch_vault_uuid_sync=lambda environment: "prod-conn")
    monkeypatch.setattr(
        connection_id_fetcher, "get_connection_id_fetcher", lambda: fetcher
    )

    _manager().create_embeddings(["q"], environment="production")

    assert [vault_uuid for vault_uuid, _ in tracker.charged] == ["prod-conn"]


# Charging within a request


def test_request_embeddings_join_the_request_budget_update(
    tracker: FakeBudgetTracker,
) -> None:
    llm_costs = {"response_generator": {"total_cost": 0.01}}

    with embedding_usage_scope():
        record_embedding_usage("conn-a", 0.002, 100)
        record_embedding_usage("conn-a", 0.001, 50)
        cost_budget.update_connection_budget("conn-a", llm_costs)

    assert tracker.charged == []  # nothing charged separately
    [(vault_uuid, charged_costs)] = tracker.request_updates
    assert vault_uuid == "conn-a"
    assert charged_costs["response_generator"] == {"total_cost": 0.01}
    assert charged_costs["embeddings"]["total_cost"] == pytest.approx(0.003)
    assert charged_costs["embeddings"]["num_calls"] == 2
    assert "embeddings" not in llm_costs  # the caller's dict is left alone


def test_embeddings_the_request_update_did_not_take_are_charged_at_scope_end(
    tracker: FakeBudgetTracker,
) -> None:
    with embedding_usage_scope():
        record_embedding_usage("conn-a", 0.002, 100)
        record_embedding_usage("other-conn", 0.004, 200)
        cost_budget.update_connection_budget("conn-a", {})

    assert tracker.charged == [("other-conn", 0.004)]


def test_a_request_that_skips_its_budget_update_still_pays_for_embeddings(
    tracker: FakeBudgetTracker,
) -> None:
    with embedding_usage_scope():
        record_embedding_usage("conn-a", 0.002, 100)

    assert tracker.charged == [("conn-a", 0.002)]


def test_embeddings_made_on_worker_threads_belong_to_the_request(
    tracker: FakeBudgetTracker,
) -> None:
    async def request() -> Optional[Dict[str, Any]]:
        with embedding_usage_scope():
            await asyncio.to_thread(record_embedding_usage, "conn-a", 0.002, 100)
            return take_request_embedding_usage("conn-a")

    usage = asyncio.run(request())

    assert usage is not None and usage["total_cost"] == pytest.approx(0.002)
    assert tracker.charged == []


def test_outside_a_request_embeddings_are_charged_right_away(
    tracker: FakeBudgetTracker,
) -> None:
    record_embedding_usage("conn-a", 0.002, 100)

    assert tracker.charged == [("conn-a", 0.002)]
    assert take_request_embedding_usage("conn-a") is None


@pytest.mark.parametrize("vault_uuid, cost", [(None, 0.002), ("conn-a", 0.0)])
def test_nothing_is_charged_without_a_connection_or_a_cost(
    tracker: FakeBudgetTracker, vault_uuid: Optional[str], cost: float
) -> None:
    record_embedding_usage(vault_uuid, cost, 100)

    assert tracker.charged == []
