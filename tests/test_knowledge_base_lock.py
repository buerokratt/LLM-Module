"""Tests for the knowledge base embedding model lock (issue #806)."""

from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
import requests

from src import constants_loader
from src.llm_orchestrator_config import knowledge_base_lock as kbl
from src.llm_orchestrator_config.knowledge_base_lock import (
    KnowledgeBaseLockError,
    LockedModel,
    OtherConnection,
    check_embedding_compatibility,
    read_locked_models,
    read_other_connections,
)

TEST_SERVICE_KEY = "unit-test-llm-orchestrator-ruuter-service-key"


@pytest.fixture(autouse=True)
def service_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The orchestrator's Ruuter key, a constants.ini line in the container."""
    monkeypatch.setitem(
        constants_loader._CONSTANTS, "LLM_ORCHESTRATOR_SERVICE_KEY", TEST_SERVICE_KEY
    )


AZURE = LockedModel("azure", "text-embedding-3-large", 3072, 120)
AWS = LockedModel("aws", "amazon.titan-embed-text-v2:0", 1024, 80)


def other(
    platform: str, model: str, environment: str = "production"
) -> OtherConnection:
    return OtherConnection(1, "Prod", environment, platform, model)


# check_embedding_compatibility


def test_empty_knowledge_base_and_no_other_connection_allows_any_approved_model() -> (
    None
):
    result = check_embedding_compatibility(
        "aws", "amazon.titan-embed-text-v2:0", 1024, [], []
    )
    assert result.allowed
    assert result.locked_by is None


def test_same_model_as_knowledge_base_is_allowed() -> None:
    result = check_embedding_compatibility(
        "azure", "text-embedding-3-large", 3072, [AZURE], []
    )
    assert result.allowed
    assert result.locked_by == "knowledge_base"


def test_other_platform_than_knowledge_base_is_blocked_with_reason() -> None:
    result = check_embedding_compatibility(
        "aws", "amazon.titan-embed-text-v2:0", 1024, [AZURE], []
    )
    assert not result.allowed
    assert result.code == "model_mismatch"
    assert result.detail == "different_model"
    assert result.required_model == "text-embedding-3-large"
    assert result.requested_model == "amazon.titan-embed-text-v2:0"
    assert result.locked_by == "knowledge_base"
    assert "text-embedding-3-large (azure, 3072 dimensions)" in (result.reason or "")


def test_azure_deployment_pointing_at_another_model_is_blocked_by_vector_size() -> None:
    # Dropdown says text-embedding-3-large, the deployment is really ada-002 (1536)
    result = check_embedding_compatibility(
        "azure", "text-embedding-3-large", 1536, [AZURE], []
    )
    assert not result.allowed
    assert result.code == "model_mismatch"
    assert result.detail == "wrong_deployment"
    assert result.required_model == "text-embedding-3-large"
    assert result.detected_vector_dimensions == 1536
    assert "1536" in (result.reason or "")


def test_wrong_vector_size_is_blocked_even_when_knowledge_base_is_empty() -> None:
    result = check_embedding_compatibility(
        "azure", "text-embedding-3-large", 1536, [], []
    )
    assert not result.allowed


def test_unapproved_model_is_blocked() -> None:
    result = check_embedding_compatibility(
        "azure", "text-embedding-ada-002", None, [], []
    )
    assert not result.allowed
    assert result.required_model == "text-embedding-3-large"


def test_unsupported_platform_is_blocked() -> None:
    result = check_embedding_compatibility(
        "openai", "text-embedding-3-large", None, [], []
    )
    assert not result.allowed


def test_empty_knowledge_base_requires_same_model_as_other_connection() -> None:
    result = check_embedding_compatibility(
        "aws",
        "amazon.titan-embed-text-v2:0",
        1024,
        [],
        [other("azure", "text-embedding-3-large")],
    )
    assert not result.allowed
    assert result.locked_by == "connection"
    assert result.required_model == "text-embedding-3-large"
    assert "'Prod'" in (result.reason or "")


def test_empty_knowledge_base_same_model_as_other_connection_is_allowed() -> None:
    result = check_embedding_compatibility(
        "azure",
        "text-embedding-3-large",
        3072,
        [],
        [other("azure", "text-embedding-3-large")],
    )
    assert result.allowed


def test_knowledge_base_wins_over_other_connections() -> None:
    # A legacy mismatching connection must not block a connection that matches the knowledge base
    result = check_embedding_compatibility(
        "azure",
        "text-embedding-3-large",
        3072,
        [AZURE],
        [other("aws", "amazon.titan-embed-text-v2:0")],
    )
    assert result.allowed


def test_both_platforms_filled_allows_either() -> None:
    # Setups that indexed on both platforms before the lock keep working
    assert check_embedding_compatibility(
        "azure", "text-embedding-3-large", 3072, [AZURE, AWS], []
    ).allowed
    assert check_embedding_compatibility(
        "aws", "amazon.titan-embed-text-v2:0", 1024, [AZURE, AWS], []
    ).allowed


def test_declared_check_without_test_embedding() -> None:
    # Ruuter's backstop has no credentials, so no vector size
    result = check_embedding_compatibility(
        "azure", "text-embedding-3-large", None, [AZURE], []
    )
    assert result.allowed
    assert result.detected_vector_dimensions is None


# Issue #588: production may change the embedding model; the knowledge base is
# then re-indexed. Testing connections keep the strict lock.


@pytest.mark.parametrize(
    "platform, model, dims, locked",
    [
        ("aws", "amazon.titan-embed-text-v2:0", 1024, AZURE),  # Azure -> AWS
        ("azure", "text-embedding-3-large", 3072, AWS),  # AWS -> Azure
    ],
)
def test_production_with_other_model_is_allowed_and_requires_reindex(
    platform: str, model: str, dims: int, locked: LockedModel
) -> None:
    result = check_embedding_compatibility(
        platform, model, dims, [locked], [], environment="production"
    )
    assert result.allowed
    assert result.reindex_required
    assert result.locked_by == "knowledge_base"
    assert result.required_model == model
    assert locked.embedding_model in (result.reason or "")
    assert "re-indexed" in (result.reason or "")


def test_testing_with_other_model_is_still_blocked() -> None:
    result = check_embedding_compatibility(
        "aws", "amazon.titan-embed-text-v2:0", 1024, [AZURE], [], environment="testing"
    )
    assert not result.allowed
    assert not result.reindex_required
    assert result.required_model == "text-embedding-3-large"


def test_missing_environment_uses_the_strict_testing_rules() -> None:
    result = check_embedding_compatibility(
        "aws", "amazon.titan-embed-text-v2:0", 1024, [AZURE], []
    )
    assert not result.allowed
    assert not result.reindex_required


def test_production_with_same_model_needs_no_reindex() -> None:
    result = check_embedding_compatibility(
        "azure", "text-embedding-3-large", 3072, [AZURE], [], environment="production"
    )
    assert result.allowed
    assert not result.reindex_required


def test_production_switch_reports_the_test_connection_that_no_longer_matches() -> None:
    result = check_embedding_compatibility(
        "aws",
        "amazon.titan-embed-text-v2:0",
        1024,
        [AZURE],
        [other("azure", "text-embedding-3-large", environment="testing")],
        environment="production",
    )
    assert result.allowed and result.reindex_required
    assert [c["environment"] for c in result.mismatched_connections] == ["testing"]


def test_production_mid_reindex_keeps_requiring_reindex() -> None:
    # An interrupted Azure -> AWS re-index: both collections hold embeddings.
    result = check_embedding_compatibility(
        "aws",
        "amazon.titan-embed-text-v2:0",
        1024,
        [AZURE, AWS],
        [],
        environment="production",
    )
    assert result.allowed
    assert result.reindex_required


def test_testing_on_old_model_keeps_working_until_the_reindex_finishes() -> None:
    result = check_embedding_compatibility(
        "azure",
        "text-embedding-3-large",
        3072,
        [AZURE, AWS],
        [],
        environment="testing",
    )
    assert result.allowed
    assert not result.reindex_required


def test_production_still_needs_an_approved_model_and_the_right_deployment() -> None:
    assert not check_embedding_compatibility(
        "azure", "text-embedding-ada-002", None, [AWS], [], environment="production"
    ).allowed
    wrong_deployment = check_embedding_compatibility(
        "azure", "text-embedding-3-large", 1536, [AWS], [], environment="production"
    )
    assert not wrong_deployment.allowed
    assert wrong_deployment.detail == "wrong_deployment"


def test_production_wins_over_test_connection_when_knowledge_base_is_empty() -> None:
    result = check_embedding_compatibility(
        "aws",
        "amazon.titan-embed-text-v2:0",
        1024,
        [],
        [other("azure", "text-embedding-3-large", environment="testing")],
        environment="production",
    )
    assert result.allowed
    assert not result.reindex_required  # nothing indexed yet
    assert len(result.mismatched_connections) == 1


def test_testing_must_match_production_when_knowledge_base_is_empty() -> None:
    result = check_embedding_compatibility(
        "aws",
        "amazon.titan-embed-text-v2:0",
        1024,
        [],
        [other("azure", "text-embedding-3-large")],
        environment="testing",
    )
    assert not result.allowed
    assert result.locked_by == "connection"


@pytest.mark.parametrize(
    "platform, locked, expected",
    [
        ("azure", [], False),
        ("azure", [AZURE], False),
        ("aws", [AZURE], True),
        ("azure", [AZURE, AWS], True),
        ("aws", [AWS], False),
    ],
)
def test_reindex_required_for(
    platform: str, locked: List[LockedModel], expected: bool
) -> None:
    assert kbl.reindex_required_for(platform, locked) is expected


# read_locked_models / read_other_connections (HTTP faked)


class FakeResponse:
    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> Any:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def fake_post(routes: Dict[str, FakeResponse]):
    def post(
        url: str,
        json: Optional[Dict[str, Any]] = None,
        timeout: float = 0,
        headers: Optional[Dict[str, str]] = None,
    ) -> FakeResponse:
        for suffix, response in routes.items():
            if url.endswith(suffix):
                return response
        raise AssertionError(f"unexpected URL {url}")

    return post


def test_read_locked_models_from_filled_collection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        kbl.requests,
        "post",
        fake_post(
            {
                "contextual_chunks_azure/points/count": FakeResponse(
                    200, {"result": {"count": 4}}
                ),
                "contextual_chunks_azure/points/scroll": FakeResponse(
                    200,
                    {
                        "result": {
                            "points": [
                                {
                                    "payload": {
                                        "embedding_model": "azure_openai/text-embedding-3-large",
                                        "vector_dimensions": 3072,
                                    }
                                }
                            ]
                        }
                    },
                ),
                "contextual_chunks_aws/points/count": FakeResponse(404, {}),
            }
        ),
    )
    locked = read_locked_models("http://qdrant:6333")
    # The provider prefix the indexer stores is dropped for display
    assert locked == [LockedModel("azure", "text-embedding-3-large", 3072, 4)]


def test_read_locked_models_empty_knowledge_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        kbl.requests,
        "post",
        fake_post(
            {
                "contextual_chunks_azure/points/count": FakeResponse(
                    200, {"result": {"count": 0}}
                ),
                "contextual_chunks_aws/points/count": FakeResponse(404, {}),
            }
        ),
    )
    assert read_locked_models("http://qdrant:6333") == []


def test_read_locked_models_qdrant_down_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def down(*_args: Any, **_kwargs: Any) -> FakeResponse:
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(kbl.requests, "post", down)
    with pytest.raises(KnowledgeBaseLockError):
        read_locked_models("http://qdrant:6333")


ACTIVE_CONNECTIONS_URL = (
    "http://ruuter-private:8088/rag-search/internal/llm-connections/active"
)


def _connection_row(
    conn_id: int, environment: str, platform: str, model: str
) -> Dict[str, Any]:
    """A row as get-active-llm-connections returns it (camelCase via Resql)."""
    return {
        "id": conn_id,
        "vaultUuid": f"uuid-{conn_id}",
        "connectionName": f"c{conn_id}",
        "environment": environment,
        "embeddingPlatform": platform,
        "embeddingModel": model,
    }


PRODUCTION_ROW = _connection_row(7, "production", "azure", "text-embedding-3-large")
TESTING_ROW = _connection_row(8, "testing", "aws", "amazon.titan-embed-text-v2:0")


class NotJsonResponse(FakeResponse):
    """A 200 whose body is not JSON (e.g. a proxy's HTML error page)."""

    def json(self) -> Any:
        # requests raises requests.JSONDecodeError, a ValueError subclass
        raise ValueError("Expecting value: line 1 column 1 (char 0)")


def test_read_other_connections_excludes_the_edited_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: List[str] = []
    sent_headers: List[Dict[str, str]] = []
    # Testing first in the answer: production still comes first in the result
    answer = FakeResponse(200, {"response": [TESTING_ROW, PRODUCTION_ROW]})

    def post(url: str, **kwargs: Any) -> FakeResponse:
        called.append(url)
        sent_headers.append(kwargs.get("headers") or {})
        return answer

    monkeypatch.setattr(kbl.requests, "post", post)
    assert [
        (o.connection_id, o.environment, o.platform)
        for o in read_other_connections(ACTIVE_CONNECTIONS_URL)
    ] == [(7, "production", "azure"), (8, "testing", "aws")]

    others = read_other_connections(ACTIVE_CONNECTIONS_URL, exclude_connection_id=8)
    assert [(o.connection_id, o.environment, o.platform) for o in others] == [
        (7, "production", "azure")
    ]
    # Read through Ruuter, one call each time, never from Resql directly
    assert called == [ACTIVE_CONNECTIONS_URL, ACTIVE_CONNECTIONS_URL]
    # With this service's key in the header internal/.guard checks
    assert sent_headers == [{"x-ruuter-service-key": TEST_SERVICE_KEY}] * 2


def test_read_other_connections_without_service_key_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing key is an error, never a call without one."""
    monkeypatch.delitem(constants_loader._CONSTANTS, "LLM_ORCHESTRATOR_SERVICE_KEY")
    called: List[str] = []

    def post(url: str, **_kwargs: Any) -> FakeResponse:
        called.append(url)
        return FakeResponse(200, {"response": []})

    monkeypatch.setattr(kbl.requests, "post", post)
    monkeypatch.setattr(kbl.logger, "error", lambda _message: None)
    with pytest.raises(KnowledgeBaseLockError, match="LLM_ORCHESTRATOR_SERVICE_KEY"):
        read_other_connections(ACTIVE_CONNECTIONS_URL)
    assert called == []


def test_read_other_connections_refused_key_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ruuter refusing the key (internal/.guard: 401) is an error, not "none"."""
    logged: List[str] = []
    monkeypatch.setattr(
        kbl.requests,
        "post",
        fake_post({"llm-connections/active": FakeResponse(401, "unauthorized")}),
    )
    monkeypatch.setattr(kbl.logger, "error", logged.append)
    with pytest.raises(KnowledgeBaseLockError, match="401"):
        read_other_connections(ACTIVE_CONNECTIONS_URL)
    # The key itself is never logged
    assert TEST_SERVICE_KEY not in logged[0]


def test_read_other_connections_without_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        kbl.requests,
        "post",
        fake_post({"llm-connections/active": FakeResponse(200, {"response": []})}),
    )
    assert read_other_connections(ACTIVE_CONNECTIONS_URL) == []


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(500, {"response": {"error": "CONNECTION_LOOKUP_FAILED"}}),
        FakeResponse(500, None),  # Resql unreachable: Ruuter's empty 500
        NotJsonResponse(200, None),
        FakeResponse(200, {"response": "Internal Server Error"}),
        FakeResponse(200, {"response": None}),
        # A row that cannot be read must not pass as "no other connection"
        FakeResponse(200, {"response": ["garbage"]}),
        FakeResponse(200, {"response": [{**PRODUCTION_ROW, "id": None}]}),
        FakeResponse(200, {"response": [{**PRODUCTION_ROW, "Id": 7, "id": None}]}),
        FakeResponse(200, {"response": [{**PRODUCTION_ROW, "environment": None}]}),
        FakeResponse(200, {"response": [PRODUCTION_ROW, PRODUCTION_ROW]}),
    ],
)
def test_read_other_connections_unreadable_raises(
    monkeypatch: pytest.MonkeyPatch, response: FakeResponse
) -> None:
    monkeypatch.setattr(
        kbl.requests, "post", fake_post({"llm-connections/active": response})
    )
    with pytest.raises(KnowledgeBaseLockError):
        read_other_connections(ACTIVE_CONNECTIONS_URL)


def test_read_other_connections_ruuter_unreachable_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def down(*_args: Any, **_kwargs: Any) -> FakeResponse:
        raise requests.ConnectionError("Name or service not known")

    logged: List[str] = []
    monkeypatch.setattr(kbl.requests, "post", down)
    monkeypatch.setattr(kbl.logger, "error", logged.append)
    with pytest.raises(KnowledgeBaseLockError, match="Name or service"):
        read_other_connections(ACTIVE_CONNECTIONS_URL)
    # The reason is logged, since the endpoints log only the exception type
    assert len(logged) == 1
    assert "ConnectionError: Name or service not known" in logged[0]
    assert ACTIVE_CONNECTIONS_URL in logged[0]


def test_indexer_support_reads_connections_through_ruuter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The embedding check and /knowledge-base/status ask Ruuter, not Resql."""
    from models.request_models import EmbeddingLockCheckRequest
    from src.llm_orchestrator_config.llm_ochestrator_constants import (
        RAG_SEARCH_RUUTER_PRIVATE,
        RUUTER_ACTIVE_CONNECTIONS_ENDPOINT,
    )
    from src.vector_indexer import indexer_support

    # A service-to-service route: Ruuter private's key-guarded internal/
    assert RUUTER_ACTIVE_CONNECTIONS_ENDPOINT == (
        f"{RAG_SEARCH_RUUTER_PRIVATE}/internal/llm-connections/active"
    )
    urls: List[str] = []

    def read_others(url: str, exclude: Optional[int] = None) -> List[OtherConnection]:
        urls.append(url)
        return []

    monkeypatch.setattr(kbl, "read_locked_models", lambda url: [AZURE])
    monkeypatch.setattr(kbl, "read_other_connections", read_others)
    support = indexer_support.IndexerSupport.__new__(indexer_support.IndexerSupport)

    support.get_knowledge_base_status()
    support.check_embedding_lock(
        EmbeddingLockCheckRequest(
            embedding_platform="azure", embedding_model="text-embedding-3-large"
        )
    )

    assert urls == [RUUTER_ACTIVE_CONNECTIONS_ENDPOINT] * 2


# EmbeddingManager.measure_test_embedding (secret stored asynchronously)


class LookupNotReadyError(Exception):
    """Stands in for the loader's ConfigurationError, which is imported under
    another module path and so is a different class than the manager's."""


def test_test_embedding_waits_for_a_secret_that_is_still_being_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from src.llm_orchestrator_config import embedding_manager as em

    calls = {"resolve": 0}

    class FakeLoader:
        def resolve_embedding_model(self, environment: str, connection_id: str):
            calls["resolve"] += 1
            if calls["resolve"] < 3:  # CronManager has not written it yet
                raise LookupNotReadyError("No embedding models available")
            return "azure_openai", "text-embedding-3-large"

        def get_embedding_provider_config(self, *args: Any) -> Dict[str, Any]:
            return {"endpoint": "https://x.openai.azure.com/", "deployment_name": "d"}

    manager = em.EmbeddingManager.__new__(em.EmbeddingManager)
    manager.config_loader = FakeLoader()
    monkeypatch.setattr(em.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        manager,
        "_create_dspy_embedder",
        lambda config, caching=True: lambda texts: np.zeros((1, 3072)),
    )

    measured = manager.measure_test_embedding("temp-id", wait_seconds=30)

    assert calls["resolve"] == 3
    assert measured["vector_dimensions"] == 3072


# Saved API keys are never sent to a new host (review finding H1)

SAVED_ENDPOINT = (
    "https://res.openai.azure.com/openai/deployments/text-embedding-3-large/"
    "embeddings?api-version=2023-05-15"
)


def _manager_with_saved_key(monkeypatch: pytest.MonkeyPatch) -> Any:
    import numpy as np

    from src.llm_orchestrator_config import embedding_manager as em

    class FakeLoader:
        def resolve_embedding_model(self, environment: str, connection_id: str):
            return "azure_openai", "text-embedding-3-large"

        def get_embedding_provider_config(self, *args: Any) -> Dict[str, Any]:
            return {
                "endpoint": SAVED_ENDPOINT,
                "deployment_name": "text-embedding-3-large",
                "api_key": "saved-key",
            }

    manager = em.EmbeddingManager.__new__(em.EmbeddingManager)
    manager.config_loader = FakeLoader()
    manager.used_configs = []

    def create_embedder(config: Dict[str, Any], caching: bool = True):
        manager.used_configs.append(dict(config))
        return lambda texts: np.zeros((1, 3072))

    monkeypatch.setattr(manager, "_create_dspy_embedder", create_embedder)
    return manager


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://evil.example/azure/embeddings",  # attacker's host
        "https://res.openai.azure.com.evil.example/",  # look-alike host
        "https://10.0.0.5/azure",  # internal address
        "http://res.openai.azure.com/openai/deployments/x/embeddings",  # not https
        "https://res.openai.azure.com:8443/",  # another port
    ],
)
def test_saved_key_is_never_sent_to_another_endpoint_host(
    monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    manager = _manager_with_saved_key(monkeypatch)

    with pytest.raises(Exception) as raised:
        manager.measure_test_embedding(
            "saved-connection", overrides={"endpoint": endpoint}
        )

    assert getattr(raised.value, "detail", None) == "endpoint_host_changed"
    assert manager.used_configs == []  # no request was built with the key


def test_new_deployment_on_the_saved_host_is_still_tested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _manager_with_saved_key(monkeypatch)
    other_deployment = SAVED_ENDPOINT.replace("text-embedding-3-large/", "other/")

    measured = manager.measure_test_embedding(
        "saved-connection",
        overrides={"endpoint": other_deployment, "deployment_name": "other"},
    )

    assert measured["vector_dimensions"] == 3072
    assert manager.used_configs[0]["endpoint"] == other_deployment
    assert manager.used_configs[0]["deployment_name"] == "other"


def test_check_reports_a_changed_endpoint_host_so_the_key_is_asked_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.llm_orchestrator_config.embedding_manager import EndpointHostChangedError
    from models.request_models import EmbeddingLockCheckRequest
    from src.vector_indexer import indexer_support

    support = indexer_support.IndexerSupport.__new__(indexer_support.IndexerSupport)
    manager = SimpleNamespace(
        measure_test_embedding=lambda *a, **k: (_ for _ in ()).throw(
            EndpointHostChangedError("another host")
        )
    )
    monkeypatch.setattr(support, "_get_embedding_manager", lambda: manager)
    monkeypatch.setattr(kbl, "read_locked_models", lambda url: [AZURE])
    monkeypatch.setattr(kbl, "read_other_connections", lambda url, exclude=None: [])

    result = support.check_embedding_lock(
        EmbeddingLockCheckRequest(
            embedding_platform="azure",
            embedding_model="text-embedding-3-large",
            existing_vault_uuid="saved-connection",
            embedding_target_uri="https://evil.example/azure",
        )
    )

    assert result["allowed"] is False
    assert result["code"] == "test_embedding_failed"
    assert result["detail"] == "endpoint_host_changed"
