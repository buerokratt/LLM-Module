"""vault/secret/create reports success only when the credentials are in Vault.

CronManager runs the store script in the background and drops its exit code, so
the orchestration service looks for the request's write_id in Vault instead.
"""

from typing import Any, Callable, Dict, List, Optional

import pytest
from pydantic import ValidationError

from src.llm_orchestrator_config import embedding_manager as em

UUID = "11111111-2222-4333-8444-555555555555"
WRITE_ID = "1766900000000-123"
STORED = {"write_id": WRITE_ID, "api_key": "secret-value"}
STALE = {"write_id": "older-write", "api_key": "old-value"}

AZURE_LLM = f"llm/connections/azure_openai/{UUID}"
AZURE_EMBEDDINGS = f"embeddings/connections/azure_openai/{UUID}"
AWS_LLM = f"llm/connections/aws_bedrock/{UUID}"
AWS_EMBEDDINGS = f"embeddings/connections/aws_bedrock/{UUID}"


class FakeClock:
    """time.monotonic/sleep without waiting."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(em, "time", fake)
    return fake


def manager_reading(read: Callable[[str], Optional[Dict[str, Any]]]) -> Any:
    class FakeVault:
        def get_secret(self, path: str) -> Optional[Dict[str, Any]]:
            return read(path)

    manager = em.EmbeddingManager.__new__(em.EmbeddingManager)
    manager.vault_client = FakeVault()  # type: ignore[assignment]
    return manager


def missing_after_wait(
    vault: Dict[str, Dict[str, Any]],
    llm_platform: str = "azure",
    embedding_platform: Optional[str] = "azure",
) -> List[str]:
    return manager_reading(vault.get).wait_until_secrets_stored(
        UUID, WRITE_ID, llm_platform, embedding_platform
    )


@pytest.mark.parametrize(
    ("llm_platform", "embedding_platform", "paths"),
    [
        ("azure", "azure", [AZURE_LLM, AZURE_EMBEDDINGS]),
        ("aws", "aws", [AWS_LLM, AWS_EMBEDDINGS]),
        ("azure", "aws", [AZURE_LLM, AWS_EMBEDDINGS]),
        ("azure", None, [AZURE_LLM]),
        ("azure", "", [AZURE_LLM]),
        ("azure", "other", [AZURE_LLM]),  # the script skips unsupported ones
    ],
)
def test_stored_secrets_are_found_at_once(
    clock: FakeClock,
    llm_platform: str,
    embedding_platform: Optional[str],
    paths: List[str],
) -> None:
    vault = {path: STORED for path in paths}
    assert missing_after_wait(vault, llm_platform, embedding_platform) == []
    assert clock.now == 0


def test_secret_of_an_earlier_write_does_not_count(clock: FakeClock) -> None:
    """Edit: the old secrets are still there after a failed store."""
    vault = {AZURE_LLM: STALE, AZURE_EMBEDDINGS: STALE}
    assert missing_after_wait(vault) == ["llm", "embeddings"]
    assert clock.now == em.SECRET_STORE_WAIT_SECONDS


def test_secret_without_a_write_id_does_not_count(clock: FakeClock) -> None:
    vault = {AZURE_LLM: {"api_key": "x"}, AZURE_EMBEDDINGS: STORED}
    assert missing_after_wait(vault) == ["llm"]


def test_partial_store_is_reported(clock: FakeClock) -> None:
    assert missing_after_wait({AZURE_LLM: STORED}) == ["embeddings"]


def test_waits_for_the_background_job(clock: FakeClock) -> None:
    def read(path: str) -> Optional[Dict[str, Any]]:
        ready_at = 2 if path == AZURE_LLM else 4
        return STORED if clock.now >= ready_at else None

    missing = manager_reading(read).wait_until_secrets_stored(
        UUID, WRITE_ID, "azure", "azure"
    )
    assert missing == []
    assert clock.now == 4


def test_vault_errors_are_retried_and_then_reported(clock: FakeClock) -> None:
    def failing_until(seconds: float) -> Callable[[str], Dict[str, Any]]:
        def read(_path: str) -> Dict[str, Any]:
            if clock.now < seconds:
                raise ConnectionError("Vault is not available")
            return STORED

        return read

    args = (UUID, WRITE_ID, "azure", "azure")
    assert manager_reading(failing_until(3)).wait_until_secrets_stored(*args) == []
    down = manager_reading(failing_until(float("inf")))
    assert down.wait_until_secrets_stored(*args) == ["llm", "embeddings"]


@pytest.mark.parametrize("missing", [[], ["embeddings"]])
def test_support_reports_only_the_outcome(
    monkeypatch: pytest.MonkeyPatch, missing: List[str]
) -> None:
    from models.request_models import VaultStoreCheckRequest
    from src.vector_indexer import indexer_support

    calls: List[Dict[str, Any]] = []

    class FakeManager:
        def wait_until_secrets_stored(self, **kwargs: Any) -> List[str]:
            calls.append(kwargs)
            return missing

    support = indexer_support.IndexerSupport.__new__(indexer_support.IndexerSupport)
    monkeypatch.setattr(support, "_get_embedding_manager", lambda: FakeManager())

    result = support.verify_secrets_stored(
        VaultStoreCheckRequest(
            vault_uuid=UUID,
            write_id=WRITE_ID,
            llm_platform="azure",
            embedding_platform="aws",
        )
    )

    assert result == {"stored": not missing, "missing": missing}
    assert calls == [
        {
            "vault_uuid": UUID,
            "write_id": WRITE_ID,
            "llm_platform": "azure",
            "embedding_platform": "aws",
        }
    ]


@pytest.mark.parametrize("field", ["vault_uuid", "write_id", "llm_platform"])
def test_request_needs_every_id(field: str) -> None:
    """An empty write_id would match secrets stored without one."""
    from models.request_models import VaultStoreCheckRequest

    values = {"vault_uuid": UUID, "write_id": WRITE_ID, "llm_platform": "azure"}
    with pytest.raises(ValidationError):
        VaultStoreCheckRequest(**{**values, field: ""})  # type: ignore[arg-type]
