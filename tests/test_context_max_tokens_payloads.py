"""The /generate-context callers send an explicit output cap (max_tokens).

The cap is what the LLM call uses and what the indexer token budget counts, so
each caller must send its own instead of relying on the request default.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from intent_data_enrichment.api_client import LLMAPIClient
from intent_data_enrichment.constants import EnrichmentConstants
from intent_data_enrichment.models import ServiceData
from vector_indexer.api_client import LLMOrchestrationAPIClient
from vector_indexer.config.config_loader import ConfigLoader, VectorIndexerConfig
from vector_indexer.constants import ProcessingConstants


def _session_returning_context() -> MagicMock:
    response = MagicMock()
    response.json.return_value = {"context": "A short context."}
    session = MagicMock()
    session.post = AsyncMock(return_value=response)
    return session


# --- Vector indexer ----------------------------------------------------------


def _write_config(tmp_path: Path, body: str) -> str:
    path = tmp_path / "vector_indexer_config.yaml"
    path.write_text(f"vector_indexer:\n{body}", encoding="utf-8")
    return str(path)


def test_vector_indexer_cap_defaults_to_constant(tmp_path: Path) -> None:
    config = ConfigLoader.load_config(
        _write_config(tmp_path, "  api:\n    timeout: 5\n")
    )

    assert config.context_max_tokens == ProcessingConstants.CONTEXT_MAX_TOKENS


def test_vector_indexer_cap_read_from_yaml(tmp_path: Path) -> None:
    config = ConfigLoader.load_config(
        _write_config(tmp_path, "  context_generation:\n    max_tokens: 123\n")
    )

    assert config.context_max_tokens == 123


def test_shipped_config_sets_vector_indexer_cap() -> None:
    config = ConfigLoader.load_config(
        "src/vector_indexer/config/vector_indexer_config.yaml"
    )

    assert config.context_max_tokens == ProcessingConstants.CONTEXT_MAX_TOKENS


@pytest.mark.asyncio
async def test_vector_indexer_request_sends_cap() -> None:
    client = LLMOrchestrationAPIClient(VectorIndexerConfig(context_max_tokens=123))
    await client.session.aclose()
    client.session = _session_returning_context()

    await client._generate_context_with_retry("document text", "chunk text")

    payload = client.session.post.call_args.kwargs["json"]
    assert payload["max_tokens"] == 123


# --- Intent data enrichment --------------------------------------------------


@pytest.mark.asyncio
async def test_intent_enrichment_request_sends_cap() -> None:
    client = LLMAPIClient(api_base_url="http://llm-service.test")
    client.session = _session_returning_context()

    await client.generate_context(
        ServiceData(
            service_id="svc-holidays",
            name="Public holidays",
            description="Returns public holidays.",
            examples=["When is the next holiday?"],
            entities=["date"],
        )
    )

    payload = client.session.post.call_args.kwargs["json"]
    assert payload["max_tokens"] == EnrichmentConstants.CONTEXT_MAX_TOKENS
