"""ConfigurationLoader lists embedding models from the secrets behind Vault UUIDs.

Vault stores embedding secrets under embeddings/connections/{provider}/{uuid},
so the listing returns UUIDs. The model name must come from each secret.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import pytest

from llm_orchestrator_config.config.loader import ConfigurationLoader


class _FakeResolver:
    """Stands in for SecretResolver: Vault UUIDs per provider, a model per UUID."""

    def __init__(
        self,
        uuids: Dict[str, List[str]],
        models: Dict[str, Optional[str]],
    ) -> None:
        self._uuids = uuids
        self._models = models

    def list_available_embedding_models(
        self, provider: str, environment: str
    ) -> List[str]:
        return self._uuids.get(provider, [])

    def get_embedding_secret_for_model(
        self,
        provider: str,
        environment: str,
        model_name: str,
        connection_id: Optional[str] = None,
    ) -> Optional[SimpleNamespace]:
        model = self._models.get(str(connection_id))
        return SimpleNamespace(model=model) if model else None


def _loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resolver: _FakeResolver
) -> ConfigurationLoader:
    config_file = tmp_path / "llm_config.yaml"
    config_file.write_text("llm:\n  vault: {}\n", encoding="utf-8")
    loader = ConfigurationLoader(config_path=str(config_file))
    monkeypatch.setattr(loader, "_initialize_vault_resolver", lambda config: resolver)
    return loader


def test_models_come_from_secrets_not_uuids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolver = _FakeResolver(
        uuids={
            "azure_openai": ["uuid-a", "uuid-b", "uuid-c"],
            "aws_bedrock": ["uuid-d"],
        },
        models={
            "uuid-a": "text-embedding-3-large",
            "uuid-b": "text-embedding-3-large",  # duplicate model, listed once
            "uuid-c": "text-embedding-3-small",
            "uuid-d": "amazon.titan-embed-text-v2:0",
        },
    )

    result = _loader(tmp_path, monkeypatch, resolver).get_available_embedding_models(
        "production"
    )

    assert result == {
        "azure_openai": ["text-embedding-3-large", "text-embedding-3-small"],
        "aws_bedrock": ["amazon.titan-embed-text-v2:0"],
    }


def test_skips_missing_and_non_embedding_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolver = _FakeResolver(
        uuids={"azure_openai": ["uuid-missing", "uuid-chat", "uuid-embed"]},
        models={
            "uuid-missing": None,  # secret could not be read
            "uuid-chat": "gpt-4.1",  # not an embedding model
            "uuid-embed": "text-embedding-3-large",
        },
    )

    result = _loader(tmp_path, monkeypatch, resolver).get_available_embedding_models(
        "production"
    )

    assert result == {"azure_openai": ["text-embedding-3-large"]}


def test_provider_without_connections_is_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolver = _FakeResolver(uuids={}, models={})

    result = _loader(tmp_path, monkeypatch, resolver).get_available_embedding_models(
        "production"
    )

    assert result == {}
