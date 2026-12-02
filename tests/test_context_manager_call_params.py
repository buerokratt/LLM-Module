"""Unit tests for ContextGenerationManager._call_llm_for_context parameters.

The indexer token budget estimates each /generate-context call with the
request's max_tokens, and Azure reserves prompt + max_tokens against the TPM
quota. The request's max_tokens and temperature must therefore reach the LLM
call, except for reasoning models, whose limits are fixed when the LM is built.

The LMs are real DSPy LMs built by AzureOpenAIProvider; only litellm.completion
is replaced, so the assertions cover what would be sent to Azure.
"""

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List
from unittest.mock import MagicMock, patch

import dspy
import litellm
import pytest

from llm_orchestrator_config.config.schema import AzureOpenAIConfig
from llm_orchestrator_config.providers.azure_openai import AzureOpenAIProvider
from src.llm_orchestrator_config.context_manager import ContextGenerationManager

PROMPT = "<document>doc</document>\n\nSituate this chunk."
CONTEXT = "A short context."


def _azure_lm(model: str, deployment_name: str) -> dspy.LM:
    """Build the DSPy LM the provider would build for a connection."""
    provider = AzureOpenAIProvider(
        AzureOpenAIConfig(
            enabled=True,
            model=model,
            endpoint="https://example.openai.azure.com",
            api_key="test-key",
            deployment_name=deployment_name,
            max_tokens=13107,
            temperature=0.6,
        ).to_dict()
    )
    provider.initialize()
    lm = provider.get_dspy_client()
    # A cached response would skip litellm.completion and the assertions.
    lm.cache = False
    return lm


@pytest.fixture
def chat_lm() -> dspy.LM:
    return _azure_lm("gpt-4.1", "bk-chat")


@pytest.fixture
def reasoning_lm() -> dspy.LM:
    return _azure_lm("gpt-5.4", "bk-reasoning")


def _manager(task_lm: dspy.LM) -> ContextGenerationManager:
    """Manager whose use_task_local() activates task_lm, like LLMManager does."""

    @contextmanager
    def use_task_local(*_: Any, **__: Any) -> Iterator[None]:
        with dspy.context(lm=task_lm):
            yield

    llm_manager = MagicMock()
    llm_manager.use_task_local.side_effect = use_task_local
    return ContextGenerationManager(llm_manager)


def _model_response(finish_reason: str = "stop") -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model="gpt-4.1",
        choices=[
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {
                    "role": "assistant",
                    "content": f"[[ ## context ## ]]\n{CONTEXT}\n\n[[ ## completed ## ]]",
                },
            }
        ],
        usage={"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
    )


def _run(
    task_lm: dspy.LM,
    default_lm: dspy.LM,
    finish_reason: str = "stop",
) -> List[Dict[str, Any]]:
    """Call _call_llm_for_context with task_lm as the connection's LM and
    default_lm as the process default; return the litellm.completion kwargs."""
    calls: List[Dict[str, Any]] = []

    def completion(**kwargs: Any) -> litellm.ModelResponse:
        calls.append(kwargs)
        return _model_response(finish_reason)

    with (
        patch("dspy.clients.lm.litellm.completion", side_effect=completion),
        dspy.context(lm=default_lm),
    ):
        response = _manager(task_lm)._call_llm_for_context(
            prompt=PROMPT, model="gpt-4.1", max_tokens=300, temperature=0.1
        )

    assert response.content == CONTEXT
    return calls


def test_request_limits_reach_azure(chat_lm, reasoning_lm) -> None:
    # The process default is a reasoning LM, so reading it instead of the
    # connection's LM would skip the override and fail this test.
    calls = _run(task_lm=chat_lm, default_lm=reasoning_lm)

    assert len(calls) == 1
    assert calls[0]["model"] == chat_lm.model
    assert calls[0]["max_tokens"] == 300
    assert calls[0]["temperature"] == 0.1
    assert any(PROMPT in message["content"] for message in calls[0]["messages"])


def test_reasoning_model_keeps_build_time_limits(chat_lm, reasoning_lm) -> None:
    # The process default is a chat LM, so reading it instead of the
    # connection's LM would apply the override and fail this test.
    calls = _run(task_lm=reasoning_lm, default_lm=chat_lm)

    assert len(calls) == 1
    assert calls[0]["model"] == reasoning_lm.model
    assert calls[0]["temperature"] == 1.0
    sent_cap = calls[0].get("max_completion_tokens", calls[0].get("max_tokens"))
    assert sent_cap >= 16000


def test_truncated_context_is_logged(chat_lm, reasoning_lm) -> None:
    with patch("src.llm_orchestrator_config.context_manager.logger") as logger:
        _run(task_lm=chat_lm, default_lm=reasoning_lm, finish_reason="length")

    logger.warning.assert_called_once()
    assert "max_tokens (300)" in logger.warning.call_args.args[0]


def test_complete_context_is_not_logged_as_truncated(chat_lm, reasoning_lm) -> None:
    with patch("src.llm_orchestrator_config.context_manager.logger") as logger:
        _run(task_lm=chat_lm, default_lm=reasoning_lm)

    logger.warning.assert_not_called()
