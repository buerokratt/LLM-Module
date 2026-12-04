"""The classifier streaming path hands its managed StreamContext to the workflows.

The RAG workflow (also reached as a fallback from the context and service layers)
counts tokens, enforces the per-stream token limit and registers its generator on
``context["stream_ctx"]``. Without it, it built a throwaway context, so the
managed stream always logged ``0 tokens``.
"""

from typing import Any, AsyncIterator, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.llm_orchestration_service import LLMOrchestrationService
from src.tool_classifier import WorkflowType
from src.utils.stream_manager import StreamContext


def _make_service(workflow_body: Any) -> LLMOrchestrationService:
    """A service with __init__ bypassed whose classifier routes to ``workflow_body``."""
    svc: LLMOrchestrationService = object.__new__(LLMOrchestrationService)
    svc.conversation_history_store = None
    svc._preamble = MagicMock()
    svc._preamble.run_early.return_value = ("en", None)
    svc._preamble.run_late.return_value = None
    svc._initialize_service_components = MagicMock(
        return_value={"guardrails_adapter": None, "llm_manager": MagicMock()}
    )
    svc.log_costs = MagicMock()
    svc._update_connection_budget = MagicMock()

    classification = MagicMock()
    classification.workflow = WorkflowType.CONTEXT
    classification.confidence = 1.0
    classification.metadata = {}

    async def route_to_workflow(**kwargs: Any) -> AsyncIterator[str]:
        return workflow_body(kwargs["classification"].metadata)

    svc.tool_classifier = MagicMock()
    svc.tool_classifier.classify = AsyncMock(return_value=classification)
    svc.tool_classifier.route_to_workflow = AsyncMock(side_effect=route_to_workflow)
    return svc


def _make_request() -> MagicMock:
    request = MagicMock()
    request.chatId = "chat-ctx"
    request.authorId = "author-ctx"
    request.message = "What is an investment account?"
    request.environment = "production"
    request.connection_id = "vault-uuid"
    return request


async def _drain(svc: LLMOrchestrationService) -> List[str]:
    with (
        patch(
            "src.llm_orchestration_service.FeatureFlags.TOOL_CLASSIFIER_ENABLED", True
        ),
        patch("src.llm_orchestration_service.log_step_timings"),
    ):
        return [
            chunk async for chunk in svc.stream_orchestration_response(_make_request())
        ]


@pytest.mark.asyncio
async def test_workflow_receives_the_managed_stream_context() -> None:
    seen: Dict[str, Any] = {}

    async def rag_like_workflow(context: Dict[str, Any]) -> AsyncIterator[str]:
        stream_ctx = context.get("stream_ctx")
        seen["ctx"] = stream_ctx
        for token in ["An investment ", "account defers ", "income tax."]:
            stream_ctx.token_count += len(token) // 4
            yield token
        stream_ctx.mark_completed()

    svc = _make_service(rag_like_workflow)
    with patch.object(
        StreamContext,
        "mark_completed",
        autospec=True,
        wraps=StreamContext.mark_completed,
    ) as mark_completed:
        chunks = await _drain(svc)

    ctx = seen["ctx"]
    assert isinstance(ctx, StreamContext)
    assert ctx.stream_id.startswith("stream-")
    assert ctx.token_count > 0
    assert ctx.status == "completed"
    # The workflow settled the stream; the service must not mark it a second time.
    assert mark_completed.call_count == 1
    assert chunks == ["An investment ", "account defers ", "income tax."]


@pytest.mark.asyncio
async def test_error_status_set_by_workflow_is_not_overwritten() -> None:
    seen: Dict[str, Any] = {}

    async def failing_rag_workflow(context: Dict[str, Any]) -> AsyncIterator[str]:
        stream_ctx = context["stream_ctx"]
        seen["ctx"] = stream_ctx
        # RagPipeline catches its own errors, marks the stream and returns normally.
        stream_ctx.mark_error("ERR-TEST")
        yield "technical issue"

    svc = _make_service(failing_rag_workflow)
    await _drain(svc)

    assert seen["ctx"].status == "error"
    assert seen["ctx"].error_id == "ERR-TEST"


@pytest.mark.asyncio
async def test_service_marks_completion_when_workflow_does_not() -> None:
    seen: Dict[str, Any] = {}

    async def service_like_workflow(context: Dict[str, Any]) -> AsyncIterator[str]:
        seen["ctx"] = context["stream_ctx"]
        yield "Service answer"

    svc = _make_service(service_like_workflow)
    with patch.object(
        StreamContext,
        "mark_completed",
        autospec=True,
        wraps=StreamContext.mark_completed,
    ) as mark_completed:
        await _drain(svc)

    assert seen["ctx"].status == "completed"
    assert mark_completed.call_count == 1
