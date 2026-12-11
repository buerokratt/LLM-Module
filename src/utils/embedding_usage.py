"""Embedding usage, charged to the same budget as the connection's LLM calls.

An LLM connection has one monthly budget with warn and stop thresholds, and it
covers both of the connection's models: the LLM and the embedding model. LLM
costs are read from the DSPy LM history, which embedding calls never write to,
so EmbeddingManager reports each embedding call's usage here instead.

Inside an orchestration request (``embedding_usage_scope``) the usage is
collected and added to the request's own budget update
(``take_request_embedding_usage``, used by ``update_connection_budget``), so a
request still makes one budget update. Usage the request did not take (an exit
that skips the budget update, or another connection's embeddings) is charged
when the scope ends. Outside a request, e.g. the indexers' ``/embeddings``
calls, each call is charged right away.
"""

import threading
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import Any, Dict, Generator, Optional

from src.loki_logger import LokiLogger
from src.utils.budget_tracker import get_budget_tracker
from src.utils.cost_utils import get_default_usage_dict

logger = LokiLogger(service_name="embedding-usage")

# Key under which a request's embedding cost appears in its costs breakdown.
EMBEDDING_COST_COMPONENT = "embeddings"


class _EmbeddingUsageLedger:
    """Embedding usage of one request, per connection vault_uuid.

    Embedding calls run on worker threads (asyncio.to_thread), which share this
    object through the copied context, so updates are locked.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._usage: Dict[str, Dict[str, Any]] = {}

    def add(self, vault_uuid: str, cost: float, prompt_tokens: int) -> None:
        with self._lock:
            usage = self._usage.setdefault(vault_uuid, get_default_usage_dict())
            usage["total_cost"] += cost
            usage["total_prompt_tokens"] += prompt_tokens
            usage["total_tokens"] += prompt_tokens
            usage["num_calls"] += 1

    def take(self, vault_uuid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._usage.pop(vault_uuid, None)

    def take_all(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            usage, self._usage = self._usage, {}
            return usage


_request_ledger: ContextVar[Optional[_EmbeddingUsageLedger]] = ContextVar(
    "request_embedding_usage", default=None
)


def _charge(vault_uuid: str, cost: float) -> None:
    """Add ``cost`` to the connection's used budget right away."""
    result = get_budget_tracker().update_budget(vault_uuid, cost)
    if not result.get("success") and result.get("reason") != "zero_or_negative_cost":
        logger.warning(
            f"Failed to charge embedding cost ${cost:.6f} to vault_uuid={vault_uuid}: "
            f"{result.get('reason', 'unknown')}"
        )


@contextmanager
def embedding_usage_scope() -> Generator[None, None, None]:
    """Collect the embedding usage of one orchestration request.

    Whatever the request's budget update did not take is charged on exit, so no
    embedding call goes uncharged whichever way the request ends.
    """
    ledger = _EmbeddingUsageLedger()
    token = _request_ledger.set(ledger)
    try:
        yield
    finally:
        # A ValueError means the scope is closed from another context, e.g. a
        # streaming generator finalized elsewhere; there is nothing to restore.
        with suppress(ValueError):
            _request_ledger.reset(token)
        for vault_uuid, usage in ledger.take_all().items():
            _charge(vault_uuid, usage["total_cost"])


def record_embedding_usage(
    vault_uuid: Optional[str], cost: float, prompt_tokens: int
) -> None:
    """Record one embedding call against the connection's budget.

    Args:
        vault_uuid: The connection whose embedding model made the call.
        cost: Price of the call in dollars (0 when it was served from cache).
        prompt_tokens: Tokens the provider billed for the call.
    """
    if not vault_uuid or cost <= 0:
        return

    ledger = _request_ledger.get()
    if ledger is not None:
        ledger.add(vault_uuid, cost, prompt_tokens)
        return

    try:
        _charge(vault_uuid, cost)
    except Exception as e:
        # The embeddings were made; failing the caller now would only waste them.
        logger.error(f"Error charging embedding cost to vault_uuid={vault_uuid}: {e}")


def take_request_embedding_usage(vault_uuid: Optional[str]) -> Optional[Dict[str, Any]]:
    """Remove and return the current request's embedding usage for a connection.

    Returns None outside a request or when the request made no billed
    embedding calls with that connection.
    """
    ledger = _request_ledger.get()
    if ledger is None or not vault_uuid:
        return None
    return ledger.take(vault_uuid)
