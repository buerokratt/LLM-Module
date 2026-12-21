"""Calling the LLM module's Ruuter internal endpoints.

The Resql queries this service needs are exposed as Ruuter internal endpoints
under DSL/Ruuter.private/rag-search/POST/internal/ (base URL:
RAG_SEARCH_RUUTER_INTERNAL). Each of those DSLs returns the Resql rows as-is,
and Ruuter wraps a DSL's return value as ``{"response": <value>}``.

Every request must carry this service's key in the ``x-ruuter-service-key``
header (see ``ruuter_internal_headers``). The key is LLM_ORCHESTRATOR_SERVICE_KEY
from constants.ini; it is never committed to git, so in an environment without
it every internal call is rejected by POST/internal/.guard with HTTP 401.

A 200 response without a row list (for example ``{"response": null}``) means the
DSL produced nothing, so it must be treated as a failed call, never as "no rows".
"""

from typing import Any, Dict, List, Optional, cast

from src.constants_loader import get_optional_constant
from src.loki_logger import LokiLogger

logger = LokiLogger(service_name="ruuter-internal")

SERVICE_KEY_HEADER = "x-ruuter-service-key"
SERVICE_KEY_NAME = "LLM_ORCHESTRATOR_SERVICE_KEY"

_missing_key_logged = False


def ruuter_internal_headers() -> Dict[str, str]:
    """Return the headers that authenticate this service to Ruuter internal endpoints.

    The key goes in a header, never in the URL: URLs end up in Ruuter, ingress
    and Loki logs. Never log the returned dict.

    Returns:
        ``{"x-ruuter-service-key": <key>}``, or an empty dict when the key is not
        configured (Ruuter then answers 401; an error is logged once).
    """
    global _missing_key_logged
    key = get_optional_constant(SERVICE_KEY_NAME)
    if key:
        return {SERVICE_KEY_HEADER: key}
    if not _missing_key_logged:
        logger.error(
            f"{SERVICE_KEY_NAME} is not set in constants.ini - every Ruuter "
            f"internal call will be rejected with 401"
        )
        _missing_key_logged = True
    return {}


def extract_ruuter_rows(payload: object) -> Optional[List[Dict[str, Any]]]:
    """Return the Resql rows from a Ruuter internal endpoint's JSON body.

    Args:
        payload: The decoded JSON body of a 200 response.

    Returns:
        The list of row dicts (possibly empty), or None if the body carries no
        row list: the DSL returned nothing or the call was refused.
    """
    if isinstance(payload, dict) and "response" in payload:
        payload = cast(Dict[str, object], payload)["response"]

    if isinstance(payload, list):
        return [
            cast(Dict[str, Any], row)
            for row in cast(List[object], payload)
            if isinstance(row, dict)
        ]

    return None
