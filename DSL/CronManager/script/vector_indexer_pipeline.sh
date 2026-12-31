#!/bin/bash

echo "Starting vector indexer pipeline..."

if [ -z "$signedUrl" ] || [ -z "$clientDataHash" ]; then
  echo "Please set the signedUrl and clientDataHash environment variables."
  exit 1
fi

PYTHON_SCRIPT="/app/src/vector_indexer/main_indexer.py"

# The presigned URL's query string carries the S3 signature; never log it.
SIGNED_URL_REDACTED="${signedUrl%%\?*}?<redacted>"

echo "Using signedUrl: $SIGNED_URL_REDACTED"
echo "Using clientDataHash: $clientDataHash"

# Install uv if not found
UV_BIN="/root/.local/bin/uv"
if [ ! -f "$UV_BIN" ]; then
    echo "[UV] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh || {
        echo "[ERROR] Failed to install uv"
        exit 1
    }
fi

# Activate Python virtual environment
VENV_PATH="/app/python_virtual_env"
echo "[VENV] Activating virtual environment at: $VENV_PATH"
source "$VENV_PATH/bin/activate" || {
    echo "[ERROR] Failed to activate virtual environment"
    exit 1
}

# Install required packages
echo "[PACKAGES] Installing required packages..."

"$UV_BIN" pip install --python "$VENV_PATH/bin/python3" "numpy>=1.21.0,<2.0" || exit 1
"$UV_BIN" pip install --python "$VENV_PATH/bin/python3" "requests>=2.32.5" || exit 1
"$UV_BIN" pip install --python "$VENV_PATH/bin/python3" "pydantic>=2.11.7" || exit 1
"$UV_BIN" pip install --python "$VENV_PATH/bin/python3" "qdrant-client>=1.15.1" || exit 1
"$UV_BIN" pip install --python "$VENV_PATH/bin/python3" "rank-bm25>=0.2.2" || exit 1
"$UV_BIN" pip install --python "$VENV_PATH/bin/python3" "tiktoken>=0.11.0" || exit 1
"$UV_BIN" pip install --python "$VENV_PATH/bin/python3" "dvc[s3]>=3.55.2" || exit 1
"$UV_BIN" pip install --python "$VENV_PATH/bin/python3" "loguru>=0.7.3" || exit 1

echo "[PACKAGES] All packages installed successfully"

export PYTHONPATH="/app:/app/src:/app/src/vector_indexer:$PYTHONPATH"

# Service endpoint URLs; also exports RAG_SEARCH_CONSTANTS so the Python
# process below resolves the same constants.ini.
source /app/scripts/load_constants.sh

[ ! -f "$PYTHON_SCRIPT" ] && { echo "[ERROR] Python script not found"; exit 1; }

echo "[FOUND] Python script at: $PYTHON_SCRIPT"

# Run vector indexer with signed URL parameter
echo "[STARTING] Vector indexer processing..."

echo "[DEBUG] About to execute main_indexer.py..."
if [ -n "$signedUrl" ]; then
    echo "[SIGNED_URL] Using signed URL for dataset processing"
    echo "[COMMAND] python3 -u $PYTHON_SCRIPT --signed-url $SIGNED_URL_REDACTED --data-hash $clientDataHash"
    python3 -u "$PYTHON_SCRIPT" --signed-url "$signedUrl" --data-hash "$clientDataHash" 2>&1
    PYTHON_EXIT_CODE=$?
else
    echo "[NO_URL] Running without signed URL"
    echo "[COMMAND] python3 -u $PYTHON_SCRIPT --data-hash $clientDataHash"
    python3 -u "$PYTHON_SCRIPT" --data-hash "$clientDataHash" 2>&1
    PYTHON_EXIT_CODE=$?
fi

echo "[DEBUG] Python execution completed with exit code: $PYTHON_EXIT_CODE"

# Handle exit codes
if [ $PYTHON_EXIT_CODE -eq 0 ]; then
    echo "[SUCCESS] Vector indexer completed successfully"
    # Save the agency hash only after a fully successful run, so that a failed
    # or partial run is retried by the next data/update sync.
    if [ -n "$agencyId" ]; then
        # Build the body with json.dumps so quotes/backslashes in the values
        # can't break or inject into the JSON.
        HASH_BODY=$(python3 -c 'import json, sys; print(json.dumps({"id": sys.argv[1], "newAgencyDataHash": sys.argv[2], "dataUrl": sys.argv[3]}))' \
            "$agencyId" "$clientDataHash" "$signedUrl")
        # Saved through ruuter-private's internal endpoint, never Resql directly.
        # The endpoint's guard requires CronManager's key in the
        # x-ruuter-service-key header (from constants.ini; never echo it).
        # A 200 without a row list means the DSL produced nothing, and an empty
        # list means no agency_sync row has this id (UPDATE ... RETURNING matched
        # nothing), so nothing was saved. Only a non-empty row list counts as
        # saved. The body is not logged: it echoes dataUrl, the presigned URL.
        HASH_RESPONSE=""
        if [ -z "${CRONMANAGER_SERVICE_KEY:-}" ]; then
            echo "[ERROR] CRONMANAGER_SERVICE_KEY is not set in constants.ini - Ruuter will reject the agency hash update"
        elif [ -n "$HASH_BODY" ]; then
            HASH_RESPONSE=$(curl -sf --max-time 30 --retry 3 -X POST "$RAG_SEARCH_RUUTER_PRIVATE/internal/agency/update-hash" \
                -H "Content-Type: application/json" \
                -H "x-ruuter-service-key: ${CRONMANAGER_SERVICE_KEY}" \
                --data-binary "$HASH_BODY")
        fi
        if [ -n "$HASH_RESPONSE" ] && printf '%s' "$HASH_RESPONSE" | python3 -c 'import json, sys; body = json.load(sys.stdin); sys.exit(0 if isinstance(body, dict) and isinstance(body.get("response"), list) and len(body["response"]) > 0 else 1)' 2>/dev/null; then
            echo "[HASH] Agency data hash updated to $clientDataHash"
        else
            echo "[ERROR] Indexing succeeded but agency data hash update failed (request rejected or failed, or no agency_sync row with id $agencyId) - next sync will re-run the indexer"
        fi
    else
        echo "[WARNING] agencyId not provided - agency data hash not updated"
    fi
    exit 0
elif [ $PYTHON_EXIT_CODE -eq 2 ]; then
    echo "[WARNING] Vector indexer completed with some failures - agency data hash not updated, will retry on next sync"
    exit 2
elif [ $PYTHON_EXIT_CODE -eq 130 ]; then
    echo "[INTERRUPTED] Vector indexer was interrupted by user"
    exit 130
elif [ $PYTHON_EXIT_CODE -eq 3 ]; then
    echo "[SKIPPED] Existing indexer run for this dataset was already in progress"
    exit 0
elif [ $PYTHON_EXIT_CODE -eq 4 ]; then
    # Not a failure: nothing can be indexed until an LLM connection exists.
    # The hash is left unsaved so the next hourly sync retries.
    echo "[SKIPPED] No active LLM connection (production or testing) - agency data hash not updated, will retry on next sync"
    exit 0
elif [ $PYTHON_EXIT_CODE -eq 5 ]; then
    # Nothing was indexed: without change detection every document would go to
    # the LLM again. Retrying costs no LLM calls.
    echo "[ERROR] Change detection failed (check S3_FERRY_URL in constants.ini and the S3Ferry service) - nothing indexed, agency data hash not updated, will retry on next sync"
    exit 5
elif [ $PYTHON_EXIT_CODE -eq 6 ]; then
    echo "[ERROR] Indexing skipped: this CKB data failed too many indexing runs - see the indexer log for when it is retried"
    exit 6
elif [ $PYTHON_EXIT_CODE -eq 7 ]; then
    # The indexing LLM connection is inactive or over its stop-budget threshold
    # (indexing spend counts against the same budget as chat). Checked before
    # any LLM call; documents finished before a mid-run stop were recorded.
    echo "[ERROR] Indexing stopped: the indexing LLM connection is inactive or over its budget - agency data hash not updated, will retry on next sync"
    exit 7
else
    echo "[ERROR] Vector indexer failed with exit code: $PYTHON_EXIT_CODE"
    exit $PYTHON_EXIT_CODE
fi