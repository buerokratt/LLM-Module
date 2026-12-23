#!/bin/bash

# DEFINING ENDPOINTS
source /app/scripts/load_constants.sh

BUDGET_RESET_ENDPOINT="${RAG_SEARCH_RUUTER_PRIVATE}/internal/llm-connections/budget/reset"

# Ruuter private's internal endpoint: its guard requires CronManager's key in
# the x-ruuter-service-key header (CRONMANAGER_SERVICE_KEY from constants.ini).
# Never echo the key or export it.
if [ -z "${CRONMANAGER_SERVICE_KEY:-}" ]; then
    echo "[ERROR] CRONMANAGER_SERVICE_KEY is not set in constants.ini - Ruuter would reject the request, skipping"
    exit 1
fi

payload=$(cat <<EOF
{}
EOF
)

# Upper bound for the whole request, so an unresponsive Ruuter cannot hang the job.
REQUEST_TIMEOUT_SECONDS=60

echo "SENDING REQUEST TO RESET MONTHLY USED BUDGET TO 0"
# -w appends the HTTP status on its own last line (000 when no response came).
response=$(curl -s --max-time "$REQUEST_TIMEOUT_SECONDS" -w '\n%{http_code}' -X POST "$BUDGET_RESET_ENDPOINT" \
    -H "Content-Type: application/json" \
    -H "x-ruuter-service-key: ${CRONMANAGER_SERVICE_KEY}" \
    -d "$payload")
curl_exit=$?
http_status="${response##*$'\n'}"
response_body="${response%$'\n'*}"

echo "BUDGET RESET SUMMARY:"
  echo "$response_body"

# Only a 200 means the budgets were reset. A rejected key (401), a DSL or
# Resql failure (500) or an unreachable Ruuter must fail the job, not pass as
# a reset that never happened.
if [ "$curl_exit" -ne 0 ] || [ "$http_status" != "200" ]; then
    echo "[ERROR] Budget reset failed (HTTP status ${http_status}, curl exit ${curl_exit}) - used budgets were NOT reset"
    exit 1
fi
