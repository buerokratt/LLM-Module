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

echo "SENDING REQUEST TO RESET MONTHLY USED BUDGET TO 0"
response=$(curl -s -X POST "$BUDGET_RESET_ENDPOINT" \
    -H "Content-Type: application/json" \
    -H "x-ruuter-service-key: ${CRONMANAGER_SERVICE_KEY}" \
    -d "$payload")

echo "BUDGET RESET SUMMARY:"
  echo "$response"
