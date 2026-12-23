#!/bin/bash

# PREVENT OVERLAPPING RUNS
# Non-blocking flock: if another run already holds the lock, skip this invocation instead of queuing.
LOCKFILE="/app/data/agency_data_resync.lock"
exec 200>"$LOCKFILE"
if ! flock -n 200; then
    echo "An existing agency_data_resync run is already in progress - skipping this invocation."
    exit 0
fi

# DEFINING ENDPOINTS
source /app/scripts/load_constants.sh

CHECK_RESYNC_DATA_AVAILABILITY_ENDPOINT="${RAG_SEARCH_RUUTER_PRIVATE}/internal/data/update"

# Ruuter private's internal endpoint: its guard requires CronManager's key in
# the x-ruuter-service-key header (CRONMANAGER_SERVICE_KEY from constants.ini).
# Never echo the key or export it.
if [ -z "${CRONMANAGER_SERVICE_KEY:-}" ]; then
    echo "[ERROR] CRONMANAGER_SERVICE_KEY is not set in constants.ini - Ruuter would reject the request, skipping"
    exit 1
fi

# Construct payload to update training status using cat
payload=$(cat <<EOF
{}
EOF
)

# Upper bound for the whole request (CKB fetch + CronManager trigger), so a
# hung call cannot hold the flock above and block every later sync.
REQUEST_TIMEOUT_SECONDS=120

echo "SENDING REQUEST TO CHECK_RESYNC_DATA_AVAILABILITY_ENDPOINT"
# -w appends the HTTP status on its own last line (000 when no response came).
response=$(curl -s --max-time "$REQUEST_TIMEOUT_SECONDS" -w '\n%{http_code}' -X POST "$CHECK_RESYNC_DATA_AVAILABILITY_ENDPOINT" \
    -H "Content-Type: application/json" \
    -H "x-ruuter-service-key: ${CRONMANAGER_SERVICE_KEY}" \
    -d "$payload")
curl_exit=$?
http_status="${response##*$'\n'}"
response_body="${response%$'\n'*}"

echo "DATA RESYNC SUMMARY:"
  echo "$response_body"

# data/update answers 200 for every handled outcome (indexer started, no sync
# required, CKB has no content) and 400 when CKB or the CronManager trigger
# failed. Anything but 200 - including a rejected key (401) or an unreachable
# Ruuter - fails the job.
if [ "$curl_exit" -ne 0 ] || [ "$http_status" != "200" ]; then
    echo "[ERROR] Data resync failed (HTTP status ${http_status}, curl exit ${curl_exit})"
    exit 1
fi