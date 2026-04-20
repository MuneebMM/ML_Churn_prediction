#!/usr/bin/env bash
# Exits 0 if the API responds healthily, 1 otherwise.

set -eu

URL="${1:-http://localhost:8000/health}"

if curl --fail --silent --show-error --max-time 5 "$URL" > /dev/null; then
    exit 0
fi

exit 1
