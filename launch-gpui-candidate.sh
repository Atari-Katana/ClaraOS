#!/usr/bin/env bash
# Isolated GPUI and Dreadnought candidate with exact context budgeting.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${CLARA_STATE_HOME:-${XDG_STATE_HOME:-$HOME/.local/state}/clara-os}"
: "${DREADNOUGHT_BIN:?Set DREADNOUGHT_BIN to the separately built candidate executable}"
[[ -x "$DREADNOUGHT_BIN" ]] || {
    printf 'Candidate Dreadnought binary is not executable: %s\n' "$DREADNOUGHT_BIN" >&2
    exit 1
}

export CLARA_STRICT_CONTEXT=1
export DREADNOUGHT_BIND="${DREADNOUGHT_BIND:-127.0.0.1:18089}"
export DREADNOUGHT_DATA_DIR="${DREADNOUGHT_DATA_DIR:-${STATE_DIR}/dreadnought-clara-candidate-state}"
export DREADNOUGHT_UNIX_SOCKET="${DREADNOUGHT_UNIX_SOCKET:-${STATE_DIR}/dreadnought-clara-candidate.sock}"
export DREADNOUGHT_LOG="${DREADNOUGHT_LOG:-${STATE_DIR}/dreadnought-clara-candidate.log}"
export CARGO_TARGET_DIR="${CLARA_GPUI_TARGET_DIR:-${ROOT_DIR}/target/clara-candidate}"
unset DREADNOUGHT_URL

if command -v curl >/dev/null 2>&1 && curl -sf "http://${DREADNOUGHT_BIND}/health" >/dev/null 2>&1; then
    if ! curl -sf -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"probe"}]}' \
        "http://${DREADNOUGHT_BIND}/v1/dreadnought/count-chat-tokens" >/dev/null; then
        printf 'Existing server on %s lacks the exact chat token-count endpoint.\n' "$DREADNOUGHT_BIND" >&2
        exit 1
    fi
fi

exec "${ROOT_DIR}/launch-gpui.sh" --rebuild "$@"
