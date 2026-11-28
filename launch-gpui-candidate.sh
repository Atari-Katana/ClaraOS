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

if ! command -v curl >/dev/null 2>&1; then
    printf 'Missing required curl command for Dreadnought health check.\n' >&2
    exit 1
fi

DREADNOUGHT_PID=""
cleanup() {
    if [[ -n "$DREADNOUGHT_PID" ]] && kill -0 "$DREADNOUGHT_PID" 2>/dev/null; then
        kill -TERM "$DREADNOUGHT_PID" 2>/dev/null || true
        for _ in $(seq 1 50); do
            if ! kill -0 "$DREADNOUGHT_PID" 2>/dev/null; then
                break
            fi
            sleep 0.1
        done
        if kill -0 "$DREADNOUGHT_PID" 2>/dev/null; then
            kill -KILL "$DREADNOUGHT_PID" 2>/dev/null || true
        fi
        wait "$DREADNOUGHT_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if curl -sf --connect-timeout 2 --max-time 5 "http://${DREADNOUGHT_BIND}/health" >/dev/null 2>&1; then
    if ! curl -sf --connect-timeout 2 --max-time 5 -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"probe"}]}' \
        "http://${DREADNOUGHT_BIND}/v1/dreadnought/count-chat-tokens" >/dev/null; then
        printf 'Existing server on %s lacks the exact chat token-count endpoint.\n' "$DREADNOUGHT_BIND" >&2
        exit 1
    fi
    export LLAMA_SERVER_URL="http://${DREADNOUGHT_BIND}"
else
    mkdir -p "$(dirname "$DREADNOUGHT_LOG")" "$DREADNOUGHT_DATA_DIR" "$(dirname "$DREADNOUGHT_UNIX_SOCKET")"
    printf '• Starting Dreadnought candidate at http://%s (log: %s)...\n' "$DREADNOUGHT_BIND" "$DREADNOUGHT_LOG"
    "$DREADNOUGHT_BIN" >"$DREADNOUGHT_LOG" 2>&1 &
    DREADNOUGHT_PID=$!

    MAX_WAIT="${DREADNOUGHT_WAIT_SECONDS:-180}"
    READY=0
    for _ in $(seq 1 "$MAX_WAIT"); do
        if ! kill -0 "$DREADNOUGHT_PID" 2>/dev/null; then
            printf '✗ Dreadnought candidate exited during startup. Check %s\n' "$DREADNOUGHT_LOG" >&2
            exit 1
        fi
        if curl -sf --connect-timeout 2 --max-time 5 "http://${DREADNOUGHT_BIND}/health" >/dev/null 2>&1; then
            READY=1
            break
        fi
        sleep 1
    done
    if [[ "$READY" -ne 1 ]]; then
        printf '✗ Timed out waiting for Dreadnought candidate after %ss. Check %s\n' "$MAX_WAIT" "$DREADNOUGHT_LOG" >&2
        exit 1
    fi
    export LLAMA_SERVER_URL="http://${DREADNOUGHT_BIND}"
fi

"${ROOT_DIR}/launch-gpui.sh" --rebuild "$@"
