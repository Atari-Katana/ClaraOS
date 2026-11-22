#!/usr/bin/env bash
# ==============================================================================
#  Clara OS — GPUI Desktop Prototype Evaluation Launcher
# ==============================================================================
#  Separate evaluation launcher for `clara-gpui` (leaves ./launch.sh and
#  `clara-ui` untouched until the GPUI prototype passes its promotion gates).
# ==============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DREADNOUGHT_REPO="${DREADNOUGHT_REPO:-/home/davidjackson/dreadnought}"
STATE_DIR="${CLARA_STATE_HOME:-${XDG_STATE_HOME:-$HOME/.local/state}/clara-os}"
CONFIG_FILE="${CLARA_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/clara-os}/clara.toml"
DREADNOUGHT_LOG="${STATE_DIR}/dreadnought-gpui-eval.log"
DREADNOUGHT_BIND_ADDR="${DREADNOUGHT_BIND:-127.0.0.1:8080}"

CHECK_ONLY=0
REBUILD=0
BACKEND="auto" # auto | wayland | x11

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check-only) CHECK_ONLY=1; shift ;;
        --rebuild)    REBUILD=1; shift ;;
        --wayland)    BACKEND="wayland"; shift ;;
        --x11)        BACKEND="x11"; shift ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --check-only   Verify nightly toolchain, clara-gpui binary, config, and Dreadnought.
  --rebuild      Force release rebuild of clara-gpui (cargo +nightly build --release).
  --wayland      Run using Wayland display backend.
  --x11          Force X11/XWayland backend (unsets WAYLAND_DISPLAY).
  -h, --help     Show this help message.
EOF
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

GPUI_BIN="${ROOT_DIR}/target/release/clara-gpui"
if [[ "$REBUILD" -eq 1 || ! -x "$GPUI_BIN" ]]; then
    echo "• Building clara-gpui release binary (nightly toolchain)..."
    cargo +nightly build --manifest-path "${ROOT_DIR}/Cargo.toml" --release --offline --bin clara-gpui
fi

[[ -x "$GPUI_BIN" ]] || { echo "✗ Missing ${GPUI_BIN}" >&2; exit 1; }
"$GPUI_BIN" --headless-check

if [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo "✓ clara-gpui evaluation preflight passed."
    exit 0
fi

DREADNOUGHT_PID=""
cleanup() {
    if [[ -n "$DREADNOUGHT_PID" ]] && kill -0 "$DREADNOUGHT_PID" 2>/dev/null; then
        kill "$DREADNOUGHT_PID" 2>/dev/null || true
        wait "$DREADNOUGHT_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if [[ -z "${DREADNOUGHT_URL:-}" ]]; then
    if command -v curl >/dev/null 2>&1 && curl -sf "http://${DREADNOUGHT_BIND_ADDR}/health" >/dev/null 2>&1; then
        export DREADNOUGHT_URL="http://${DREADNOUGHT_BIND_ADDR}"
        echo "• Connected to existing Dreadnought at ${DREADNOUGHT_URL}"
    else
        DN_BIN="${DREADNOUGHT_BIN:-${DREADNOUGHT_REPO}/target/release/dreadnought}"
        if [[ -x "$DN_BIN" ]]; then
            mkdir -p "$STATE_DIR" "${STATE_DIR}/dreadnought-state"
            echo "• Starting Dreadnought at http://${DREADNOUGHT_BIND_ADDR} (log: ${DREADNOUGHT_LOG})..."
            TARGET_MODEL="${CLARA_MODEL:-$(awk -F'=' '/^[[:space:]]*default_model[[:space:]]*=/{v=$2; sub(/^[[:space:]]*"/,"",v); sub(/"[[:space:]]*$/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)}"
            DRAFT_MODEL="$(awk -F'=' '/^[[:space:]]*draft_model[[:space:]]*=/{v=$2; sub(/^[[:space:]]*"/,"",v); sub(/"[[:space:]]*$/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)}"
            SPEC_ENABLED="$(awk -F'=' '/^[[:space:]]*spec_enabled[[:space:]]*=/{v=$2; gsub(/[[:space:]]/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)"
            SPEC_DEPTH="$(awk -F'=' '/^[[:space:]]*spec_depth[[:space:]]*=/{v=$2; gsub(/[[:space:]]/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)"
            (
                export DREADNOUGHT_BIND="$DREADNOUGHT_BIND_ADDR"
                export DREADNOUGHT_UNIX_SOCKET="${STATE_DIR}/dreadnought.sock"
                export DREADNOUGHT_DATA_DIR="${STATE_DIR}/dreadnought-state"
                export DREADNOUGHT_MAX_CTX="${DREADNOUGHT_MAX_CTX:-2048}"
                [[ -n "$TARGET_MODEL" ]] && export DREADNOUGHT_TARGET_MODEL="$TARGET_MODEL"
                if [[ -n "$DRAFT_MODEL" && -f "$DRAFT_MODEL" ]]; then
                    export DREADNOUGHT_DRAFT_MODEL="$DRAFT_MODEL"
                    [[ "$SPEC_ENABLED" == "true" ]] && export DREADNOUGHT_SPEC_ENABLED="1" || export DREADNOUGHT_SPEC_ENABLED="0"
                    [[ -n "$SPEC_DEPTH" ]] && export DREADNOUGHT_SPEC_DEPTH="$SPEC_DEPTH"
                fi
                exec "$DN_BIN"
            ) >"$DREADNOUGHT_LOG" 2>&1 &
            DREADNOUGHT_PID=$!
            for _ in $(seq 1 180); do
                if ! kill -0 "$DREADNOUGHT_PID" 2>/dev/null; then
                    echo "✗ Dreadnought exited during startup. Check ${DREADNOUGHT_LOG}" >&2
                    exit 1
                fi
                if curl -sf "http://${DREADNOUGHT_BIND_ADDR}/health" >/dev/null 2>&1; then
                    export DREADNOUGHT_URL="http://${DREADNOUGHT_BIND_ADDR}"
                    break
                fi
                sleep 1
            done
        fi
    fi
fi

if [[ "$BACKEND" == "x11" ]]; then
    unset WAYLAND_DISPLAY
fi

echo "• Launching clara-gpui (${BACKEND})..."
"$GPUI_BIN"
