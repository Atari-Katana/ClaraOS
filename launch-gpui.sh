#!/usr/bin/env bash
# ==============================================================================
#  Clara OS — GPUI Desktop Prototype Evaluation Launcher
# ==============================================================================
#  Separate evaluation launcher for `clara-gpui` (leaves ./launch.sh and
#  `clara-ui` untouched until the GPUI prototype passes its promotion gates).
# ==============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${ROOT_DIR}/scripts/resolve-model-path.sh"
STATE_DIR="${CLARA_STATE_HOME:-${XDG_STATE_HOME:-$HOME/.local/state}/clara-os}"
DATA_DIR="${CLARA_DATA_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/clara-os}"
CONFIG_FILE="${CLARA_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/clara-os}/clara.toml"
DEFAULT_LLAMA_BIN="$HOME/.local/share/clara-os/llama-cuda-sm120/bin/llama-server"
if [[ ! -x "$DEFAULT_LLAMA_BIN" ]]; then
    DEFAULT_LLAMA_BIN="$HOME/.unsloth/llama.cpp/llama-server"
fi
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-$DEFAULT_LLAMA_BIN}"
LLAMA_LOG="${LLAMA_LOG:-${STATE_DIR}/llama-server-gpui.log}"
LLAMA_BIND_ADDR="${LLAMA_BIND:-127.0.0.1:8080}"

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

GPUI_BIN="${CLARA_GPUI_BIN:-${CARGO_TARGET_DIR:-${ROOT_DIR}/target}/release/clara-gpui}"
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

LLAMA_PID=""
cleanup() {
    if [[ -n "$LLAMA_PID" ]] && kill -0 "$LLAMA_PID" 2>/dev/null; then
        kill -TERM "$LLAMA_PID" 2>/dev/null || true
        for _ in $(seq 1 50); do
            if ! kill -0 "$LLAMA_PID" 2>/dev/null; then
                break
            fi
            sleep 0.1
        done
        if kill -0 "$LLAMA_PID" 2>/dev/null; then
            kill -KILL "$LLAMA_PID" 2>/dev/null || true
        fi
        wait "$LLAMA_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if [[ -z "${LLAMA_SERVER_URL:-}" ]]; then
    if command -v curl >/dev/null 2>&1 && curl -sf --connect-timeout 2 --max-time 5 "http://${LLAMA_BIND_ADDR}/health" >/dev/null 2>&1; then
        export LLAMA_SERVER_URL="http://${LLAMA_BIND_ADDR}"
        echo "• Connected to existing llama-server at ${LLAMA_SERVER_URL}"
    else
        if [[ ! -x "$LLAMA_SERVER_BIN" ]] && command -v llama-server >/dev/null 2>&1; then
            LLAMA_SERVER_BIN="$(command -v llama-server)"
        fi
        if [[ -x "$LLAMA_SERVER_BIN" ]]; then
            if ! command -v curl >/dev/null 2>&1; then
                echo "✗ Missing required 'curl' command for llama-server health check." >&2
                exit 1
            fi
            mkdir -p "$STATE_DIR"
            echo "• Starting llama-server at http://${LLAMA_BIND_ADDR} (log: ${LLAMA_LOG})..."
            TARGET_MODEL="${CLARA_MODEL:-$(awk -F'=' '/^[[:space:]]*default_model[[:space:]]*=/{v=$2; sub(/#.*/,"",v); sub(/^[[:space:]]*"/,"",v); sub(/"[[:space:]]*$/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)}"
            TARGET_MODEL="${TARGET_MODEL:-unsloth/Qwen3.5-9B-GGUF}"
            DRAFT_MODEL="$(awk -F'=' '/^[[:space:]]*draft_model[[:space:]]*=/{v=$2; sub(/#.*/,"",v); sub(/^[[:space:]]*"/,"",v); sub(/"[[:space:]]*$/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)"
            DRAFT_MODEL="${DRAFT_MODEL:-unsloth/Qwen3.5-2B-GGUF}"
            SPEC_ENABLED="$(awk -F'=' '/^[[:space:]]*spec_enabled[[:space:]]*=/{v=$2; sub(/#.*/,"",v); gsub(/[[:space:]]/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)"
            SPEC_DEPTH="$(awk -F'=' '/^[[:space:]]*spec_depth[[:space:]]*=/{v=$2; sub(/#.*/,"",v); gsub(/[[:space:]]/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)"
            MAX_CTX="$(awk -F'=' '/^[[:space:]]*max_context_tokens[[:space:]]*=/{v=$2; sub(/#.*/,"",v); gsub(/[[:space:]]/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)"
            MAX_CTX="${MAX_CTX:-4096}"
            if [[ "$LLAMA_BIND_ADDR" == *:* ]]; then
                LLAMA_HOST="${LLAMA_BIND_ADDR%:*}"
                LLAMA_PORT="${LLAMA_BIND_ADDR##*:}"
            else
                LLAMA_HOST="$LLAMA_BIND_ADDR"
                LLAMA_PORT="8080"
            fi
            PARALLEL="${LLAMA_PARALLEL:-1}"
            if [[ "${CLARA_LLAMA_CONCURRENT:-0}" == "1" ]]; then
                PARALLEL="${LLAMA_PARALLEL:-4}"
                MAX_CTX="${CLARA_CONCURRENT_CTX:-16384}"
            fi
            ARGS=(--host "${LLAMA_HOST:-127.0.0.1}" --port "${LLAMA_PORT:-8080}" --ctx-size "$MAX_CTX" --n-gpu-layers 99 --parallel "$PARALLEL" --reasoning off -fa on --backend-sampling -ctk q8_0 -ctv q8_0)
            if [[ "$PARALLEL" -gt 1 ]]; then
                ARGS+=(--kv-unified)
            fi
            if [[ "$TARGET_MODEL" =~ ^https?://huggingface\.co/(.+)$ ]]; then
                ARGS+=(--hf-repo "${BASH_REMATCH[1]%/}")
            elif [[ ! -f "$TARGET_MODEL" && ! "$TARGET_MODEL" =~ ^(/|\.) && ! "$TARGET_MODEL" =~ \.gguf$ && "$TARGET_MODEL" =~ ^[^/[:space:]]+/[^/[:space:]]+$ ]]; then
                ARGS+=(--hf-repo "$TARGET_MODEL")
            else
                TARGET_MODEL="$(resolve_model_path "$TARGET_MODEL")"
                if [[ -n "$TARGET_MODEL" ]]; then
                    if [[ ! -f "$TARGET_MODEL" ]]; then
                        echo "✗ Target model file not found: ${TARGET_MODEL}" >&2
                        exit 1
                    fi
                    ARGS+=(--model "$TARGET_MODEL")
                fi
            fi
            if [[ "$SPEC_ENABLED" == "true" && -n "$DRAFT_MODEL" ]]; then
                if [[ "$DRAFT_MODEL" =~ ^https?://huggingface\.co/(.+)$ ]]; then
                    ARGS+=(--hf-repo-draft "${BASH_REMATCH[1]%/}" --spec-draft-n-max "${SPEC_DEPTH:-2}")
                elif [[ ! -f "$DRAFT_MODEL" && ! "$DRAFT_MODEL" =~ ^(/|\.) && ! "$DRAFT_MODEL" =~ \.gguf$ && "$DRAFT_MODEL" =~ ^[^/[:space:]]+/[^/[:space:]]+$ ]]; then
                    ARGS+=(--hf-repo-draft "$DRAFT_MODEL" --spec-draft-n-max "${SPEC_DEPTH:-2}")
                else
                    DRAFT_MODEL="$(resolve_model_path "$DRAFT_MODEL")"
                    if [[ -f "$DRAFT_MODEL" ]]; then
                        ARGS+=(--spec-draft-model "$DRAFT_MODEL" --spec-draft-n-max "${SPEC_DEPTH:-2}")
                    fi
                fi
            fi
            LLAMA_BIN_DIR="$(dirname "$LLAMA_SERVER_BIN")"
            LD_LIBRARY_PATH="${LLAMA_BIN_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
                GGML_CUDA_GRAPH_OPT=1 "$LLAMA_SERVER_BIN" "${ARGS[@]}" >"$LLAMA_LOG" 2>&1 &
            LLAMA_PID=$!
            MAX_WAIT=180
            BAR_WIDTH=24
            READY=0
            for elapsed in $(seq 1 "$MAX_WAIT"); do
                if ! kill -0 "$LLAMA_PID" 2>/dev/null; then
                    printf "\r\033[K"
                    echo "✗ llama-server exited during startup. Check ${LLAMA_LOG}" >&2
                    exit 1
                fi
                if curl -sf --connect-timeout 2 --max-time 5 "http://${LLAMA_BIND_ADDR}/health" >/dev/null 2>&1; then
                    export LLAMA_SERVER_URL="http://${LLAMA_BIND_ADDR}"
                    READY=1
                    filled_str="$(printf '%*s' "$BAR_WIDTH" '' | tr ' ' '#')"
                    printf "\r\033[K  [%s] 100%% (%ds) llama-server ready\n" "$filled_str" "$elapsed"
                    break
                fi
                pct=$(( elapsed * 100 / MAX_WAIT ))
                filled=$(( elapsed * BAR_WIDTH / MAX_WAIT ))
                empty=$(( BAR_WIDTH - filled ))
                filled_str="$(printf '%*s' "$filled" '' | tr ' ' '#')"
                empty_str="$(printf '%*s' "$empty" '' | tr ' ' '-')"
                printf "\r  [%s%s] %3d%% (%ds/%ds) Loading model..." "$filled_str" "$empty_str" "$pct" "$elapsed" "$MAX_WAIT"
                sleep 1
            done
            if [[ "$READY" -ne 1 ]]; then
                printf "\n"
                echo "✗ Timed out waiting for llama-server after ${MAX_WAIT}s. Check ${LLAMA_LOG}" >&2
                exit 1
            fi
        fi
    fi
fi

if [[ "$BACKEND" == "x11" ]]; then
    unset WAYLAND_DISPLAY
elif [[ "$BACKEND" == "wayland" ]]; then
    if [[ -z "${WAYLAND_DISPLAY:-}" ]]; then
        echo "✗ --wayland requested, but WAYLAND_DISPLAY is not set." >&2
        exit 1
    fi
fi

echo "• Launching clara-gpui (${BACKEND})..."
"$GPUI_BIN"
