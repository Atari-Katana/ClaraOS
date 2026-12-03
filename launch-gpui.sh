#!/usr/bin/env bash
# ==============================================================================
#  Clara OS — GPUI Desktop Launcher
# ==============================================================================
#  Launches `clara-gpui` together with `llama-server`.
#
#  `--clean` stops recorded PIDs plus Clara binaries built under this
#  checkout's target/ directory. `--force` broadens it to any user-owned
#  matching process or inference-port listener.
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
LLAMA_PID_FILE="${STATE_DIR}/llama-server-gpui.pid"
LLAMA_BIND_ADDR="${LLAMA_BIND:-127.0.0.1:8080}"
TARGET_DIR="${CARGO_TARGET_DIR:-${ROOT_DIR}/target}"

CHECK_ONLY=0
CLEAN=0
FORCE=0
REBUILD=0
BACKEND="auto" # auto | wayland | x11

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check-only) CHECK_ONLY=1; shift ;;
        --clean)      CLEAN=1; shift ;;
        --force)      FORCE=1; shift ;;
        --rebuild)    REBUILD=1; shift ;;
        --wayland)    BACKEND="wayland"; shift ;;
        --x11)        BACKEND="x11"; shift ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --check-only   Verify nightly toolchain, clara-gpui binary, config, and llama-server.
  --clean        Stop recorded PIDs and Clara binaries built under this checkout's target/.
  --force        With --clean, also stop any user-owned matching process or port listener.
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

stop_external_pid() {
    local pid="$1"
    local label="${2:-process}"
    [[ -n "$pid" && "$pid" =~ ^[0-9]+$ ]] || return 0
    if [[ "$pid" -eq "$$" ]] || ! kill -0 "$pid" 2>/dev/null; then
        return 0
    fi
    echo "• Stopping ${label} (PID ${pid})..."
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "✓ Stopped ${label} (PID ${pid})."
            return 0
        fi
        sleep 0.1
    done
    kill -KILL "$pid" 2>/dev/null || true
    echo "✓ Force-stopped ${label} (PID ${pid})."
}

STOPPED_PIDS=""

warn() {
    printf "! %s\n" "$*" >&2
}

proc_exe() {
    local pid="$1"
    readlink "/proc/${pid}/exe" 2>/dev/null || true
}

pid_seen() {
    [[ " ${STOPPED_PIDS} " == *" $1 "* ]]
}

stop_pid_once() {
    local pid="$1"
    local label="${2:-process}"
    [[ -n "$pid" && "$pid" =~ ^[0-9]+$ ]] || return 0
    if pid_seen "$pid"; then
        return 0
    fi
    STOPPED_PIDS="${STOPPED_PIDS} ${pid}"
    stop_external_pid "$pid" "$label"
}

pid_is_target_clara() {
    local pid="$1"
    local exe base
    exe="$(proc_exe "$pid")"
    [[ -n "$exe" && ( "$exe" == "${TARGET_DIR%/}/"* || "$exe" == "${ROOT_DIR}/target/"* ) ]] || return 1
    base="${exe##*/}"
    base="${base% (deleted)}"
    case "$base" in
        clara-os|clara-gpui) return 0 ;;
        *) return 1 ;;
    esac
}

pid_matches_checkout() {
    local pid="$1"
    local label="${2:-}"
    local exe base
    exe="$(proc_exe "$pid")"
    if [[ -z "$exe" ]]; then
        # /proc/<pid>/exe may be unreadable; trust the recorded PID rather than
        # leaving a Clara process behind.
        return 0
    fi
    [[ "$exe" == "${TARGET_DIR%/}/"* || "$exe" == "${ROOT_DIR}/target/"* ]] || return 1
    if [[ "$label" == "clara-os" || "$label" == "clara-gpui" ]]; then
        base="${exe##*/}"
        base="${base% (deleted)}"
        [[ "$base" == "$label"* ]] || return 1
    fi
    return 0
}

pid_is_llama_server() {
    local pid="$1"
    local exe base comm
    exe="$(proc_exe "$pid")"
    if [[ -n "$exe" ]]; then
        base="${exe##*/}"
        base="${base% (deleted)}"
        [[ "$base" == "llama-server"* ]] && return 0
    fi
    comm="$(cat "/proc/${pid}/comm" 2>/dev/null || true)"
    [[ "$comm" == "llama-server"* ]]
}

stop_recorded_pidfile() {
    local pf="$1"
    local allow_external="${2:-0}"
    local pid label exe
    [[ -f "$pf" ]] || return 0
    pid="$(tr -d '[:space:]' < "$pf" || true)"
    label="$(basename "$pf" .pid)"
    if [[ -z "$pid" || ! "$pid" =~ ^[0-9]+$ ]]; then
        rm -f "$pf"
        return 0
    fi
    if [[ "$pid" -eq "$$" ]] || ! kill -0 "$pid" 2>/dev/null; then
        rm -f "$pf"
        return 0
    fi
    if [[ "$allow_external" -eq 1 ]]; then
        if ! pid_is_llama_server "$pid"; then
            exe="$(proc_exe "$pid")"
            if [[ "$FORCE" -eq 1 ]]; then
                warn "Recorded ${label} PID ${pid} resolves to ${exe:-an unreadable executable}, not llama-server; stopping because --force."
            else
                warn "Skipping recorded ${label} PID ${pid}: executable is ${exe:-unreadable} (not llama-server; stale or reused PID file)."
                return 0
            fi
        fi
    elif ! pid_matches_checkout "$pid" "$label"; then
        exe="$(proc_exe "$pid")"
        if [[ "$FORCE" -eq 1 ]]; then
            warn "Recorded ${label} PID ${pid} resolves to ${exe:-an unreadable executable} outside ${TARGET_DIR}; stopping because --force."
        else
            warn "Skipping recorded ${label} PID ${pid}: executable is ${exe:-unreadable} (outside ${TARGET_DIR}; stale or reused PID file)."
            return 0
        fi
    fi
    stop_pid_once "$pid" "$label"
    rm -f "$pf"
}

if [[ "$CLEAN" -eq 1 ]]; then
    PID_DIR="${ROOT_DIR}/.pids"
    echo "• Conservative clean: recorded PIDs plus Clara binaries under ${TARGET_DIR} only."

    # 1. Stop PIDs recorded in .pids/*.pid. llama-server may live outside target/.
    if [[ -d "$PID_DIR" ]]; then
        for pf in "${PID_DIR}"/*.pid; do
            [[ -e "$pf" ]] || continue
            case "$(basename "$pf" .pid)" in
                llama-server*) stop_recorded_pidfile "$pf" 1 ;;
                *)             stop_recorded_pidfile "$pf" 0 ;;
            esac
        done
    fi

    # 2. Stop the llama-server PID recorded by this launcher.
    stop_recorded_pidfile "$LLAMA_PID_FILE" 1

    # 3. Stop clara-os/clara-gpui processes whose executable lives in this checkout.
    uid="$(id -u)"
    if command -v pgrep >/dev/null 2>&1; then
        for proc_name in clara-gpui clara-os; do
            while IFS= read -r pid; do
                [[ -n "$pid" ]] || continue
                if pid_is_target_clara "$pid"; then
                    stop_pid_once "$pid" "${proc_name} (${TARGET_DIR})"
                fi
            done < <(pgrep -u "$uid" -x "$proc_name" 2>/dev/null || true)
        done
    fi

    # 4. Broad sweep, only when explicitly requested with --force.
    if [[ "$FORCE" -eq 1 ]]; then
        warn "Broad --force sweep: stopping any user-owned clara-os/clara-gpui/llama-server process."
        if command -v pgrep >/dev/null 2>&1; then
            for proc_name in clara-gpui clara-os llama-server; do
                while IFS= read -r pid; do
                    [[ -n "$pid" ]] || continue
                    stop_pid_once "$pid" "${proc_name} (--force)"
                done < <(pgrep -u "$uid" -x "$proc_name" 2>/dev/null || true)
            done
        else
            warn "pgrep not found; cannot perform the --force process sweep."
        fi
    fi

    # 5. Inspect the inference port. Unrecorded listeners are warned about, not killed.
    llama_port=""
    if [[ "$LLAMA_BIND_ADDR" == *:* ]]; then
        llama_port="${LLAMA_BIND_ADDR##*:}"
    fi
    if [[ -n "$llama_port" && "$llama_port" =~ ^[0-9]+$ ]]; then
        port_seen=0
        port_left=0
        if command -v ss >/dev/null 2>&1 || command -v lsof >/dev/null 2>&1; then
            while IFS= read -r pid; do
                [[ -n "$pid" ]] || continue
                [[ "$pid" =~ ^[0-9]+$ ]] || continue
                if [[ "$pid" -eq "$$" ]] || pid_seen "$pid"; then
                    continue
                fi
                port_seen=1
                exe="$(proc_exe "$pid")"
                if [[ "$FORCE" -eq 1 ]]; then
                    warn "Stopping unrecorded port ${llama_port} listener PID ${pid} (${exe:-unreadable executable}) because --force."
                    stop_pid_once "$pid" "listener on port ${llama_port} (--force)"
                else
                    port_left=1
                    warn "Port ${llama_port} is held by unrecorded PID ${pid} (${exe:-unreadable executable}); leaving it running (use --clean --force to stop it)."
                fi
            done < <(
                if command -v ss >/dev/null 2>&1; then
                    ss -ltnp "sport = :${llama_port}" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u || true
                else
                    lsof -tiTCP:"${llama_port}" -sTCP:LISTEN 2>/dev/null | sort -u || true
                fi
            )
            if [[ "$port_seen" -eq 0 ]]; then
                echo "✓ No user-owned listener found on port ${llama_port}."
            elif [[ "$port_left" -eq 1 ]]; then
                warn "Port ${llama_port} is still in use; left alone (not recorded in a Clara PID file)."
            else
                echo "✓ Port ${llama_port} released."
            fi
        else
            warn "Cannot inspect port ${llama_port}: neither ss nor lsof is available."
        fi
    fi

    rm -f "${STATE_DIR}/runtime.sock" "${STATE_DIR}/runtime.lock"
    echo "✓ Cleared runtime.sock and runtime.lock; processed recorded PID files."
    exit 0
fi

GPUI_BIN="${CLARA_GPUI_BIN:-${CARGO_TARGET_DIR:-${ROOT_DIR}/target}/release/clara-gpui}"
if [[ "$REBUILD" -eq 1 || ! -x "$GPUI_BIN" ]]; then
    echo "• Building clara-gpui release binary (nightly toolchain)..."
    cargo +nightly build --manifest-path "${ROOT_DIR}/Cargo.toml" --release --offline --bin clara-gpui
fi

[[ -x "$GPUI_BIN" ]] || { echo "✗ Missing ${GPUI_BIN}" >&2; exit 1; }
"$GPUI_BIN" --headless-check

if [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo "✓ clara-gpui preflight passed."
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
    if [[ -n "$LLAMA_PID" ]]; then
        rm -f "$LLAMA_PID_FILE"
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
            TARGET_MODEL="${TARGET_MODEL:-Qwen3.8-27B-IQ3_XXS.gguf}"
            DRAFT_MODEL="$(awk -F'=' '/^[[:space:]]*draft_model[[:space:]]*=/{v=$2; sub(/#.*/,"",v); sub(/^[[:space:]]*"/,"",v); sub(/"[[:space:]]*$/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)"
            DRAFT_MODEL="${DRAFT_MODEL:-Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q8_0.gguf}"
            SPEC_ENABLED="$(awk -F'=' '/^[[:space:]]*spec_enabled[[:space:]]*=/{v=$2; sub(/#.*/,"",v); gsub(/["\047[:space:]]/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)"
            SPEC_DEPTH="$(awk -F'=' '/^[[:space:]]*spec_depth[[:space:]]*=/{v=$2; sub(/#.*/,"",v); gsub(/["\047[:space:]]/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)"
            MAX_CTX="$(awk -F'=' '/^[[:space:]]*max_context_tokens[[:space:]]*=/{v=$2; sub(/#.*/,"",v); gsub(/["\047[:space:]]/,"",v); print v; exit}' "$CONFIG_FILE" 2>/dev/null || true)"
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
                    ARGS+=(--spec-type draft-simple --hf-repo-draft "${BASH_REMATCH[1]%/}" --spec-draft-n-max "${SPEC_DEPTH:-2}")
                elif [[ ! -f "$DRAFT_MODEL" && ! "$DRAFT_MODEL" =~ ^(/|\.) && ! "$DRAFT_MODEL" =~ \.gguf$ && "$DRAFT_MODEL" =~ ^[^/[:space:]]+/[^/[:space:]]+$ ]]; then
                    ARGS+=(--spec-type draft-simple --hf-repo-draft "$DRAFT_MODEL" --spec-draft-n-max "${SPEC_DEPTH:-2}")
                else
                    DRAFT_MODEL="$(resolve_model_path "$DRAFT_MODEL")"
                    if [[ -f "$DRAFT_MODEL" ]]; then
                        ARGS+=(--spec-type draft-simple --spec-draft-model "$DRAFT_MODEL" --spec-draft-n-max "${SPEC_DEPTH:-2}")
                    fi
                fi
            fi
            LLAMA_BIN_DIR="$(dirname "$LLAMA_SERVER_BIN")"
            LD_LIBRARY_PATH="${LLAMA_BIN_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
                GGML_CUDA_GRAPH_OPT=1 "$LLAMA_SERVER_BIN" "${ARGS[@]}" >"$LLAMA_LOG" 2>&1 &
            LLAMA_PID=$!
            echo "$LLAMA_PID" > "$LLAMA_PID_FILE"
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
