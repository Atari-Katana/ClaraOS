#!/usr/bin/env bash
# ==============================================================================
#  Clara OS — Extensive Preflight & Launch Script
# ==============================================================================
#  Verifies hardware, toolchains, release binaries, XDG directories, config,
#  target/draft GGUF models, and speculative decoding settings with verbose
#  diagnostics before launching `clara-os` and `clara-ui`.
# ==============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${ROOT_DIR}/scripts/resolve-model-path.sh"
DREADNOUGHT_REPO="${DREADNOUGHT_REPO:-/home/davidjackson/dreadnought}"
CONFIG_DIR="${CLARA_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/clara-os}"
DATA_DIR="${CLARA_DATA_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/clara-os}"
STATE_DIR="${CLARA_STATE_HOME:-${XDG_STATE_HOME:-$HOME/.local/state}/clara-os}"
CONFIG_FILE="${CONFIG_DIR}/clara.toml"
PID_DIR="${ROOT_DIR}/.pids"
DAEMON_LOG="${STATE_DIR}/clara-os-daemon.log"
DREADNOUGHT_LOG="${STATE_DIR}/dreadnought.log"
DREADNOUGHT_BIND_ADDR="${DREADNOUGHT_BIND:-127.0.0.1:8080}"

REBUILD=0
CHECK_ONLY=0
MODE="both" # both | ui-only | daemon-only
OVERRIDE_SPEC=""

# ------------------------------------------------------------------------------
#  Pretty Terminal Styling (auto-disables if not a TTY or NO_COLOR is set)
# ------------------------------------------------------------------------------
if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
    C_RESET=$'\033[0m'
    C_BOLD=$'\033[1m'
    C_DIM=$'\033[2m'
    C_CYAN=$'\033[38;5;45m'
    C_BLUE=$'\033[38;5;39m'
    C_GREEN=$'\033[38;5;82m'
    C_YELLOW=$'\033[38;5;220m'
    C_RED=$'\033[38;5;196m'
    C_MAGENTA=$'\033[38;5;177m'
else
    C_RESET="" C_BOLD="" C_DIM="" C_CYAN="" C_BLUE=""
    C_GREEN="" C_YELLOW="" C_RED="" C_MAGENTA=""
fi

banner() {
    printf "%s\n" "${C_CYAN}${C_BOLD}"
    cat <<'EOF'
   ╔══════════════════════════════════════════════════════════════════════╗
   ║                                                                      ║
   ║      ██████╗██╗      █████╗ ██████╗  █████╗      ██████╗ ███████╗    ║
   ║     ██╔════╝██║     ██╔══██╗██╔══██╗██╔══██╗    ██╔═══██╗██╔════╝    ║
   ║     ██║     ██║     ███████║██████╔╝███████║    ██║   ██║███████╗    ║
   ║     ██║     ██║     ██╔══██║██╔══██╗██╔══██║    ██║   ██║╚════██║    ║
   ║     ╚██████╗███████╗██║  ██║██║  ██║██║  ██║    ╚██████╔╝███████║    ║
   ║      ╚═════╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝     ╚═════╝ ╚══════╝    ║
   ║                                                                      ║
   ║         Local-First Autonomous OS  •  Dreadnought CUDA Engine        ║
   ╚══════════════════════════════════════════════════════════════════════╝
EOF
    printf "%s\n" "${C_RESET}"
}

section() {
    printf "\n%s[%s]%s %s%s%s\n" \
        "${C_BLUE}${C_BOLD}" "$1" "${C_RESET}" \
        "${C_BOLD}" "$2" "${C_RESET}"
    printf "%s%s%s\n" "${C_DIM}" "──────────────────────────────────────────────────────────────────────────" "${C_RESET}"
}

info() {
    printf "  %s•%s %s\n" "${C_CYAN}" "${C_RESET}" "$*"
}

ok() {
    printf "  %s✓%s %s\n" "${C_GREEN}${C_BOLD}" "${C_RESET}" "$*"
}

warn() {
    printf "  %s!%s %s%s%s\n" "${C_YELLOW}${C_BOLD}" "${C_RESET}" "${C_YELLOW}" "$*" "${C_RESET}"
}

fail() {
    printf "  %s✗%s %s%s%s\n" "${C_RED}${C_BOLD}" "${C_RESET}" "${C_RED}" "$*" "${C_RESET}" >&2
    exit 1
}

human_size() {
    local path="$1"
    if [[ -f "$path" ]]; then
        du -h "$path" | awk '{print $1}'
    else
        printf "missing"
    fi
}

toml_get() {
    local key="$1"
    local file="$2"
    if [[ ! -f "$file" ]]; then
        return 0
    fi
    awk -F'=' -v k="$key" '
        $0 ~ "^[[:space:]]*" k "[[:space:]]*=" {
            val = $2
            sub(/^[[:space:]]+/, "", val)
            sub(/[[:space:]]*(#.*)?$/, "", val)
            gsub(/^"|"$/, "", val)
            print val
            exit
        }
    ' "$file"
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --check-only     Run all hardware, binary, config, and model checks without launching.
  --rebuild        Force release rebuild of clara-os, clara-ui, and dreadnought.
  --ui-only        Launch only clara-ui (skip starting clara-os background daemon).
  --daemon-only    Start only the clara-os daemon in the foreground.
  --no-spec        Override spec_enabled=false for this launch (via CLARA_SPEC_ENABLED=0).
  -h, --help       Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check-only)   CHECK_ONLY=1; shift ;;
        --rebuild)      REBUILD=1; shift ;;
        --ui-only)      MODE="ui-only"; shift ;;
        --daemon-only)  MODE="daemon-only"; shift ;;
        --no-spec)      OVERRIDE_SPEC="0"; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              fail "Unknown option: $1 (try --help)" ;;
    esac
done

banner

# ==============================================================================
#  1. System & Hardware Telemetry
# ==============================================================================
section "1/6" "System & Hardware Telemetry"

info "Workspace root: ${C_BOLD}${ROOT_DIR}${C_RESET}"
info "Host kernel:    $(uname -srm)"
info "CPU cores:      $(nproc) logical threads"

if command -v free >/dev/null 2>&1; then
    RAM_LINE="$(free -h | awk '/^Mem:/ {printf "%s total, %s used, %s available", $2, $3, $7}')"
    ok "System RAM:     ${RAM_LINE}"
else
    warn "free(1) not found; skipping RAM check."
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_INFO="$(timeout 5 nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total,driver_version --format=csv,noheader,nounits | head -n1 || true)"
    if [[ -n "$GPU_INFO" ]]; then
        IFS=',' read -r GPU_NAME VRAM_USED VRAM_FREE VRAM_TOTAL DRV_VER <<< "$GPU_INFO"
        GPU_NAME="$(echo "$GPU_NAME" | xargs)"
        VRAM_USED="$(echo "$VRAM_USED" | xargs)"
        VRAM_FREE="$(echo "$VRAM_FREE" | xargs)"
        VRAM_TOTAL="$(echo "$VRAM_TOTAL" | xargs)"
        DRV_VER="$(echo "$DRV_VER" | xargs)"
        ok "GPU detected:   ${GPU_NAME} (Driver ${DRV_VER})"
        ok "GPU VRAM:       ${VRAM_TOTAL} MiB total, ${VRAM_USED} MiB used, ${VRAM_FREE} MiB free"
    else
        warn "nvidia-smi returned no GPU rows; CUDA acceleration may be unavailable."
    fi
else
    warn "nvidia-smi not found; cannot inspect GPU VRAM."
fi

# ==============================================================================
#  2. Toolchain & Workspace Checks
# ==============================================================================
section "2/6" "Toolchain & Repository Verification"

[[ -f "${ROOT_DIR}/Cargo.toml" ]] || fail "Cargo.toml not found in ${ROOT_DIR}"
ok "Found Clara OS Cargo workspace."

if command -v cargo >/dev/null 2>&1 && command -v rustc >/dev/null 2>&1; then
    ok "Rust toolchain: $(rustc --version)"
else
    fail "cargo / rustc not found in PATH."
fi

# Locate Dreadnought binary
RESOLVED_DREADNOUGHT="${DREADNOUGHT_BIN:-}"
if [[ -z "$RESOLVED_DREADNOUGHT" && -x "${DREADNOUGHT_REPO}/target/release/dreadnought" ]]; then
    RESOLVED_DREADNOUGHT="${DREADNOUGHT_REPO}/target/release/dreadnought"
elif [[ -z "$RESOLVED_DREADNOUGHT" ]] && command -v dreadnought >/dev/null 2>&1; then
    RESOLVED_DREADNOUGHT="$(command -v dreadnought)"
fi

# ==============================================================================
#  3. Release Binaries (Check & Auto-Build if Missing or --rebuild)
# ==============================================================================
section "3/6" "Release Binaries (clara-os, clara-ui, dreadnought)"

CLARA_OS_BIN="${ROOT_DIR}/target/release/clara-os"
CLARA_UI_BIN="${ROOT_DIR}/target/release/clara-ui"

if [[ "$REBUILD" -eq 1 || ! -x "$CLARA_OS_BIN" || ! -x "$CLARA_UI_BIN" ]]; then
    info "Building release binaries \`clara-os\` and \`clara-ui\` (offline)..."
    cargo build --manifest-path "${ROOT_DIR}/Cargo.toml" --release --offline --bin clara-os --bin clara-ui
fi

[[ -x "$CLARA_OS_BIN" ]] || fail "Missing executable: ${CLARA_OS_BIN}"
[[ -x "$CLARA_UI_BIN" ]] || fail "Missing executable: ${CLARA_UI_BIN}"
ok "clara-os:       ${CLARA_OS_BIN} ($(human_size "$CLARA_OS_BIN"))"
ok "clara-ui:       ${CLARA_UI_BIN} ($(human_size "$CLARA_UI_BIN"))"

if [[ "$REBUILD" -eq 1 || -z "$RESOLVED_DREADNOUGHT" || ! -x "$RESOLVED_DREADNOUGHT" ]]; then
    if [[ -f "${DREADNOUGHT_REPO}/Cargo.toml" ]]; then
        info "Building Dreadnought CUDA release binary from ${DREADNOUGHT_REPO}..."
        cargo build --manifest-path "${DREADNOUGHT_REPO}/Cargo.toml" --release --features cuda --bin dreadnought --offline
        RESOLVED_DREADNOUGHT="${DREADNOUGHT_REPO}/target/release/dreadnought"
    else
        fail "Dreadnought binary not found. Set DREADNOUGHT_BIN or DREADNOUGHT_REPO."
    fi
fi

[[ -x "$RESOLVED_DREADNOUGHT" ]] || fail "Dreadnought binary is not executable: ${RESOLVED_DREADNOUGHT}"
export DREADNOUGHT_BIN="$RESOLVED_DREADNOUGHT"
ok "dreadnought:    ${DREADNOUGHT_BIN} ($(human_size "$DREADNOUGHT_BIN"))"

# ==============================================================================
#  4. XDG Directories & Configuration Validation
# ==============================================================================
section "4/6" "Directories & Clara OS Configuration"

mkdir -p "$CONFIG_DIR" "$DATA_DIR" "$STATE_DIR" "$PID_DIR"
ok "Config dir:     ${CONFIG_DIR}"
ok "Data dir:       ${DATA_DIR}"
ok "State dir:      ${STATE_DIR}"

if [[ ! -f "$CONFIG_FILE" ]]; then
    warn "No config found at ${CONFIG_FILE}; generating default clara.toml..."
    DEFAULT_MAIN="unsloth/Qwen3.5-9B-GGUF"
    DEFAULT_DRAFT="unsloth/Qwen3.5-2B-GGUF"
    cat > "$CONFIG_FILE" <<EOF
persona_name = "Clara Pennington"

[inference]
engine = "dreadnought"
default_model = "${DEFAULT_MAIN}"
draft_model = "${DEFAULT_DRAFT}"
spec_enabled = true
spec_depth = 2
max_queued_requests = 16

[limits]
idle_tick_ms = 1000
allow_paid_apis = false
max_ram_mib = 4096
EOF
    ok "Created ${CONFIG_FILE}"
else
    ok "Config file:    ${CONFIG_FILE}"
fi

CHECK_OUT="$("$CLARA_OS_BIN" --check-config 2>&1)" || fail "clara-os --check-config failed: ${CHECK_OUT}"
ok "Config valid:   ${CHECK_OUT}"

# ==============================================================================
#  5. Model & Speculative Decoding Verification
# ==============================================================================
section "5/6" "Models & Speculative Decoding"

CFG_MAIN_MODEL="${CLARA_MODEL:-$(toml_get default_model "$CONFIG_FILE")}"
CFG_DRAFT_MODEL="$(toml_get draft_model "$CONFIG_FILE")"
CFG_SPEC_ENABLED="$(toml_get spec_enabled "$CONFIG_FILE")"
CFG_SPEC_DEPTH="$(toml_get spec_depth "$CONFIG_FILE")"
CFG_SPEC_DEPTH="${CFG_SPEC_DEPTH:-2}"

if [[ -n "$OVERRIDE_SPEC" ]]; then
    CFG_SPEC_ENABLED="false"
    export CLARA_SPEC_ENABLED="$OVERRIDE_SPEC"
fi

is_hf_repo_spec() {
    local spec="$1"
    [[ -z "$spec" ]] && return 1
    if [[ "$spec" =~ ^https?://huggingface\.co/.+$ ]]; then
        return 0
    fi
    if [[ ! -f "$spec" && ! "$spec" =~ ^(/|\.) && ! "$spec" =~ \.gguf$ && "$spec" =~ ^[^/[:space:]]+/[^/[:space:]]+$ ]]; then
        return 0
    fi
    return 1
}

MAIN_MODEL_PATH="$(resolve_model_path "$CFG_MAIN_MODEL")"
DRAFT_MODEL_PATH="$(resolve_model_path "$CFG_DRAFT_MODEL")"

if [[ -n "$MAIN_MODEL_PATH" && -f "$MAIN_MODEL_PATH" ]]; then
    ok "Main model:     ${MAIN_MODEL_PATH} (${C_MAGENTA}$(human_size "$MAIN_MODEL_PATH")${C_RESET})"
elif is_hf_repo_spec "$CFG_MAIN_MODEL"; then
    ok "Main model:     ${CFG_MAIN_MODEL} (Hugging Face repo)"
else
    fail "Main GGUF model not found: '${CFG_MAIN_MODEL}' (resolved: '${MAIN_MODEL_PATH}')"
fi

if [[ "$CFG_SPEC_ENABLED" == "true" ]]; then
    if [[ -n "$DRAFT_MODEL_PATH" && -f "$DRAFT_MODEL_PATH" ]]; then
        ok "Draft model:    ${DRAFT_MODEL_PATH} (${C_MAGENTA}$(human_size "$DRAFT_MODEL_PATH")${C_RESET})"
        ok "Speculative:    ${C_GREEN}ENABLED${C_RESET} (spec_depth=${CFG_SPEC_DEPTH})"
    elif is_hf_repo_spec "$CFG_DRAFT_MODEL"; then
        ok "Draft model:    ${CFG_DRAFT_MODEL} (Hugging Face repo)"
        ok "Speculative:    ${C_GREEN}ENABLED${C_RESET} (spec_depth=${CFG_SPEC_DEPTH})"
    else
        warn "spec_enabled=true but draft model was not found ('${CFG_DRAFT_MODEL}'). Dreadnought will run target-only."
    fi
else
    info "Speculative:    DISABLED (target-only mode)"
    if [[ -n "$DRAFT_MODEL_PATH" && -f "$DRAFT_MODEL_PATH" ]]; then
        info "Draft on disk:  ${DRAFT_MODEL_PATH} ($(human_size "$DRAFT_MODEL_PATH"))"
    elif is_hf_repo_spec "$CFG_DRAFT_MODEL"; then
        info "Draft repo:     ${CFG_DRAFT_MODEL} (Hugging Face repo)"
    fi
fi

# ==============================================================================
#  6. Launch
# ==============================================================================
section "6/6" "Launch Summary"

info "Launch mode:    ${C_BOLD}${MODE}${C_RESET}"
info "DREADNOUGHT_BIN=${DREADNOUGHT_BIN}"
info "Dreadnought:    http://${DREADNOUGHT_BIND_ADDR} (logs -> ${DREADNOUGHT_LOG})"
info "Daemon log:     ${DAEMON_LOG}"

if [[ "$CHECK_ONLY" -eq 1 ]]; then
    printf "\n%sAll preflight checks passed (--check-only). Ready to launch!%s\n" "${C_GREEN}${C_BOLD}" "${C_RESET}"
    exit 0
fi

DAEMON_PID=""
DREADNOUGHT_PID=""
stop_pid() {
    local pid="$1"
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 50); do
        if ! kill -0 "$pid" 2>/dev/null; then
            break
        fi
        sleep 0.1
    done
    if kill -0 "$pid" 2>/dev/null; then
        kill -KILL "$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
}
cleanup() {
    if [[ -n "$DAEMON_PID" ]] && kill -0 "$DAEMON_PID" 2>/dev/null; then
        printf "\n%sStopping clara-os daemon (PID %s)...%s\n" "${C_DIM}" "$DAEMON_PID" "${C_RESET}"
        stop_pid "$DAEMON_PID"
        rm -f "${PID_DIR}/clara-os.pid"
    fi
    if [[ -n "$DREADNOUGHT_PID" ]] && kill -0 "$DREADNOUGHT_PID" 2>/dev/null; then
        printf "%sStopping dreadnought (PID %s)...%s\n" "${C_DIM}" "$DREADNOUGHT_PID" "${C_RESET}"
        stop_pid "$DREADNOUGHT_PID"
        rm -f "${PID_DIR}/dreadnought.pid"
    fi
}
trap cleanup EXIT INT TERM

if [[ "$MODE" == "daemon-only" ]]; then
    printf "\n%sStarting clara-os daemon in foreground...%s\n" "${C_GREEN}${C_BOLD}" "${C_RESET}"
    exec "$CLARA_OS_BIN"
fi

if [[ -z "${DREADNOUGHT_URL:-}" ]]; then
    if command -v curl >/dev/null 2>&1 && curl -sf --connect-timeout 2 --max-time 5 "http://${DREADNOUGHT_BIND_ADDR}/health" >/dev/null 2>&1; then
        ok "Dreadnought already healthy at http://${DREADNOUGHT_BIND_ADDR}"
        export DREADNOUGHT_URL="http://${DREADNOUGHT_BIND_ADDR}"
    else
        info "Starting Dreadnought inference engine (logs -> ${DREADNOUGHT_LOG})..."
        mkdir -p "${STATE_DIR}/dreadnought-state"
        SPEC_FLAG="0"
        [[ "$CFG_SPEC_ENABLED" == "true" ]] && SPEC_FLAG="1"
        (
            export DREADNOUGHT_BIND="$DREADNOUGHT_BIND_ADDR"
            export DREADNOUGHT_UNIX_SOCKET="${STATE_DIR}/dreadnought.sock"
            export DREADNOUGHT_DATA_DIR="${STATE_DIR}/dreadnought-state"
            export DREADNOUGHT_MAX_CTX="${DREADNOUGHT_MAX_CTX:-4096}"
            export DREADNOUGHT_TARGET_MODEL="$MAIN_MODEL_PATH"
            if [[ "$CFG_SPEC_ENABLED" == "true" && -n "$DRAFT_MODEL_PATH" ]] && { [[ -f "$DRAFT_MODEL_PATH" ]] || is_hf_repo_spec "$CFG_DRAFT_MODEL"; }; then
                export DREADNOUGHT_DRAFT_MODEL="$DRAFT_MODEL_PATH"
                export DREADNOUGHT_SPEC_ENABLED="$SPEC_FLAG"
                export DREADNOUGHT_SPEC_DEPTH="$CFG_SPEC_DEPTH"
            fi
            exec "$DREADNOUGHT_BIN"
        ) >"$DREADNOUGHT_LOG" 2>&1 &
        DREADNOUGHT_PID=$!
        echo "$DREADNOUGHT_PID" > "${PID_DIR}/dreadnought.pid"

        info "Waiting for Dreadnought to load model weights into VRAM..."
        READY=0
        for i in $(seq 1 180); do
            if ! kill -0 "$DREADNOUGHT_PID" 2>/dev/null; then
                fail "Dreadnought exited during startup. Check ${DREADNOUGHT_LOG}"
            fi
            if command -v curl >/dev/null 2>&1 && curl -sf --connect-timeout 2 --max-time 5 "http://${DREADNOUGHT_BIND_ADDR}/health" >/dev/null 2>&1; then
                READY=1
                break
            fi
            sleep 1
        done
        [[ "$READY" -eq 1 ]] || fail "Timed out waiting for Dreadnought health check. Check ${DREADNOUGHT_LOG}"
        export DREADNOUGHT_URL="http://${DREADNOUGHT_BIND_ADDR}"
        ok "Dreadnought ready at ${DREADNOUGHT_URL} (PID ${DREADNOUGHT_PID})."
    fi
fi

if [[ "$MODE" == "both" ]]; then
    info "Starting clara-os daemon in background (logs -> ${DAEMON_LOG})..."
    "$CLARA_OS_BIN" >"$DAEMON_LOG" 2>&1 &
    DAEMON_PID=$!
    echo "$DAEMON_PID" > "${PID_DIR}/clara-os.pid"
    sleep 0.4
    if ! kill -0 "$DAEMON_PID" 2>/dev/null; then
        fail "clara-os daemon exited immediately. Check ${DAEMON_LOG}"
    fi
    ok "clara-os daemon running (PID ${DAEMON_PID})."
fi

printf "\n%sLaunching Clara OS Desktop UI...%s\n\n" "${C_GREEN}${C_BOLD}" "${C_RESET}"
"$CLARA_UI_BIN"
