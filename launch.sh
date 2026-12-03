#!/usr/bin/env bash
# ==============================================================================
#  Clara OS — Extensive Preflight & Launch Script
# ==============================================================================
#  Verifies hardware, toolchains, release binaries, XDG directories, config,
#  target/draft GGUF models, and speculative decoding settings with verbose
#  diagnostics before launching `clara-os`, `llama-server`, and `clara-gpui`.
#
#  `--clean` is conservative: it stops recorded PIDs and Clara binaries built
#  under this repository's target/ directory. `--force` broadens it to any
#  user-owned matching process or inference-port listener.
# ==============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${ROOT_DIR}/scripts/resolve-model-path.sh"
CONFIG_DIR="${CLARA_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/clara-os}"
DATA_DIR="${CLARA_DATA_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/clara-os}"
STATE_DIR="${CLARA_STATE_HOME:-${XDG_STATE_HOME:-$HOME/.local/state}/clara-os}"
CONFIG_FILE="${CONFIG_DIR}/clara.toml"
PID_DIR="${ROOT_DIR}/.pids"
DAEMON_LOG="${STATE_DIR}/clara-os-daemon.log"
LLAMA_SERVER_LOG="${STATE_DIR}/llama-server.log"
LLAMA_SERVER_BIND_ADDR="${LLAMA_SERVER_BIND:-127.0.0.1:8080}"

REBUILD=0
CHECK_ONLY=0
CLEAN=0
FORCE=0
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
   ║         Local-First Autonomous OS  •  llama.cpp Inference Engine     ║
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
  --clean          Stop recorded PIDs and Clara binaries built under this checkout's target/.
  --force          With --clean, also stop any user-owned clara-os/clara-gpui/llama-server
                   process or inference-port listener (broad, destructive sweep).
  --rebuild        Force release rebuild of clara-os and clara-gpui.
  --ui-only        Launch only clara-gpui (skip starting clara-os background daemon).
  --daemon-only    Start only the clara-os daemon in the foreground.
  --no-spec        Override spec_enabled=false for this launch (via CLARA_SPEC_ENABLED=0).
  -h, --help       Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check-only)   CHECK_ONLY=1; shift ;;
        --clean)        CLEAN=1; shift ;;
        --force)        FORCE=1; shift ;;
        --rebuild)      REBUILD=1; shift ;;
        --ui-only)      MODE="ui-only"; shift ;;
        --daemon-only)  MODE="daemon-only"; shift ;;
        --no-spec)      OVERRIDE_SPEC="0"; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              fail "Unknown option: $1 (try --help)" ;;
    esac
done

banner

stop_external_pid() {
    local pid="$1"
    local label="${2:-process}"
    [[ -n "$pid" && "$pid" =~ ^[0-9]+$ ]] || return 0
    if [[ "$pid" -eq "$$" ]]; then
        return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
        return 0
    fi
    info "Stopping ${label} (PID ${pid})..."
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
        if ! kill -0 "$pid" 2>/dev/null; then
            ok "Stopped ${label} (PID ${pid})."
            return 0
        fi
        sleep 0.1
    done
    kill -KILL "$pid" 2>/dev/null || true
    ok "Force-stopped ${label} (PID ${pid})."
}

STOPPED_PIDS=""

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
    [[ -n "$exe" && "$exe" == "${ROOT_DIR}/target/"* ]] || return 1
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
    [[ "$exe" == "${ROOT_DIR}/target/"* ]] || return 1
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
            warn "Recorded ${label} PID ${pid} resolves to ${exe:-an unreadable executable} outside ${ROOT_DIR}/target; stopping because --force."
        else
            warn "Skipping recorded ${label} PID ${pid}: executable is ${exe:-unreadable} (outside ${ROOT_DIR}/target; stale or reused PID file)."
            return 0
        fi
    fi
    stop_pid_once "$pid" "$label"
    rm -f "$pf"
}

clean_all_clara() {
    section "CLEAN" "Stopping Recorded ClaraOS Processes"

    info "Conservative clean: recorded PIDs plus Clara binaries under ${ROOT_DIR}/target only."

    # 1. Stop PIDs recorded in .pids/*.pid. llama-server may live outside target/.
    local pf
    if [[ -d "$PID_DIR" ]]; then
        for pf in "${PID_DIR}"/*.pid; do
            [[ -e "$pf" ]] || continue
            case "$(basename "$pf" .pid)" in
                llama-server*) stop_recorded_pidfile "$pf" 1 ;;
                *)             stop_recorded_pidfile "$pf" 0 ;;
            esac
        done
    fi

    # 2. Stop the dedicated PID recorded when launch-gpui.sh started llama-server.
    stop_recorded_pidfile "${STATE_DIR}/llama-server-gpui.pid" 1

    # 3. Stop clara-os/clara-gpui processes whose executable lives in this checkout.
    local uid pid proc_name exe
    uid="$(id -u)"
    if command -v pgrep >/dev/null 2>&1; then
        for proc_name in clara-gpui clara-os; do
            while IFS= read -r pid; do
                [[ -n "$pid" ]] || continue
                if pid_is_target_clara "$pid"; then
                    stop_pid_once "$pid" "${proc_name} (${ROOT_DIR}/target)"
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
    local llama_port=""
    if [[ "$LLAMA_SERVER_BIND_ADDR" == *:* ]]; then
        llama_port="${LLAMA_SERVER_BIND_ADDR##*:}"
    fi
    if [[ -n "$llama_port" && "$llama_port" =~ ^[0-9]+$ ]]; then
        local port_seen=0
        local port_left=0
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
                ok "No user-owned listener found on port ${llama_port}."
            elif [[ "$port_left" -eq 1 ]]; then
                warn "Port ${llama_port} is still in use; left alone (not recorded in a Clara PID file)."
            else
                ok "Port ${llama_port} released."
            fi
        else
            warn "Cannot inspect port ${llama_port}: neither ss nor lsof is available."
        fi
    fi

    # 6. Clean up stale IPC socket & lock files
    rm -f "${STATE_DIR}/runtime.sock" "${STATE_DIR}/runtime.lock"
    ok "Cleared runtime.sock and runtime.lock; processed recorded PID files."
}

if [[ "$CLEAN" -eq 1 ]]; then
    clean_all_clara
    exit 0
fi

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

# Locate llama-server binary
RESOLVED_LLAMA_SERVER="${LLAMA_SERVER_BIN:-}"
if [[ -z "$RESOLVED_LLAMA_SERVER" ]]; then
    for candidate in \
        "${HOME}/.local/share/clara-os/llama-cuda-sm120/bin/llama-server" \
        "${HOME}/.unsloth/llama.cpp/llama-server" \
        "${HOME}/Applications/llama.cpp/build/bin/llama-server" \
        "${HOME}/Applications/llama.cpp/llama-server"; do
        if [[ -x "$candidate" ]]; then
            RESOLVED_LLAMA_SERVER="$candidate"
            break
        fi
    done
fi
if [[ -z "$RESOLVED_LLAMA_SERVER" ]] && command -v llama-server >/dev/null 2>&1; then
    RESOLVED_LLAMA_SERVER="$(command -v llama-server)"
fi

# ==============================================================================
#  3. Release Binaries (Check & Auto-Build if Missing or --rebuild)
# ==============================================================================
section "3/6" "Release Binaries (clara-os, clara-gpui, llama-server)"

CLARA_OS_BIN="${ROOT_DIR}/target/release/clara-os"
CLARA_GPUI_BIN="${ROOT_DIR}/target/release/clara-gpui"

if [[ "$REBUILD" -eq 1 || ! -x "$CLARA_OS_BIN" ]]; then
    info "Building release binary \`clara-os\` (offline)..."
    cargo build --manifest-path "${ROOT_DIR}/Cargo.toml" --release --offline --bin clara-os
fi

if [[ "$REBUILD" -eq 1 || ! -x "$CLARA_GPUI_BIN" ]]; then
    info "Building nightly release binary \`clara-gpui\` (offline)..."
    cargo +nightly build --manifest-path "${ROOT_DIR}/Cargo.toml" --release --offline --bin clara-gpui
fi

[[ -x "$CLARA_OS_BIN" ]] || fail "Missing executable: ${CLARA_OS_BIN}"
[[ -x "$CLARA_GPUI_BIN" ]] || fail "Missing executable: ${CLARA_GPUI_BIN}"
ok "clara-os:       ${CLARA_OS_BIN} ($(human_size "$CLARA_OS_BIN"))"
ok "clara-gpui:     ${CLARA_GPUI_BIN} ($(human_size "$CLARA_GPUI_BIN"))"

if [[ -z "$RESOLVED_LLAMA_SERVER" || ! -x "$RESOLVED_LLAMA_SERVER" ]]; then
    fail "llama-server binary not found. Set LLAMA_SERVER_BIN or install llama-server in PATH."
fi

export LLAMA_SERVER_BIN="$RESOLVED_LLAMA_SERVER"
ok "llama-server:   ${LLAMA_SERVER_BIN} ($(human_size "$LLAMA_SERVER_BIN"))"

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
    DEFAULT_MAIN="Qwen3.8-27B-IQ3_XXS.gguf"
    DEFAULT_DRAFT="Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q8_0.gguf"
    cat > "$CONFIG_FILE" <<EOF
persona_name = "Clara Pennington"

[inference]
engine = "llamacpp"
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
        warn "spec_enabled=true but draft model was not found ('${CFG_DRAFT_MODEL}'). llama-server will run target-only."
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
info "LLAMA_SERVER_BIN=${LLAMA_SERVER_BIN}"
info "llama-server:   http://${LLAMA_SERVER_BIND_ADDR} (logs -> ${LLAMA_SERVER_LOG})"
info "Daemon log:     ${DAEMON_LOG}"

if [[ "$CHECK_ONLY" -eq 1 ]]; then
    printf "\n%sAll preflight checks passed (--check-only). Ready to launch!%s\n" "${C_GREEN}${C_BOLD}" "${C_RESET}"
    exit 0
fi

DAEMON_PID=""
LLAMA_SERVER_PID=""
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
    fi
    if [[ -n "$LLAMA_SERVER_PID" ]] && kill -0 "$LLAMA_SERVER_PID" 2>/dev/null; then
        printf "%sStopping llama-server (PID %s)...%s\n" "${C_DIM}" "$LLAMA_SERVER_PID" "${C_RESET}"
        stop_pid "$LLAMA_SERVER_PID"
    fi
    rm -f "${PID_DIR}/clara-os.pid" "${PID_DIR}/llama-server.pid"
}
trap cleanup EXIT INT TERM

if [[ "$MODE" == "daemon-only" ]]; then
    printf "\n%sStarting clara-os daemon in foreground...%s\n" "${C_GREEN}${C_BOLD}" "${C_RESET}"
    exec "$CLARA_OS_BIN"
fi

if [[ -z "${LLAMA_SERVER_URL:-}" ]]; then
    if command -v curl >/dev/null 2>&1 && curl -sf --connect-timeout 2 --max-time 5 "http://${LLAMA_SERVER_BIND_ADDR}/health" >/dev/null 2>&1; then
        ok "llama-server already healthy at http://${LLAMA_SERVER_BIND_ADDR}"
        export LLAMA_SERVER_URL="http://${LLAMA_SERVER_BIND_ADDR}"
    elif [[ -n "${MAIN_MODEL_PATH:-}" && -f "${MAIN_MODEL_PATH:-}" ]]; then
        info "Starting llama-server inference engine (logs -> ${LLAMA_SERVER_LOG})..."
        if [[ "$LLAMA_SERVER_BIND_ADDR" == *:* ]]; then
            LLAMA_HOST="${LLAMA_SERVER_BIND_ADDR%:*}"
            LLAMA_PORT="${LLAMA_SERVER_BIND_ADDR##*:}"
        else
            LLAMA_HOST="$LLAMA_SERVER_BIND_ADDR"
            LLAMA_PORT="8080"
        fi
        LLAMA_ARGS=(
            -m "$MAIN_MODEL_PATH"
            --host "$LLAMA_HOST"
            --port "$LLAMA_PORT"
            -c "${LLAMA_SERVER_CTX:-4096}"
            -ngl "${LLAMA_SERVER_NGL:-99}"
        )
        if [[ "$CFG_SPEC_ENABLED" == "true" && -n "${DRAFT_MODEL_PATH:-}" && -f "${DRAFT_MODEL_PATH:-}" ]]; then
            LLAMA_ARGS+=(--spec-draft-model "$DRAFT_MODEL_PATH" --spec-type draft-simple --spec-draft-n-max "${CFG_SPEC_DEPTH:-2}")
        fi
        "$LLAMA_SERVER_BIN" "${LLAMA_ARGS[@]}" >"$LLAMA_SERVER_LOG" 2>&1 &
        LLAMA_SERVER_PID=$!
        echo "$LLAMA_SERVER_PID" > "${PID_DIR}/llama-server.pid"

        info "Waiting for llama-server to load model weights into VRAM..."
        READY=0
        for i in $(seq 1 180); do
            if ! kill -0 "$LLAMA_SERVER_PID" 2>/dev/null; then
                fail "llama-server exited during startup. Check ${LLAMA_SERVER_LOG}"
            fi
            if command -v curl >/dev/null 2>&1 && curl -sf --connect-timeout 2 --max-time 5 "http://${LLAMA_SERVER_BIND_ADDR}/health" >/dev/null 2>&1; then
                READY=1
                break
            fi
            sleep 1
        done
        [[ "$READY" -eq 1 ]] || fail "Timed out waiting for llama-server health check. Check ${LLAMA_SERVER_LOG}"
        export LLAMA_SERVER_URL="http://${LLAMA_SERVER_BIND_ADDR}"
        ok "llama-server ready at ${LLAMA_SERVER_URL} (PID ${LLAMA_SERVER_PID})."
    else
        info "No local GGUF path resolved for pre-launch; clara-gpui will manage llama-server."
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
"$CLARA_GPUI_BIN"
