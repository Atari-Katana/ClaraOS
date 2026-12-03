#!/usr/bin/env bash
# ==============================================================================
#  Clara OS — Full Workspace Rebuild Script
# ==============================================================================
#  Rebuilds all stable workspace crates (`clara-os`, libraries) and the nightly
#  `clara-gpui` desktop binary, then runs headless smoke checks on the built
#  binaries.
# ==============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${ROOT_DIR}/Cargo.toml"

PROFILE="release"
CLEAN=0
RUN_TESTS=0
RUN_CHECKS=0
OFFLINE_FLAG="--offline"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --clean)  CLEAN=1; shift ;;
        --debug)  PROFILE="debug"; shift ;;
        --test)   RUN_TESTS=1; shift ;;
        --check)  RUN_CHECKS=1; shift ;;
        --online) OFFLINE_FLAG=""; shift ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Rebuilds the entire Clara OS workspace (stable crates + nightly clara-gpui).

Options:
  --clean    Run 'cargo clean' before rebuilding
  --debug    Build debug profile instead of release (default: release)
  --check    Run 'cargo fmt --check' and workspace clippy (-D warnings)
  --test     Run workspace unit tests after building
  --online   Allow Cargo network access (default: --offline)
  -h, --help Show this help message
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

command -v cargo >/dev/null 2>&1 || {
    echo "✗ 'cargo' not found in PATH." >&2
    exit 1
}
grep -q '^nightly' <<<"$(rustup toolchain list)" || {
    echo "✗ Rust nightly toolchain is required for clara-gpui (install with: rustup toolchain install nightly)." >&2
    exit 1
}

PROFILE_FLAG=()
if [[ "$PROFILE" == "release" ]]; then
    PROFILE_FLAG=(--release)
fi

CARGO_OFFLINE=()
if [[ -n "$OFFLINE_FLAG" ]]; then
    CARGO_OFFLINE=("$OFFLINE_FLAG")
fi

if [[ "$CLEAN" -eq 1 ]]; then
    echo "• Cleaning build artifacts..."
    cargo clean --manifest-path "$MANIFEST"
fi

if [[ "$RUN_CHECKS" -eq 1 ]]; then
    echo "• Checking formatting (cargo fmt --all -- --check)..."
    cargo fmt --manifest-path "$MANIFEST" --all -- --check
    echo "• Running stable workspace clippy (cargo clippy --workspace --exclude clara-gpui --all-targets -- -D warnings)..."
    cargo clippy --manifest-path "$MANIFEST" --workspace --exclude clara-gpui --all-targets "${CARGO_OFFLINE[@]}" -- -D warnings
    echo "• Running nightly clippy for clara-gpui (cargo +nightly clippy -p clara-gpui --all-targets -- -D warnings)..."
    cargo +nightly clippy --manifest-path "$MANIFEST" -p clara-gpui --all-targets "${CARGO_OFFLINE[@]}" -- -D warnings
fi

echo "• Building stable workspace crates (${PROFILE})..."
cargo build --manifest-path "$MANIFEST" "${PROFILE_FLAG[@]}" "${CARGO_OFFLINE[@]}" --workspace --exclude clara-gpui

echo "• Building clara-gpui (${PROFILE}, nightly toolchain)..."
cargo +nightly build --manifest-path "$MANIFEST" "${PROFILE_FLAG[@]}" "${CARGO_OFFLINE[@]}" -p clara-gpui

if [[ "$RUN_TESTS" -eq 1 ]]; then
    echo "• Running stable workspace unit tests..."
    cargo test --manifest-path "$MANIFEST" "${CARGO_OFFLINE[@]}" --workspace --exclude clara-gpui
    echo "• Running clara-gpui unit tests (nightly toolchain)..."
    cargo +nightly test --manifest-path "$MANIFEST" "${CARGO_OFFLINE[@]}" -p clara-gpui
fi

TARGET_BIN_DIR="${ROOT_DIR}/target/${PROFILE}"
echo "• Running headless binary checks (${TARGET_BIN_DIR})..."
"${TARGET_BIN_DIR}/clara-os" --check-config
"${TARGET_BIN_DIR}/clara-gpui" --headless-check

echo "✓ Clara OS rebuild complete (${PROFILE})."
