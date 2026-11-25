#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fixture_dir="$(mktemp -d)"
trap 'rm -rf "$fixture_dir"' EXIT

model_path="$fixture_dir/draft model.gguf"
: > "$model_path"
CONFIG_FILE="$fixture_dir/clara.toml"
printf 'draft_model = "%s"\n' "$model_path" > "$CONFIG_FILE"

assignment="$(sed -n '/^[[:space:]]*DRAFT_MODEL="$(awk /p' "$repo_root/launch-gpui.sh")"
eval "$assignment"

if [[ "$DRAFT_MODEL" != "$model_path" || ! -f "$DRAFT_MODEL" ]]; then
    printf 'draft path parsed incorrectly: <%s>\n' "$DRAFT_MODEL" >&2
    exit 1
fi

DATA_DIR="$fixture_dir/data"
ROOT_DIR="$repo_root"
mkdir -p "$DATA_DIR/models"
cp "$model_path" "$DATA_DIR/models/draft model.gguf"
source "$repo_root/scripts/resolve-model-path.sh"
resolved="$(resolve_model_path "draft model.gguf")"
[[ "$resolved" == "$DATA_DIR/models/draft model.gguf" ]]
