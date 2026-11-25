#!/usr/bin/env bash
# Shared model-path resolution for the Iced and GPUI launchers.

resolve_model_path() {
    local path="$1"
    if [[ -z "$path" ]]; then
        return 0
    fi
    if [[ "$path" == ~/* ]]; then
        path="${HOME}/${path#~/}"
    fi
    if [[ -f "$path" ]]; then
        printf '%s' "$path"
    elif [[ -f "${ROOT_DIR}/models/${path}" ]]; then
        printf '%s' "${ROOT_DIR}/models/${path}"
    elif [[ -f "${DATA_DIR}/models/${path}" ]]; then
        printf '%s' "${DATA_DIR}/models/${path}"
    else
        printf '%s' "$path"
    fi
}
