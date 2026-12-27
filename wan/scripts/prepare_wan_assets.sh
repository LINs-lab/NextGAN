#!/usr/bin/env bash
set -euo pipefail

# Run this on a Linux host with shared storage.
# The script downloads only missing files and never touches the dataset.

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ASSET_DATA_ROOT=${RCM_DATA_ROOT:-$ROOT/data}
BASE_DIR=${WAN_ASSET_ROOT:-$ASSET_DATA_ROOT/pretrained/wan_base}
DIFFUSERS_DIR=$BASE_DIR/diffusers
NATIVE_DIR=$BASE_DIR/native
REPO_1P3B=${WAN_1P3B_REPO:-Wan-AI/Wan2.1-T2V-1.3B-Diffusers}
REPO_14B=${WAN_14B_REPO:-Wan-AI/Wan2.1-T2V-14B-Diffusers}

download_model() {
    local repo=$1
    local destination=$2
    if [[ -f "$destination/model_index.json" ]]; then
        echo "[SKIP] model exists: $destination"
        return
    fi
    command -v hf >/dev/null 2>&1 || {
        echo "[ERROR] hf command not found; install huggingface_hub first" >&2
        exit 1
    }
    mkdir -p "$destination"
    echo "[INFO] downloading $repo -> $destination"
    hf download "$repo" --local-dir "$destination"
}

mkdir -p "$DIFFUSERS_DIR" "$NATIVE_DIR"
download_model "$REPO_1P3B" "$DIFFUSERS_DIR/Wan2.1-T2V-1.3B-Diffusers"
download_model "$REPO_14B" "$DIFFUSERS_DIR/Wan2.1-T2V-14B-Diffusers"

if [[ ! -s "$NATIVE_DIR/Wan2.1-T2V-1.3B.dcp/.metadata" ]]; then
    python "$ROOT/scripts/convert_diffusers_wan.py" \
        --diffusers "$DIFFUSERS_DIR/Wan2.1-T2V-1.3B-Diffusers" \
        --out-dir "$NATIVE_DIR" \
        --model-name Wan2.1-T2V-1.3B \
        --transformer-only \
        --to-dcp
else
    echo "[SKIP] converted 1.3B DCP exists"
fi

if [[ ! -s "$NATIVE_DIR/Wan2.1-T2V-14B.dcp/.metadata" ]]; then
    python "$ROOT/scripts/convert_diffusers_wan.py" \
        --diffusers "$DIFFUSERS_DIR/Wan2.1-T2V-14B-Diffusers" \
        --out-dir "$NATIVE_DIR" \
        --model-name Wan2.1-T2V-14B \
        --transformer-only \
        --to-dcp
else
    echo "[SKIP] converted 14B DCP exists"
fi

if [[ ! -s "$NATIVE_DIR/Wan2.1_VAE.pth" ]]; then
    python "$ROOT/scripts/convert_diffusers_wan.py" \
        --diffusers "$DIFFUSERS_DIR/Wan2.1-T2V-1.3B-Diffusers" \
        --out-dir "$NATIVE_DIR" \
        --model-name Wan2.1-T2V-1.3B \
        --vae-only
else
    echo "[SKIP] VAE exists"
fi

printf '\n[RESULT] Wan assets prepared under: %s\n' "$BASE_DIR"
find "$NATIVE_DIR" -maxdepth 2 -type f -o -type d | sort
