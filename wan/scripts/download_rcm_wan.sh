#!/usr/bin/env bash

set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
repo_id=worstcoder/rcm-Wan
endpoint=${HF_ENDPOINT:-https://huggingface.co}
asset_data_root=${RCM_DATA_ROOT:-$repo_root/data}
output_dir=${RCM_WAN_OUTPUT_DIR:-$asset_data_root/pretrained/rcm_trained/worstcoder-rcm-Wan}

# These trained rCM weights are optional comparison assets. NextGAN/GAN
# students initialize from separately converted official Wan base checkpoints.
# Additional release filenames may be passed explicitly as arguments.
if (( $# == 0 )); then
  files=(rCM_Wan2.1_T2V_1.3B_480p.pt)
else
  files=("$@")
fi

mkdir -p "$output_dir"
for filename in "${files[@]}"; do
  if [[ "$filename" == */* || "$filename" == .* ]]; then
    echo "invalid checkpoint filename: $filename" >&2
    exit 2
  fi
  destination="$output_dir/$filename"
  partial="$destination.partial"
  url="$endpoint/$repo_id/resolve/main/$filename"
  echo "downloading $url"
  curl --fail --location --retry 5 --retry-delay 5 \
    --continue-at - --output "$partial" "$url"
  mv "$partial" "$destination"
  sha256sum "$destination"
  stat --printf='%s bytes  %n\n' "$destination"
done
