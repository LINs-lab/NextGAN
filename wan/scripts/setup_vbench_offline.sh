#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
CACHE="${VBENCH_CACHE_DIR:-$ROOT/runs/vbench/vbench_cache}"

HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}
cd "$ROOT"
source .venv/bin/activate
python scripts/prepare_vbench.py

UV_BIN=$(command -v uv || true)
if [[ -z "$UV_BIN" ]]; then
  echo "uv is required to install into this pip-less virtualenv." >&2
  exit 2
fi
uv pip install --python "$ROOT/.venv/bin/python" -r evaluation/vbench_requirements_shared.txt
uv pip install --python "$ROOT/.venv/bin/python" --no-build-isolation \
  'detectron2@git+https://github.com/facebookresearch/detectron2.git@a2f4a8771ab77e8411c26b27f24f9489a28a2453'

mkdir -p \
  "$CACHE/clip_model" "$CACHE/umt_model" "$CACHE/amt_model" \
  "$CACHE/raft_model" "$CACHE/dino_model" \
  "$CACHE/aesthetic_model/emb_reader" "$CACHE/pyiqa_model" \
  "$CACHE/grit_model" "$CACHE/caption_model" "$CACHE/ViCLIP"

download() {
  local url=$1
  local output=$2
  local expected_size=${3:-}
  if [[ -n "$expected_size" && -e "$output" && $(stat -Lc %s "$output") -ne $expected_size ]]; then
    echo "Discarding incomplete download: $output" >&2
    unlink "$output"
  fi
  if [[ ! -s "$output" ]]; then
    curl --fail --location --retry 5 --continue-at - --output "$output" "$url"
  fi
  if [[ -n "$expected_size" && $(stat -Lc %s "$output") -ne $expected_size ]]; then
    echo "Wrong download size for $output (expected $expected_size)" >&2
    exit 1
  fi
}

download "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt" \
  "$CACHE/clip_model/ViT-B-32.pt" 353976522
download "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt" \
  "$CACHE/clip_model/ViT-L-14.pt" 932768134
download "${HF_ENDPOINT}/OpenGVLab/VBench_Used_Models/resolve/main/l16_ptk710_ftk710_ftk400_f16_res224.pth" \
  "$CACHE/umt_model/l16_ptk710_ftk710_ftk400_f16_res224.pth" 607024201
download "${HF_ENDPOINT}/lalala125/AMT/resolve/main/amt-s.pth" \
  "$CACHE/amt_model/amt-s.pth" 12038359
download "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth" \
  "$CACHE/dino_model/dino_vitbase16_pretrain.pth" 343242485
download "${HF_ENDPOINT}/trl-lib/ddpo-aesthetic-predictor/resolve/main/aesthetic-model.pth" \
  "$CACHE/aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth" 3714759
download "${HF_ENDPOINT}/chaofengc/IQA-PyTorch-Weights/resolve/main/musiq_spaq_ckpt-358bb6af.pth" \
  "$CACHE/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth" 108610983
download "${HF_ENDPOINT}/OpenGVLab/VBench_Used_Models/resolve/main/grit_b_densecap_objectdet.pth" \
  "$CACHE/grit_model/grit_b_densecap_objectdet.pth" 417381733
download "${HF_ENDPOINT}/spaces/xinyu1205/recognize-anything/resolve/main/tag2text_swin_14m.pth" \
  "$CACHE/caption_model/tag2text_swin_14m.pth" 4478705095
download "${HF_ENDPOINT}/OpenGVLab/VBench_Used_Models/resolve/main/ViClip-InternVid-10M-FLT.pth" \
  "$CACHE/ViCLIP/ViClip-InternVid-10M-FLT.pth" 1710545812
if [[ ! -s "$CACHE/ViCLIP/bpe_simple_vocab_16e6.txt.gz" ]]; then
  python - "$CACHE/ViCLIP/bpe_simple_vocab_16e6.txt.gz" <<'PY'
import shutil
import sys
from pathlib import Path
import clip.simple_tokenizer

source = Path(clip.simple_tokenizer.default_bpe())
target = Path(sys.argv[1])
target.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(source, target)
PY
fi

mkdir -p "$CACHE/raft_model/models"
download "${HF_ENDPOINT}/sbalani/raft-things/resolve/main/raft-things.pth" \
  "$CACHE/raft_model/models/raft-things.pth" 21108000

if [[ ! -f "$CACHE/dino_model/facebookresearch_dino_main/hubconf.py" ]]; then
  dino_revision="7c446df5b9f45747937fb0d72314eb9f7b66930a"
  dino_tar="$CACHE/dino_model/dino-$dino_revision.tar.gz"
  download "https://codeload.github.com/facebookresearch/dino/tar.gz/$dino_revision" \
    "$dino_tar"
  printf '%s  %s\n' b4e56a51a36a10b5d0a26ce44966efd4499b7cf08ce8675a04127780d05394d1 "$dino_tar" | sha256sum --check -
  mkdir -p "$CACHE/dino_model/facebookresearch_dino_main"
  tar -xzf "$dino_tar" --strip-components=1 \
    -C "$CACHE/dino_model/facebookresearch_dino_main"
  unlink "$dino_tar"
fi

HF_ENDPOINT="$HF_ENDPOINT" python - "$CACHE/bert-base-uncased" <<'PY'
import sys
from pathlib import Path
from transformers import BertModel, BertTokenizer

target = Path(sys.argv[1])
if not (target / "config.json").is_file() or not (target / "vocab.txt").is_file():
    target.mkdir(parents=True, exist_ok=True)
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertModel.from_pretrained("bert-base-uncased")
    tokenizer.save_pretrained(target)
    model.save_pretrained(target, safe_serialization=False)
PY

export PYTHONPATH="$ROOT/third_party/vbench:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python scripts/preflight_vbench.py --cache-dir "$CACHE"
