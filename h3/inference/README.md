# MiniMax-H3 · FL2VA in ComfyUI

Use the CPU export tools with a trusted [FL2VA training checkpoint](../training/README.md). You can also start with a converted FL2VA adapter and go directly to the workflow below. The tools use PyTorch and safetensors from the training environment.

## Export a checkpoint

Run from the repository root. Set `CKPT` to a completed checkpoint folder containing `manifest.json` and `tensors/`. Use the original recipe file for the run. Each command creates a new output directory.

```bash
export CKPT=/shared/runs/fl2va/checkpoints/00250
export CONFIG=h3/training/recipe.json
export EXPORT=/shared/exports/fl2va
python h3/inference/tools/export_lora.py --checkpoint "$CKPT" --config "$CONFIG" \
  --variant fl2va --weights ema --output "$EXPORT/native"
python h3/inference/tools/convert_lora_comfyui.py --source "$EXPORT/native" \
  --fl2va-fixed4 --streaming --output "$EXPORT/comfyui"
```

The exporter checks the recipe digest, update counters, projection pairs and tensor shapes. Conversion verifies the saved factors and scales. Use `nextgan2-h3-fl2va.safetensors` with the workflows below. Store exports from different runs in separate folders.

For older schema-v2 checkpoints, supply the original experiment JSON with `--config`. The original four-step sampling profile is available under [tools/profiles](tools/profiles/fl2va-legacy.json). It is tied to its original checkpoint manifest.

## Generate with first and last frames

Use a ComfyUI installation with built-in MiniMax H3 audio/video nodes. From the repository root, set `COMFYUI` to that installation and `COMFY_PY` to its Python interpreter.

```bash
cp -R h3/inference/comfyui/ComfyUI-NextGAN "$COMFYUI/custom_nodes/"
"$COMFY_PY" -m pip install -r h3/inference/comfyui/ComfyUI-NextGAN/requirements.txt
mkdir -p "$COMFYUI/models/loras"
cp "$EXPORT"/comfyui/*.safetensors "$COMFYUI/models/loras/"
```

Place the following [Comfy-Org base files](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a) under `$COMFYUI/models/`, preserving the listed paths.

```text
diffusion_models/minimax_h3_fl2va_bf16.safetensors
text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors
vae/minimax_h3_video_vae_fp16.safetensors
vae/minimax_h3_audio_vae_fp32.safetensors
```

Restart ComfyUI and open the [interactive workflow](workflows/fl2va.json). Select your adapter in the NextGAN loader and supply both images. For the [API workflow](workflows/fl2va.api.json), set node 2's `lora_name`, put the images in ComfyUI's input directory and set nodes 18 and 19 to their filenames. Node 16 controls the output filename. The workflow requests 124 frames at 1344 × 768 and saves an MP4 with audio.

The conversion tests use CPU fixtures. End-to-end ComfyUI generation on the full model remains unverified.
