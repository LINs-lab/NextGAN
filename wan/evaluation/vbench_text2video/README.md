# VBench Text-to-Video Evaluation

This directory keeps the upstream RCM prompt sets, VBench score aggregation and
optional VisionReward evaluator. Provenance is recorded in
[UPSTREAM.md](../UPSTREAM.md).

## Prompts

[prompts.json](prompts.json) contains the 944 VBench-T2V prompts, augmented
prompts and semantic `auxiliary_info`. It is the default prompt file for
[`generate_vbench`](../../scripts/generate_vbench.py).
[prompts_one_per_dimension.json](prompts_one_per_dimension.json) is a smaller
prompt set. Preserve the chosen prompt file and per-prompt sample count across
generation, validation and scoring.

## Generate, validate and score

Use the retained checkpoint generation tools and matching recipe described in
[Sampling and VBench](../../README.md#checkpoints-and-sampling). The old standalone
sampler and its causal/long-video examples have been removed. Current scripts
record checkpoint identity, prompts, seeds, time grid and worker layout.

The workflow is:

1. Generate with [generate_vbench.py](../../scripts/generate_vbench.py).
2. Check output coverage and decoding with
   [validate_vbench_generation.py](../../scripts/validate_vbench_generation.py).
3. Run [score_vbench.py](../../scripts/score_vbench.py), which checks offline
   assets, builds evaluation metadata, calls the prepared VBench runtime and
   validates result dimensions.
4. Aggregate scores after the requested dimensions have passed validation.

Run these commands from `wan/`, using the same prompt file and sample count
as generation:

```bash
python -m scripts.score_vbench \
  --videos-dir /path/to/generated-videos \
  --results-dir /path/to/vbench-results \
  --prompt-file evaluation/vbench_text2video/prompts.json \
  --num-samples 5 --num-gpus 8

python -m scripts.validate_vbench_results --result-dir /path/to/vbench-results
python evaluation/vbench_text2video/cal_scores.py --result_dir /path/to/vbench-results
```

The offline setup script prepares VBench under `third_party/vbench/`. To prepare only the evaluator, run `python scripts/prepare_vbench.py` from `wan/` with internet access. For offline installation pass `--archive /path/to/VBench.tar.gz` with the [pinned archive](https://codeload.github.com/Vchitect/VBench/tar.gz/45e79ec14e69a2187202c675d2dbce1a71843d53). You can repeat the command to verify installed files. See the [upstream notices](../UPSTREAM.md).

`cal_scores.py` preserves the upstream normalization ranges and dimension
weights, then combines Quality and Semantic scores with weights 4:1. It can
print a partial summary when dimensions are missing, so validate all 16
dimensions before treating the aggregate as a complete VBench result.

# VisionReward Evaluation

## Prerequisites

Run from `wan/`. VisionReward's upstream model code uses
`transformers==4.42.4`, while the training and checkpoint samplers require
`transformers>=4.56,<5`. Use a separate environment for this optional evaluator;
do not downgrade the training `.venv`.

```bash
python -m venv .venv-visionreward
source .venv-visionreward/bin/activate
python -m pip install 'torch==2.6.0' 'torchvision==0.21.0' \
  'transformers==4.42.4' 'numpy>=1.26,<2' decord tqdm nvidia-ml-py loguru
python -m pip install git+https://github.com/facebookresearch/pytorchvideo.git
```

The model (`THUDM/VisionReward-Video`) is downloaded automatically from
HuggingFace on first run. `--model_path` can select an already staged model.
The isolated environment recipe follows the upstream evaluator's transformer
version; GPU model loading, remote model-code compatibility and full scoring
have not been validated for this cleaned release.

### Run evaluation

```bash
# Single GPU
python -m evaluation.vbench_text2video.eval_vision_reward \
    --eval_info "$VIDEO_DIR/vbench_eval_info.json"

# Multi-GPU (videos are distributed across ranks)
torchrun --nproc_per_node=8 --module evaluation.vbench_text2video.eval_vision_reward \
    --eval_info "$VIDEO_DIR/vbench_eval_info.json"
```

### Output

Results are saved to `<output_dir>/vision_reward_scores.json`:

```json
{
  "mean_score": 0.1234,
  "num_videos": 4720,
  "video_results": [
    {"video_path": "...", "prompt": "...", "score": 0.1500},
    ...
  ]
}
```

## Optional VisionReward evaluation

VisionReward loads custom Python from a [pinned model revision](https://huggingface.co/zai-org/VisionReward-Video/tree/f60e47a5ce9c9082c5d1e508b737dc7cdb5a7c67). Review its code and terms before running this optional evaluator. For another model, pass a trusted local path with `--model_path` or use a repository ID and a reviewed `--revision`.
