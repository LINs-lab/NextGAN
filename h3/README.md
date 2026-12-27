# MiniMax-H3

NextGAN2.0 trains a single generator for video and stereo audio. The FL2VA task conditions generation on a prompt and keyframes.

| Goal | Entry point |
| --- | --- |
| Encode your clips and train | [Training guide](training/README.md) · [Recipe](training/recipe.json) |
| Resume training or sample | [Checkpoint guide](training/README.md#train-resume-and-sample) |
| Export an adapter and open the workflow | [Inference guide](inference/README.md) · [ComfyUI nodes](inference/comfyui/ComfyUI-NextGAN) |

Run training commands from `h3/training/` and export commands from the repository root. The training package uses Diffusers and PyTorch FSDP2. Obtain [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) separately and review its terms. Training clips and pretrained weights are external inputs.

For camera-controlled generation see [SolarWM](../solarwm/README.md).
