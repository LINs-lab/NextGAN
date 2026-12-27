# Third-Party Notices

Unless otherwise noted, original project code is licensed under the repository's [Apache License 2.0](./LICENSE). The adapted components below retain their upstream licenses and have been modified for this project.

| Component | Local scope | License |
|---|---|---|
| [PixelDiT](https://github.com/NVlabs/PixelDiT) | `imagenet/networks/backbone/pixeldit/{modules.py,model.py}` | [NVIDIA NSCLv1](./LICENSES/PixelDiT-NSCLv1.txt) |
| [PixNerd](https://github.com/MCG-NJU/PixNerd) | portions of the PixelDiT modules above, attributed by its [upstream NOTICE](./LICENSES/PixelDiT-NOTICE.txt) | [MIT](./LICENSES/MIT-NOTICES.txt) |
| [FD-Loss](https://github.com/Jiawei-Yang/FD-Loss) | adapted portions of `imagenet/networks/backbone/jit/{modules.py,denoiser.py,model.py}` and `imagenet/metrics/{eval_all_fds.py,frechet_distance/**,utils/**}` | [MIT](./LICENSES/MIT-NOTICES.txt) |
| [JiT](https://github.com/LTH14/JiT) | JiT-derived portions of `imagenet/networks/backbone/jit/{modules.py,model.py}` | [MIT](./LICENSES/MIT-NOTICES.txt) |
| [EVA-02](https://github.com/baaivision/EVA) / [rotary-embedding-torch](https://github.com/lucidrains/rotary-embedding-torch) | `imagenet/networks/backbone/dit/pos_embed.py` | [MIT](./LICENSES/MIT-NOTICES.txt) |
| [UCGM](https://github.com/LINs-lab/UCGM) | `imagenet/networks/backbone/dit/model.py`, adapted from its TiT implementation developed by Peng Sun | [Apache-2.0](./LICENSE) |
| [torch-fidelity](https://github.com/toshas/torch-fidelity) / [pytorch-fid](https://github.com/mseitzer/pytorch-fid) | Inception implementation in `imagenet/metrics/utils/perception_util.py` (torch-fidelity: Copyright 2020 Anton Obukhov) | [Apache-2.0](./LICENSE) |
| [torchvision](https://github.com/pytorch/vision) | upstream Inception blocks in `imagenet/metrics/utils/perception_util.py` | [BSD-3-Clause](./LICENSES/Torchvision-BSD-3-Clause.txt) |
| [Meta DINOv2](https://github.com/facebookresearch/dinov2) | `imagenet/networks/backbone/dit/swiglu_ffn.py` | [Apache-2.0](./LICENSE) |
| [OpenAI guided-diffusion](https://github.com/openai/guided-diffusion) | `center_crop_arr` in `imagenet/networks/representors/utils.py`; reference implementation for `compute_fid` in `imagenet/metrics/frechet_distance/metrics.py` | [MIT](./LICENSES/MIT-NOTICES.txt) |

The PixelDiT files above and their modifications are governed by NSCLv1, not Apache-2.0. Its [upstream NOTICE](./LICENSES/PixelDiT-NOTICE.txt), including Copyright (c) NVIDIA Corporation, is retained; the local scope table identifies the vendored files. NSCLv1 permits their use only for non-commercial research or evaluation. Copyright and permission notices for MIT-licensed components are consolidated in [MIT-NOTICES.txt](./LICENSES/MIT-NOTICES.txt).

External model weights, datasets, and separately installed dependencies remain subject to their respective upstream terms.

## Wan training and video evaluation

The Wan training tree includes Wan2.1, rCM and Imaginaire. Original attributions, scope and license texts are listed in the [Wan source inventory](wan/third_party/UPSTREAM.md).

The optional [VBench evaluator](wan/evaluation/UPSTREAM.md) is prepared locally from a [pinned source archive](https://github.com/Vchitect/VBench/blob/45e79ec14e69a2187202c675d2dbce1a71843d53/LICENSE). This repository includes a [compatibility patch](wan/evaluation/vbench/compatibility.patch) and file digests. Upstream components have separate terms, including [AMT](https://github.com/Vchitect/VBench/blob/45e79ec14e69a2187202c675d2dbce1a71843d53/vbench/third_party/amt/LICENSE) and the [BiFPN module](https://github.com/Vchitect/VBench/blob/45e79ec14e69a2187202c675d2dbce1a71843d53/vbench/third_party/grit_src/centernet2/centernet/modeling/backbone/bifpn_fcos.py). Review the non-commercial restrictions before using these components.

## H3 FL2VA

The H3 FL2VA trainer imports the MiniMax-H3 transformer, encoders and decoders from [Diffusers (Apache-2.0)](https://github.com/huggingface/diffusers/blob/main/LICENSE). Distributed training uses [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE). Obtain the model weights under the terms published with [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3).

## ImageNet scalar and vector comparison

The comparison runtime includes the DiT implementation adapted from UCGM, its EVA-02 rotary position embedding and DINOv2 feed-forward module under `imagenet/paper_comparison/runtime/networks/`. The representation preprocessing and metrics under that runtime have the same guided-diffusion, FD-Loss, torch-fidelity, pytorch-fid and torchvision attributions and license texts listed above.

## SolarWM

The [SolarWM NextGAN2 runtime](solarwm/README.md) adapts the MiniMax-H3 backend of [SolarWM](https://github.com/Junchao-cs/SolarWM) at revision `96b92a082ae860a082ad10e02b5d863857ccee4e`. The modified files are under `solarwm/overlay` and `solarwm/profiles`. The [upstream Apache-2.0 license](solarwm/LICENSE) and [NOTICE](solarwm/NOTICE) accompany them.
