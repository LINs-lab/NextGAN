# Upstream sources and local adaptations

This note describes the video source layout. Original copyright, SPDX and
license headers remain in their respective files. It does not assign one
upstream revision to the complete local tree.

| Component | Source reference | Current local scope | Local license text |
| --- | --- | --- | --- |
| NVIDIA rCM | [NVlabs/rcm](https://github.com/NVlabs/rcm) | Native methods under `method/models/rcm*.py`, recipes under `method/configs/experiments/rcm/`, and attributed shared Wan components under `method/` | [../LICENSES/rCM-Apache-2.0.txt](../LICENSES/rCM-Apache-2.0.txt), Apache-2.0 where identified by retained headers |
| Imaginaire infrastructure | [Imaginaire bundled with rCM](https://github.com/NVlabs/rcm/tree/main/imaginaire); [Imaginaire project](https://github.com/NVlabs/imaginaire) | Configuration, lazy construction, model/trainer interfaces, checkpoint/I/O and callback infrastructure under `third_party/imaginaire/` | [imaginaire/LICENSE.txt](imaginaire/LICENSE.txt), Apache-2.0 as identified by retained source headers |
| Wan2.1 | [Wan-Video/Wan2.1](https://github.com/Wan-Video/Wan2.1) | Wan-derived DiT/VAE components under `method/backbones/`; derived source retains the Alibaba Wan Team attribution and NVIDIA adaptation headers | [../LICENSE.txt](../LICENSE.txt), Apache-2.0 text distributed with the video source |

The Imaginaire package here was retained from the rCM-based video integration;
the separate Imaginaire project link is a project reference, not a claim that
this local package is an unmodified checkout of that repository. No verified
upstream revision for the entire rCM, Imaginaire or Wan-derived source tree is
asserted by this note.

The evaluation-specific rCM and VBench revision records are in
[../evaluation/UPSTREAM.md](../evaluation/UPSTREAM.md). Those revisions describe
the scopes identified there and must not be used as provenance for unrelated
training, model or infrastructure files. The optional VBench installer retains upstream notices in the local `third_party/vbench/` checkout. The adapted YAML handler defaults to safe loading.

## Gradient norm implementation

The former `method/runtime/torch_future.py` backport and unused
`method/backbones/wan21_jvp_test.py` carried NVIDIA proprietary/confidential
headers. Both files have been removed from the release tree; their headers
were not stripped or relabeled with another license.

[`method/runtime/grad_norm.py`](../method/runtime/grad_norm.py) is a small project
adapter using PyTorch 2.6's public `torch.nn.utils.get_total_norm` and
`torch.nn.utils.clip_grads_with_norm_` APIs. It materializes a DTensor norm before
scaling gradients and returning the global value. The public exports and their
implementation can be inspected in the installed PyTorch 2.6 source or the
official [namespace exports](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/nn/utils/__init__.py)
and [gradient clipping implementation](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/nn/utils/clip_grad.py).
The adapter calls the installed dependency; no PyTorch implementation has been
copied into the release tree. PyTorch retains its own
[license](https://github.com/pytorch/pytorch/blob/v2.6.0/LICENSE).

The old unused pipeline-parallel mesh option is not exposed. No retained caller
passes such a mesh. Parameter iterables are materialized once, so direct calls
using a generator both compute the norm and scale the gradients; the former
backport exhausted that generator before its clipping pass. The in-tree
training optimizer-step path remains separate and unchanged.

## Directory mapping

Paths in this table are relative to `wan/`.
Earlier paths document source history only; they are not retained import aliases.

| Earlier local scope | Current scope |
| --- | --- |
| `imaginaire/` | `third_party/imaginaire/` |
| Native rCM distillation and causal training under `rcm/` (later `third_party/rcm/`) | `method/models/rcm*.py`, `method/objectives/rcm/`, and `method/configs/experiments/rcm/` |
| Video algorithm losses and trackers under `methods/` | `method/objectives/` |
| Video representors under `networks/representors/` | `method/representations/` |
| Project video models under `rcm/models/` | `method/models/` |
| Public recipe constructors under `rcm/configs/` | `method/configs/experiments/` and `method/configs/builders/` |
| Shared Wan backbones, LoRA and VAE/tokenizer implementation | `method/backbones/` |
| Shared distributed, decoder and numerical helpers | `method/runtime/` |
| Project training/checkpoint and sampling support | `method/training/`, `method/checkpointing/`, `method/sampling/` |

## Local changes

The retained source is modified integration code. Local changes include the
NextGAN/NextGAN2/TBSM video methods, LoRA and frozen representation extraction,
context parallelism and decoder execution, tracker/optimizer scheduling,
checkpoint and EMA handling, callback dispatch, and validation for public
training and sampling entry points. The package refactor separates project
methods from native rCM extensions and redirects their imports to the current
shared implementations.

`method/models/wan_base.py` owns method-neutral Wan precision, network
construction and CP synchronization. `representation_base.py` holds shared LoRA,
feature, decoder and rollout support. NextGAN2 no longer inherits TBSM training
logic. Native rCM keeps its teachers, fake-score, targets and EMA in its method
implementation while reusing the neutral base. Historical package, module,
script and class aliases have been removed. Only current import paths are
distributed; old pickles referencing removed names are not supported. Directory
placement under `method/` does not replace inherited upstream attributions or
licenses. Source attribution does not require retaining historical import names.

External model weights, downloaded datasets and separately installed packages
remain subject to their respective upstream terms. The license copies here
cover source notices and do not bundle those assets.
