# ImageNet asset contracts

This guide describes the main ImageNet reproduction entry. The [four-arm comparison](paper_comparison/README.md) uses the same asset formats and its native training-checkpoint loader.

Run from `imagenet/`. Replace the template paths with your local assets. Model
weights and datasets are not included. Select only the assets needed by your
configuration; generator-only evaluation does not load training representations
or construct training algorithms, critics or optimizers. Current training checkpoints
provide `backbone` for online evaluation and `model._eval_generator.backbone.*`
for EMA, with strict network matching. Old training checkpoint layouts are not
supported. Pretrained initialization assets use the separate initialization loader.
The critic optimizer is stored as `critic_optimizer`, with critic network weights
under `model.matchers.<index>.critic.*`.

## Training assets

| Configuration field | Required contents |
| --- | --- |
| `data.data_dir`, `data.name: in1k` | ImageFolder class directories, either directly below the path or below its `train/` directory. Class ordering follows ImageFolder. |
| `data.data_dir`, `data.name: in1k_latent` | `.safetensors` shards with `latents` and `latents_flip` shaped `[N,C,H,W]`, and integer `labels` shaped `[N]`. Both latent arrays must use the same encoder and scale. |
| `experiment.init_weights` | Weights matching `network.name`, architecture parameters and any `network.adapter` conventions. Training starts at step zero with fresh optimizers. |
| `experiment.resume` | A training checkpoint with optimizers and a matching schedule: GAN version 2 at a complete G update, or TBSM version 1 including pending gradients. Takes precedence over initialization. |
| Representation `mae_b` / `ckpt_path` | A state dictionary matching timm `vit_base_patch16_224.mae` with `num_classes=0`; `.safetensors` or a PyTorch checkpoint. The loader checks keys strictly. A generic MAE pretraining checkpoint may require conversion. |
| Representation `siglip2_b` / `ckpt_path` | A local Transformers model directory for `google/siglip2-base-patch16-256`, containing configuration and weights. |
| Representation `resnet18` / `ckpt_path` | A torchvision ResNet18 state dictionary, including the original classifier; features are extracted after loading the full backbone. |
| `latent.decoder_path`, `decoder_type: sdvae` | A local Diffusers `AutoencoderKL` directory, including configuration and weights. The multiplier must match the stored data convention. |
| `latent.decoder_path` and `latent.stat_path`, `decoder_type: vavae` | A converted Diffusers AutoencoderKL decoder and a PyTorch statistics file with `mean` and `std` tensors; see [the VA-VAE implementation](networks/vaes/vavae.py). The verified DiT recipes use this converted decoder with 32 channels and 16× downsampling; match the exact initialization, latent preprocessing and statistics. |

Explicit representation paths override the fallback paths under
`$DM_MODEL_ZOO/pretrained/`. Setting `DM_MODEL_ZOO` alone does not populate them.
Keep ImageFolder data fixed while reusing its cached file index; remove the
index or choose a fresh `data.cache_dir` after changing nested image contents.

## Prepare the ImageNet DiT-XL/1 inputs

The original and shared-alpha NextGAN2 DiT recipes use the same 32-channel VA-VAE. These commands reproduce the training checkpoint's initialization, converted decoder and statistics. Run from `imagenet/` with the Hugging Face CLI installed and `DM_MODEL_ZOO` set to a writable directory.

```bash
model="$DM_MODEL_ZOO/pretrained"
release="$PWD"
mkdir -p "$model"/{ucgm,vavae,mae,resnet}
init='outputs/training_few_steps/in1k256_tit_xl_vavae/checkpoints/0000000.pt'
stat='buffers/vaes/stat/vavae_f16d32_256.pt'
hf download sp12138sp/UCGM "$init" "$stat" \
  --revision 70390166373abc2fac49d722ffa1757d6d09bd0b --local-dir "$model/ucgm"
hf download REPA-E/vavae-hf diffusion_pytorch_model.safetensors \
  --revision 7c3f57d13ffcfbe3d750e787622fed985343515c --local-dir "$model/vavae"
cp configs/assets/vavae_f16d32.json "$model/vavae/config.json"
curl -fL --retry 3 -o "$model/mae/vit_base_patch16_224.mae.pth" \
  https://huggingface.co/timm/vit_base_patch16_224.mae/resolve/a64dffd137c0cc3b09d9a1f55fa70fbddd3bf53a/pytorch_model.bin
curl -fL --retry 3 -o "$model/resnet/resnet18-f37072fd.pth" \
  https://download.pytorch.org/models/resnet18-f37072fd.pth
hf download google/siglip2-base-patch16-256 \
  --revision 3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab \
  --include '*.json' 'model.safetensors' --local-dir "$model/siglip2/siglip2-base-patch16-256"
(cd "$model" && sha256sum --check "$release/configs/assets/dit-vavae.sha256")
```

Set `experiment.init_weights` to `$model/ucgm/$init`, `latent.decoder_path` to `$model/vavae`, and `latent.stat_path` to `$model/ucgm/$stat`, using the expanded paths. The supplied decoder configuration matches the training file byte for byte. The [manifest](configs/assets/dit-vavae.sha256) records the original SHA256 values for the initialization, decoder, statistics and representation inputs.

To build the latent dataset, supply the ImageNet training ImageFolder. Set `LATENTS` to a new or empty output directory with a common parent filesystem visible to all ranks.

```bash
torchrun --standalone --nproc-per-node=8 scripts/encode_latents_vavae.py \
  --data_dir "$IMAGENET_TRAIN" --output_dir "$LATENTS" --image_size 256 \
  --vae_path "$model/vavae" --stat_path "$model/ucgm/$stat"
```

Each image contributes one row containing the original and horizontally flipped posterior means and one ImageFolder label. Ranks partition input indices without padding. The encoder applies the UCGM channel mean and standard deviation once. Set `data.data_dir` to `$LATENTS` and keep `latent.multiplier: 1.0`. Shards become visible together when the final row count matches the selected inputs. Use a separate output directory for a subset or rerun.

## SD-VAE latent convention

The local safetensors loader returns `stored_latent * latent.multiplier`. The
SD-VAE decoder divides generated latents by that same multiplier. The public
templates use `0.18215`, four channels and a downsampling ratio of eight.
Store raw posterior means when following this convention; supplying latents
already scaled by `0.18215` would apply the factor twice. The optional NumPy
loader expects NHWC arrays in `<split>_moments.npy`,
`<split>_moments_flip.npy`, and `<split>_targets.npy`; despite the filenames,
it reads latent values directly and does not sample a posterior.

[UCGM's SD-VAE encoder](https://github.com/LINs-lab/UCGM/blob/main/autoencs/sdvae.py)
exports unscaled posterior means. It maps `sdvae_f8c4` to the MSE VAE and
`sdvae_ema_f8c4` to the EMA VAE. Its
[SD-VAE training configuration](https://github.com/LINs-lab/UCGM/blob/main/configs/training_multi_steps/in1k256_tit_xl_sdvae.yaml)
uses data from `sdvae_f8c4`, disables latent normalization, applies `0.18215`,
and selects an EMA decoder. The public templates retain that combination;
the encoder and decoder variant names are not interchangeable asset aliases.
When reproducing another checkpoint, follow its actual preprocessing and VAE
choices. Shape compatibility alone does not verify the latent distribution.

The upstream [data exporter](https://github.com/LINs-lab/UCGM/blob/main/data.py)
writes the three safetensors keys above. Its
[256-pixel launcher](https://github.com/LINs-lab/UCGM/blob/main/scripts/data/in1k256.sh)
iterates over several VAE configurations; select the intended SD-VAE variant
when preparing these templates instead of treating all outputs as equivalent.

## Evaluation assets

Set `DM_MODEL_ZOO` and `DM_DATA_ZOO` before using `scripts/eval.sh`.
`evaluation.models` chooses evaluation encoders independently of the training
representations. The public templates request Inception only.

Inception weights are cached at
`$DM_MODEL_ZOO/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth`,
or the path selected by `DM_INCEPTION_CKPT`. The loader can download missing
weights from the torch-fidelity release. Prepopulate this file for offline runs.
Reference statistics live in `$DM_DATA_ZOO/fid_stats`, or `DM_FID_STATS_DIR`:

- `jit_in256_stats.npz` produces the `FID(JiT)` row.
- `guided_diffusion_stats.npz` produces the `FID(ADM)` row.

At least one file must exist for Inception evaluation; an absent second file
is skipped with a warning. Each must contain `mu` and `sigma` for the matching
feature extractor and dataset. Other evaluation representations require their
own statistics and cached weights. Precision/recall additionally needs the
reference data selected by `evaluation.prc_ref_dir`.

## Comparing evaluations

Use the same decoder, normalization statistics, class mapping and ImageNet split when comparing FID. Record their versions or hashes alongside the generator checkpoint and evaluation seed.
