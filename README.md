<h1 align="center">NextGAN &amp; NextGAN2.0</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2611.06270"><img src="assets/readme/nextgan-paper.svg" alt="NextGAN paper on arXiv, 2611.06270"></a>
  &nbsp;
  <a href="#nextgan20"><img src="assets/readme/nextgan2-paper.svg" alt="NextGAN2.0 manuscript in preparation"></a>
</p>

<p align="center">
  <a href="https://lins-lab.github.io/NextGAN/"><strong>Project page</strong></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/LINs-lab/NextGAN-Models"><strong>Hugging Face</strong></a> &nbsp;·&nbsp;
  <a href="https://lins-lab.github.io/NextGAN/#gallery"><strong>Sample gallery</strong></a> &nbsp;·&nbsp;
  <a href="https://lins-lab.github.io/NextGAN/#video"><strong>▶ Video overview (1:54)</strong></a>
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#papers-and-citation">Citation</a>
</p>

**From optimal transport to adversarial training.** We borrow velocity regression from Flow Matching to train a critic. [NextGAN](#nextgan) learns the field as the gradient of a scalar potential. [NextGAN2.0](#nextgan20) predicts it directly.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (max-width: 640px)" srcset="assets/readme/nextgan-fields-mobile.jpg">
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/nextgan-fields.jpg">
    <source media="(max-width: 640px)" srcset="assets/readme/nextgan-particle-flow-mobile.gif">
    <img src="assets/readme/nextgan-particle-flow.gif" width="100%" alt="Eight rounds in 2D. NextGAN shapes a surface and NextGAN2.0 fits a vector field. With each field fixed, the generator moves orange points toward blue rings.">
  </picture>
</p>

In each round, the [critic](assets/readme/nextgan-fields.jpg) updates the field and the [generator](assets/readme/nextgan-feedback.jpg) uses it to move the orange points toward the blue rings.

## How it works

### 1. The geometry of optimal transport

How much energy does it take to transport the generated feature distribution $P_\theta$ to the real feature distribution $Q$? In the [Benamou–Brenier formulation](https://doi.org/10.1007/s002110050002), half the squared Wasserstein-2 distance is the minimum kinetic energy integrated over time.

```math
\tfrac12 W_2^2(P_\theta,Q)
=\inf_{\rho,b}\ \tfrac12\int_0^1
\mathbb E_{\rho_t}\lVert b_t(x)\rVert^2\,dt.
```

Here $b_t$ is the velocity field that transports mass along a path $\rho_t$ from $P_\theta$ to $Q$. To obtain velocity targets from samples, we choose a simple path whose derivative we can compute directly.

### 2. Velocity regression with Flow Matching

We borrow the velocity prediction task from [Flow Matching](https://arxiv.org/abs/2210.02747). A straight path $x_\alpha=(1-\alpha)x_p+\alpha x_r$ from a generated feature $x_p$ to a real feature $x_r$ has a known velocity $\dot x_\alpha=x_r-x_p$. This gives the critic a training target.

```math
\mathcal L_D(a)=\tfrac12\mathbb E\big\lVert
\underbrace{a(x_\alpha)}_{\text{critic prediction}}
-\underbrace{(x_r-x_p)}_{\text{velocity } \Delta}
\big\rVert^2.
```

We sample $\alpha$ uniformly on $[0,1]$ and give the critic the position $x_\alpha$ while keeping $\alpha$ hidden. The critic learns one field across all interpolation times. In [round 3](assets/readme/nextgan-fields.jpg), the dark arrow is the prediction and the red arrow is the velocity target.

### 3. From regression to a variational game

Expanding the square gives $\mathcal L_D=\tfrac12\mathbb E\lVert\Delta\rVert^2-\mathcal J$. With the generator fixed, the first term is constant. Fitting the critic therefore **maximizes** $\mathcal J$. The generator aims to **minimize** the largest payoff the critic can achieve.

```math
\begin{gathered}
\min_\theta\ \sup_{a\in\mathcal C}\ \mathcal J(P_\theta,Q;a) \\[6pt]
\mathcal J = \mathbb E\big[\,
\underbrace{a(x_\alpha)^\top\Delta}_{\text{alignment}}
-\underbrace{\tfrac12\lVert a(x_\alpha)\rVert^2}_{\text{field energy}}
\,\big]
\end{gathered}
```

With prescribed paths and a time-independent field, this payoff defines a discrepancy inspired by $W_2$. Both papers use it, with different **critic representations** and **generator updates**.

| | NextGAN | NextGAN2.0 |
| --- | --- | --- |
| Field class $\mathcal C$ | Gradients of scalar potentials | General vector fields |
| Critic field $a(x)$ | $\nabla_x u_\phi(x)$ | $v_\phi(x)$ |
| Generator loss | $-\mathbb E[u_\phi(x_p)]$ | $\mathcal J(P_\theta,Q;v_\phi)$ |

- **NextGAN** raises the potential at the generated endpoint. The orange points move downhill on the plotted surface $-u_\phi$.
- **NextGAN2.0** differentiates the full payoff. Moving $x_p$ changes both $\Delta$ and $x_\alpha$. The first change gives the predicted vector. The second adds the [gold correction](assets/readme/nextgan-feedback.jpg), producing the purple arrow.

**At inference**, we discard the critic. The generator produces samples without integrating the learned velocity field.

[Interactive training](https://lins-lab.github.io/NextGAN/#research) · [NextGAN Figure 2](assets/readme/nextgan-pipeline.png) · [NextGAN critic](imagenet/methods/nextgan.py#L10-L43) · [NextGAN generator](imagenet/methods/nextgan.py#L45-L50) · [NextGAN2.0 implementation](imagenet/methods/nextgan2.py)

## Results

[ImageNet](#imagenet-results) · [Wan2.1](#wan21) · [MiniMax-H3](#minimax-h3) · [Detailed results and ablations](docs/results/README.md)

### ImageNet results

**Class-conditional generation · 256 × 256 · one generator call without classifier-free guidance.** For each run, we report the lowest FID-50K (ADM) and the Inception Score (IS) at the same EMA checkpoint.

| Method | Generator | Best FID ↓ | Step | IS ↑ | FID at 100K ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| NextGAN | DiT-XL/1 + VA-VAE | **1.27** | [95K](assets/readme/imagenet-reproduction.csv) | 258.9 | 1.30 |
| NextGAN | JiT-B | **2.75** | [75K](assets/readme/imagenet-jit-reproduction.csv) | 213.0 | 2.93 |
| NextGAN2.0 | DiT-XL/1 + VA-VAE | **2.56** | [70K](docs/results/imagenet-shared-alpha.csv) | 303.4 | 3.11 |

[DiT weights](https://huggingface.co/LINs-lab/NextGAN-Models/tree/main/imagenet) · [Checkpoint scores](docs/results/README.md#imagenet-checkpoints) · [Ablations](docs/results/README.md#imagenet-ablations)

### Wan2.1

**Text to video · 832 × 480 · 81 frames.** We report VBench total scores (%) over 944 prompts with five videos per prompt. NFE counts generator calls per video. **Bold** marks the highest score at each model size and NFE.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">VBench ↑</th>
      <th colspan="3" align="center">Wan2.1 · 1.3B</th><th colspan="3" align="center">Wan2.1 · 14B</th>
    </tr>
    <tr>
      <th align="center">1 NFE</th><th align="center">2 NFE</th><th align="center">4 NFE</th>
      <th align="center">1 NFE</th><th align="center">2 NFE</th><th align="center">4 NFE</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">DMD2</td>
      <td align="center">78.61</td><td align="center">82.78</td><td align="center">82.59</td>
      <td align="center">—</td><td align="center">—</td><td align="center">—</td>
    </tr>
    <tr>
      <td align="left">rCM</td>
      <td align="center">80.68</td><td align="center">81.88</td><td align="center">81.79</td>
      <td align="center">78.90</td><td align="center">83.09</td><td align="center">83.17</td>
    </tr>
    <tr>
      <td align="left">AnyFlow</td>
      <td align="center">78.12</td><td align="center">82.66</td><td align="center"><strong>83.54</strong></td>
      <td align="center">81.23</td><td align="center"><strong>83.89</strong></td><td align="center"><strong>84.10</strong></td>
    </tr>
    <tr>
      <td align="left"><strong>NextGAN</strong></td>
      <td align="center">80.80</td><td align="center"><strong>83.13</strong></td><td align="center">82.72</td>
      <td align="center">79.77</td><td align="center">82.73</td><td align="center">82.02</td>
    </tr>
    <tr>
      <td align="left"><strong>NextGAN2.0</strong></td>
      <td align="center"><strong>81.58</strong></td><td align="center">82.77</td><td align="center">82.36</td>
      <td align="center"><strong>82.51</strong></td><td align="center">83.28</td><td align="center">83.22</td>
    </tr>
    <tr>
      <td align="left">Base (50 × 2 NFE)</td>
      <td colspan="3" align="center">82.37</td>
      <td colspan="3" align="center">83.58</td>
    </tr>
  </tbody>
</table>

The base model uses 50 steps with two calls per step for guidance. DMD2 results are available only for 1.3B.

[Wan adapters](https://huggingface.co/LINs-lab/NextGAN-Models/tree/main/wan) · [Quality and semantic scores](docs/results/README.md#wan21) · [VBench CSV](docs/results/wan-vbench.csv) · [Code](wan/README.md)

### MiniMax-H3

**Text to audio and video · 387 VideoGen-Eval prompts.** Each generator call produces both modalities. A local judge scores video separately. For each metric at each NFE, **bold** marks the best score and <ins>underlining</ins> marks the second best.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Metric</th>
      <th colspan="3" align="center">1 NFE</th><th colspan="3" align="center">2 NFE</th>
    </tr>
    <tr>
      <th align="center">PDMD</th><th align="center">DMAD</th><th align="center">NextGAN2.0</th>
      <th align="center">PDMD</th><th align="center">DMAD</th><th align="center">NextGAN2.0</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">Video total (%) ↑</td>
      <td align="center"><ins>72.27</ins></td><td align="center">61.36</td><td align="center"><strong>72.62</strong></td>
      <td align="center"><strong>82.05</strong></td><td align="center">79.78</td><td align="center"><ins>81.04</ins></td>
    </tr>
    <tr>
      <td align="left">Audio IS ↑</td>
      <td align="center">2.310</td><td align="center"><strong>2.703</strong></td><td align="center"><ins>2.521</ins></td>
      <td align="center"><ins>3.045</ins></td><td align="center"><strong>3.939</strong></td><td align="center">2.705</td>
    </tr>
    <tr>
      <td align="left">ImageBind ↑</td>
      <td align="center">0.089</td><td align="center"><ins>0.110</ins></td><td align="center"><strong>0.116</strong></td>
      <td align="center">0.116</td><td align="center"><strong>0.187</strong></td><td align="center"><ins>0.161</ins></td>
    </tr>
    <tr>
      <td align="left">DeSync (s) ↓</td>
      <td align="center">1.158</td><td align="center"><strong>1.018</strong></td><td align="center"><ins>1.088</ins></td>
      <td align="center">0.929</td><td align="center"><ins>0.915</ins></td><td align="center"><strong>0.867</strong></td>
    </tr>
  </tbody>
</table>

ImageBind measures audio–video similarity and DeSync measures timing error. Both NextGAN2.0 results use the same 5K EMA checkpoint. We selected the two-step intermediate angle of 1.4 on these prompts.

[H3 adapters and workflows](https://huggingface.co/LINs-lab/NextGAN-Models/tree/main/h3) · [Video and audio breakdown](docs/results/README.md#minimax-h3) · [H3 CSV](docs/results/h3-videogen-eval.csv) · [Code](h3/README.md)

<a name="getting-started"></a>

<a name="quickstart--train-nextgan-on-imagenet"></a>

## Quick start

Choose a task and follow its environment setup. The two methods share data and evaluation code for ImageNet and Wan2.1.

| Task | Start here | Other tools |
| --- | --- | --- |
| ImageNet · class to image | [Training and evaluation](imagenet/README.md) | [Assets](imagenet/ASSETS.md) · [Architecture](docs/imagenet.md) |
| Wan2.1 · text to video | [Recipes](wan/REPRODUCE.md) | [Training](wan/README.md) · [VBench](wan/evaluation/vbench_text2video/README.md) |
| MiniMax-H3 · video and audio | [FL2VA training](h3/training/README.md) | [LoRA export and ComfyUI](h3/inference/README.md) |
| SolarWM · camera control | [Training and sampling](solarwm/README.md) | [Configuration files](solarwm/configs) |

### ImageNet example

For NextGAN on ImageNet, start at the repository root with Linux, CUDA, Bash and Python 3.10–3.12. The latent DiT recipe uses eight GPUs. Prepare the ImageNet VA-VAE latent shards, generator initialization, decoder, frozen encoders and evaluation statistics using the [asset guide](imagenet/ASSETS.md). Set the four local paths for the initialization, latents, decoder and channel statistics in the [DiT configuration](imagenet/configs/reproduced/nextgan_dit_vavae_256.yaml).

```bash
cd imagenet
export DM_MODEL_ZOO=/path/to/model_zoo
export DM_DATA_ZOO=/path/to/data_zoo
config=configs/reproduced/nextgan_dit_vavae_256.yaml
run=./reproductions/nextgan-dit-256

python3 reproduce.py --config "$config" --runs-dir "$run" --stage check
EVAL_NPROC_PER_NODE=8 python3 reproduce.py --config "$config" --runs-dir "$run" --skip-install
```

The first command sets up the environment and checks the inputs. The second trains for 100,000 generator updates and evaluates the final EMA on 50,000 images. The run directory contains the resolved config, logs and metrics. To evaluate an intermediate checkpoint or train on RGB images, follow the [ImageNet guide](imagenet/README.md).

<a name="citation" id="citation"></a>

## Papers and citation

### NextGAN

[**Towards Simple and Scalable GAN Training for Image and Video Generation**](https://arxiv.org/abs/2611.06270)

Xinhao Lou<sup>1,∗</sup> · Dongye Xie<sup>2,∗</sup> · Peng Sun<sup>1,4,∗</sup> · Chenyi Zhuang<sup>3</sup> · Kaicheng Yu<sup>1,†</sup> · Tao Lin<sup>1,†</sup>

<sup>1</sup> Westlake University · <sup>2</sup> University of Cambridge · <sup>3</sup> Independent Researcher · <sup>4</sup> Zhejiang University<br>
<sup>∗</sup> Equal contribution &nbsp; <sup>†</sup> Corresponding authors

```bibtex
@article{lou2026nextgan,
  title={NextGAN: Towards Simple and Scalable GAN Training for Image and Video Generation},
  author={Lou, Xinhao and Xie, Dongye and Sun, Peng and Zhuang, Chenyi and Yu, Kaicheng and Lin, Tao},
  journal={arXiv preprint arXiv:2611.06270},
  year={2026},
  url={https://arxiv.org/abs/2611.06270}
}
```

### NextGAN2.0

**Witness Representations and Updates for Large-Scale Few-Step Generation** · *Manuscript in preparation*

## License and acknowledgments

Use trusted sources for model code, Python configurations and checkpoints. Some optional encoders and evaluation tools execute model-provided Python, and distributed checkpoint readers use pickle metadata. Review the [asset and dependency notes](docs/dependencies.md) before running them.

Original project code is licensed under [Apache 2.0](LICENSE). This implementation builds on UCGM, JiT and FD-Loss. Bundled third-party components have their own terms, including non-commercial terms for PixelDiT and parts of the optional video evaluator. Model weights and datasets are licensed by their providers. See [third-party notices](THIRD_PARTY_NOTICES.md).
