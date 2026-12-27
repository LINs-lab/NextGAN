# Experimental results

[Project](../../README.md#results) · [ImageNet ablations](#imagenet-ablations) · [Wan2.1](#wan21) · [MiniMax-H3](#minimax-h3) · [Eight modes](#eight-modes)

The ImageNet scores below come from recorded EMA checkpoints. [NextGAN](https://arxiv.org/abs/2611.06270) supplies the eight-mode study, the ImageNet objective and encoder comparisons, and the original Wan scores. The NextGAN2.0 manuscript in preparation supplies the time-conditioning study and the video and audio evaluations. See the CSV links under each table for the individual results.

<a name="imagenet-recipes" id="imagenet-recipes"></a>

## ImageNet checkpoints

All three runs use 256 × 256 images, a single generator evaluation, EMA weights and no classifier-free guidance. The links cover 50K through 100K generator updates at 5K intervals. Select the minimum **FID (ADM)** within each run and read IS at that same checkpoint. Each CSV also reports FID against the JiT reference statistics.

| Run | Best FID (ADM) ↓ | Step | FID (JiT) ↓ | IS ↑ | Final FID (ADM) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| [NextGAN DiT-XL/1](../../assets/readme/imagenet-reproduction.csv) | 1.267855 | 95000 | 1.202588 | 258.9260 | 1.302688 |
| [NextGAN JiT-B](../../assets/readme/imagenet-jit-reproduction.csv) | 2.749671 | 75000 | 2.949016 | 212.9616 | 2.927296 |
| [NextGAN2.0 DiT-XL/1, shared alpha](imagenet-shared-alpha.csv) | 2.559597 | 70000 | 2.523271 | 303.4444 | 3.112701 |

## ImageNet ablations

[Four-way generator update study · checkpoint scores (CSV)](../../imagenet/paper_comparison/fid.csv)

[Loss-function ablations at all recorded steps (CSV)](imagenet-objectives.csv)

### Time conditioning

A separate 100K comparison changes whether the vector critic observes a constant or the symmetric interpolation time. Both runs use the complete generator update. Each arm has 20 scheduled FID-50K evaluations with ADM references.

| Critic | Best FID ↓ | Step | FID at 100K ↓ |
| --- | ---: | ---: | ---: |
| Static | 2.3937 | 100K | 2.3937 |
| Time-conditioned | 2.3184 | 90K | 2.5236 |

[Time-conditioning scores](imagenet-time.csv)

### Frozen encoders

FID-50K with JiT references at 20K updates. M denotes MAE-B/16, S denotes SigLIP2-B/16 and R denotes ResNet-18. Each repeated letter uses an independent potential head. A dash marks a combination outside that experiment.

| Heads | JiT-B ↓ | DiT-XL/1 ↓ |
| --- | ---: | ---: |
| M | 7.08 | 1.933 |
| R | 5.55 | 5.755 |
| S | 17.78 | 2.111 |
| MM | — | 1.956 |
| MR | 4.67 | 2.065 |
| MS | 6.64 | 2.077 |
| RR | — | 2.649 |
| SR | 4.65 | 1.806 |
| SS | — | 1.981 |
| MMM | — | 1.815 |
| MMR | — | 1.858 |
| MMS | — | 1.674 |
| MRR | — | 1.695 |
| MSR | 4.10 | 1.321 |
| MSS | — | 1.703 |
| RRR | — | 2.515 |
| RRS | — | 1.395 |
| RSS | — | 1.405 |
| SSS | — | 1.986 |

[All 26 encoder combinations](imagenet-encoders.csv)

## Wan2.1

VBench scores for 81 frames at 832 × 480. The [NextGAN paper](https://arxiv.org/abs/2611.06270) and the NextGAN2.0 manuscript report these evaluations. NFE counts actual generator calls. The base model uses 50 steps with two calls for guidance. Bold marks the best few-step score for each size and NFE. The base model and the separate GAN, WGAN and TBSM objective study are excluded from this ranking.

| Size | NFE | Method | Quality ↑ | Semantic ↑ | Total ↑ |
| --- | --- | --- | ---: | ---: | ---: |
| 1.3B | 50×2 | Wan2.1 T2V | 82.91 | 80.22 | 82.37 |
| 1.3B | 1 | rCM | 81.76 | 76.34 | 80.68 |
| 1.3B | 1 | AnyFlow | 78.74 | 75.63 | 78.12 |
| 1.3B | 1 | Wan2.1 + DMD2 | 80.30 | 71.85 | 78.61 |
| 1.3B | 1 | NextGAN | 82.15 | 75.41 | 80.80 |
| 1.3B | 1 | NextGAN2.0 | **82.51** | **77.86** | **81.58** |
| 1.3B | 2 | rCM | 82.61 | 78.99 | 81.88 |
| 1.3B | 2 | AnyFlow | 83.08 | **80.95** | 82.66 |
| 1.3B | 2 | Wan2.1 + DMD2 | **84.08** | 77.56 | 82.78 |
| 1.3B | 2 | NextGAN | 83.98 | 79.73 | **83.13** |
| 1.3B | 2 | NextGAN2.0 | 83.57 | 79.56 | 82.77 |
| 1.3B | 4 | rCM | 82.61 | 78.55 | 81.79 |
| 1.3B | 4 | AnyFlow | 84.01 | **81.67** | **83.54** |
| 1.3B | 4 | Wan2.1 + DMD2 | **84.13** | 76.45 | 82.59 |
| 1.3B | 4 | GAN | 82.29 | 77.78 | 81.38 |
| 1.3B | 4 | WGAN | 70.09 | 23.17 | 60.71 |
| 1.3B | 4 | TBSM (GAN) | 80.19 | 44.57 | 73.07 |
| 1.3B | 4 | NextGAN | 83.79 | 78.44 | 82.72 |
| 1.3B | 4 | NextGAN2.0 | 83.08 | 79.51 | 82.36 |
| 14B | 50×2 | Wan2.1 T2V | 84.26 | 80.92 | 83.58 |
| 14B | 1 | rCM | 80.04 | 74.33 | 78.90 |
| 14B | 1 | AnyFlow | 81.36 | 80.71 | 81.23 |
| 14B | 1 | NextGAN | 79.78 | 79.71 | 79.77 |
| 14B | 1 | NextGAN2.0 | **82.57** | **82.31** | **82.51** |
| 14B | 2 | rCM | 83.72 | 80.58 | 83.09 |
| 14B | 2 | AnyFlow | **84.12** | **82.97** | **83.89** |
| 14B | 2 | NextGAN | 82.82 | 82.41 | 82.73 |
| 14B | 2 | NextGAN2.0 | 83.45 | 82.60 | 83.28 |
| 14B | 4 | rCM | 83.66 | 81.22 | 83.17 |
| 14B | 4 | AnyFlow | **84.36** | **83.07** | **84.10** |
| 14B | 4 | NextGAN | 82.24 | 81.14 | 82.02 |
| 14B | 4 | NextGAN2.0 | 83.44 | 82.32 | 83.22 |

NextGAN uses an 8K checkpoint at each scale. NextGAN2.0 uses 8K at 1.3B and 6K at 14B. Each model uses the same weights across its three budgets. Each total is the reported aggregate. For NextGAN and NextGAN2.0, the quality and semantic components carry weights of 4 and 1 before rounding.

[Aggregate scores](wan-vbench.csv) · [16 raw and normalized dimensions for each NextGAN2.0 run](wan-nextgan2-dimensions.csv)

## MiniMax-H3

We compare PDMD, DMAD and NextGAN2.0 at one and two generator calls on all 387 VideoGen-Eval prompts. The local fixed-v4 evaluation uses a 16-frame Qwen judge. Results are specific to this pipeline. The NextGAN2.0 checkpoint uses first/last-frame conditioning in training and text alone in this benchmark. The two-NFE operating point uses an intermediate angle of 1.4, selected on this benchmark. Both settings use the same NextGAN2.0 5K EMA checkpoint. One NFE is one joint audio and video forward pass. For each metric at each NFE, **bold** marks the best score and <ins>underlining</ins> marks the second best.

### Video and synchronization

Video scores are percentages. Total is the weighted mean of quality and semantics (4 to 1). ImageBind measures audio–video similarity and DeSync measures temporal misalignment in seconds.

| NFE | Method | Quality ↑ | Semantic ↑ | Total ↑ | ImageBind ↑ | DeSync (s) ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | PDMD | <ins>75.13</ins> | **60.84** | <ins>72.27</ins> | 0.089 | 1.158 |
| 1 | DMAD | 73.43 | 13.10 | 61.36 | <ins>0.110</ins> | **1.018** |
| 1 | NextGAN2.0 | **75.94** | <ins>59.35</ins> | **72.62** | **0.116** | <ins>1.088</ins> |
| 2 | PDMD | **82.26** | **81.23** | **82.05** | 0.116 | 0.929 |
| 2 | DMAD | 80.28 | 77.79 | 79.78 | **0.187** | <ins>0.915</ins> |
| 2 | NextGAN2.0 | <ins>81.13</ins> | <ins>80.68</ins> | <ins>81.04</ins> | <ins>0.161</ins> | **0.867** |

### Audio quality

Audiobox Aesthetics reports production quality (PQ), content enjoyment (CE) and content usefulness (CU). IS is the PaSST audio Inception Score. SD measures variation across IS splits.

| NFE | Method | PQ ↑ | CE ↑ | CU ↑ | Audio IS ↑ | IS split SD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | PDMD | **6.251** | <ins>2.983</ins> | **5.917** | 2.310 | 0.123 |
| 1 | DMAD | 6.079 | 2.726 | 5.668 | **2.703** | 0.250 |
| 1 | NextGAN2.0 | <ins>6.117</ins> | **3.023** | <ins>5.694</ins> | <ins>2.521</ins> | 0.203 |
| 2 | PDMD | <ins>6.209</ins> | 3.080 | <ins>5.689</ins> | <ins>3.045</ins> | 0.290 |
| 2 | DMAD | **6.393** | **3.833** | **5.942** | **3.939** | 0.500 |
| 2 | NextGAN2.0 | 6.182 | <ins>3.150</ins> | 5.537 | 2.705 | 0.259 |

[Video and audio scores at 1 and 2 NFE](h3-videogen-eval.csv) · [Seven quality and nine semantic dimensions](h3-video-dimensions.csv)

### Uncertainty

[Paired differences and 95% intervals](paired-differences.csv) report NextGAN2.0 minus the indicated baseline over 20,000 paired prompt bootstrap replicates. Video differences are percentage points. Audio differences use native units. The intervals describe sensitivity to prompts with the evaluated checkpoints held fixed.

## Eight modes

The NextGAN synthetic mode-coverage experiment evaluates fixed probes over 30K updates. Mode imbalance is eight minus the effective mode count. The two-dimensional animation on the front page is a separate illustration.

| Method | Effective modes ↑ | Mode imbalance ↓ | Captured fraction ↑ |
| --- | ---: | ---: | ---: |
| NextGAN | 7.995 | 0.005 | 92.83% |
| Logistic GAN | 2.770 | 5.230 | 93.27% |

[All 62 measurements](eight-modes.csv)
