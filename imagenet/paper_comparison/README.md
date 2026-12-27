# ImageNet scalar and vector critic comparison

These four DiT-XL/1 + VA-VAE runs start at G0 from the same pretrained generator. Each uses ImageNet-1K at 256 px, MAE-B/16, SigLIP2-B/16 and ResNet18 representations, seed 42, BF16 and 32 examples per GPU on eight GPUs. The generator and critic learning rates are 1e-5 and 5e-5. A training iteration makes its critic updates on one batch before updating the generator. Interpolation coefficients are drawn per representation and per query. The separate [shared-alpha recipe](../README.md#nextgan2-shared-alpha-dit-recipe) has its own update rule, checkpoint format and scores.

| Config | Generator update | Critic updates per G | Best FID(ADM) | Best G step | G100000 FID(ADM) |
| --- | --- | ---: | ---: | ---: | ---: |
| [scalar-endpoint](configs/scalar-endpoint.yaml) | Maximize the scalar potential at the generated endpoint | 2 | 1.365106 | 90000 | 1.548237 |
| [scalar-complete](configs/scalar-complete.yaml) | Include the interpolated potential-gradient energy in the payoff | 2 | 1.347046 | 80000 | 1.391375 |
| [vector-raw](configs/vector-raw.yaml) | Follow the detached vector prediction | 1 | 4.219009 | 7500 | 12.568056 |
| [vector-complete](configs/vector-complete.yaml) | Differentiate the vector payoff through both the field and the displacement | 1 | 2.505648 | 75000 | 3.611378 |

Best is the minimum over the 40 scheduled EMA checkpoints in each run, one every 2,500 generator updates. Each evaluation generated 50,000 images on eight ranks, with seed 1, one generator evaluation, CFG 1, BF16 and a per-rank batch of 256. The [recorded sweep](fid.csv) gives both reference-statistics variants, Inception Score and the evaluated checkpoint's SHA-256. Scores describe a single training seed per arm.

## Train and evaluate

Use the pinned [ImageNet environment](../requirements.txt) and the [asset specifications](../ASSETS.md). From this directory in a Python environment on a Linux CUDA host, set absolute paths to your local assets. The converted VA-VAE, channel statistics, latent shards and pretrained initialization must match.

```bash
python -m pip install -r ../requirements.txt
export PAPER_RUNS=/path/to/comparison-runs
export PAPER_INIT=/path/to/dit_xl_1_initialization.pt
export PAPER_LATENTS=/path/to/vavae_train_256_shards
export PAPER_VAE=/path/to/converted_vavae
export PAPER_STATS=/path/to/vavae_f16d32_256.pt
export DM_MODEL_ZOO=/path/to/model_zoo
export DM_DATA_ZOO=/path/to/data_zoo

python reproduce.py check scalar-complete
python reproduce.py train scalar-complete
python reproduce.py eval scalar-complete --checkpoint "$PAPER_RUNS/scalar-complete/gan_step_80000.pt"
```

Use the arm names from the table to train and evaluate the other three configurations. Training creates a fresh directory per arm and writes native `gan_step_<G>.pt` checkpoints. Evaluation defaults to G100000, reconstructs the native training model to load EMA and therefore also needs the three representation models. Put the two reference files in `$DM_DATA_ZOO/fid_stats` and the Inception weights in `$DM_MODEL_ZOO/hub/checkpoints`. Results are written to `$PAPER_RUNS/<arm>/eval/gan_step_<G>/final_eval_summary.csv`. To repeat a measurement, select a new output root and pass the original checkpoint explicitly.

```bash
for step in $(seq 2500 2500 100000); do
  python reproduce.py eval vector-complete --checkpoint "$PAPER_RUNS/vector-complete/gan_step_${step}.pt" || exit 1
done
```

The comparison uses the [historical training loop](runtime/main.py) and its [scalar and vector objectives](runtime/methods/gan_ref.py). The main ImageNet reproduction entry uses a different optimizer/checkpoint layout.
