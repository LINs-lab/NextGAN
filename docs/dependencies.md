# Models, data and third-party code

Start with a separate Python environment for each task. The ImageNet and Wan training environments pin different PyTorch versions. Use the GPU versions and installation steps in the corresponding guide.

| Component | Local inputs | Reference |
| --- | --- | --- |
| ImageNet | Licensed images or latent shards, VA-VAE and representation weights | [Asset guide](../imagenet/ASSETS.md) |
| Wan2.1 | Wan transformer, text encoder, VAE, optional video encoders and local training clips | [Asset paths](../wan/README.md#assets-and-paths) |
| VBench | Pinned source archive, compatibility patch and evaluation models | [Source inventory](../wan/evaluation/UPSTREAM.md) |
| MiniMax-H3 | Base model and clips with audio and keyframes | [Training guide](../h3/training/README.md) |
| SolarWM | Pinned upstream checkout, base model and camera data | [Assembly guide](../solarwm/README.md) |

## Loading inputs

- Treat Python recipe files, local Torch Hub packages and custom nodes as code. Review them before importing. InternVideo-Next uses local model code. The optional VisionReward evaluator pins its default model revision and runs model-provided Python.
- Use checkpoints and precomputed caches from trusted producers. Some loaders read Python pickle, PyTorch objects or distributed checkpoint metadata. A filename extension alone cannot establish the origin of a file.
- Use the recorded revisions and digests where available. Save generated videos, model weights, logs and machine-specific configuration outside the source tree. Keep credentials in the service's normal local login store.
- Review the [third-party notices](../THIRD_PARTY_NOTICES.md) for the components you use. In particular, PixelDiT has separate non-commercial terms. VBench is an optional local installation with its own component licenses.
