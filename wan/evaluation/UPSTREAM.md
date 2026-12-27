# Upstream provenance

This directory was vendored from `https://github.com/NVlabs/rcm` at commit
`ed3cb14dd936f92cdc9f9381af7369991509b41f` (2026-06-26).

The retained prompt sets, score aggregation and optional VisionReward evaluator
under `vbench_text2video/` come from the upstream RCM evaluation implementation.
The Wan2.1 scripts below generate the T2V benchmark videos.

The optional VBench v1 runtime is assembled locally from [VBench 0.1.5](https://github.com/Vchitect/VBench/blob/45e79ec14e69a2187202c675d2dbce1a71843d53/LICENSE) at revision `45e79ec14e69a2187202c675d2dbce1a71843d53`. The [installer](../scripts/prepare_vbench.py) checks the archive before extracting the selected files, applies [our changes](vbench/compatibility.patch) and verifies [all resulting file hashes](vbench/files.sha256). It retains upstream licenses. Individual components include the [AMT non-commercial license](https://github.com/Vchitect/VBench/blob/45e79ec14e69a2187202c675d2dbce1a71843d53/vbench/third_party/amt/LICENSE) and the [BiFPN source notice](https://github.com/Vchitect/VBench/blob/45e79ec14e69a2187202c675d2dbce1a71843d53/vbench/third_party/grit_src/centernet2/centernet/modeling/backbone/bifpn_fcos.py). See [third-party notices](../../THIRD_PARTY_NOTICES.md).

Local compatibility patches cover the following changes.

- preserving explicit `video_list` entries and validating their paths;
- broadcasting one result name to all distributed ranks;
- forcing GRiT to use the assigned CUDA device and its staged BERT tokenizer;
- fixing GRiT object-type alignment;
- requiring staged offline BERT and ViCLIP tokenizer assets.

The runtime is no longer a Git submodule and has no FastVideo dependency.

For the retained repository generation and scoring workflow, see
[Sampling and VBench](../README.md#checkpoints-and-sampling). The current entry points are:

- [generate_vbench.py](../scripts/generate_vbench.py): generate from a
  matching training checkpoint and record the generation protocol;
- [validate_vbench_generation.py](../scripts/validate_vbench_generation.py):
  check generated-video coverage and decoding;
- [score_vbench.py](../scripts/score_vbench.py): launch the prepared evaluator
  with prepared offline assets;
- [validate_vbench_results.py](../scripts/validate_vbench_results.py): verify
  result coverage.
