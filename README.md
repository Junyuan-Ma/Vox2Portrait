# Vox2Portrait

**Prototype-Assisted Latent Diffusion for Voice-to-Portrait Generation**

Junyuan Ma · Beijing University of Posts and Telecommunications (BUPT)

Source implementation, executed configurations and saved evaluation records accompanying the English course paper.

- [Paper PDF](paper/Vox2Portrait.pdf)
- [Artifact index: tables, code and saved results](ARTIFACT_INDEX.md)
- [Executed training settings](configs/EXECUTED_SETTINGS.json)

`src/cmpc/` preserves the inspected local conditioning, training, bank and sampling implementation. `src/evaluation/` contains the existing full-report scoring and selected-cohort diagnostic entrypoints. `results/` contains saved measurements/protocols; `configs/original/` preserves original configurations and `configs/EXECUTED_SETTINGS.json` records effective runtime settings. Source copies are unchanged. The source manifest records their origin; existing per-result hashes remain provenance, not a new verification scheme.

## Reproduction scope

This repository enables inspection of the reported implementation, settings and measurement records. Original scripts/configurations contain workstation paths. Update those paths and obtain the assets below before running them. No training/inference/runtime reproduction was performed while preparing the source snapshot. An AST parse of copied Python files checks syntax only.

Re-scoring saved features/images is different from reproducing every historical generated image. Full image inventories, feature arrays, data, checkpoints and per-query bulk generation seeds are not bundled; exact historical replay remains incomplete. Selected diagnostic seeds/gallery protocols are recorded separately and must not be substituted for full-report generation metadata.

## Dependencies and entrypoints

Provide the frozen0915 CMPC checkpoint, verified encoder-matched bank, Voice2Visage VAE/code, repaired manifests/audio/image data, and the two local diffusion checkpoints. Voice2Visage's LDM dependency is obtained from its original repository: https://github.com/audio-visual/Voice2Visage-Deciphering-Faces-from-Voices . The handoff does not assign a new license to third-party code or weights; retained CMPC upstream license is in `third_party/CMPC_LICENSE`.

The code imports PyTorch, NumPy, pandas, Pillow and PyYAML; the LDM path additionally requires its upstream environment (including Lightning, taming-transformers and einops). Metric entrypoints use torch-fidelity0.3.0, LPIPS-AlexNet0.1, OpenCLIP, InsightFace/ONNX Runtime and their recorded model files. This is an observed dependency list, not a newly tested or fully reconstructed environment lock. `requirements.lock.txt` in the assignment root describes the writing environment, not the original training environment.

From a configured environment, `python src/cmpc/diffusion/train_diffusion.py --help` and `python src/cmpc/diffusion/generate_test_faces.py --help` describe the preserved CLI. Inspect the effective settings before launching anything: base YAML epochs/batch and final nominal warmup are not the executed global settings. `src/evaluation/quality/compute_metrics.py` requires its original cached-feature layout; `score_current.py`/`score_base5.py` require native run manifests and recognizer assets. The table-generation scripts retain original project-relative input expectations; they are source records, not standalone reproduced results.

Original files that call external attribute APIs are omitted; the Face++ table is supported by its saved common-cohort CSV.
