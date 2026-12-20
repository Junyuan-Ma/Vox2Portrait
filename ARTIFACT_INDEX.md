# Vox2Portrait artifact index

Paths below are relative to this research-code handoff. The paper PDF and LaTeX package are delivered separately. This index links inspected source and saved evidence; data/weights/cached feature arrays are external inputs, so source availability alone does not establish full historical replay.

| Paper artifact | Saved input | Source/entrypoint |
|---|---|---|
| Table1 image quality | `results/quality/metrics.json`, `results/comparison/comparison_summary.json` | `src/evaluation/quality/extract_quality_features.py`, `compute_metrics.py`; `src/evaluation/current/score_current.py`, `score_base5.py` |
| Table2 main identity/intervals | `results/comparison/comparison_summary.json` | `src/evaluation/current/score_current.py`, `score_base5.py`, `build_comparison.py` |
| TableS1 executed training | `configs/EXECUTED_SETTINGS.json`, `configs/original/` | `src/cmpc/diffusion/train_diffusion.py`, `distributed_training.py`, `identity_loss.py` |
| TableS2 full correspondence | `results/comparison/comparison_summary.json` | full-report scoring above |
| TableS3 sensitivities / FigureS1 | `results/quality/metrics.json`, `source_filtered_sensitivity.json` | `src/evaluation/quality/compute_metrics.py`, `audit_source_split.py`, `plot_quality.py` |
| TablesS4–S6 selected diagnostics | `results/diagnostics/comparison_metrics.json`, `recognition_protocol.json`, `selection_protocol.json` | `src/evaluation/diagnostics/analyze_comparison.py`, `prepare_cases.py`, `generate_comparison.py` |
| TableS7 full attribute proxies | `results/comparison/comparison_summary.json` | `src/evaluation/current/evaluate_attributes.py` |
| TableS8 separate Face++ cohort | `results/comparison/facepp_common.csv` | `src/paper_tables/gen_tables.py`; cached API measurements, no new API call |
| Figure1 implemented interface | `results/provenance/method_source_hashes.json` | `src/cmpc/diffusion/train_diffusion.py`, `conditioning_protocol.py`, `inference_utils.py` |
| Figure2 / FiguresS2–S3 selection | `results/provenance/qualitative_selection_manifest.json` | fixed seeded retrospective selection; images and figure assembly are in the separate paper package/workspace |

## Important protocol distinctions

Full-report retrieval excludes the query source video for every candidate identity. Diagnostic galleries contain8 or118 identities, each with two reference images: only the other-source reference forms the correct-identity prototype; wrong identities use the mean of both references. These cases inherit historical detection-valid, strict cross-YouTube selection fixed before final-stage training completed. Selected diagnostics and their real-face controls do not replace the full report.

Original configuration defaults are not effective runtime settings. The internal audio/bank repair predates the evaluated training; cross-method frontend/window differences remain separate. KID deviations are subset Monte Carlo SDs, not training-run or population confidence intervals. Native-reference protocols and incomplete pretrained exposure are documented in `results/quality/`.

## External assets and availability

Obtain the paired dataset under its original access conditions, the CMPC/bank/VAE/local diffusion and recognition weights, original generated-image manifests and cached features. Exact source/checkpoint locations/hashes recorded by the existing audit are in the provenance records. This handoff contains no model-weight files, original face-image dataset, feature arrays or complete historical command/seed trace. The present preparation does not claim a new runtime validation or public release.
