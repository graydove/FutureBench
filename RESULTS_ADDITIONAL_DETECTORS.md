# Additional Task-Trained Detectors

Each evaluation uses the frozen MSCOCO-SD14 or post-release Flickr-SD14 PNG manifest (5,000 real photos and 5,000 SD 1.4 VAE reconstructions). Models are evaluated with fixed checkpoint settings and a probability threshold of 0.5. The validation sets are not used to fit a detector or calibrate its threshold.

Most runs use the released preprocessing. **MIRROR (no JPEG)** is a deliberately labeled ablation. CPTFormer retains its native preprocessing, including a deterministic per-image seed for the default blur. We do not use title or provenance metadata as model input.

Checkpoint dates below are documented weight upload or commit dates for the measured variants, not paper dates or claims about the first public access. Undocumented dates are not inferred. The fixed-VFM temporal exposure claim in the README does not automatically extend to these task-trained detectors.

| Detector | Checkpoint Evidence (UTC) | MSCOCO Acc | MSCOCO Real Recall | MSCOCO Fake Recall | MSCOCO AUROC | Flickr Acc | Flickr Real Recall | Flickr Fake Recall | Flickr AUROC | Configuration |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Effort`[\[12\]](README.md#ref-detector-effort) | Not verified | [73.19%](runs/additional-detectors/effort/val_mscoco_sd14.json) | 92.98% | 53.40% | 0.8547 | [66.64%](runs/additional-detectors/effort/val_post_2026-08-19_sd14.json) | 76.52% | 56.76% | 0.7254 | Official SD v1.4 checkpoint |
| `Community Forensics (384)`[\[13\]](README.md#ref-detector-community-forensics) | [2025-08-28](https://huggingface.co/OwensLab/commfor-model-384/commit/87b013b3d134dea22518e743bd7a1901e52fe9da) | [98.39%](runs/additional-detectors/community_forensics/val_mscoco_sd14.json) | 99.98% | 96.80% | 0.9999 | [69.52%](runs/additional-detectors/community_forensics/val_post_2026-08-19_sd14.json) | 98.54% | 40.50% | 0.8606 | Official 384-pixel checkpoint |
| `BCNet`[\[14\]](README.md#ref-detector-bcnet) | Not verified | [65.77%](runs/additional-detectors/bcnet/val_mscoco_sd14.json) | 99.82% | 31.72% | 0.7960 | [52.32%](runs/additional-detectors/bcnet/val_post_2026-08-19_sd14.json) | 97.26% | 7.38% | 0.5672 | Released BCNet detector with DINOv3 ViT-H+/16 backbone |
| `DDA`[\[15\]](README.md#ref-detector-dual-data-alignment) | Not verified | [99.12%](runs/additional-detectors/dual_data_alignment/val_mscoco_sd14.json) | 98.98% | 99.26% | 0.9995 | [95.87%](runs/additional-detectors/dual_data_alignment/val_post_2026-08-19_sd14.json) | 93.00% | 98.74% | 0.9958 | Official DINOv2-LoRA checkpoint |
| `RealNet (no crop)`[\[16\]](README.md#ref-detector-realnet-nocrop) | Not verified | [49.98%](runs/additional-detectors/realnet_nocrop/val_mscoco_sd14.json) | 99.88% | 0.08% | 0.4994 | [50.00%](runs/additional-detectors/realnet_nocrop/val_post_2026-08-19_sd14.json) | 100.00% | 0.00% | 0.5021 | Full-image RPE input; no oversized-input center-crop override |
| `MIRROR (no JPEG)`[\[17\]](README.md#ref-detector-mirror-nojpeg) | Not verified | [87.19%](runs/additional-detectors/mirror_nojpeg/val_mscoco_sd14.json) | 99.98% | 74.40% | 0.9810 | [55.82%](runs/additional-detectors/mirror_nojpeg/val_post_2026-08-19_sd14.json) | 98.14% | 13.50% | 0.6859 | Ablation: skips native JPEG re-encoding; preserves spatial preprocessing |
| `GAPL`[\[18\]](README.md#ref-detector-gapl) | Not verified | [97.40%](runs/additional-detectors/gapl/val_mscoco_sd14.json) | 98.96% | 95.84% | 0.9978 | [89.01%](runs/additional-detectors/gapl/val_post_2026-08-19_sd14.json) | 80.88% | 97.14% | 0.9757 | Final detector and prototype checkpoint |
| `CPTFormer`[\[19\]](README.md#ref-detector-cptformer) | Not verified | [51.41%](runs/additional-detectors/cptformer/val_mscoco_sd14.json) | 98.48% | 4.34% | 0.5742 | [50.62%](runs/additional-detectors/cptformer/val_post_2026-08-19_sd14.json) | 96.48% | 4.76% | 0.5248 | Native preprocessing with deterministic per-image blur seed |
| `SICA (train)`[\[20\]](README.md#ref-detector-sica-train) | Not verified | [77.75%](runs/additional-detectors/sica_train/val_mscoco_sd14.json) | 97.80% | 57.70% | 0.9295 | [66.93%](runs/additional-detectors/sica_train/val_post_2026-08-19_sd14.json) | 86.38% | 47.48% | 0.7567 | Train checkpoint, not the full-data variant |
| `ForensicConcept (DINOv3)`[\[21\]](README.md#ref-detector-forensicconcept-dino) | Not verified | [64.23%](runs/additional-detectors/forensicconcept_dino/val_mscoco_sd14.json) | 99.72% | 28.74% | 0.8116 | [53.18%](runs/additional-detectors/forensicconcept_dino/val_post_2026-08-19_sd14.json) | 96.02% | 10.34% | 0.6007 | DINOv3 ViT-L/16 stage-2 checkpoint and DINOv3 concept codebook |
| `ForensicConcept (CLIP)`[\[21\]](README.md#ref-detector-forensicconcept-dino) | Not verified | [74.06%](runs/additional-detectors/forensicconcept_clip/val_mscoco_sd14.json) | 97.78% | 50.34% | 0.8471 | [63.86%](runs/additional-detectors/forensicconcept_clip/val_post_2026-08-19_sd14.json) | 76.66% | 51.06% | 0.6801 | CLIP stage-2 checkpoint and CLIP concept codebook |
| `B-Free (DINOv2-reg4)`[\[22\]](README.md#ref-detector-bfree) | Not verified | [99.29%](runs/additional-detectors/bfree/val_mscoco_sd14.json) | 99.08% | 99.50% | 0.9997 | [96.37%](runs/additional-detectors/bfree/val_post_2026-08-19_sd14.json) | 93.48% | 99.26% | 0.9965 | Released DINOv2-reg4 checkpoint |
| `GenSign`[\[23\]](README.md#ref-detector-gensign) | Not verified | [99.79%](runs/additional-detectors/gensign/val_mscoco_sd14.json) | 99.86% | 99.72% | 0.9994 | [93.22%](runs/additional-detectors/gensign/val_post_2026-08-19_sd14.json) | 86.44% | 100.00% | 0.9963 | Dual-stream detector and denoising extractor |
| `PGC (joint)`[\[24\]](README.md#ref-detector-pgc) | Not verified | [82.69%](runs/additional-detectors/pgc/val_mscoco_sd14.json) | 99.16% | 66.22% | 0.9904 | [87.21%](runs/additional-detectors/pgc/val_post_2026-08-19_sd14.json) | 85.34% | 89.08% | 0.9626 | Single detector trained jointly on ProGAN and SD v1.4 sources |

**MSCOCO interpretation.** The [DDA paper](https://arxiv.org/html/2505.14359v2#S4.SS1) uses MSCOCO-based training data and separately evaluates reconstructions of MSCOCO validation photographs. Its MSCOCO-SD14 result is a dataset-family control, not evidence of new-source transfer or proof of exact sample overlap.

Published 14 configurations on both splits. The local audit recomputed confusion matrices and AUROC from the per-image scores before export. This release includes metrics and score checksums, not the input images or the full additional-detector score files.

## Runs Without a Verified Pair of Results

- DoU: pending.
- OmniAID (DINO v2 checkpoint): pending.
- PROBE (DINOv2): pending.
