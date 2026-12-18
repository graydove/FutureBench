# FutureBench: Benchmarking Temporal Generalization and Encoding Sensitivity in AI-Generated Image Detection

FutureBench tests how AI-generated image detectors behave on recently uploaded photographs and how their results change when the same image pairs are encoded differently. It contains 10,000 Flickr photographs across two splits that share neither Flickr photo IDs nor uploader account IDs. The upload cutoff is **August 19, 2026 UTC**; it refers to upload time, not capture time or first publication. A later upload does not rule out prior training exposure.

| Component | What it measures |
| --- | --- |
| **FutureBench-Val** | 5,000 photographs from 519 accounts and 5,000 Stable Diffusion v1.4 VAE reconstructions, all in PNG, for validation comparisons. |
| **FutureBench-Eval** | 5,000 photographs from 510 accounts and 30,000 reconstructions from six VAEs, evaluated as [Raw PNG](FutureBench-Eval/manifest.jsonl) and [Aligned JPEG](FutureBench-Eval-Aligned/manifest.jsonl). Aligned keeps the original JPEGs and matches their quantization tables and chroma sampling on the paired reconstructions. |
| **Text-to-image (T2I)** | Two 1,000-photo Eval subsets pair real photographs with images generated from photo descriptions, not source pixels. Compare Raw and Aligned within each cohort; the cohorts are not interchangeable. |

## Main results

At a fixed threshold of 0.5, **all 14 detector configurations** scored lower on Aligned than on Raw when averaged across the six VAEs. Yet the Aligned ranking agreed more closely with the ranking across eight historical benchmarks.

| FutureBench-Eval view | Mean balanced accuracy | Spearman ρ vs. the eight-benchmark mean |
| --- | ---: | ---: |
| Raw (PNG) | 67.49% | 0.204 |
| Aligned (JPEG) | 57.65% | 0.749 |

The 9.84 percentage point drop came almost entirely from missed reconstructions: mean synthetic recall fell from 48.06% to 28.38%, while real recall rounded to 86.92% in both views. Each VAE receives equal weight.

The [frozen results snapshot (v6.3.3)](paper/v6.3.3/) contains the configuration-level results, the 20-setting validation study, upload dates, and T2I results. The [Figure 5 cohort summaries](paper/v6.3.3/flickr-dda-fpr.csv) report aggregate DDA false-positive rates and confidence intervals, not row-level predictions.

The leaderboards below show the **original repository runs**, not the 14 paper configurations. They include checkpoints such as CPTFormer that are not in the paper cohort and omit some configurations from that cohort. Do not pool the two sets.

## Quick start

1. **Check the results.** From the repository root, run these checks with Python 3.11+; no images, model weights, or third-party Python packages are needed.

   ```sh
   python3 paper/v6.3.3/verify.py
   python3 verify_release.py
   python3 verify_additional.py
   ```

   The first recomputes the paper's rankings and checks the validation aggregates and upload dates. The others check the original repository records and leaderboards. They do not rerun inference or reconstruct uncertainty intervals from individual paper predictions.
2. **Choose the inputs.** Read the [evaluation protocol](PROTOCOL.md), then pick a split and encoding. This repository contains image-free manifests and results. The image archives are not yet public. Keep the photographer attribution and per-photo license information in the manifests.
3. **Evaluate a fixed detector.** Do not train or tune on Eval. For a paper-style comparison, keep the checkpoint and preprocessing policy fixed across views, use the 0.5 fake-score threshold, and report real and synthetic recall alongside balanced accuracy. Record the encoding and cohort.

## Citation

If you use FutureBench, cite the work and identify the data revision, split, and encoding you evaluated.

```bibtex
@misc{zhou-futurebench,
  author = {Zhou, Xinghui and Huang, Heng and Mao, Ming and Zhang, Weiming},
  title = {{FutureBench}: Benchmarking Temporal Generalization and Encoding
           Sensitivity in AI-Generated Image Detection},
  note = {Preprint},
  url = {https://github.com/graydove/FutureBench}
}
```

## FutureBench-Eval (Raw Version)

The Raw version evaluates the PNG inputs: 30,000 VAE reconstructions (5,000 per generator) and 5,000 shared real Flickr photos. Each generator column reports balanced accuracy. Mean balanced accuracy gives equal weight to each generator. Thresholds were not tuned on the evaluation set. Detectors are ranked by mean PNG balanced accuracy, lowest first.

Within each metric column, **bold** marks the highest value and <ins>underlining</ins> marks the second-highest distinct value. Ties share the same rank.

| Detector | Venue | FLUX.1 | FLUX.2 | KVAE-2D-3.0 | MiniMax-H3-Image | Qwen-Image-2.1 | SD3.5-Large | Mean Balanced Acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CPTFormer`[\[17\]](#ref-detector-cptformer) | CVPR 2026 | 50.11% | 49.97% | 49.98% | 50.00% | 50.09% | 50.11% | 50.04% |
| `BCNet`[\[26\]](#ref-detector-bcnet) | ECCV 2026 | 50.04% | 50.35% | 50.45% | 50.06% | 50.17% | 49.91% | 50.16% |
| `MIRROR (official JPEG QF=96)`[\[27\]](#ref-detector-mirror-nojpeg) | NeurIPS 2026 | 49.96% | 51.15% | 52.02% | 49.92% | 50.04% | 49.96% | 50.51% |
| `ForensicConcept (CLIP)`[\[21\]](#ref-detector-forensicconcept-dino) | ICML 2026 | 52.46% | 55.11% | 53.63% | 53.92% | 52.33% | 52.64% | 53.35% |
| `B-Free`[\[12\]](#ref-detector-bfree) | CVPR 2025 | 54.90% | 54.26% | 53.65% | 69.74% | 49.94% | 69.53% | 58.67% |
| `PROBE (DINOv2)`[\[24\]](#ref-detector-probe) | ICML 2026 | 58.80% | 54.39% | 56.42% | 88.10% | 52.85% | 71.40% | 63.66% |
| `DEAR-r`[\[28\]](#ref-detector-dear) | ICML 2026 | 54.01% | 52.57% | 53.48% | 79.45% | 61.30% | 90.80% | 65.27% |
| `ForensicConcept (DINOv3)`[\[21\]](#ref-detector-forensicconcept-dino) | ICML 2026 | 62.06% | 60.38% | 68.35% | 73.15% | 68.85% | 66.47% | 66.54% |
| `DoU`[\[18\]](#ref-detector-dou) | CVPR 2026 | 53.71% | 64.63% | 63.00% | 80.73% | 93.73% | 78.75% | 72.43% |
| `DDA`[\[15\]](#ref-detector-dual-data-alignment) | NeurIPS 2025 | 65.48% | 66.39% | 74.37% | 82.08% | 69.41% | 77.73% | 72.58% |
| `PGC (joint)`[\[23\]](#ref-detector-pgc) | ICML 2026 | 67.09% | 68.55% | 73.06% | 81.68% | 73.76% | 72.55% | 72.78% |
| `GAPL`[\[19\]](#ref-detector-gapl) | CVPR 2026 | 66.36% | 70.04% | 68.84% | 83.18% | 73.78% | 79.15% | 73.56% |
| `DEAR-c`[\[28\]](#ref-detector-dear) | ICML 2026 | 77.75% | 87.01% | 88.74% | 67.89% | **99.24%** | **99.24%** | 86.64% |
| `GenSign`[\[20\]](#ref-detector-gensign) | CVPR 2026 | <ins>92.52%</ins> | <ins>92.24%</ins> | <ins>93.30%</ins> | <ins>92.58%</ins> | 93.40% | 93.34% | <ins>92.90%</ins> |
| `HybridDet`[\[11\]](#ref-hybriddet) | ACM CIKM 2026 | **97.38%** | **95.92%** | **95.56%** | **97.41%** | <ins>97.51%</ins> | <ins>97.84%</ins> | **96.94%** |

&nbsp;

## FutureBench-Eval (Aligned Version)

The Aligned version re-encodes the same reconstructions as JPEGs to match the quantization tables and chroma subsampling of their paired real JPEGs. Detectors are ranked by mean aligned JPEG balanced accuracy, lowest first. MIRROR's official QF=96 preprocessing re-encodes Raw PNG inputs but not Aligned JPEG inputs. See the [per-generator results](eval_results.csv), [inference audit records](runs/eval-detectors/), and the [evaluation protocol](PROTOCOL.md#futurebench-eval).

Within each metric column, **bold** marks the highest value and <ins>underlining</ins> marks the second-highest distinct value. Ties share the same rank.

| Detector | Venue | FLUX.1 | FLUX.2 | KVAE-2D-3.0 | MiniMax-H3-Image | Qwen-Image-2.1 | SD3.5-Large | Mean Balanced Acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ForensicConcept (CLIP)`[\[21\]](#ref-detector-forensicconcept-dino) | ICML 2026 | 47.67% | 49.15% | 48.94% | 47.72% | 48.71% | 47.68% | 48.31% |
| `GenSign`[\[20\]](#ref-detector-gensign) | CVPR 2026 | 48.09% | 49.57% | 50.39% | 50.03% | 51.26% | 49.85% | 49.87% |
| `BCNet`[\[26\]](#ref-detector-bcnet) | ECCV 2026 | 49.87% | 50.22% | 50.31% | 49.92% | 49.98% | 49.76% | 50.01% |
| `CPTFormer`[\[17\]](#ref-detector-cptformer) | CVPR 2026 | 50.02% | 50.03% | 50.05% | 50.04% | 50.25% | 50.07% | 50.08% |
| `DoU`[\[18\]](#ref-detector-dou) | CVPR 2026 | 50.09% | 50.05% | 50.08% | 50.13% | 50.25% | 50.10% | 50.12% |
| `MIRROR (official JPEG QF=96)`[\[27\]](#ref-detector-mirror-nojpeg) | NeurIPS 2026 | 50.03% | 50.41% | 51.31% | 50.33% | 50.17% | 50.02% | 50.38% |
| `PGC (joint)`[\[23\]](#ref-detector-pgc) | ICML 2026 | 50.54% | 51.08% | 52.47% | 59.12% | 53.64% | 52.67% | 53.25% |
| `DEAR-r`[\[28\]](#ref-detector-dear) | ICML 2026 | 50.92% | 50.38% | 50.66% | 67.20% | 56.28% | <ins>71.88%</ins> | 57.89% |
| `B-Free`[\[12\]](#ref-detector-bfree) | CVPR 2025 | 53.44% | 53.52% | 53.26% | 71.44% | 52.47% | 64.94% | 58.18% |
| `GAPL`[\[19\]](#ref-detector-gapl) | CVPR 2026 | 57.63% | 55.18% | 58.99% | 69.25% | 61.98% | 61.22% | 60.71% |
| `HybridDet`[\[11\]](#ref-hybriddet) | ACM CIKM 2026 | 55.23% | 53.07% | 54.66% | <ins>86.22%</ins> | 55.82% | 66.02% | 61.84% |
| `PROBE (DINOv2)`[\[24\]](#ref-detector-probe) | ICML 2026 | 56.16% | 53.11% | 54.82% | **89.25%** | 54.30% | 64.94% | 62.10% |
| `ForensicConcept (DINOv3)`[\[21\]](#ref-detector-forensicconcept-dino) | ICML 2026 | 58.41% | <ins>56.94%</ins> | **63.50%** | 69.01% | <ins>65.19%</ins> | 62.59% | 62.61% |
| `DDA`[\[15\]](#ref-detector-dual-data-alignment) | NeurIPS 2025 | <ins>59.06%</ins> | **57.99%** | <ins>61.63%</ins> | 73.71% | 63.68% | 64.98% | <ins>63.51%</ins> |
| `DEAR-c`[\[28\]](#ref-detector-dear) | ICML 2026 | **61.56%** | 53.99% | 54.38% | 62.42% | **87.75%** | **91.40%** | **68.58%** |

<a name="futurebench"></a>

&nbsp;

## FutureBench-Val

**Original repository protocol.** For Table 1 of the paper, use the [20-setting validation results](paper/v6.3.3/val.csv) instead of the single-setting baselines below.

Each validation split uses the **Raw Version: 5,000 real photos and 5,000 same-size SD 1.4 VAE reconstructions,** all stored as `.png` files.

These results use the [FutureBench-Val manifest](val_post_2026-08-19_sd14/manifest.jsonl).

VFM rows are grouped by backbone in upstream weight-release order, earliest first, with the linear head and frozen baseline shown separately. **Text zero-shot** uses two fixed prompts; **Frozen 1-NN** uses the same labeled training reference pool on both splits. All dates are in UTC and do not refer to training or release of the local linear heads. See the [release evidence](VFM_RELEASE_DATES.md) and [full frozen results, including MSCOCO recalls and accuracy gaps](RESULTS_VAL_FLICKR.md).

| Detector | Weight Release Date (UTC) | MSCOCO Val Acc | FutureBench Val Acc | FutureBench Val Real Recall | FutureBench Val Fake Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| `clip-vit-large-patch14`[\[1\]](#ref-clip) + Linear | [2022-01-26](https://github.com/openai/CLIP/commit/67fc250eb6aa84ef9ad19a020e3f8eb4e698feb4) | [79.49%](runs/linear-val-mscoco/results/clip-vit-large-patch14.json) | [54.79%](runs/linear-val-flickr/results/clip-vit-large-patch14.json) | 47.98% | 61.60% |
| `clip-vit-large-patch14`[\[1\]](#ref-clip) + Text zero-shot | [2022-01-26](https://github.com/openai/CLIP/commit/67fc250eb6aa84ef9ad19a020e3f8eb4e698feb4) | [53.88%](runs/val-flickr-13/results/clip-vit-large-patch14__val_mscoco_sd14.json) | [50.58%](runs/val-flickr-13/results/clip-vit-large-patch14__val_post_2026-08-19_sd14.json) | 19.56% | 81.60% |
| `siglip2-giant-opt-patch16-384`[\[2\]](#ref-siglip2) + Linear | [2025-02-21](https://huggingface.co/blog/siglip2#tldr) | [71.21%](runs/linear-val-mscoco/results/siglip2-giant-opt-patch16-384.json) | [54.23%](runs/linear-val-flickr/results/siglip2-giant-opt-patch16-384.json) | 35.66% | 72.80% |
| `siglip2-giant-opt-patch16-384`[\[2\]](#ref-siglip2) + Text zero-shot | [2025-02-21](https://huggingface.co/blog/siglip2#tldr) | [50.59%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_mscoco_sd14.json) | [49.89%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_post_2026-08-19_sd14.json) | 29.66% | 70.12% |
| `PE-Core-G14-448`[\[3\]](#ref-pe) + Linear | [2025-04-17](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/) | [99.18%](runs/linear-val-mscoco/results/PE-Core-G14-448.json) | [60.75%](runs/linear-val-flickr/results/PE-Core-G14-448.json) | 33.26% | 88.24% |
| `PE-Core-G14-448`[\[3\]](#ref-pe) + Text zero-shot | [2025-04-17](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/) | [92.78%](runs/val-flickr-13/results/PE-Core-G14-448__val_mscoco_sd14.json) | [60.30%](runs/val-flickr-13/results/PE-Core-G14-448__val_post_2026-08-19_sd14.json) | 48.10% | 72.50% |
| `PE-Spatial-G14-448`[\[3\]](#ref-pe) + Linear | [2025-04-17](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/) | [97.79%](runs/linear-val-mscoco/results/PE-Spatial-G14-448.json) | [61.93%](runs/linear-val-flickr/results/PE-Spatial-G14-448.json) | 92.76% | 31.10% |
| `PE-Spatial-G14-448`[\[3\]](#ref-pe) + Frozen 1-NN | [2025-04-17](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/) | [80.01%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_mscoco_sd14.json) | [59.94%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_post_2026-08-19_sd14.json) | 50.18% | 69.70% |
| `vjepa2-vitg-fpc64-384`[\[4\]](#ref-vjepa2) + Linear | [2025-06-11](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/) | [79.32%](runs/linear-val-mscoco/results/vjepa2-vitg-fpc64-384.json) | [57.60%](runs/linear-val-flickr/results/vjepa2-vitg-fpc64-384.json) | 49.90% | 65.30% |
| `vjepa2-vitg-fpc64-384`[\[4\]](#ref-vjepa2) + Frozen 1-NN | [2025-06-11](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/) | [63.18%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_mscoco_sd14.json) | [52.44%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_post_2026-08-19_sd14.json) | 40.82% | 64.06% |
| `dinov3-vit7b16-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Linear | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [76.34%](runs/linear-val-mscoco/results/dinov3-vit7b16-pretrain-lvd1689m.json) | [54.39%](runs/linear-val-flickr/results/dinov3-vit7b16-pretrain-lvd1689m.json) | 30.02% | 78.76% |
| `dinov3-vit7b16-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Frozen 1-NN | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [56.60%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_mscoco_sd14.json) | [50.79%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 41.46% | 60.12% |
| `dinov3-vith16plus-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Linear | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [69.33%](runs/linear-val-mscoco/results/dinov3-vith16plus-pretrain-lvd1689m.json) | [53.27%](runs/linear-val-flickr/results/dinov3-vith16plus-pretrain-lvd1689m.json) | 31.54% | 75.00% |
| `dinov3-vith16plus-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Frozen 1-NN | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [55.48%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_mscoco_sd14.json) | [50.60%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 43.16% | 58.04% |
| `dinov3-vitl16-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Linear | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [71.03%](runs/linear-val-mscoco/results/dinov3-vitl16-pretrain-lvd1689m.json) | [53.41%](runs/linear-val-flickr/results/dinov3-vitl16-pretrain-lvd1689m.json) | 25.24% | 81.58% |
| `dinov3-vitl16-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Frozen 1-NN | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [56.40%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_mscoco_sd14.json) | [50.71%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 39.92% | 61.50% |
| `metaclip-2-worldwide-huge-378`[\[6\]](#ref-metaclip2) + Linear | [2025-08-25](https://github.com/facebookresearch/MetaCLIP#updates) | [86.88%](runs/linear-val-mscoco/results/metaclip-2-worldwide-huge-378.json) | [56.52%](runs/linear-val-flickr/results/metaclip-2-worldwide-huge-378.json) | 36.10% | 76.94% |
| `metaclip-2-worldwide-huge-378`[\[6\]](#ref-metaclip2) + Text zero-shot | [2025-08-25](https://github.com/facebookresearch/MetaCLIP#updates) | [51.78%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_mscoco_sd14.json) | [51.50%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_post_2026-08-19_sd14.json) | 64.68% | 38.32% |
| `C-RADIOv4-H`[\[7\]](#ref-radio) + Linear | [2026-01-27](https://huggingface.co/nvidia/C-RADIOv4-H#release-date) | [84.65%](runs/linear-val-mscoco/results/C-RADIOv4-H.json) | [53.87%](runs/linear-val-flickr/results/C-RADIOv4-H.json) | 38.06% | 69.68% |
| `C-RADIOv4-H`[\[7\]](#ref-radio) + Frozen 1-NN | [2026-01-27](https://huggingface.co/nvidia/C-RADIOv4-H#release-date) | [59.30%](runs/val-flickr-13/results/C-RADIOv4-H__val_mscoco_sd14.json) | [50.96%](runs/val-flickr-13/results/C-RADIOv4-H__val_post_2026-08-19_sd14.json) | 33.92% | 68.00% |
| `tipsv2-g14`[\[8\]](#ref-tipsv2) + Linear | [2026-04-09](https://huggingface.co/google/tipsv2-g14/commits/main) | [74.43%](runs/linear-val-mscoco/results/tipsv2-g14.json) | [55.52%](runs/linear-val-flickr/results/tipsv2-g14.json) | 60.58% | 50.46% |
| `tipsv2-g14`[\[8\]](#ref-tipsv2) + Text zero-shot | [2026-04-09](https://huggingface.co/google/tipsv2-g14/commits/main) | [48.57%](runs/val-flickr-13/results/tipsv2-g14__val_mscoco_sd14.json) | [49.70%](runs/val-flickr-13/results/tipsv2-g14__val_post_2026-08-19_sd14.json) | 48.80% | 50.60% |
| `lingbot-vision-vit-giant`[\[9\]](#ref-lingbot) + Linear | [2026-07-06](https://huggingface.co/robbyant/lingbot-vision-vit-giant/commit/7ca14190a041ddc2ce901aadd41afe6b7e831133) | [73.16%](runs/linear-val-mscoco/results/lingbot-vision-vit-giant.json) | [53.39%](runs/linear-val-flickr/results/lingbot-vision-vit-giant.json) | 66.10% | 40.68% |
| `lingbot-vision-vit-giant`[\[9\]](#ref-lingbot) + Frozen 1-NN | [2026-07-06](https://huggingface.co/robbyant/lingbot-vision-vit-giant/commit/7ca14190a041ddc2ce901aadd41afe6b7e831133) | [55.68%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_mscoco_sd14.json) | [50.34%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_post_2026-08-19_sd14.json) | 56.12% | 44.56% |
| `MoEViE-H14-448`[\[10\]](#ref-moevie) + Linear | [2026-08-19](https://huggingface.co/facebook/MoEViE-H14-448/commit/9c5a613df3855620dd3ac9c1eeef3de65962d90a) | [99.67%](runs/linear-val-mscoco/results/MoEViE-H14-448.json) | [64.55%](runs/linear-val-flickr/results/MoEViE-H14-448.json) | 33.50% | 95.60% |
| `MoEViE-H14-448`[\[10\]](#ref-moevie) + Text zero-shot | [2026-08-19](https://huggingface.co/facebook/MoEViE-H14-448/commit/9c5a613df3855620dd3ac9c1eeef3de65962d90a) | [94.64%](runs/val-flickr-13/results/MoEViE-H14-448__val_mscoco_sd14.json) | [60.52%](runs/val-flickr-13/results/MoEViE-H14-448__val_post_2026-08-19_sd14.json) | 82.84% | 38.20% |
| `HybridDet`[\[11\]](#ref-hybriddet) | [2026-05-21](https://github.com/graydove/HybridDet/commit/c0d59487d56909d51e986011236f252a12f0a211) | [99.68%](runs/hybriddet-val-mscoco/metrics.json) | [97.30%](runs/hybriddet-val-flickr/metrics.json) | 94.62% | 99.98% |

&nbsp;
### Possible MSCOCO validation overlap

The MSCOCO and Flickr validation sets differ in photo source, image size, and camera distribution. A performance gap does not establish training exposure or prove benchmark leakage; checking overlap requires comparing the original training data with both validation sets.

<!--
## Results at a glance

| Setting | MSCOCO-SD14 | FutureBench Val |
|---|---:|---:|
| Frozen VFM baselines, mean over 13 backbones | 62.99% | 52.94% |
| VFM + Linear, mean over 13 backbones | **81.73%** | 56.48% |
| Full HybridDet, released experts and fixed routing | **99.68%** | 97.30% |
-->

&nbsp;
## Temporal Separation of FutureBench-Val

The latest fixed VFM weights in the comparison were released on **2026-08-19**. The earliest recorded Flickr upload of a Val photo is **2026-08-20T00:26:28Z**; the earliest recorded Val reconstruction was completed at **2026-12-03T14:34:00Z**. Source metadata reports capture dates from **2000-01-01** to **2026-10-26**, including **1,476** before the checkpoint release day. An upload date does not establish when a photo first appeared publicly or rule out training exposure. See the [per-image dates](provenance/flickr_sample_dates.csv) and [timeline audit](provenance/timeline_audit.json).

## Evaluation Protocol

The two validation splits use the same VAE and PNG protocol but differ in photo source, image size, and camera distribution. The cross-split gap therefore does not isolate the effect of time. Neither validation split was used to train the linear heads or tune decision thresholds. The frozen baselines use six native text zero-shot classifiers and seven frozen 1-NN classifiers.

- [Frozen VFM results on both splits](RESULTS_VAL_FLICKR.md).
- [FutureBench Val Linear results and baseline deltas](RESULTS_VAL_FLICKR_LINEAR.md) and [MSCOCO-SD14 Linear results](RESULTS_VAL_MSCOCO_SD14_LINEAR.md).
- [Full HybridDet results, AUROC, and per-image scores](RESULTS_VAL_FLICKR_HYBRIDDET.md).
- [All 54 FutureBench-Val result records](results.csv) · [Protocol and licensing](PROTOCOL.md) · Paired manifests: [FutureBench Val](val_post_2026-08-19_sd14/manifest.jsonl), [MSCOCO](val_mscoco_sd14/manifest.jsonl).
- The repository verifier checks both legacy Eval tables against the published records and validates the Val manifests, timeline, metrics, and legacy HybridDet scores.

&nbsp;
## Additional Task-Trained Detectors

These detectors use the same paired inputs and fixed thresholds as described in the [evaluation details](RESULTS_ADDITIONAL_DETECTORS.md). Rows are ordered by the month of the formal conference, from earliest to latest, then by method name within a venue. Variants of the same paper stay together. This is not the order of preprints, proceedings deposits, or weight uploads. Weight dates are shown separately from publication. The VFM rows in [FutureBench-Val](#futurebench-val) retain their weight-release ordering.

| Detector | Publication | Weight Release Date (UTC) | MSCOCO Val Acc | FutureBench Val Acc | FutureBench Val Real Recall | FutureBench Val Fake Recall | FutureBench Val AUROC |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `B-Free (DINOv2-reg4)`[\[12\]](#ref-detector-bfree) | [CVPR 2025](https://cvpr.thecvf.com/Conferences/2025) · 2025-06 | Not verified · [download link dated 2025-06-13](https://github.com/grip-unina/B-Free/blob/ecdebf5f25233481ec8c9baa1f552800aed105a0/code/README.md) | [99.29%](runs/additional-detectors/bfree/val_mscoco_sd14.json) | [96.82%](runs/additional-detectors/bfree/val_post_2026-08-19_sd14.json) | 94.36% | 99.28% | 0.9973 |
| `Community Forensics (384)`[\[13\]](#ref-detector-community-forensics) | [CVPR 2025](https://cvpr.thecvf.com/Conferences/2025) · 2025-06 | [2025-08-28](https://huggingface.co/OwensLab/commfor-model-384/commit/87b013b3d134dea22518e743bd7a1901e52fe9da) | [98.39%](runs/additional-detectors/community_forensics/val_mscoco_sd14.json) | [68.12%](runs/additional-detectors/community_forensics/val_post_2026-08-19_sd14.json) | 98.40% | 37.84% | 0.8536 |
| `Effort`[\[14\]](#ref-detector-effort) | [ICML 2025](https://icml.cc/Conferences/2025) · 2025-07 | Not verified · [download link dated 2025-05-20](https://github.com/YZY-stack/Effort-AIGI-Detection/blob/31d8f042dd1fc40ece2eab2766a6b3a19e33ee64/README.md) | [73.19%](runs/additional-detectors/effort/val_mscoco_sd14.json) | [66.68%](runs/additional-detectors/effort/val_post_2026-08-19_sd14.json) | 72.46% | 60.90% | 0.7195 |
| `DDA`[\[15\]](#ref-detector-dual-data-alignment) | [NeurIPS 2025](https://neurips.cc/Conferences/2025) · 2025-12 | [2025-12-16](https://huggingface.co/Junwei-Xi/Dual-Data-Alignment/commit/21a83bae9df37e5dd64ed995441764caf26ee1ab) | [99.12%](runs/additional-detectors/dual_data_alignment/val_mscoco_sd14.json) | [95.70%](runs/additional-detectors/dual_data_alignment/val_post_2026-08-19_sd14.json) | 92.50% | 98.90% | 0.9958 |
| `RealNet (no crop)`[\[16\]](#ref-detector-realnet-nocrop) | [AAAI 2026](https://aaai.org/conference/aaai/aaai-26/) · 2026-01 | [2026-03-21](https://github.com/realnet2026/RealNet/commit/ef4d09a24ee1baf82926c2f6343591601559763d) | [49.98%](runs/additional-detectors/realnet_nocrop/val_mscoco_sd14.json) | [50.01%](runs/additional-detectors/realnet_nocrop/val_post_2026-08-19_sd14.json) | 100.00% | 0.02% | 0.5000 |
| `CPTFormer`[\[17\]](#ref-detector-cptformer) | [CVPR 2026](https://cvpr.thecvf.com/Conferences/2026) · 2026-06 | Not verified · [download link dated 2026-05-16](https://github.com/gdmn-evone/CPTFormer/blob/89d55d39189bf5c5270341904f92d6599614b513/README.md) | [51.41%](runs/additional-detectors/cptformer/val_mscoco_sd14.json) | [50.50%](runs/additional-detectors/cptformer/val_post_2026-08-19_sd14.json) | 97.88% | 3.12% | 0.5188 |
| `DoU`[\[18\]](#ref-detector-dou) | [CVPR 2026](https://cvpr.thecvf.com/Conferences/2026) · 2026-06 | Not verified · [download link dated 2026-06-03](https://github.com/Yanmou-Hui/DoU/blob/230856fabd137e00580d5457b3b1ce7b664bcf99/README.md) | [99.72%](runs/additional-detectors/dou/val_mscoco_sd14.json) | [99.69%](runs/additional-detectors/dou/val_post_2026-08-19_sd14.json) | 99.50% | 99.88% | 0.9999 |
| `GAPL`[\[19\]](#ref-detector-gapl) | [CVPR 2026](https://cvpr.thecvf.com/Conferences/2026) · 2026-06 | [2025-12-13](https://huggingface.co/AbyssLumine/GAPL/commit/f42c524883a3b22eebe4e6de6c8f7b286091362c) | [97.40%](runs/additional-detectors/gapl/val_mscoco_sd14.json) | [89.08%](runs/additional-detectors/gapl/val_post_2026-08-19_sd14.json) | 81.22% | 96.94% | 0.9793 |
| `GenSign`[\[20\]](#ref-detector-gensign) | [CVPR 2026](https://cvpr.thecvf.com/Conferences/2026) · 2026-06 | Not verified · [download link dated 2026-06-12](https://github.com/jumpycat/GenSign/blob/6eaad4f8c7fef57fbff125d7e877dad8c694f42f/README.md) | [99.79%](runs/additional-detectors/gensign/val_mscoco_sd14.json) | [93.42%](runs/additional-detectors/gensign/val_post_2026-08-19_sd14.json) | 86.84% | 100.00% | 0.9967 |
| `ForensicConcept (DINOv3)`[\[21\]](#ref-detector-forensicconcept-dino) | [ICML 2026](https://icml.cc/Conferences/2026) · 2026-07 | [2026-07-20](https://huggingface.co/ethan225/ForensicConcept/commit/b0594bea321f1b90bfa89e632896d5dea50170e8) | [64.23%](runs/additional-detectors/forensicconcept_dino/val_mscoco_sd14.json) | [53.65%](runs/additional-detectors/forensicconcept_dino/val_post_2026-08-19_sd14.json) | 96.06% | 11.24% | 0.5984 |
| `ForensicConcept (CLIP)`[\[21\]](#ref-detector-forensicconcept-dino) | [ICML 2026](https://icml.cc/Conferences/2026) · 2026-07 | [2026-07-20](https://huggingface.co/ethan225/ForensicConcept/commit/b0594bea321f1b90bfa89e632896d5dea50170e8) | [74.06%](runs/additional-detectors/forensicconcept_clip/val_mscoco_sd14.json) | [63.69%](runs/additional-detectors/forensicconcept_clip/val_post_2026-08-19_sd14.json) | 75.78% | 51.60% | 0.6781 |
| `OmniAID-DINO v2 (DINOv3 ViT-L/16)`[\[22\]](#ref-detector-omniaid) | [ICML 2026](https://icml.cc/Conferences/2026) · 2026-07 | [2026-06-26](https://huggingface.co/Yunncheng/OmniAID/commit/279cae7398ac6636f46fc4668f755f11210b36bf) | [93.56%](runs/additional-detectors/omniaid/val_mscoco_sd14.json) | [52.97%](runs/additional-detectors/omniaid/val_post_2026-08-19_sd14.json) | 98.56% | 7.38% | 0.6883 |
| `PGC (joint)`[\[23\]](#ref-detector-pgc) | [ICML 2026](https://icml.cc/Conferences/2026) · 2026-07 | [2026-05-27](https://huggingface.co/xiaoyuzhou68/PGC_ckpt/commit/13f01de79f9f5e65bdb34abf434073f19c288c78) | [82.69%](runs/additional-detectors/pgc/val_mscoco_sd14.json) | [88.45%](runs/additional-detectors/pgc/val_post_2026-08-19_sd14.json) | 85.20% | 91.70% | 0.9670 |
| `PROBE (DINOv2)`[\[24\]](#ref-detector-probe) | [ICML 2026](https://icml.cc/Conferences/2026) · 2026-07 | [2026-05-23](https://modelscope.cn/api/v1/models/shuinishaojiu/PROBE-AIGI-Detection/repo/files?Revision=423e5877bc5ac51248508de56f3ac22f7dd1128f&Recursive=true) | [99.70%](runs/additional-detectors/probe/val_mscoco_sd14.json) | [98.84%](runs/additional-detectors/probe/val_post_2026-08-19_sd14.json) | 97.68% | 100.00% | 0.9998 |
| `SICA (train)`[\[25\]](#ref-detector-sica-train) | [ICML 2026](https://icml.cc/Conferences/2026) · 2026-07 | Not verified · [download link dated 2026-09-21](https://github.com/venus-guangjian/SICA_OpenMMSec/blob/def6e344ca3f18a2313adb6be3bd1f8fb8d27e7d/README.md) | [77.75%](runs/additional-detectors/sica_train/val_mscoco_sd14.json) | [66.21%](runs/additional-detectors/sica_train/val_post_2026-08-19_sd14.json) | 85.38% | 47.04% | 0.7440 |
| `BCNet`[\[26\]](#ref-detector-bcnet) | [ECCV 2026](https://eccv.ecva.net/Conferences/2026) · 2026-09 | Not verified · [download link dated 2026-06-18](https://github.com/rstao-bjtu/BCNet/blob/61fff5ec041dfa195cfe8f8d187cc30a4fac4f2e/README.md) | [65.77%](runs/additional-detectors/bcnet/val_mscoco_sd14.json) | [52.09%](runs/additional-detectors/bcnet/val_post_2026-08-19_sd14.json) | 98.00% | 6.18% | 0.5669 |
| `MIRROR (official JPEG QF=96)`[\[27\]](#ref-detector-mirror-nojpeg) | [NeurIPS 2026 (accepted)](https://neurips.cc/virtual/2026/poster/149292) · 2026-12 | [Download links archived 2026-02-03](https://web.archive.org/web/20260203050310/https://github.com/349793927/MIRROR) · [2026-04 (author announcement)](RESULTS_ADDITIONAL_DETECTORS.md#mirror-weight-release-evidence); upload day unverified | [90.06%](runs/additional-detectors/mirror/val_mscoco_sd14.json) | [56.09%](runs/additional-detectors/mirror/val_post_2026-08-19_sd14.json) | 96.36% | 15.82% | 0.6816 |
| `MIRROR (no JPEG)`[\[27\]](#ref-detector-mirror-nojpeg) | [NeurIPS 2026 (accepted)](https://neurips.cc/virtual/2026/poster/149292) · 2026-12 | [Download links archived 2026-02-03](https://web.archive.org/web/20260203050310/https://github.com/349793927/MIRROR) · [2026-04 (author announcement)](RESULTS_ADDITIONAL_DETECTORS.md#mirror-weight-release-evidence); upload day unverified | [87.19%](runs/additional-detectors/mirror_nojpeg/val_mscoco_sd14.json) | [55.05%](runs/additional-detectors/mirror_nojpeg/val_post_2026-08-19_sd14.json) | 98.56% | 11.54% | 0.6802 |

&nbsp;
## References

These are the primary publications for the tested method families. See [VFM weight release evidence](VFM_RELEASE_DATES.md) and [additional-detector dates](RESULTS_ADDITIONAL_DETECTORS.md).

<a name="ref-clip"></a>
**[1] CLIP ViT-L/14.** Radford et al., *[Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html)*. ICML 2021.

<a name="ref-siglip2"></a>
**[2] SigLIP 2 Giant Opt/384.** Tschannen et al., *[SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features](https://arxiv.org/abs/2502.14786)*. 2025.

<a name="ref-pe"></a>
**[3] Perception Encoder (PE-Core and PE-Spatial).** Bolya et al., *[Perception Encoder: The best visual embeddings are not at the output of the network](https://papers.nips.cc/paper_files/paper/2025/hash/57bc0a850255e2041341bf74c7e2b9fa-Abstract-Conference.html)*. NeurIPS 2025.

<a name="ref-vjepa2"></a>
**[4] V-JEPA 2 ViT-g.** Assran et al., *[V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985)*. 2025.

<a name="ref-dinov3"></a>
**[5] DINOv3 ViT-L/16, ViT-H+/16, and ViT-7B/16.** Siméoni et al., *[DINOv3](https://arxiv.org/abs/2508.10104)*. 2025.

<a name="ref-metaclip2"></a>
**[6] Meta CLIP 2 Worldwide Huge/378.** Chuang et al., *[Meta CLIP 2: A Worldwide Scaling Recipe](https://papers.neurips.cc/paper_files/paper/2025/hash/449fb670956a93b3d4d95167f72093e1-Abstract-Conference.html)*. NeurIPS 2025.

<a name="ref-radio"></a>
**[7] C-RADIOv4-H.** Ranzinger et al., *[C-RADIOv4 (Tech Report)](https://arxiv.org/abs/2601.17237)*. 2026.

<a name="ref-tipsv2"></a>
**[8] TIPSv2 g/14.** Cao et al., *[TIPSv2: Advancing Vision-Language Pretraining with Enhanced Patch-Text Alignment](https://openaccess.thecvf.com/content/CVPR2026/html/Cao_TIPSv2_Advancing_Vision-Language_Pretraining_with_Enhanced_Patch-Text_Alignment_CVPR_2026_paper.html)*. CVPR 2026.

<a name="ref-lingbot"></a>
**[9] LingBot-Vision Giant.** Fu et al., *[Vision Pretraining for Dense Spatial Perception](https://arxiv.org/abs/2607.05247)*. 2026.

<a name="ref-moevie"></a>
**[10] MoEViE-H14-448.** Zhang et al., *[MoE-ViE: Mixture of Experts Vision Encoder for Efficient Image and Video Understanding](https://arxiv.org/abs/2608.17402)*. ECCV 2026.

<a name="ref-hybriddet"></a>
**[11] HybridDet.** Zhou et al., *[HybridDet: Redistribution-Robust Visual Content Provenance for Information Credibility](https://doi.org/10.1145/3799682.3840784)*. ACM CIKM 2026.

<!-- Additional detector references begin -->

<a name="ref-detector-bfree"></a>
**[12] B-Free.** *[A Bias-Free Training Paradigm for More General AI-generated Image Detection](https://openaccess.thecvf.com/content/CVPR2025/html/Guillaro_A_Bias-Free_Training_Paradigm_for_More_General_AI-generated_Image_Detection_CVPR_2025_paper.html)*. CVPR 2025.

<a name="ref-detector-community-forensics"></a>
**[13] Community Forensics.** *[Community Forensics: Using Thousands of Generators to Train Fake Image Detectors](https://openaccess.thecvf.com/content/CVPR2025/papers/Park_Community_Forensics_Using_Thousands_of_Generators_to_Train_Fake_Image_CVPR_2025_paper.pdf)*. CVPR 2025.

<a name="ref-detector-effort"></a>
**[14] Effort.** *[Orthogonal Subspace Decomposition for Generalizable AI-Generated Image Detection](https://proceedings.mlr.press/v267/yan25b.html)*. ICML 2025.

<a name="ref-detector-dual-data-alignment"></a>
**[15] DDA.** *[Dual Data Alignment Makes AI-Generated Image Detector Easier Generalizable](https://papers.nips.cc/paper_files/paper/2025/hash/991c9f1799cfeebb4217baaacc462d86-Abstract-Conference.html)*. NeurIPS 2025.

<a name="ref-detector-realnet-nocrop"></a>
**[16] RealNet.** *[RealNet: Efficient and Unsupervised Detection of AI-Generated Images via Real-Only Representation Learning](https://ojs.aaai.org/index.php/AAAI/article/view/41234)*. AAAI 2026.

<a name="ref-detector-cptformer"></a>
**[17] CPTFormer.** *[Detecting Compressed AI-Generated Images via Phase Spectrum Robustness](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Detecting_Compressed_AI-Generated_Images_via_Phase_Spectrum_Robustness_CVPR_2026_paper.pdf)*. CVPR 2026.

<a name="ref-detector-dou"></a>
**[18] DoU.** *[Diversity over Uniformity: Rethinking Representation in Generated Image Detection](https://openaccess.thecvf.com/content/CVPR2026/papers/He_Diversity_over_Uniformity_Rethinking_Representation_in_Generated_Image_Detection_CVPR_2026_paper.pdf)*. CVPR 2026.

<a name="ref-detector-gapl"></a>
**[19] GAPL.** *[Scaling Up AI-Generated Image Detection with Generator-Aware Prototypes](https://openaccess.thecvf.com/content/CVPR2026/html/Qin_Scaling_Up_AI-Generated_Image_Detection_with_Generator-Aware_Prototypes_CVPR_2026_paper.html)*. CVPR 2026.

<a name="ref-detector-gensign"></a>
**[20] GenSign.** *[Enabling Supervised Learning of Generative Signatures for Generalized AI-Generated Images Detection](https://openaccess.thecvf.com/content/CVPR2026/papers/Fei_Enabling_Supervised_Learning_of_Generative_Signatures_for_Generalized_AI-Generated_Images_CVPR_2026_paper.pdf)*. CVPR 2026.

<a name="ref-detector-forensicconcept-dino"></a>
**[21] ForensicConcept.** *[ForensicConcept: Transferable Forensic Concepts for AIGI Detection](https://arxiv.org/abs/2606.07034)*. ICML 2026.

<a name="ref-detector-omniaid"></a>
**[22] OmniAID.** *[OmniAID: Decoupling Semantics and Artifacts for Universal AI-Generated Image Detection in the Wild](https://arxiv.org/abs/2511.08423)*. ICML 2026.

<a name="ref-detector-pgc"></a>
**[23] PGC.** *[PGC: Peak-Guided Calibration for Generalizable AI-Generated Image Detection](https://arxiv.org/abs/2605.21207)*. ICML 2026.

<a name="ref-detector-probe"></a>
**[24] PROBE.** *[Where Detectors Fail: Probing Generative Space for Generalizable AI-Generated Image Detection](https://arxiv.org/abs/2605.24906)*. ICML 2026.

<a name="ref-detector-sica-train"></a>
**[25] SICA.** *[Can We Build a Monolithic Model for Fake Image Detection? SICA: Semantic-Induced Constrained Adaptation for Unified-Yet-Discriminative Artifact Feature Space Reconstruction](https://proceedings.mlr.press/v306/du26g.html)*. ICML 2026.

<a name="ref-detector-bcnet"></a>
**[26] BCNet.** *[Revisiting Deepfake Detection: BCNet for Robust Generalization Beyond Semantic Dependence](https://rstao-bjtu.github.io/assets/pdf/ECCV2026_JianYang.pdf)*. ECCV 2026.

<a name="ref-detector-mirror-nojpeg"></a>
**[27] MIRROR.** *[MIRROR: Manifold Ideal Reference ReconstructOR for Generalizable AI-Generated Image Detection](https://arxiv.org/abs/2602.02222)*. [NeurIPS 2026 (accepted)](https://neurips.cc/virtual/2026/poster/149292).

<a name="ref-detector-dear"></a>
**[28] DEAR.** *[Dissect and Prune: Enhancing Robustness in AI-Generated Image Detection](https://proceedings.mlr.press/v306/kim26k.html)*. ICML 2026.
