# FutureBench: Benchmarking and Improving Temporal Generalization in AI-Generated Image Detection

As Visual Foundation Models (VFMs) become more common in AI-generated image detection, benchmarks need to refresh their real photographs as well as their generated images. For FutureBench, we used the Flickr API to collect a source archive and selected 5,000 photographs by 935 photographers, all publicly uploaded after the release of the VFMs studied here. The photos are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and 98.7% have a long edge of 1,080–2,048 pixels. 

FutureBench has two challenging subsets: **FutureBench-Eval** for evaluation, with a Raw Version of PNG reconstructions and an Aligned Version with JPEG quantization tables and chroma subsampling matched to the paired real photos; and **FutureBench-Val**, a Raw PNG subset for detector development and training. The two subsets share real photos, and the runs reported here did not use FutureBench-Val for training. To assess temporal generalization, we look for consistent performance on test sets published before and after a detector's release: **a good detector stands the test of time.**

**Note:** Please do not train detectors specifically to fit the test set. **We will replace 20% of FutureBench-Eval each month, prioritizing the oldest samples, to keep the benchmark challenging.**

## FutureBench-Eval (Raw Version)

The Raw version evaluates the PNG inputs: 30,000 VAE reconstructions (5,000 per generator) and 5,000 shared real Flickr photos. Each generator column reports balanced accuracy. Mean balanced accuracy gives equal weight to each generator. Thresholds were not tuned on the evaluation set. Detectors are ranked by mean PNG balanced accuracy, lowest first.

Within each metric column, **bold** marks the highest value and <ins>underlining</ins> marks the second-highest distinct value. Ties share the same rank.

| Detector | Venue | FLUX.1 | FLUX.2 | KVAE-2D-3.0 | MiniMax-H3-Image | Qwen-Image-2.1 | SD3.5-Large | Mean Balanced Acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BCNet`[\[26\]](#ref-detector-bcnet) | ECCV 2026 | 50.06% | 50.44% | 50.62% | 50.28% | 50.23% | 49.94% | 50.26% |
| `MIRROR (official JPEG QF=96)`[\[27\]](#ref-detector-mirror-nojpeg) | NeurIPS 2026 | 50.02% | 51.01% | 52.15% | 50.36% | 50.37% | 50.08% | 50.67% |
| `ForensicConcept (CLIP)`[\[21\]](#ref-detector-forensicconcept-dino) | ICML 2026 | 52.77% | 55.81% | 53.86% | 54.20% | 52.76% | 52.67% | 53.68% |
| `MoEViE-H14-448 + Linear`[\[10\]](#ref-moevie) | ECCV 2026 | 50.87% | 53.84% | 55.72% | 58.01% | 55.96% | 55.16% | 54.93% |
| `B-Free`[\[12\]](#ref-detector-bfree) | CVPR 2025 | 54.86% | 54.09% | 53.33% | 69.53% | 49.56% | 69.72% | 58.51% |
| `PROBE (DINOv2)`[\[24\]](#ref-detector-probe) | ICML 2026 | 59.66% | 55.08% | 56.95% | 87.28% | 53.06% | 72.05% | 64.01% |
| `ForensicConcept (DINOv3)`[\[21\]](#ref-detector-forensicconcept-dino) | ICML 2026 | 62.72% | 60.49% | 69.27% | 73.44% | 69.60% | 66.81% | 67.05% |
| `PGC (joint)`[\[23\]](#ref-detector-pgc) | ICML 2026 | 63.73% | 65.10% | 70.01% | 79.04% | 70.90% | 69.97% | 69.79% |
| `DDA`[\[15\]](#ref-detector-dual-data-alignment) | NeurIPS 2025 | 65.00% | 65.87% | 73.41% | 81.29% | 68.44% | 77.41% | 71.90% |
| `DoU`[\[18\]](#ref-detector-dou) | CVPR 2026 | 53.69% | 64.29% | 63.07% | 80.28% | <ins>94.37%</ins> | 78.45% | 72.36% |
| `GAPL`[\[19\]](#ref-detector-gapl) | CVPR 2026 | 66.42% | 69.29% | 68.57% | 82.68% | 73.16% | 78.74% | 73.14% |
| `GenSign`[\[20\]](#ref-detector-gensign) | CVPR 2026 | <ins>92.41%</ins> | <ins>91.90%</ins> | <ins>93.17%</ins> | <ins>92.47%</ins> | 93.22% | <ins>93.21%</ins> | <ins>92.73%</ins> |
| `HybridDet`[\[11\]](#ref-hybriddet) | ACM CIKM 2026 | **96.76%** | **95.07%** | **94.87%** | **96.94%** | **97.02%** | **97.28%** | **96.32%** |

&nbsp;

## FutureBench-Eval (Aligned Version)

The Aligned version re-encodes the same reconstructions as JPEGs to match the quantization tables and chroma subsampling of their paired real JPEGs. Detectors are ranked by mean aligned JPEG balanced accuracy, lowest first. MIRROR's official QF=96 preprocessing re-encodes Raw PNG inputs but not Aligned JPEG inputs. See the [156 per-generator result records](eval_results.csv), [inference audit records](runs/eval-detectors/), and the [evaluation protocol](PROTOCOL.md#futurebench-eval).

Within each metric column, **bold** marks the highest value and <ins>underlining</ins> marks the second-highest distinct value. Ties share the same rank.

| Detector | Venue | FLUX.1 | FLUX.2 | KVAE-2D-3.0 | MiniMax-H3-Image | Qwen-Image-2.1 | SD3.5-Large | Mean Balanced Acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ForensicConcept (CLIP)`[\[21\]](#ref-detector-forensicconcept-dino) | ICML 2026 | 47.74% | 49.30% | 49.03% | 48.11% | 48.61% | 47.91% | 48.45% |
| `MoEViE-H14-448 + Linear`[\[10\]](#ref-moevie) | ECCV 2026 | 46.70% | 48.10% | 49.96% | 52.08% | 49.86% | 47.96% | 49.11% |
| `BCNet`[\[26\]](#ref-detector-bcnet) | ECCV 2026 | 49.86% | 50.19% | 50.34% | 50.05% | 49.97% | 49.80% | 50.04% |
| `DoU`[\[18\]](#ref-detector-dou) | CVPR 2026 | 49.94% | 49.95% | 50.03% | 50.08% | 50.22% | 50.06% | 50.05% |
| `GenSign`[\[20\]](#ref-detector-gensign) | CVPR 2026 | 48.42% | 49.75% | 50.84% | 50.39% | 51.74% | 50.04% | 50.20% |
| `MIRROR (official JPEG QF=96)`[\[27\]](#ref-detector-mirror-nojpeg) | NeurIPS 2026 | 49.99% | 50.45% | 51.27% | 50.61% | 50.20% | 49.99% | 50.42% |
| `PGC (joint)`[\[23\]](#ref-detector-pgc) | ICML 2026 | 50.43% | 50.73% | 51.86% | 58.27% | 52.75% | 52.39% | 52.74% |
| `B-Free`[\[12\]](#ref-detector-bfree) | CVPR 2025 | 53.16% | 53.21% | 53.24% | 70.98% | 52.21% | 64.50% | 57.88% |
| `GAPL`[\[19\]](#ref-detector-gapl) | CVPR 2026 | 57.89% | 55.02% | 58.99% | 69.06% | 62.54% | 61.20% | 60.78% |
| `HybridDet`[\[11\]](#ref-hybriddet) | ACM CIKM 2026 | 55.58% | 53.22% | 55.06% | <ins>86.94%</ins> | 55.71% | **67.31%** | 62.30% |
| `PROBE (DINOv2)`[\[24\]](#ref-detector-probe) | ICML 2026 | 56.82% | 53.58% | 55.20% | **88.59%** | 54.56% | <ins>65.56%</ins> | 62.39% |
| `DDA`[\[15\]](#ref-detector-dual-data-alignment) | NeurIPS 2025 | <ins>59.08%</ins> | <ins>56.99%</ins> | <ins>60.79%</ins> | 73.01% | <ins>63.29%</ins> | 65.26% | <ins>63.07%</ins> |
| `ForensicConcept (DINOv3)`[\[21\]](#ref-detector-forensicconcept-dino) | ICML 2026 | **59.24%** | **57.67%** | **64.16%** | 69.51% | **66.20%** | 63.14% | **63.32%** |

<a name="futurebench"></a>

&nbsp;

## FutureBench-Val

Each validation split uses the **Raw Version: 5,000 real photos and 5,000 same-size SD 1.4 VAE reconstructions,** all stored as `.png` files.

All 5,000 real images in FutureBench-Val are photographs first publicly uploaded to Flickr on or after **2026-08-20**, after the latest weight release of any VFM in the table (**2026-08-19**). The documented capture and upload dates rule out direct training-set contamination from these exact photos for the listed VFM checkpoints. See the [timeline audit](provenance/timeline_audit.json).

VFM rows are grouped by backbone in upstream weight-release order, earliest first, with the linear head and frozen baseline shown separately. **Text zero-shot** uses two fixed prompts; **Frozen 1-NN** uses the same labeled training reference pool on both splits. All dates are in UTC and do not refer to training or release of the local linear heads. See the [release evidence](VFM_RELEASE_DATES.md) and [full frozen results, including MSCOCO recalls and accuracy gaps](RESULTS_VAL_FLICKR.md).

| Detector | Weight Release Date (UTC) | MSCOCO Val Acc | FutureBench Val Acc | FutureBench Val Real Recall | FutureBench Val Fake Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| `clip-vit-large-patch14`[\[1\]](#ref-clip) + Linear | [2022-01-26](https://github.com/openai/CLIP/commit/67fc250eb6aa84ef9ad19a020e3f8eb4e698feb4) | [79.49%](runs/linear-val-mscoco/results/clip-vit-large-patch14.json) | [55.27%](runs/linear-val-flickr/results/clip-vit-large-patch14.json) | 49.72% | 60.82% |
| `clip-vit-large-patch14`[\[1\]](#ref-clip) + Text zero-shot | [2022-01-26](https://github.com/openai/CLIP/commit/67fc250eb6aa84ef9ad19a020e3f8eb4e698feb4) | [53.88%](runs/val-flickr-13/results/clip-vit-large-patch14__val_mscoco_sd14.json) | [50.61%](runs/val-flickr-13/results/clip-vit-large-patch14__val_post_2026-08-19_sd14.json) | 20.72% | 80.50% |
| `siglip2-giant-opt-patch16-384`[\[2\]](#ref-siglip2) + Linear | [2025-02-21](https://huggingface.co/blog/siglip2#tldr) | [71.21%](runs/linear-val-mscoco/results/siglip2-giant-opt-patch16-384.json) | [54.36%](runs/linear-val-flickr/results/siglip2-giant-opt-patch16-384.json) | 35.74% | 72.98% |
| `siglip2-giant-opt-patch16-384`[\[2\]](#ref-siglip2) + Text zero-shot | [2025-02-21](https://huggingface.co/blog/siglip2#tldr) | [50.59%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_mscoco_sd14.json) | [49.83%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_post_2026-08-19_sd14.json) | 20.14% | 79.52% |
| `PE-Core-G14-448`[\[3\]](#ref-pe) + Linear | [2025-04-17](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/) | [99.18%](runs/linear-val-mscoco/results/PE-Core-G14-448.json) | [60.91%](runs/linear-val-flickr/results/PE-Core-G14-448.json) | 33.82% | 88.00% |
| `PE-Core-G14-448`[\[3\]](#ref-pe) + Text zero-shot | [2025-04-17](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/) | [92.78%](runs/val-flickr-13/results/PE-Core-G14-448__val_mscoco_sd14.json) | [61.03%](runs/val-flickr-13/results/PE-Core-G14-448__val_post_2026-08-19_sd14.json) | 53.02% | 69.04% |
| `PE-Spatial-G14-448`[\[3\]](#ref-pe) + Linear | [2025-04-17](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/) | [97.79%](runs/linear-val-mscoco/results/PE-Spatial-G14-448.json) | [62.86%](runs/linear-val-flickr/results/PE-Spatial-G14-448.json) | 91.12% | 34.60% |
| `PE-Spatial-G14-448`[\[3\]](#ref-pe) + Frozen 1-NN | [2025-04-17](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/) | [80.01%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_mscoco_sd14.json) | [60.77%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_post_2026-08-19_sd14.json) | 50.62% | 70.92% |
| `vjepa2-vitg-fpc64-384`[\[4\]](#ref-vjepa2) + Linear | [2025-06-11](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/) | [79.32%](runs/linear-val-mscoco/results/vjepa2-vitg-fpc64-384.json) | [57.04%](runs/linear-val-flickr/results/vjepa2-vitg-fpc64-384.json) | 50.56% | 63.52% |
| `vjepa2-vitg-fpc64-384`[\[4\]](#ref-vjepa2) + Frozen 1-NN | [2025-06-11](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/) | [63.18%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_mscoco_sd14.json) | [52.09%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_post_2026-08-19_sd14.json) | 39.22% | 64.96% |
| `dinov3-vit7b16-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Linear | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [76.34%](runs/linear-val-mscoco/results/dinov3-vit7b16-pretrain-lvd1689m.json) | [55.52%](runs/linear-val-flickr/results/dinov3-vit7b16-pretrain-lvd1689m.json) | 35.92% | 75.12% |
| `dinov3-vit7b16-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Frozen 1-NN | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [56.60%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_mscoco_sd14.json) | [50.84%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 41.94% | 59.74% |
| `dinov3-vith16plus-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Linear | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [69.33%](runs/linear-val-mscoco/results/dinov3-vith16plus-pretrain-lvd1689m.json) | [53.39%](runs/linear-val-flickr/results/dinov3-vith16plus-pretrain-lvd1689m.json) | 37.14% | 69.64% |
| `dinov3-vith16plus-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Frozen 1-NN | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [55.48%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_mscoco_sd14.json) | [50.51%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 44.78% | 56.24% |
| `dinov3-vitl16-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Linear | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [71.03%](runs/linear-val-mscoco/results/dinov3-vitl16-pretrain-lvd1689m.json) | [53.82%](runs/linear-val-flickr/results/dinov3-vitl16-pretrain-lvd1689m.json) | 29.32% | 78.32% |
| `dinov3-vitl16-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Frozen 1-NN | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [56.40%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_mscoco_sd14.json) | [50.95%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 42.06% | 59.84% |
| `metaclip-2-worldwide-huge-378`[\[6\]](#ref-metaclip2) + Linear | [2025-08-25](https://github.com/facebookresearch/MetaCLIP#updates) | [86.88%](runs/linear-val-mscoco/results/metaclip-2-worldwide-huge-378.json) | [56.57%](runs/linear-val-flickr/results/metaclip-2-worldwide-huge-378.json) | 37.50% | 75.64% |
| `metaclip-2-worldwide-huge-378`[\[6\]](#ref-metaclip2) + Text zero-shot | [2025-08-25](https://github.com/facebookresearch/MetaCLIP#updates) | [51.78%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_mscoco_sd14.json) | [51.61%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_post_2026-08-19_sd14.json) | 64.30% | 38.92% |
| `C-RADIOv4-H`[\[7\]](#ref-radio) + Linear | [2026-01-27](https://huggingface.co/nvidia/C-RADIOv4-H#release-date) | [84.65%](runs/linear-val-mscoco/results/C-RADIOv4-H.json) | [53.85%](runs/linear-val-flickr/results/C-RADIOv4-H.json) | 38.00% | 69.70% |
| `C-RADIOv4-H`[\[7\]](#ref-radio) + Frozen 1-NN | [2026-01-27](https://huggingface.co/nvidia/C-RADIOv4-H#release-date) | [59.30%](runs/val-flickr-13/results/C-RADIOv4-H__val_mscoco_sd14.json) | [51.12%](runs/val-flickr-13/results/C-RADIOv4-H__val_post_2026-08-19_sd14.json) | 34.60% | 67.64% |
| `tipsv2-g14`[\[8\]](#ref-tipsv2) + Linear | [2026-04-09](https://huggingface.co/google/tipsv2-g14/commits/main) | [74.43%](runs/linear-val-mscoco/results/tipsv2-g14.json) | [55.14%](runs/linear-val-flickr/results/tipsv2-g14.json) | 63.14% | 47.14% |
| `tipsv2-g14`[\[8\]](#ref-tipsv2) + Text zero-shot | [2026-04-09](https://huggingface.co/google/tipsv2-g14/commits/main) | [48.57%](runs/val-flickr-13/results/tipsv2-g14__val_mscoco_sd14.json) | [49.86%](runs/val-flickr-13/results/tipsv2-g14__val_post_2026-08-19_sd14.json) | 47.74% | 51.98% |
| `lingbot-vision-vit-giant`[\[9\]](#ref-lingbot) + Linear | [2026-07-06](https://huggingface.co/robbyant/lingbot-vision-vit-giant/commit/7ca14190a041ddc2ce901aadd41afe6b7e831133) | [73.16%](runs/linear-val-mscoco/results/lingbot-vision-vit-giant.json) | [53.32%](runs/linear-val-flickr/results/lingbot-vision-vit-giant.json) | 68.18% | 38.46% |
| `lingbot-vision-vit-giant`[\[9\]](#ref-lingbot) + Frozen 1-NN | [2026-07-06](https://huggingface.co/robbyant/lingbot-vision-vit-giant/commit/7ca14190a041ddc2ce901aadd41afe6b7e831133) | [55.68%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_mscoco_sd14.json) | [50.28%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_post_2026-08-19_sd14.json) | 56.34% | 44.22% |
| `MoEViE-H14-448`[\[10\]](#ref-moevie) + Linear | [2026-08-19](https://huggingface.co/facebook/MoEViE-H14-448/commit/9c5a613df3855620dd3ac9c1eeef3de65962d90a) | [99.67%](runs/linear-val-mscoco/results/MoEViE-H14-448.json) | [63.78%](runs/linear-val-flickr/results/MoEViE-H14-448.json) | 33.36% | 94.20% |
| `MoEViE-H14-448`[\[10\]](#ref-moevie) + Text zero-shot | [2026-08-19](https://huggingface.co/facebook/MoEViE-H14-448/commit/9c5a613df3855620dd3ac9c1eeef3de65962d90a) | [94.64%](runs/val-flickr-13/results/MoEViE-H14-448__val_mscoco_sd14.json) | [60.97%](runs/val-flickr-13/results/MoEViE-H14-448__val_post_2026-08-19_sd14.json) | 80.20% | 41.74% |
| `HybridDet`[\[11\]](#ref-hybriddet) | [2026-05-21](https://github.com/graydove/HybridDet/commit/c0d59487d56909d51e986011236f252a12f0a211) | [99.68%](runs/hybriddet-val-mscoco/metrics.json) | [97.29%](runs/hybriddet-val-flickr/metrics.json) | 94.60% | 99.98% |

&nbsp;
### Possible MSCOCO validation overlap

**PE-Core-G14-448**, **PE-Spatial-G14-448**, and **MoEViE-H14-448** show the three largest drops from MSCOCO to FutureBench-Val among the 13 frozen baselines: **31.75**, **19.24**, and **33.67 pp**, respectively. None of the other ten drops by more than 11.09 pp. The same three backbones also show large gaps with linear heads. For PE-Core and MoEViE, the gap is already visible in native text zero-shot inference, without fitting a local classifier. PE-Spatial's frozen result uses labeled 1-NN references.

This pattern motivates checking for possible **MSCOCO validation data contamination**: upstream training or alignment may have seen the original photos or near-duplicates. **The accuracy gap does not establish that exposure or prove evaluation leakage.** The two splits also differ in photo source, resolution, and camera distribution; PE-Spatial's 1-NN result may also reflect how closely the labeled reference pool matches each split. The exact MSCOCO VAE reconstructions used here were newly generated. Confirming overlap would require an audit of upstream training data against the MSCOCO validation photos and their near-duplicates.

<!--
## Results at a glance

| Setting | MSCOCO-SD14 | FutureBench Val |
|---|---:|---:|
| Frozen VFM baselines, mean over 13 backbones | 62.99% | 53.11% |
| VFM + Linear, mean over 13 backbones | **81.73%** | **56.60%** |
| Full HybridDet, released experts and fixed routing | **99.68%** | **97.29%** |
-->

&nbsp;
## Temporal Separation of FutureBench-Val

| Evidence | Date (YYYY-MM-DD) | Basis |
| --- | --- | --- |
| Latest weight release among the 13 VFMs: MoEViE-H14-448 | **2026-08-19** | Initial weight release at 00:55:13 UTC |
| Earliest Flickr photo capture | **2026-08-20** | EXIF and Flickr capture records agree at day granularity |
| Earliest documented public Flickr upload | **2026-08-20** | Flickr upload record at 09:56:51 UTC |
| Earliest Flickr reconstruction | **2026-11-30** | SD 1.4 VAE generation log, UTC |

**All 5,000 real photos were captured and uploaded after the latest tested VFM release, and all 5,000 fake images were reconstructed afterward.** The documented time ordering rules out direct training exposure to these exact samples for the 13 fixed upstream VFM weights. It does not establish that the models never saw similar content, and it is not an audit of HybridDet's training data.

The real photos span **2026-08-20** to **2026-10-16** and cover 935 photographers and 491 camera systems. See the [per-image dates](provenance/flickr_sample_dates.csv) and [timeline audit](provenance/timeline_audit.json).

&nbsp;
## Evaluation Protocol

The two validation splits use the same VAE and PNG protocol but differ in photo source, image size, and camera distribution. The cross-split gap therefore does not isolate the effect of time. Neither validation split was used to train the linear heads or tune decision thresholds. The frozen baselines use six native text zero-shot classifiers and seven frozen 1-NN classifiers.

- [Frozen VFM results on both splits](RESULTS_VAL_FLICKR.md).
- [FutureBench Val Linear results and baseline deltas](RESULTS_VAL_FLICKR_LINEAR.md) and [MSCOCO-SD14 Linear results](RESULTS_VAL_MSCOCO_SD14_LINEAR.md).
- [Full HybridDet results, AUROC, and per-image scores](RESULTS_VAL_FLICKR_HYBRIDDET.md).
- [All 54 FutureBench-Val result records](results.csv) · [Protocol and licensing](PROTOCOL.md) · Paired manifests: [FutureBench Val](val_post_2026-08-19_sd14/manifest.jsonl), [MSCOCO](val_mscoco_sd14/manifest.jsonl).
- Run `python3 verify_release.py` to verify both Eval tables against the published records, plus the Val manifests, timeline, metrics, and both sets of Val HybridDet predictions, without downloading images or models.

&nbsp;
## Additional Task-Trained Detectors

These detectors use the same paired inputs and fixed thresholds as described in the [evaluation details](RESULTS_ADDITIONAL_DETECTORS.md). Rows are ordered by the month of the formal conference, from earliest to latest, then by method name within a venue. Variants of the same paper stay together. This is not the order of preprints, proceedings deposits, or weight uploads. Weight dates are shown separately from publication. The VFM rows in [FutureBench-Val](#futurebench-val) retain their weight-release ordering.

| Detector | Publication | Weight Release Date (UTC) | MSCOCO Val Acc | FutureBench Val Acc | FutureBench Val Real Recall | FutureBench Val Fake Recall | FutureBench Val AUROC |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `B-Free (DINOv2-reg4)`[\[12\]](#ref-detector-bfree) | [CVPR 2025](https://cvpr.thecvf.com/Conferences/2025) · 2025-06 | Not verified · [download link dated 2025-06-13](https://github.com/grip-unina/B-Free/blob/ecdebf5f25233481ec8c9baa1f552800aed105a0/code/README.md) | [99.29%](runs/additional-detectors/bfree/val_mscoco_sd14.json) | [96.37%](runs/additional-detectors/bfree/val_post_2026-08-19_sd14.json) | 93.48% | 99.26% | 0.9965 |
| `Community Forensics (384)`[\[13\]](#ref-detector-community-forensics) | [CVPR 2025](https://cvpr.thecvf.com/Conferences/2025) · 2025-06 | [2025-08-28](https://huggingface.co/OwensLab/commfor-model-384/commit/87b013b3d134dea22518e743bd7a1901e52fe9da) | [98.39%](runs/additional-detectors/community_forensics/val_mscoco_sd14.json) | [69.52%](runs/additional-detectors/community_forensics/val_post_2026-08-19_sd14.json) | 98.54% | 40.50% | 0.8606 |
| `Effort`[\[14\]](#ref-detector-effort) | [ICML 2025](https://icml.cc/Conferences/2025) · 2025-07 | Not verified · [download link dated 2025-05-20](https://github.com/YZY-stack/Effort-AIGI-Detection/blob/31d8f042dd1fc40ece2eab2766a6b3a19e33ee64/README.md) | [73.19%](runs/additional-detectors/effort/val_mscoco_sd14.json) | [66.64%](runs/additional-detectors/effort/val_post_2026-08-19_sd14.json) | 76.52% | 56.76% | 0.7254 |
| `DDA`[\[15\]](#ref-detector-dual-data-alignment) | [NeurIPS 2025](https://neurips.cc/Conferences/2025) · 2025-12 | [2025-12-16](https://huggingface.co/Junwei-Xi/Dual-Data-Alignment/commit/21a83bae9df37e5dd64ed995441764caf26ee1ab) | [99.12%](runs/additional-detectors/dual_data_alignment/val_mscoco_sd14.json) | [95.87%](runs/additional-detectors/dual_data_alignment/val_post_2026-08-19_sd14.json) | 93.00% | 98.74% | 0.9958 |
| `RealNet (no crop)`[\[16\]](#ref-detector-realnet-nocrop) | [AAAI 2026](https://aaai.org/conference/aaai/aaai-26/) · 2026-01 | [2026-03-21](https://github.com/realnet2026/RealNet/commit/ef4d09a24ee1baf82926c2f6343591601559763d) | [49.98%](runs/additional-detectors/realnet_nocrop/val_mscoco_sd14.json) | [50.00%](runs/additional-detectors/realnet_nocrop/val_post_2026-08-19_sd14.json) | 100.00% | 0.00% | 0.5021 |
| `CPTFormer`[\[17\]](#ref-detector-cptformer) | [CVPR 2026](https://cvpr.thecvf.com/Conferences/2026) · 2026-06 | Not verified · [download link dated 2026-05-16](https://github.com/gdmn-evone/CPTFormer/blob/89d55d39189bf5c5270341904f92d6599614b513/README.md) | [51.41%](runs/additional-detectors/cptformer/val_mscoco_sd14.json) | [50.62%](runs/additional-detectors/cptformer/val_post_2026-08-19_sd14.json) | 96.48% | 4.76% | 0.5248 |
| `DoU`[\[18\]](#ref-detector-dou) | [CVPR 2026](https://cvpr.thecvf.com/Conferences/2026) · 2026-06 | Not verified · [download link dated 2026-06-03](https://github.com/Yanmou-Hui/DoU/blob/230856fabd137e00580d5457b3b1ce7b664bcf99/README.md) | [99.72%](runs/additional-detectors/dou/val_mscoco_sd14.json) | [99.72%](runs/additional-detectors/dou/val_post_2026-08-19_sd14.json) | 99.48% | 99.96% | 0.9999 |
| `GAPL`[\[19\]](#ref-detector-gapl) | [CVPR 2026](https://cvpr.thecvf.com/Conferences/2026) · 2026-06 | [2025-12-13](https://huggingface.co/AbyssLumine/GAPL/commit/f42c524883a3b22eebe4e6de6c8f7b286091362c) | [97.40%](runs/additional-detectors/gapl/val_mscoco_sd14.json) | [89.01%](runs/additional-detectors/gapl/val_post_2026-08-19_sd14.json) | 80.88% | 97.14% | 0.9757 |
| `GenSign`[\[20\]](#ref-detector-gensign) | [CVPR 2026](https://cvpr.thecvf.com/Conferences/2026) · 2026-06 | Not verified · [download link dated 2026-06-12](https://github.com/jumpycat/GenSign/blob/6eaad4f8c7fef57fbff125d7e877dad8c694f42f/README.md) | [99.79%](runs/additional-detectors/gensign/val_mscoco_sd14.json) | [93.22%](runs/additional-detectors/gensign/val_post_2026-08-19_sd14.json) | 86.44% | 100.00% | 0.9963 |
| `ForensicConcept (DINOv3)`[\[21\]](#ref-detector-forensicconcept-dino) | [ICML 2026](https://icml.cc/Conferences/2026) · 2026-07 | [2026-07-20](https://huggingface.co/ethan225/ForensicConcept/commit/b0594bea321f1b90bfa89e632896d5dea50170e8) | [64.23%](runs/additional-detectors/forensicconcept_dino/val_mscoco_sd14.json) | [53.18%](runs/additional-detectors/forensicconcept_dino/val_post_2026-08-19_sd14.json) | 96.02% | 10.34% | 0.6007 |
| `ForensicConcept (CLIP)`[\[21\]](#ref-detector-forensicconcept-dino) | [ICML 2026](https://icml.cc/Conferences/2026) · 2026-07 | [2026-07-20](https://huggingface.co/ethan225/ForensicConcept/commit/b0594bea321f1b90bfa89e632896d5dea50170e8) | [74.06%](runs/additional-detectors/forensicconcept_clip/val_mscoco_sd14.json) | [63.86%](runs/additional-detectors/forensicconcept_clip/val_post_2026-08-19_sd14.json) | 76.66% | 51.06% | 0.6801 |
| `OmniAID-DINO v2 (DINOv3 ViT-L/16)`[\[22\]](#ref-detector-omniaid) | [ICML 2026](https://icml.cc/Conferences/2026) · 2026-07 | [2026-06-26](https://huggingface.co/Yunncheng/OmniAID/commit/279cae7398ac6636f46fc4668f755f11210b36bf) | [93.56%](runs/additional-detectors/omniaid/val_mscoco_sd14.json) | [52.65%](runs/additional-detectors/omniaid/val_post_2026-08-19_sd14.json) | 98.72% | 6.58% | 0.6898 |
| `PGC (joint)`[\[23\]](#ref-detector-pgc) | [ICML 2026](https://icml.cc/Conferences/2026) · 2026-07 | [2026-05-27](https://huggingface.co/xiaoyuzhou68/PGC_ckpt/commit/13f01de79f9f5e65bdb34abf434073f19c288c78) | [82.69%](runs/additional-detectors/pgc/val_mscoco_sd14.json) | [87.21%](runs/additional-detectors/pgc/val_post_2026-08-19_sd14.json) | 85.34% | 89.08% | 0.9626 |
| `PROBE (DINOv2)`[\[24\]](#ref-detector-probe) | [ICML 2026](https://icml.cc/Conferences/2026) · 2026-07 | [2026-05-23](https://modelscope.cn/api/v1/models/shuinishaojiu/PROBE-AIGI-Detection/repo/files?Revision=423e5877bc5ac51248508de56f3ac22f7dd1128f&Recursive=true) | [99.70%](runs/additional-detectors/probe/val_mscoco_sd14.json) | [98.46%](runs/additional-detectors/probe/val_post_2026-08-19_sd14.json) | 97.02% | 99.90% | 0.9994 |
| `SICA (train)`[\[25\]](#ref-detector-sica-train) | [ICML 2026](https://icml.cc/Conferences/2026) · 2026-07 | Not verified · [download link dated 2026-09-21](https://github.com/venus-guangjian/SICA_OpenMMSec/blob/def6e344ca3f18a2313adb6be3bd1f8fb8d27e7d/README.md) | [77.75%](runs/additional-detectors/sica_train/val_mscoco_sd14.json) | [66.93%](runs/additional-detectors/sica_train/val_post_2026-08-19_sd14.json) | 86.38% | 47.48% | 0.7567 |
| `BCNet`[\[26\]](#ref-detector-bcnet) | [ECCV 2026](https://eccv.ecva.net/Conferences/2026) · 2026-09 | Not verified · [download link dated 2026-06-18](https://github.com/rstao-bjtu/BCNet/blob/61fff5ec041dfa195cfe8f8d187cc30a4fac4f2e/README.md) | [65.77%](runs/additional-detectors/bcnet/val_mscoco_sd14.json) | [52.32%](runs/additional-detectors/bcnet/val_post_2026-08-19_sd14.json) | 97.26% | 7.38% | 0.5672 |
| `MIRROR (official JPEG QF=96)`[\[27\]](#ref-detector-mirror-nojpeg) | [NeurIPS 2026 (accepted)](https://neurips.cc/virtual/2026/poster/149292) · 2026-12 | [Download links archived 2026-02-03](https://web.archive.org/web/20260203050310/https://github.com/349793927/MIRROR) · [2026-04 (author announcement)](RESULTS_ADDITIONAL_DETECTORS.md#mirror-weight-release-evidence); upload day unverified | [90.06%](runs/additional-detectors/mirror/val_mscoco_sd14.json) | [56.79%](runs/additional-detectors/mirror/val_post_2026-08-19_sd14.json) | 96.36% | 17.22% | 0.6956 |
| `MIRROR (no JPEG)`[\[27\]](#ref-detector-mirror-nojpeg) | [NeurIPS 2026 (accepted)](https://neurips.cc/virtual/2026/poster/149292) · 2026-12 | [Download links archived 2026-02-03](https://web.archive.org/web/20260203050310/https://github.com/349793927/MIRROR) · [2026-04 (author announcement)](RESULTS_ADDITIONAL_DETECTORS.md#mirror-weight-release-evidence); upload day unverified | [87.19%](runs/additional-detectors/mirror_nojpeg/val_mscoco_sd14.json) | [55.82%](runs/additional-detectors/mirror_nojpeg/val_post_2026-08-19_sd14.json) | 98.14% | 13.50% | 0.6859 |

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
