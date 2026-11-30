# FutureBench: Benchmarking and Improving Temporal Generalization in AI-Generated Image Detection

FutureBench evaluates AI-generated image detection on a post-release Flickr validation set and an MSCOCO control set. Each split contains 5,000 real photos and 5,000 same-size SD 1.4 VAE reconstructions. This repository publishes results, manifests, and timestamp evidence, **not images or model weights**.

## FutureBench

VFM + Linear rows are ordered by the upstream backbone weight release date, earliest first. HybridDet is listed last as a standalone detector. Its date is the initial official commit containing the two released experts and the routing code. The Linear dates do not refer to training or release of the local heads. All dates are in UTC; see the [release evidence](VFM_RELEASE_DATES.md).

| Detector | Weight Release Date (UTC) | MSCOCO Val Acc | Flickr Val Acc | Flickr Real Recall | Flickr Fake Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| `clip-vit-large-patch14`[\[1\]](#ref-clip) + Linear | [2022-01-26](https://github.com/openai/CLIP/commit/67fc250eb6aa84ef9ad19a020e3f8eb4e698feb4) | [79.49%](runs/linear-val-mscoco/results/clip-vit-large-patch14.json) | [55.27%](runs/linear-val-flickr/results/clip-vit-large-patch14.json) | 49.72% | 60.82% |
| `siglip2-giant-opt-patch16-384`[\[2\]](#ref-siglip2) + Linear | [2025-02-21](https://huggingface.co/blog/siglip2#tldr) | [71.21%](runs/linear-val-mscoco/results/siglip2-giant-opt-patch16-384.json) | [54.36%](runs/linear-val-flickr/results/siglip2-giant-opt-patch16-384.json) | 35.74% | 72.98% |
| `PE-Core-G14-448`[\[3\]](#ref-pe) + Linear | [2025-04-17](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/) | [99.18%](runs/linear-val-mscoco/results/PE-Core-G14-448.json) | [60.91%](runs/linear-val-flickr/results/PE-Core-G14-448.json) | 33.82% | 88.00% |
| `PE-Spatial-G14-448`[\[3\]](#ref-pe) + Linear | [2025-04-17](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/) | [97.79%](runs/linear-val-mscoco/results/PE-Spatial-G14-448.json) | [62.86%](runs/linear-val-flickr/results/PE-Spatial-G14-448.json) | 91.12% | 34.60% |
| `vjepa2-vitg-fpc64-384`[\[4\]](#ref-vjepa2) + Linear | [2025-06-11](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/) | [79.32%](runs/linear-val-mscoco/results/vjepa2-vitg-fpc64-384.json) | [57.04%](runs/linear-val-flickr/results/vjepa2-vitg-fpc64-384.json) | 50.56% | 63.52% |
| `dinov3-vit7b16-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Linear | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [76.34%](runs/linear-val-mscoco/results/dinov3-vit7b16-pretrain-lvd1689m.json) | [55.52%](runs/linear-val-flickr/results/dinov3-vit7b16-pretrain-lvd1689m.json) | 35.92% | 75.12% |
| `dinov3-vith16plus-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Linear | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [69.33%](runs/linear-val-mscoco/results/dinov3-vith16plus-pretrain-lvd1689m.json) | [53.39%](runs/linear-val-flickr/results/dinov3-vith16plus-pretrain-lvd1689m.json) | 37.14% | 69.64% |
| `dinov3-vitl16-pretrain-lvd1689m`[\[5\]](#ref-dinov3) + Linear | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [71.03%](runs/linear-val-mscoco/results/dinov3-vitl16-pretrain-lvd1689m.json) | [53.82%](runs/linear-val-flickr/results/dinov3-vitl16-pretrain-lvd1689m.json) | 29.32% | 78.32% |
| `metaclip-2-worldwide-huge-378`[\[6\]](#ref-metaclip2) + Linear | [2025-08-25](https://github.com/facebookresearch/MetaCLIP#updates) | [86.88%](runs/linear-val-mscoco/results/metaclip-2-worldwide-huge-378.json) | [56.57%](runs/linear-val-flickr/results/metaclip-2-worldwide-huge-378.json) | 37.50% | 75.64% |
| `C-RADIOv4-H`[\[7\]](#ref-radio) + Linear | [2026-01-27](https://huggingface.co/nvidia/C-RADIOv4-H#release-date) | [84.65%](runs/linear-val-mscoco/results/C-RADIOv4-H.json) | [53.85%](runs/linear-val-flickr/results/C-RADIOv4-H.json) | 38.00% | 69.70% |
| `tipsv2-g14`[\[8\]](#ref-tipsv2) + Linear | [2026-04-09](https://huggingface.co/google/tipsv2-g14/commits/main) | [74.43%](runs/linear-val-mscoco/results/tipsv2-g14.json) | [55.14%](runs/linear-val-flickr/results/tipsv2-g14.json) | 63.14% | 47.14% |
| `lingbot-vision-vit-giant`[\[9\]](#ref-lingbot) + Linear | [2026-07-06](https://huggingface.co/robbyant/lingbot-vision-vit-giant/commit/7ca14190a041ddc2ce901aadd41afe6b7e831133) | [73.16%](runs/linear-val-mscoco/results/lingbot-vision-vit-giant.json) | [53.32%](runs/linear-val-flickr/results/lingbot-vision-vit-giant.json) | 68.18% | 38.46% |
| `MoEViE-H14-448`[\[10\]](#ref-moevie) + Linear | [2026-08-19](https://huggingface.co/facebook/MoEViE-H14-448/commit/9c5a613df3855620dd3ac9c1eeef3de65962d90a) | [99.67%](runs/linear-val-mscoco/results/MoEViE-H14-448.json) | [63.78%](runs/linear-val-flickr/results/MoEViE-H14-448.json) | 33.36% | 94.20% |
| `HybridDet`[\[11\]](#ref-hybriddet) | [2026-05-21](https://github.com/graydove/HybridDet/commit/c0d59487d56909d51e986011236f252a12f0a211) | [99.68%](runs/hybriddet-val-mscoco/metrics.json) | [97.29%](runs/hybriddet-val-flickr/metrics.json) | 94.60% | 99.98% |

### Frozen VFM baselines

The same 13 backbones are shown in the same weight-release order, without fitting a linear head. **Text zero-shot** uses two fixed prompts. **Frozen 1-NN** uses the same labeled training reference pool on both splits; it is not text zero-shot. Δ Acc is Flickr minus MSCOCO, in percentage points. See the [full frozen protocol and results](RESULTS_VAL_FLICKR.md).

| Backbone | Inference method | MSCOCO Val Acc | MSCOCO Real Recall | MSCOCO Fake Recall | Flickr Val Acc | Flickr Real Recall | Flickr Fake Recall | Δ Acc (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip-vit-large-patch14` | Text zero-shot | [53.88%](runs/val-flickr-13/results/clip-vit-large-patch14__val_mscoco_sd14.json) | 40.16% | 67.60% | [50.61%](runs/val-flickr-13/results/clip-vit-large-patch14__val_post_2026-08-19_sd14.json) | 20.72% | 80.50% | -3.27 |
| `siglip2-giant-opt-patch16-384` | Text zero-shot | [50.59%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_mscoco_sd14.json) | 33.08% | 68.10% | [49.83%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_post_2026-08-19_sd14.json) | 20.14% | 79.52% | -0.76 |
| `PE-Core-G14-448` | Text zero-shot | [92.78%](runs/val-flickr-13/results/PE-Core-G14-448__val_mscoco_sd14.json) | 92.50% | 93.06% | [61.03%](runs/val-flickr-13/results/PE-Core-G14-448__val_post_2026-08-19_sd14.json) | 53.02% | 69.04% | -31.75 |
| `PE-Spatial-G14-448` | Frozen 1-NN | [80.01%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_mscoco_sd14.json) | 64.64% | 95.38% | [60.77%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_post_2026-08-19_sd14.json) | 50.62% | 70.92% | -19.24 |
| `vjepa2-vitg-fpc64-384` | Frozen 1-NN | [63.18%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_mscoco_sd14.json) | 54.90% | 71.46% | [52.09%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_post_2026-08-19_sd14.json) | 39.22% | 64.96% | -11.09 |
| `dinov3-vit7b16-pretrain-lvd1689m` | Frozen 1-NN | [56.60%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_mscoco_sd14.json) | 54.16% | 59.04% | [50.84%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 41.94% | 59.74% | -5.76 |
| `dinov3-vith16plus-pretrain-lvd1689m` | Frozen 1-NN | [55.48%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_mscoco_sd14.json) | 51.76% | 59.20% | [50.51%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 44.78% | 56.24% | -4.97 |
| `dinov3-vitl16-pretrain-lvd1689m` | Frozen 1-NN | [56.40%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_mscoco_sd14.json) | 52.70% | 60.10% | [50.95%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 42.06% | 59.84% | -5.45 |
| `metaclip-2-worldwide-huge-378` | Text zero-shot | [51.78%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_mscoco_sd14.json) | 99.10% | 4.46% | [51.61%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_post_2026-08-19_sd14.json) | 64.30% | 38.92% | -0.17 |
| `C-RADIOv4-H` | Frozen 1-NN | [59.30%](runs/val-flickr-13/results/C-RADIOv4-H__val_mscoco_sd14.json) | 45.68% | 72.92% | [51.12%](runs/val-flickr-13/results/C-RADIOv4-H__val_post_2026-08-19_sd14.json) | 34.60% | 67.64% | -8.18 |
| `tipsv2-g14` | Text zero-shot | [48.57%](runs/val-flickr-13/results/tipsv2-g14__val_mscoco_sd14.json) | 59.00% | 38.14% | [49.86%](runs/val-flickr-13/results/tipsv2-g14__val_post_2026-08-19_sd14.json) | 47.74% | 51.98% | +1.29 |
| `lingbot-vision-vit-giant` | Frozen 1-NN | [55.68%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_mscoco_sd14.json) | 59.24% | 52.12% | [50.28%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_post_2026-08-19_sd14.json) | 56.34% | 44.22% | -5.40 |
| `MoEViE-H14-448` | Text zero-shot | [94.64%](runs/val-flickr-13/results/MoEViE-H14-448__val_mscoco_sd14.json) | 99.34% | 89.94% | [60.97%](runs/val-flickr-13/results/MoEViE-H14-448__val_post_2026-08-19_sd14.json) | 80.20% | 41.74% | -33.67 |

### Possible MSCOCO validation overlap

**PE-Core-G14-448**, **PE-Spatial-G14-448**, and **MoEViE-H14-448** show the three largest drops from MSCOCO to Flickr among the 13 frozen baselines: **31.75**, **19.24**, and **33.67 pp**, respectively. None of the other ten drops by more than 11.09 pp. The same three backbones also show large gaps with linear heads. For PE-Core and MoEViE, the gap is already visible in native text zero-shot inference, without fitting a local classifier. PE-Spatial's frozen result uses labeled 1-NN references.

This pattern motivates checking for possible **MSCOCO validation data contamination**: upstream training or alignment may have seen the original photos or near-duplicates. **The accuracy gap does not establish that exposure or prove evaluation leakage.** The two splits also differ in photo source, resolution, and camera distribution; PE-Spatial's 1-NN result may also reflect how closely the labeled reference pool matches each split. The exact MSCOCO VAE reconstructions used here were newly generated. Confirming overlap would require an audit of upstream training data against the MSCOCO validation photos and their near-duplicates.

<!--
## Results at a glance

| Setting | MSCOCO-SD14 | Post-release Flickr-SD14 |
|---|---:|---:|
| Frozen VFM baselines, mean over 13 backbones | 62.99% | 53.11% |
| VFM + Linear, mean over 13 backbones | **81.73%** | **56.60%** |
| Full HybridDet, released experts and fixed routing | **99.68%** | **97.29%** |
-->

## Temporal Separation of Flickr-Validation

| Evidence | Date (YYYY-MM-DD) | Basis |
| --- | --- | --- |
| Latest weight release among the 13 VFMs: MoEViE-H14-448 | **2026-08-19** | Initial weight release at 00:55:13 UTC |
| Earliest Flickr photo capture | **2026-08-20** | EXIF and Flickr capture records agree at day granularity |
| Earliest documented public Flickr upload | **2026-08-20** | Flickr upload record at 09:56:51 UTC |
| Earliest Flickr reconstruction | **2026-11-30** | SD 1.4 VAE generation log, UTC |

**All 5,000 real photos were captured and uploaded after the latest tested VFM release, and all 5,000 fake images were reconstructed afterward.** The documented time ordering rules out direct training exposure to these exact samples for the 13 fixed upstream VFM weights. It does not establish that the models never saw similar content, and it is not an audit of HybridDet's training data.

The real photos span 2026-08-20 to 2026-10-16 and cover 935 photographers and 491 camera systems. See the [per-image dates](provenance/flickr_sample_dates.csv) and [timeline audit](provenance/timeline_audit.json).

## Evaluation Protocol

The two validation splits use the same VAE and PNG protocol but differ in photo source, image size, and camera distribution. The cross-split gap therefore does not isolate the effect of time. Neither validation split was used to train the linear heads or tune decision thresholds. The frozen baselines use six native text zero-shot classifiers and seven frozen 1-NN classifiers.

- [Frozen VFM results on both splits](RESULTS_VAL_FLICKR.md).
- [Flickr Linear results and baseline deltas](RESULTS_VAL_FLICKR_LINEAR.md) and [MSCOCO-SD14 Linear results](RESULTS_VAL_MSCOCO_SD14_LINEAR.md).
- [Full HybridDet results, AUROC, and per-image scores](RESULTS_VAL_FLICKR_HYBRIDDET.md).
- [All 54 result records](results.csv) · [Protocol and licensing](PROTOCOL.md) · Paired manifests: [Flickr](val_post_2026-08-19_sd14/manifest.jsonl), [MSCOCO](val_mscoco_sd14/manifest.jsonl).
- Run `python3 verify_release.py` to verify the manifests, timeline, metrics, and both sets of HybridDet predictions without downloading images or models.

## Additional Task-Trained Detectors

These detectors use the same paired inputs and fixed thresholds as described in the [evaluation details](RESULTS_ADDITIONAL_DETECTORS.md). Rows are ordered by the month of the formal conference, from earliest to latest, then by method name within a venue. Variants of the same paper stay together. This is not the order of preprints, proceedings deposits, or weight uploads. Weight dates are shown separately from publication. The VFM + Linear table above retains its weight-release ordering.

| Detector | Publication | Weight Release Date (UTC) | MSCOCO Val Acc | Flickr Val Acc | Flickr Real Recall | Flickr Fake Recall | Flickr AUROC |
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
