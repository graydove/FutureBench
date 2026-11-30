# FutureBench: Benchmarking and Improving Temporal Generalization in AI-Generated Image Detection

13 个视觉基础模型的 Linear probe 与完整 HybridDet 在同协议 MSCOCO 对照集和**发布后 Flickr** 验证集上的 AIGI 检测结果。每套包含 5,000 张真图和 5,000 张同尺寸 SD 1.4 VAE 重建图。本仓库发布结果、清单和时间证据，**不发布图像或权重**。

## FutureBench 主表

按 Flickr 准确率排序。Linear 行日期为基础 VFM 的上游权重发布日期（非线性头训练日）；HybridDet 为[官方双专家权重首发提交日](https://github.com/graydove/HybridDet/commit/c0d59487d56909d51e986011236f252a12f0a211)。日期均精确到日（UTC）；来源与口径见 [权重日期证据](VFM_RELEASE_DATES.md)。

| 检测器 | 权重发布日期（UTC） | MSCOCO Acc | Flickr Acc | Flickr 正确数 | Flickr 真图召回 | Flickr 假图召回 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `HybridDet` | [2026-05-21](https://github.com/graydove/HybridDet/commit/c0d59487d56909d51e986011236f252a12f0a211) | [99.68%](runs/hybriddet-val-mscoco/metrics.json) | [97.29%](runs/hybriddet-val-flickr/metrics.json) | 9,729 / 10,000 | 94.60% | 99.98% |
| `MoEViE-H14-448 + Linear` | [2026-08-19](https://huggingface.co/facebook/MoEViE-H14-448/commit/9c5a613df3855620dd3ac9c1eeef3de65962d90a) | [99.67%](runs/linear-val-mscoco/results/MoEViE-H14-448.json) | [63.78%](runs/linear-val-flickr/results/MoEViE-H14-448.json) | 6,378 / 10,000 | 33.36% | 94.20% |
| `PE-Spatial-G14-448 + Linear` | [2025-04-17](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/) | [97.79%](runs/linear-val-mscoco/results/PE-Spatial-G14-448.json) | [62.86%](runs/linear-val-flickr/results/PE-Spatial-G14-448.json) | 6,286 / 10,000 | 91.12% | 34.60% |
| `PE-Core-G14-448 + Linear` | [2025-04-17](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/) | [99.18%](runs/linear-val-mscoco/results/PE-Core-G14-448.json) | [60.91%](runs/linear-val-flickr/results/PE-Core-G14-448.json) | 6,091 / 10,000 | 33.82% | 88.00% |
| `vjepa2-vitg-fpc64-384 + Linear` | [2025-06-11](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/) | [79.32%](runs/linear-val-mscoco/results/vjepa2-vitg-fpc64-384.json) | [57.04%](runs/linear-val-flickr/results/vjepa2-vitg-fpc64-384.json) | 5,704 / 10,000 | 50.56% | 63.52% |
| `metaclip-2-worldwide-huge-378 + Linear` | [2025-08-25](https://github.com/facebookresearch/MetaCLIP#updates) | [86.88%](runs/linear-val-mscoco/results/metaclip-2-worldwide-huge-378.json) | [56.57%](runs/linear-val-flickr/results/metaclip-2-worldwide-huge-378.json) | 5,657 / 10,000 | 37.50% | 75.64% |
| `dinov3-vit7b16-pretrain-lvd1689m + Linear` | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [76.34%](runs/linear-val-mscoco/results/dinov3-vit7b16-pretrain-lvd1689m.json) | [55.52%](runs/linear-val-flickr/results/dinov3-vit7b16-pretrain-lvd1689m.json) | 5,552 / 10,000 | 35.92% | 75.12% |
| `clip-vit-large-patch14 + Linear` | [2022-01-26](https://github.com/openai/CLIP/commit/67fc250eb6aa84ef9ad19a020e3f8eb4e698feb4) | [79.49%](runs/linear-val-mscoco/results/clip-vit-large-patch14.json) | [55.27%](runs/linear-val-flickr/results/clip-vit-large-patch14.json) | 5,527 / 10,000 | 49.72% | 60.82% |
| `tipsv2-g14 + Linear` | [2026-04-09](https://huggingface.co/google/tipsv2-g14/commits/main) | [74.43%](runs/linear-val-mscoco/results/tipsv2-g14.json) | [55.14%](runs/linear-val-flickr/results/tipsv2-g14.json) | 5,514 / 10,000 | 63.14% | 47.14% |
| `siglip2-giant-opt-patch16-384 + Linear` | [2025-02-21](https://huggingface.co/blog/siglip2#tldr) | [71.21%](runs/linear-val-mscoco/results/siglip2-giant-opt-patch16-384.json) | [54.36%](runs/linear-val-flickr/results/siglip2-giant-opt-patch16-384.json) | 5,436 / 10,000 | 35.74% | 72.98% |
| `C-RADIOv4-H + Linear` | [2026-01-27](https://huggingface.co/nvidia/C-RADIOv4-H#release-date) | [84.65%](runs/linear-val-mscoco/results/C-RADIOv4-H.json) | [53.85%](runs/linear-val-flickr/results/C-RADIOv4-H.json) | 5,385 / 10,000 | 38.00% | 69.70% |
| `dinov3-vitl16-pretrain-lvd1689m + Linear` | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [71.03%](runs/linear-val-mscoco/results/dinov3-vitl16-pretrain-lvd1689m.json) | [53.82%](runs/linear-val-flickr/results/dinov3-vitl16-pretrain-lvd1689m.json) | 5,382 / 10,000 | 29.32% | 78.32% |
| `dinov3-vith16plus-pretrain-lvd1689m + Linear` | [2025-08-14](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) | [69.33%](runs/linear-val-mscoco/results/dinov3-vith16plus-pretrain-lvd1689m.json) | [53.39%](runs/linear-val-flickr/results/dinov3-vith16plus-pretrain-lvd1689m.json) | 5,339 / 10,000 | 37.14% | 69.64% |
| `lingbot-vision-vit-giant + Linear` | [2026-07-06](https://huggingface.co/robbyant/lingbot-vision-vit-giant/commit/7ca14190a041ddc2ce901aadd41afe6b7e831133) | [73.16%](runs/linear-val-mscoco/results/lingbot-vision-vit-giant.json) | [53.32%](runs/linear-val-flickr/results/lingbot-vision-vit-giant.json) | 5,332 / 10,000 | 68.18% | 38.46% |

## Results at a glance

| Setting | MSCOCO-SD14 | Post-release Flickr-SD14 |
|---|---:|---:|
| Frozen VFM baselines, mean over 13 backbones | 62.99% | 53.11% |
| VFM + Linear, mean over 13 backbones | **81.73%** | **56.60%** |
| Full HybridDet, released experts and fixed routing | **99.68%** | **97.29%** |

- Flickr 上，Linear 比冻结对照平均提高 **3.49 个百分点**；12/13 个骨干提升。两套评估集均未用于训练或阈值选择；补测只复用 checkpoint，不训练、不调阈值、不重编码。
- 冻结对照包含 6 个图文模型的文本零样本和 7 个冻结 1-NN；不是所有结果都是文本零样本。
- 两套用同一冻结 VAE、同一重建与 PNG 协议，但真实图来源、尺寸和相机构成不同。这组跨集差异不能单独归因于时间，也不用于直接认定 MSCOCO 预训练样本泄露。

## Flickr-Validation 的时间隔离

| 证据 | 日期（YYYY-MM-DD） | 口径 |
| --- | --- | --- |
| 13 个 VFM 中最晚的权重发布：MoEViE-H14-448 | **2026-08-19** | 00:55:13 UTC，固定权重首发 |
| Flickr 真图最早拍摄 | **2026-08-20** | EXIF 与 Flickr 拍摄日期按日一致 |
| Flickr 真图最早可核验的公开上传 | **2026-08-20** | 09:56:51 UTC，Flickr 上传记录 |
| Flickr 假图最早生成 | **2026-11-30** | 本实验用 SD 1.4 VAE 生成；UTC |

**全部 5,000 张真图均在最新 VFM 发布之后拍摄及上传，全部 5,000 张假图也在之后生成。按核验的时间证据，13 个受测的固定上游 VFM 权重不可能在训练阶段直接见过这些确切样本。**这不排除看过相似内容，不将结论外推到其他权重或 HybridDet 的训练数据。

真图来自 935 位摄影者、491 种相机系统，拍摄范围 2026-08-20 至 2026-10-16。[逐图日期](provenance/flickr_sample_dates.csv) · [时间审计](provenance/timeline_audit.json) · [VFM 日期](VFM_RELEASE_DATES.md)

## 完整数据与报告

- [冻结 VFM 双域结果](RESULTS_VAL_FLICKR.md)
- [Flickr Linear 结果及相对冻结对照的变化](RESULTS_VAL_FLICKR_LINEAR.md) · [MSCOCO-SD14 Linear](RESULTS_VAL_MSCOCO_SD14_LINEAR.md)
- [HybridDet 双域结果、AUROC 与逐图分数](RESULTS_VAL_FLICKR_HYBRIDDET.md)
- [54 项结果 CSV](results.csv) · [协议与许可](PROTOCOL.md) · 配对清单：[Flickr](val_post_2026-08-19_sd14/manifest.jsonl)、[MSCOCO](val_mscoco_sd14/manifest.jsonl)
- `python3 verify_release.py`：不需要原图或模型即可核验时间、配对清单、汇总结果及逐图 HybridDet 分数。
