# Flickr 验证集：Linear（冻结骨干 + 已训练线性头）

**状态：全部完成；已核验 13/13 个骨干。** 更新：2026-11-30T15:06:00+08:00。

- 只复评 [Flickr-SD14](val_post_2026-08-19_sd14/manifest.jsonl)：5,000 张 Flickr 真图与 5,000 张同尺寸 SD 1.4 VAE 重建，读取原始 PNG，不做 JPEG 重编码。
- Linear 沿用 [历史 Linear 协议](PROTOCOL.md#linear) 的原始 checkpoint：冻结骨干，仅在旧训练集的 236,574 张图上将线性头训练 1 epoch（固定 LR=1e-4）。本次不重训，不用 Flickr 调参。
- 原生预处理、BF16 骨干/FP32 线性头，logit ≥ 0 判假。两类等量，Val Acc 等于 Balanced Accuracy。
- 对照使用 [RESULTS_VAL_FLICKR.md](RESULTS_VAL_FLICKR.md) 的同一 Flickr 清单：有文本塔的模型用文本零样本，其余用冻结 1-NN。Δ = Linear − 对照。
- Flickr 清单 SHA-256：`36b93fd4a4ba0358e6626c72460655ba1012847eccd1f2f45a877eedc31f2e3e`。

| 骨干 | Linear Acc | 正确数 | 真图召回 | 假图召回 | 对照方式 | 对照 Acc | Δ (pp) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| clip-vit-large-patch14 | [55.27%](runs/linear-val-flickr/results/clip-vit-large-patch14.json) | 5,527 / 10,000 | 49.72% | 60.82% | 文本零样本 | [50.61%](runs/val-flickr-13/results/clip-vit-large-patch14__val_post_2026-08-19_sd14.json) | +4.66 |
| dinov3-vitl16-pretrain-lvd1689m | [53.82%](runs/linear-val-flickr/results/dinov3-vitl16-pretrain-lvd1689m.json) | 5,382 / 10,000 | 29.32% | 78.32% | 冻结 1-NN | [50.95%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | +2.87 |
| dinov3-vith16plus-pretrain-lvd1689m | [53.39%](runs/linear-val-flickr/results/dinov3-vith16plus-pretrain-lvd1689m.json) | 5,339 / 10,000 | 37.14% | 69.64% | 冻结 1-NN | [50.51%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | +2.88 |
| dinov3-vit7b16-pretrain-lvd1689m | [55.52%](runs/linear-val-flickr/results/dinov3-vit7b16-pretrain-lvd1689m.json) | 5,552 / 10,000 | 35.92% | 75.12% | 冻结 1-NN | [50.84%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | +4.68 |
| lingbot-vision-vit-giant | [53.32%](runs/linear-val-flickr/results/lingbot-vision-vit-giant.json) | 5,332 / 10,000 | 68.18% | 38.46% | 冻结 1-NN | [50.28%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_post_2026-08-19_sd14.json) | +3.04 |
| metaclip-2-worldwide-huge-378 | [56.57%](runs/linear-val-flickr/results/metaclip-2-worldwide-huge-378.json) | 5,657 / 10,000 | 37.50% | 75.64% | 文本零样本 | [51.61%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_post_2026-08-19_sd14.json) | +4.96 |
| MoEViE-H14-448 | [63.78%](runs/linear-val-flickr/results/MoEViE-H14-448.json) | 6,378 / 10,000 | 33.36% | 94.20% | 文本零样本 | [60.97%](runs/val-flickr-13/results/MoEViE-H14-448__val_post_2026-08-19_sd14.json) | +2.81 |
| PE-Core-G14-448 | [60.91%](runs/linear-val-flickr/results/PE-Core-G14-448.json) | 6,091 / 10,000 | 33.82% | 88.00% | 文本零样本 | [61.03%](runs/val-flickr-13/results/PE-Core-G14-448__val_post_2026-08-19_sd14.json) | -0.12 |
| siglip2-giant-opt-patch16-384 | [54.36%](runs/linear-val-flickr/results/siglip2-giant-opt-patch16-384.json) | 5,436 / 10,000 | 35.74% | 72.98% | 文本零样本 | [49.83%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_post_2026-08-19_sd14.json) | +4.53 |
| vjepa2-vitg-fpc64-384 | [57.04%](runs/linear-val-flickr/results/vjepa2-vitg-fpc64-384.json) | 5,704 / 10,000 | 50.56% | 63.52% | 冻结 1-NN | [52.09%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_post_2026-08-19_sd14.json) | +4.95 |
| C-RADIOv4-H | [53.85%](runs/linear-val-flickr/results/C-RADIOv4-H.json) | 5,385 / 10,000 | 38.00% | 69.70% | 冻结 1-NN | [51.12%](runs/val-flickr-13/results/C-RADIOv4-H__val_post_2026-08-19_sd14.json) | +2.73 |
| PE-Spatial-G14-448 | [62.86%](runs/linear-val-flickr/results/PE-Spatial-G14-448.json) | 6,286 / 10,000 | 91.12% | 34.60% | 冻结 1-NN | [60.77%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_post_2026-08-19_sd14.json) | +2.09 |
| tipsv2-g14 | [55.14%](runs/linear-val-flickr/results/tipsv2-g14.json) | 5,514 / 10,000 | 63.14% | 47.14% | 文本零样本 | [49.86%](runs/val-flickr-13/results/tipsv2-g14__val_post_2026-08-19_sd14.json) | +5.28 |

## 汇总

- 13 个骨干等权均值：对照 **53.11%** → Linear **56.60%**（**+3.49 pp**）。
- 提升 12 个、下降 1 个、持平 0 个；Linear 最高：`MoEViE-H14-448` **63.78%**。

[逐项结果](runs/linear-val-flickr/results/)

同一组线性头的 [MSCOCO-SD14 补测](RESULTS_VAL_MSCOCO_SD14_LINEAR.md) 和 [FutureBench 主表](README.md#futurebench-主表) 已发布。
