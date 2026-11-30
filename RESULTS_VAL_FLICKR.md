# MSCOCO / Flickr 验证集：SD 1.4 VAE 同协议对照

**状态：全部完成；已验证 26/26 项。** 更新：2026-11-30T09:54:14+08:00。

- **MSCOCO-SD14**：沿用旧 `val/0_real` 的 5,000 张真图，另做 5,000 张配对重建。构建状态：`complete`。
- **Flickr-SD14**：5,000 张发布后 Flickr 真图与对应重建，沿用已核验的验证集。
- 两组复用同一冻结 SD 1.4 VAE 的后验众数重建与无元数据 RGB PNG 输出协议；本次推理不训练模型、不做 JPEG 重编码。
- **文本零样本**：原生图文塔，固定 `a real photograph` / `an AI-generated photograph`，余弦相似度 argmax。
- **冻结 1-NN**：无匹配原生文本塔的骨干，用原训练集 seed=42 的同一批 5,000 对带标签图做余弦 1-NN；不拟合参数，不视为文本零样本。
- 每组 5,000 真 + 5,000 假，准确率数值等于该组 Balanced Accuracy。差值为 Flickr − MSCOCO（百分点）。
- Flickr 列的 CLIP、DINOv3 ViT-H+ 和 MoEViE 沿用同一清单和推理协议的 已核验结果。

| 骨干 | 推理方式 | MSCOCO Acc | 真召回 | 假召回 | Flickr Acc | 真召回 | 假召回 | Δ Acc (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clip-vit-large-patch14 | 文本零样本 | [53.88%](runs/val-flickr-13/results/clip-vit-large-patch14__val_mscoco_sd14.json) | 40.16% | 67.60% | [50.61%](runs/val-flickr-13/results/clip-vit-large-patch14__val_post_2026-08-19_sd14.json) | 20.72% | 80.50% | -3.27 |
| dinov3-vitl16-pretrain-lvd1689m | 冻结 1-NN | [56.40%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_mscoco_sd14.json) | 52.70% | 60.10% | [50.95%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 42.06% | 59.84% | -5.45 |
| dinov3-vith16plus-pretrain-lvd1689m | 冻结 1-NN | [55.48%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_mscoco_sd14.json) | 51.76% | 59.20% | [50.51%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 44.78% | 56.24% | -4.97 |
| dinov3-vit7b16-pretrain-lvd1689m | 冻结 1-NN | [56.60%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_mscoco_sd14.json) | 54.16% | 59.04% | [50.84%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 41.94% | 59.74% | -5.76 |
| lingbot-vision-vit-giant | 冻结 1-NN | [55.68%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_mscoco_sd14.json) | 59.24% | 52.12% | [50.28%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_post_2026-08-19_sd14.json) | 56.34% | 44.22% | -5.40 |
| metaclip-2-worldwide-huge-378 | 文本零样本 | [51.78%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_mscoco_sd14.json) | 99.10% | 4.46% | [51.61%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_post_2026-08-19_sd14.json) | 64.30% | 38.92% | -0.17 |
| MoEViE-H14-448 | 文本零样本 | [94.64%](runs/val-flickr-13/results/MoEViE-H14-448__val_mscoco_sd14.json) | 99.34% | 89.94% | [60.97%](runs/val-flickr-13/results/MoEViE-H14-448__val_post_2026-08-19_sd14.json) | 80.20% | 41.74% | -33.67 |
| PE-Core-G14-448 | 文本零样本 | [92.78%](runs/val-flickr-13/results/PE-Core-G14-448__val_mscoco_sd14.json) | 92.50% | 93.06% | [61.03%](runs/val-flickr-13/results/PE-Core-G14-448__val_post_2026-08-19_sd14.json) | 53.02% | 69.04% | -31.75 |
| siglip2-giant-opt-patch16-384 | 文本零样本 | [50.59%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_mscoco_sd14.json) | 33.08% | 68.10% | [49.83%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_post_2026-08-19_sd14.json) | 20.14% | 79.52% | -0.76 |
| vjepa2-vitg-fpc64-384 | 冻结 1-NN | [63.18%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_mscoco_sd14.json) | 54.90% | 71.46% | [52.09%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_post_2026-08-19_sd14.json) | 39.22% | 64.96% | -11.09 |
| C-RADIOv4-H | 冻结 1-NN | [59.30%](runs/val-flickr-13/results/C-RADIOv4-H__val_mscoco_sd14.json) | 45.68% | 72.92% | [51.12%](runs/val-flickr-13/results/C-RADIOv4-H__val_post_2026-08-19_sd14.json) | 34.60% | 67.64% | -8.18 |
| PE-Spatial-G14-448 | 冻结 1-NN | [80.01%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_mscoco_sd14.json) | 64.64% | 95.38% | [60.77%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_post_2026-08-19_sd14.json) | 50.62% | 70.92% | -19.24 |
| tipsv2-g14 | 文本零样本 | [48.57%](runs/val-flickr-13/results/tipsv2-g14__val_mscoco_sd14.json) | 59.00% | 38.14% | [49.86%](runs/val-flickr-13/results/tipsv2-g14__val_post_2026-08-19_sd14.json) | 47.74% | 51.98% | +1.29 |

配对清单：[MSCOCO](./val_mscoco_sd14/manifest.jsonl) · [Flickr](./val_post_2026-08-19_sd14/manifest.jsonl)

[逐项结果](runs/val-flickr-13/results/)

Flickr 线性头复评：[RESULTS_VAL_FLICKR_LINEAR.md](RESULTS_VAL_FLICKR_LINEAR.md)。
