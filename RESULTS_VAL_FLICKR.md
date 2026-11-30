# Frozen VFM Results: MSCOCO-SD14 and Flickr-SD14

All 26 evaluations have been verified. Each split contains 5,000 source photos and 5,000 paired SD 1.4 VAE reconstructions. MSCOCO-SD14 uses the photos from the previous validation set but newly reconstructs them. Flickr-SD14 uses post-release Flickr photos.

- Both splits use the same frozen VAE, posterior-mode reconstruction, and metadata-free RGB PNG format. Evaluation uses the original PNGs without training or JPEG re-encoding.
- **Text zero-shot:** compare cosine similarity to the fixed prompts `a real photograph` and `an AI-generated photograph` using each model's native image–text towers.
- **Frozen 1-NN:** compare frozen visual features with the same 5,000 labeled reference pairs from the original training split (seed 42). The reference labels are used for nearest-neighbor prediction, not parameter fitting. This is not text zero-shot evaluation.
- Accuracy equals balanced accuracy because the two classes have equal sizes. Δ Acc is Flickr minus MSCOCO, in percentage points (pp). The Flickr CLIP, DINOv3 ViT-H+, and MoEViE results reuse verified runs with the same manifest and protocol.

| Backbone | Inference method | MSCOCO Acc | MSCOCO Real Recall | MSCOCO Fake Recall | Flickr Acc | Flickr Real Recall | Flickr Fake Recall | Δ Acc (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clip-vit-large-patch14 | Text zero-shot | [53.88%](runs/val-flickr-13/results/clip-vit-large-patch14__val_mscoco_sd14.json) | 40.16% | 67.60% | [50.61%](runs/val-flickr-13/results/clip-vit-large-patch14__val_post_2026-08-19_sd14.json) | 20.72% | 80.50% | -3.27 |
| dinov3-vitl16-pretrain-lvd1689m | Frozen 1-NN | [56.40%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_mscoco_sd14.json) | 52.70% | 60.10% | [50.95%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 42.06% | 59.84% | -5.45 |
| dinov3-vith16plus-pretrain-lvd1689m | Frozen 1-NN | [55.48%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_mscoco_sd14.json) | 51.76% | 59.20% | [50.51%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 44.78% | 56.24% | -4.97 |
| dinov3-vit7b16-pretrain-lvd1689m | Frozen 1-NN | [56.60%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_mscoco_sd14.json) | 54.16% | 59.04% | [50.84%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | 41.94% | 59.74% | -5.76 |
| lingbot-vision-vit-giant | Frozen 1-NN | [55.68%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_mscoco_sd14.json) | 59.24% | 52.12% | [50.28%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_post_2026-08-19_sd14.json) | 56.34% | 44.22% | -5.40 |
| metaclip-2-worldwide-huge-378 | Text zero-shot | [51.78%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_mscoco_sd14.json) | 99.10% | 4.46% | [51.61%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_post_2026-08-19_sd14.json) | 64.30% | 38.92% | -0.17 |
| MoEViE-H14-448 | Text zero-shot | [94.64%](runs/val-flickr-13/results/MoEViE-H14-448__val_mscoco_sd14.json) | 99.34% | 89.94% | [60.97%](runs/val-flickr-13/results/MoEViE-H14-448__val_post_2026-08-19_sd14.json) | 80.20% | 41.74% | -33.67 |
| PE-Core-G14-448 | Text zero-shot | [92.78%](runs/val-flickr-13/results/PE-Core-G14-448__val_mscoco_sd14.json) | 92.50% | 93.06% | [61.03%](runs/val-flickr-13/results/PE-Core-G14-448__val_post_2026-08-19_sd14.json) | 53.02% | 69.04% | -31.75 |
| siglip2-giant-opt-patch16-384 | Text zero-shot | [50.59%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_mscoco_sd14.json) | 33.08% | 68.10% | [49.83%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_post_2026-08-19_sd14.json) | 20.14% | 79.52% | -0.76 |
| vjepa2-vitg-fpc64-384 | Frozen 1-NN | [63.18%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_mscoco_sd14.json) | 54.90% | 71.46% | [52.09%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_post_2026-08-19_sd14.json) | 39.22% | 64.96% | -11.09 |
| C-RADIOv4-H | Frozen 1-NN | [59.30%](runs/val-flickr-13/results/C-RADIOv4-H__val_mscoco_sd14.json) | 45.68% | 72.92% | [51.12%](runs/val-flickr-13/results/C-RADIOv4-H__val_post_2026-08-19_sd14.json) | 34.60% | 67.64% | -8.18 |
| PE-Spatial-G14-448 | Frozen 1-NN | [80.01%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_mscoco_sd14.json) | 64.64% | 95.38% | [60.77%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_post_2026-08-19_sd14.json) | 50.62% | 70.92% | -19.24 |
| tipsv2-g14 | Text zero-shot | [48.57%](runs/val-flickr-13/results/tipsv2-g14__val_mscoco_sd14.json) | 59.00% | 38.14% | [49.86%](runs/val-flickr-13/results/tipsv2-g14__val_post_2026-08-19_sd14.json) | 47.74% | 51.98% | +1.29 |

Paired manifests: [MSCOCO](val_mscoco_sd14/manifest.jsonl) · [Flickr](val_post_2026-08-19_sd14/manifest.jsonl).

[Per-run results](runs/val-flickr-13/results/) · [Flickr Linear results](RESULTS_VAL_FLICKR_LINEAR.md) · [References](README.md#references)
