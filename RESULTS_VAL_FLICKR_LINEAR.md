# Flickr-SD14: Linear Probes on Frozen Backbones

All 13 runs were verified on the same [Flickr-SD14 manifest](val_post_2026-08-19_sd14/manifest.jsonl): 5,000 photos and 5,000 paired SD 1.4 VAE reconstructions.

- Reused the original checkpoints: one affine head trained for one epoch on 236,574 images at a fixed learning rate of `1e-4`. The backbone remained frozen. We did not retrain, tune on Flickr, or re-encode the PNGs.
- Each model uses its native preprocessing, a BF16 backbone, and an FP32 head. A logit of zero or greater predicts fake. Accuracy equals balanced accuracy.
- Δ is Linear accuracy minus the matching [frozen baseline](RESULTS_VAL_FLICKR.md) on the same Flickr manifest. The baseline is text zero-shot or frozen 1-NN, as indicated.
- Flickr manifest SHA-256: `36b93fd4a4ba0358e6626c72460655ba1012847eccd1f2f45a877eedc31f2e3e`.

| Backbone | Linear Acc | Correct | Real Recall | Fake Recall | Baseline Method | Baseline Acc | Δ (pp) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| clip-vit-large-patch14 | [55.27%](runs/linear-val-flickr/results/clip-vit-large-patch14.json) | 5,527 / 10,000 | 49.72% | 60.82% | Text zero-shot | [50.61%](runs/val-flickr-13/results/clip-vit-large-patch14__val_post_2026-08-19_sd14.json) | +4.66 |
| dinov3-vitl16-pretrain-lvd1689m | [53.82%](runs/linear-val-flickr/results/dinov3-vitl16-pretrain-lvd1689m.json) | 5,382 / 10,000 | 29.32% | 78.32% | Frozen 1-NN | [50.95%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | +2.87 |
| dinov3-vith16plus-pretrain-lvd1689m | [53.39%](runs/linear-val-flickr/results/dinov3-vith16plus-pretrain-lvd1689m.json) | 5,339 / 10,000 | 37.14% | 69.64% | Frozen 1-NN | [50.51%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | +2.88 |
| dinov3-vit7b16-pretrain-lvd1689m | [55.52%](runs/linear-val-flickr/results/dinov3-vit7b16-pretrain-lvd1689m.json) | 5,552 / 10,000 | 35.92% | 75.12% | Frozen 1-NN | [50.84%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | +4.68 |
| lingbot-vision-vit-giant | [53.32%](runs/linear-val-flickr/results/lingbot-vision-vit-giant.json) | 5,332 / 10,000 | 68.18% | 38.46% | Frozen 1-NN | [50.28%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_post_2026-08-19_sd14.json) | +3.04 |
| metaclip-2-worldwide-huge-378 | [56.57%](runs/linear-val-flickr/results/metaclip-2-worldwide-huge-378.json) | 5,657 / 10,000 | 37.50% | 75.64% | Text zero-shot | [51.61%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_post_2026-08-19_sd14.json) | +4.96 |
| MoEViE-H14-448 | [63.78%](runs/linear-val-flickr/results/MoEViE-H14-448.json) | 6,378 / 10,000 | 33.36% | 94.20% | Text zero-shot | [60.97%](runs/val-flickr-13/results/MoEViE-H14-448__val_post_2026-08-19_sd14.json) | +2.81 |
| PE-Core-G14-448 | [60.91%](runs/linear-val-flickr/results/PE-Core-G14-448.json) | 6,091 / 10,000 | 33.82% | 88.00% | Text zero-shot | [61.03%](runs/val-flickr-13/results/PE-Core-G14-448__val_post_2026-08-19_sd14.json) | -0.12 |
| siglip2-giant-opt-patch16-384 | [54.36%](runs/linear-val-flickr/results/siglip2-giant-opt-patch16-384.json) | 5,436 / 10,000 | 35.74% | 72.98% | Text zero-shot | [49.83%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_post_2026-08-19_sd14.json) | +4.53 |
| vjepa2-vitg-fpc64-384 | [57.04%](runs/linear-val-flickr/results/vjepa2-vitg-fpc64-384.json) | 5,704 / 10,000 | 50.56% | 63.52% | Frozen 1-NN | [52.09%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_post_2026-08-19_sd14.json) | +4.95 |
| C-RADIOv4-H | [53.85%](runs/linear-val-flickr/results/C-RADIOv4-H.json) | 5,385 / 10,000 | 38.00% | 69.70% | Frozen 1-NN | [51.12%](runs/val-flickr-13/results/C-RADIOv4-H__val_post_2026-08-19_sd14.json) | +2.73 |
| PE-Spatial-G14-448 | [62.86%](runs/linear-val-flickr/results/PE-Spatial-G14-448.json) | 6,286 / 10,000 | 91.12% | 34.60% | Frozen 1-NN | [60.77%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_post_2026-08-19_sd14.json) | +2.09 |
| tipsv2-g14 | [55.14%](runs/linear-val-flickr/results/tipsv2-g14.json) | 5,514 / 10,000 | 63.14% | 47.14% | Text zero-shot | [49.86%](runs/val-flickr-13/results/tipsv2-g14__val_post_2026-08-19_sd14.json) | +5.28 |

## Summary

The equal-weight mean increased from **53.11%** for the frozen baselines to **56.60%** with Linear (**+3.49 pp**). Twelve backbones improved and one declined. MoEViE-H14-448 had the highest Linear accuracy (**63.78%**).

[Per-run results](runs/linear-val-flickr/results/) · [Same-head MSCOCO-SD14 results](RESULTS_VAL_MSCOCO_SD14_LINEAR.md) · [FutureBench table](README.md#futurebench) · [References](README.md#references)
