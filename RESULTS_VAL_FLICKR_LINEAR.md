# Flickr-SD14: Linear Probes on Frozen Backbones

All 13 runs were verified on the same [Flickr-SD14 manifest](val_post_2026-08-19_sd14/manifest.jsonl): 5,000 photos and 5,000 paired SD 1.4 VAE reconstructions.

- Reused the original checkpoints: one affine head trained for one epoch on 236,574 images at a fixed learning rate of `1e-4`. The backbone remained frozen. We did not retrain, tune on Flickr, or re-encode the PNGs.
- Each model uses its native preprocessing, a BF16 backbone, and an FP32 head. A logit of zero or greater predicts fake. Accuracy equals balanced accuracy.
- Δ is Linear accuracy minus the matching [frozen baseline](RESULTS_VAL_FLICKR.md) on the same Flickr manifest. The baseline is text zero-shot or frozen 1-NN, as indicated.
- Flickr manifest SHA-256: `46faff7a9f5defc7e5238bb55db721f6b95c44f81b6b79603e0745968b008a38`.

| Backbone | Linear Acc | Correct | Real Recall | Fake Recall | Baseline Method | Baseline Acc | Δ (pp) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| clip-vit-large-patch14 | [54.79%](runs/linear-val-flickr/results/clip-vit-large-patch14.json) | 5,479 / 10,000 | 47.98% | 61.60% | Text zero-shot | [50.58%](runs/val-flickr-13/results/clip-vit-large-patch14__val_post_2026-08-19_sd14.json) | +4.21 |
| dinov3-vitl16-pretrain-lvd1689m | [53.41%](runs/linear-val-flickr/results/dinov3-vitl16-pretrain-lvd1689m.json) | 5,341 / 10,000 | 25.24% | 81.58% | Frozen 1-NN | [50.71%](runs/val-flickr-13/results/dinov3-vitl16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | +2.70 |
| dinov3-vith16plus-pretrain-lvd1689m | [53.27%](runs/linear-val-flickr/results/dinov3-vith16plus-pretrain-lvd1689m.json) | 5,327 / 10,000 | 31.54% | 75.00% | Frozen 1-NN | [50.60%](runs/val-flickr-13/results/dinov3-vith16plus-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | +2.67 |
| dinov3-vit7b16-pretrain-lvd1689m | [54.39%](runs/linear-val-flickr/results/dinov3-vit7b16-pretrain-lvd1689m.json) | 5,439 / 10,000 | 30.02% | 78.76% | Frozen 1-NN | [50.79%](runs/val-flickr-13/results/dinov3-vit7b16-pretrain-lvd1689m__val_post_2026-08-19_sd14.json) | +3.60 |
| lingbot-vision-vit-giant | [53.39%](runs/linear-val-flickr/results/lingbot-vision-vit-giant.json) | 5,339 / 10,000 | 66.10% | 40.68% | Frozen 1-NN | [50.34%](runs/val-flickr-13/results/lingbot-vision-vit-giant__val_post_2026-08-19_sd14.json) | +3.05 |
| metaclip-2-worldwide-huge-378 | [56.52%](runs/linear-val-flickr/results/metaclip-2-worldwide-huge-378.json) | 5,652 / 10,000 | 36.10% | 76.94% | Text zero-shot | [51.50%](runs/val-flickr-13/results/metaclip-2-worldwide-huge-378__val_post_2026-08-19_sd14.json) | +5.02 |
| MoEViE-H14-448 | [64.55%](runs/linear-val-flickr/results/MoEViE-H14-448.json) | 6,455 / 10,000 | 33.50% | 95.60% | Text zero-shot | [60.52%](runs/val-flickr-13/results/MoEViE-H14-448__val_post_2026-08-19_sd14.json) | +4.03 |
| PE-Core-G14-448 | [60.75%](runs/linear-val-flickr/results/PE-Core-G14-448.json) | 6,075 / 10,000 | 33.26% | 88.24% | Text zero-shot | [60.30%](runs/val-flickr-13/results/PE-Core-G14-448__val_post_2026-08-19_sd14.json) | +0.45 |
| siglip2-giant-opt-patch16-384 | [54.23%](runs/linear-val-flickr/results/siglip2-giant-opt-patch16-384.json) | 5,423 / 10,000 | 35.66% | 72.80% | Text zero-shot | [49.89%](runs/val-flickr-13/results/siglip2-giant-opt-patch16-384__val_post_2026-08-19_sd14.json) | +4.34 |
| vjepa2-vitg-fpc64-384 | [57.60%](runs/linear-val-flickr/results/vjepa2-vitg-fpc64-384.json) | 5,760 / 10,000 | 49.90% | 65.30% | Frozen 1-NN | [52.44%](runs/val-flickr-13/results/vjepa2-vitg-fpc64-384__val_post_2026-08-19_sd14.json) | +5.16 |
| C-RADIOv4-H | [53.87%](runs/linear-val-flickr/results/C-RADIOv4-H.json) | 5,387 / 10,000 | 38.06% | 69.68% | Frozen 1-NN | [50.96%](runs/val-flickr-13/results/C-RADIOv4-H__val_post_2026-08-19_sd14.json) | +2.91 |
| PE-Spatial-G14-448 | [61.93%](runs/linear-val-flickr/results/PE-Spatial-G14-448.json) | 6,193 / 10,000 | 92.76% | 31.10% | Frozen 1-NN | [59.94%](runs/val-flickr-13/results/PE-Spatial-G14-448__val_post_2026-08-19_sd14.json) | +1.99 |
| tipsv2-g14 | [55.52%](runs/linear-val-flickr/results/tipsv2-g14.json) | 5,552 / 10,000 | 60.58% | 50.46% | Text zero-shot | [49.70%](runs/val-flickr-13/results/tipsv2-g14__val_post_2026-08-19_sd14.json) | +5.82 |

## Summary

The equal-weight mean was **52.94%** for the frozen baselines and **56.48%** for Linear (**+3.53 pp**). Linear improved on 13 backbones, declined on 0, and tied on 0. `MoEViE-H14-448` had the highest Linear accuracy (**64.55%**).

[Per-run results](runs/linear-val-flickr/results/) · [Same-head MSCOCO-SD14 results](RESULTS_VAL_MSCOCO_SD14_LINEAR.md) · [FutureBench table](README.md#futurebench) · [References](README.md#references)
