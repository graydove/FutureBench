# MSCOCO-SD14: Linear Probes on Frozen Backbones

The 13 runs reuse the exact same checkpoints as the Flickr Linear evaluation. The MSCOCO-SD14 control uses source photos from the prior MSCOCO validation set and SD 1.4 VAE reconstructions of those photos, not the prior validation set's fake images. No retraining, calibration, or JPEG re-encoding was performed.

[Protocol](PROTOCOL.md#linear) · [Paired manifest](val_mscoco_sd14/manifest.jsonl) · [Same-head Flickr results](RESULTS_VAL_FLICKR_LINEAR.md) · [References](README.md#references)

| Backbone | Accuracy | Correct | Real Recall | Fake Recall |
| --- | ---: | ---: | ---: | ---: |
| clip-vit-large-patch14 | [79.49%](runs/linear-val-mscoco/results/clip-vit-large-patch14.json) | 7,949 / 10,000 | 79.74% | 79.24% |
| dinov3-vitl16-pretrain-lvd1689m | [71.03%](runs/linear-val-mscoco/results/dinov3-vitl16-pretrain-lvd1689m.json) | 7,103 / 10,000 | 71.28% | 70.78% |
| dinov3-vith16plus-pretrain-lvd1689m | [69.33%](runs/linear-val-mscoco/results/dinov3-vith16plus-pretrain-lvd1689m.json) | 6,933 / 10,000 | 71.98% | 66.68% |
| dinov3-vit7b16-pretrain-lvd1689m | [76.34%](runs/linear-val-mscoco/results/dinov3-vit7b16-pretrain-lvd1689m.json) | 7,634 / 10,000 | 75.32% | 77.36% |
| lingbot-vision-vit-giant | [73.16%](runs/linear-val-mscoco/results/lingbot-vision-vit-giant.json) | 7,316 / 10,000 | 74.88% | 71.44% |
| metaclip-2-worldwide-huge-378 | [86.88%](runs/linear-val-mscoco/results/metaclip-2-worldwide-huge-378.json) | 8,688 / 10,000 | 86.02% | 87.74% |
| MoEViE-H14-448 | [99.67%](runs/linear-val-mscoco/results/MoEViE-H14-448.json) | 9,967 / 10,000 | 99.64% | 99.70% |
| PE-Core-G14-448 | [99.18%](runs/linear-val-mscoco/results/PE-Core-G14-448.json) | 9,918 / 10,000 | 99.06% | 99.30% |
| siglip2-giant-opt-patch16-384 | [71.21%](runs/linear-val-mscoco/results/siglip2-giant-opt-patch16-384.json) | 7,121 / 10,000 | 71.56% | 70.86% |
| vjepa2-vitg-fpc64-384 | [79.32%](runs/linear-val-mscoco/results/vjepa2-vitg-fpc64-384.json) | 7,932 / 10,000 | 78.92% | 79.72% |
| C-RADIOv4-H | [84.65%](runs/linear-val-mscoco/results/C-RADIOv4-H.json) | 8,465 / 10,000 | 84.40% | 84.90% |
| PE-Spatial-G14-448 | [97.79%](runs/linear-val-mscoco/results/PE-Spatial-G14-448.json) | 9,779 / 10,000 | 98.30% | 97.28% |
| tipsv2-g14 | [74.43%](runs/linear-val-mscoco/results/tipsv2-g14.json) | 7,443 / 10,000 | 73.28% | 75.58% |

Equal-weight mean accuracy across 13 backbones: **81.73%**.
