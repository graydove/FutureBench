# Full HybridDet: MSCOCO-SD14 and Flickr-SD14

Both runs use the [same released experts](https://github.com/graydove/HybridDet/commit/c0d59487d56909d51e986011236f252a12f0a211), fixed routing, and a fake threshold of 0.5. Each split contains 5,000 photos and 5,000 SD 1.4 VAE reconstructions. No retraining, test-set calibration, or JPEG re-encoding was performed. See the [protocol](PROTOCOL.md#hybriddet) and [paper reference](README.md#ref-hybriddet).

| Metric | MSCOCO-SD14 | Flickr-SD14 |
| --- | ---: | ---: |
| Accuracy / Balanced Accuracy | **99.68%** | **97.29%** |
| Correct | 9,968 / 10,000 | 9,729 / 10,000 |
| Real Recall | 99.36% | 94.60% |
| Fake Recall | 100.00% | 99.98% |
| AUROC | 0.99702726 | 0.99630252 |
| Representation expert only | 99.98% | 97.23% |
| Samples routed to the artifact expert | 32 | 32 |

Confusion matrices: rows are true labels, columns are predictions (real, fake).
- MSCOCO-SD14: `[[4968, 32], [0, 5000]]`
- Flickr-SD14: `[[4730, 270], [1, 4999]]`

MSCOCO-SD14: [Metrics](runs/hybriddet-val-mscoco/metrics.json) · [Per-image scores](runs/hybriddet-val-mscoco/predictions-0.jsonl).

Flickr-SD14: [Metrics](runs/hybriddet-val-flickr/metrics.json) · Per-image scores: [Shard 0](runs/hybriddet-val-flickr/predictions-0.jsonl), [Shard 1](runs/hybriddet-val-flickr/predictions-1.jsonl).
