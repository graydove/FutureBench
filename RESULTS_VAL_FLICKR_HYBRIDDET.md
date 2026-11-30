# MSCOCO-SD14 / Flickr-SD14：完整 HybridDet

使用 [同一发布版本](https://github.com/graydove/HybridDet/commit/c0d59487d56909d51e986011236f252a12f0a211) 的两个专家、固定路由和 0.5 判假阈值。每套 5,000 真图 + 5,000 SD 1.4 VAE 重建图；原始 PNG，无重训练、无重编码、无阈值校准。[评估协议](PROTOCOL.md#hybriddet)。

| 指标 | MSCOCO-SD14 | Flickr-SD14 |
| --- | ---: | ---: |
| Accuracy / Balanced Accuracy | **99.68%** | **97.29%** |
| 正确数 | 9,968 / 10,000 | 9,729 / 10,000 |
| 真图召回 | 99.36% | 94.60% |
| 假图召回 | 100.00% | 99.98% |
| AUROC | 0.99702726 | 0.99630252 |
| 仅表征专家 | 99.98% | 97.23% |
| 路由到 artifact 专家的样本 | 32 | 32 |

行是真标签，列是预测标签（真、假）：
- MSCOCO 混淆矩阵：`[[4968, 32], [0, 5000]]`
- Flickr 混淆矩阵：`[[4730, 270], [1, 4999]]`

MSCOCO：[指标 JSON](runs/hybriddet-val-mscoco/metrics.json) · [逐图分数 0](runs/hybriddet-val-mscoco/predictions-0.jsonl)

Flickr：[指标 JSON](runs/hybriddet-val-flickr/metrics.json) · [逐图分数 0](runs/hybriddet-val-flickr/predictions-0.jsonl) · [逐图分数 1](runs/hybriddet-val-flickr/predictions-1.jsonl)
