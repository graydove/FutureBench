# Flickr-SD14：完整 HybridDet

采用官方双专家权重与固定原始分数路由，全量评估 5,000 张真图和 5,000 张 VAE 重建图；未 JPEG 重编码，未用 Flickr 校准。判假阈值为 0.5。[评估协议](PROTOCOL.md#hybriddet)

| 指标 | 结果 |
|---|---:|
| Accuracy / Balanced Accuracy | **97.29%**（9,729 / 10,000） |
| 真图召回 | 94.60%（4,730 / 5,000） |
| 假图召回 | 99.98%（4,999 / 5,000） |
| AUROC | 0.99630252 |
| 仅表征专家（不使用路由） | 97.23% |

混淆矩阵（行：真标签；列：预测标签；顺序：真图、假图）：`[[4730,270],[1,4999]]`。32 张图路由到 artifact 专家，其中真图 13 张、假图 19 张；净增 0.06 个百分点。

[指标 JSON](runs/hybriddet-val-flickr/metrics.json) · 逐图分数：[分片 0](runs/hybriddet-val-flickr/predictions-0.jsonl) · [分片 1](runs/hybriddet-val-flickr/predictions-1.jsonl)
