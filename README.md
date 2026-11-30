# Cross-Time Evaluation of Vision Foundation Models for AI-Generated Image Detection

13 个主流视觉基础模型在两套配对验证集上的 AIGI 检测结果，以及原训练集上的 Linear probe 和完整 HybridDet 在 Flickr 上的结果。**仓库只发布清单、时间证据与评估数据，不包含图片或模型权重。**

## Flickr-Validation 的时间隔离

| 证据 | 最早日期（YYYY-MM-DD） | 含义 |
|---|---|---|
| 13 个固定 VFM 中最晚发布的权重：MoEViE-H14-448 | **2026-08-19** | 官方权重首发为 00:55:13 UTC |
| Flickr 真图最早拍摄日期（源元数据） | **2026-08-20** | EXIF `DateTimeOriginal` 与 Flickr 拍摄日期按日一致 |
| Flickr 真图最早可核验的公开上传日期 | **2026-08-20** | Flickr 上传记录最早为 09:56:51 UTC |
| Flickr 假图最早生成日期 | **2026-11-30** | 本实验用 SD 1.4 VAE 新生成，最早输出记录在 UTC 当日 |
| Flickr 假图最早公开发布日期 | **未公开** | 本仓库不发布假图本体，不把生成日期写成公开日期 |

**5,000 张真图均拍摄并上传于最晚的 VFM 发布之后；与之配对的 5,000 张假图也全部之后生成。按经核对的时间证据，13 个受测的固定发布权重不可能在其训练阶段直接见过这些确切的真图或重建图。** 这个结论限定于受测权重与具体样本，不主张模型从未见过相似场景或类似的 VAE 重建，也不对 HybridDet 的训练数据作同样的声明。

这批真图来自 935 位摄影者和 491 种相机系统，拍摄日期为 2026-08-20 至 2026-10-16。逐图时间见 [日期 CSV](provenance/flickr_sample_dates.csv)，核验口径见 [时间审计](provenance/timeline_audit.json)；各骨干的官方发布依据见 [13 个权重发布日期](VFM_RELEASE_DATES.md)。

## Results at a glance

| Setting | MSCOCO-SD14 | Post-release Flickr-SD14 |
|---|---:|---:|
| Frozen VFM baselines, macro mean across 13 backbones | 62.99% | 53.11% |
| VFM + Linear, macro mean across 13 backbones | — | 56.60% |
| Full HybridDet, released experts and fixed routing | — | **97.29%** |

- 冻结骨干对照中，6 个图文模型用固定提示词，7 个没有对应文本塔的模型用冻结的余弦 1-NN。**不是把 13 个结果都称为文本零样本。**
- Linear 只用原训练集训练一个线性头，换到 Flickr 后均值比对应冻结对照提高 **3.49 pp**，12/13 个骨干提升。Flickr 未参与训练或阈值选择。
- MoEViE 文本零样本从 MSCOCO 的 **94.64%** 到 Flickr 的 **60.97%**；Flickr Linear 为 **63.78%**。完整 HybridDet 在 Flickr 的真图召回 **94.60%**、假图召回 **99.98%**、AUROC **0.9963**。
- 两组 Val 使用同一冻结 VAE、同一重建和 PNG 协议，但来源与原尺寸不同（长边中位数 640 对 2,048 px）。跨集差异不单独归因于时间，也不据此认定 MSCOCO 预训练泄露。此处假图是 VAE 重建，该成绩不代表所有类型的 AIGI。

## Files

- [RESULTS_VAL_FLICKR.md](RESULTS_VAL_FLICKR.md)：13 个冻结骨干、两套验证集的准确率与真假召回。
- [RESULTS_VAL_FLICKR_LINEAR.md](RESULTS_VAL_FLICKR_LINEAR.md)：Flickr Linear，包括与同集冻结对照的差值。
- [RESULTS_VAL_FLICKR_HYBRIDDET.md](RESULTS_VAL_FLICKR_HYBRIDDET.md)：HybridDet 指标、路由细节与逐图分数。
- [results.csv](results.csv)：40 个独立结果条目；准确率和召回为 0–1 小数。
- 两组配对清单：[Flickr](val_post_2026-08-19_sd14/manifest.jsonl) · [MSCOCO](val_mscoco_sd14/manifest.jsonl)。
- [PROTOCOL.md](PROTOCOL.md)：数据、训练、评估、署名和许可说明。
- `python3 verify_release.py`：无需模型或图片，即可核验清单哈希、时间、混淆矩阵和逐图 HybridDet 指标。
