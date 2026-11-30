# VFM 权重发布时间证据

本表对应实验中的 **13 个模型标识**。日期均按 UTC 记；优先用官方公开发布记录，同时区分权重首个上传、公开公告和后续格式转换/修复。上传记录未必等于仓库解除私有或许可访问限制的时刻；表中同时列出能确认公开可用的官方材料。衡量时间隔离时，比较的是实验所指的固定上游权重版本，而不是模型家族的论文日期、后来改过的卡片或后来推出的同名变体。

| 实验模型标识 | 上游权重发行证据 | 日期与口径 |
| --- | --- | --- |
| `clip-vit-large-patch14` | [OpenAI 官方仓库增加 ViT-L/14 权重](https://github.com/openai/CLIP/commit/67fc250eb6aa84ef9ad19a020e3f8eb4e698feb4)；[OpenAI 命名空间的 HF 权重提交](https://huggingface.co/openai/clip-vit-large-patch14/commit/e4d7ab3e826d6914f35cdc884f3dfe0c964f6f99) | **2022-01-26**，具体 ViT-L/14 权重发布；[Safetensors 格式于 2023-09-15 上架](https://huggingface.co/openai/clip-vit-large-patch14/commit/32bd64288804d66eefd0ccbe215aa642df71cc41)，不以 2021 年 CLIP 家族发布代替具体权重日期。 |
| `dinov3-vitl16-pretrain-lvd1689m` | [Meta DINOv3 权重发布公告](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/)；[官方 LVD-1689M 权重清单](https://github.com/facebookresearch/dinov3#pretrained-models) | **2025-08-14**，DINOv3 家族权重发布；该清单的 LVD-1689M ViT-L/16 为实验版本。 |
| `dinov3-vith16plus-pretrain-lvd1689m` | [Meta DINOv3 权重发布公告](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/)；[官方 LVD-1689M 权重清单](https://github.com/facebookresearch/dinov3#pretrained-models) | **2025-08-14**，DINOv3 家族权重发布；该清单的 LVD-1689M ViT-H+/16 为实验版本。 |
| `dinov3-vit7b16-pretrain-lvd1689m` | [Meta DINOv3 权重发布公告](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/)；[官方 LVD-1689M 权重清单](https://github.com/facebookresearch/dinov3#pretrained-models) | **2025-08-14**，DINOv3 家族权重发布；该清单的 LVD-1689M ViT-7B/16 为实验版本，不是卫星数据版本。 |
| `lingbot-vision-vit-giant` | [Robbyant 官方 Giant 权重上传](https://huggingface.co/robbyant/lingbot-vision-vit-giant/commit/7ca14190a041ddc2ce901aadd41afe6b7e831133)；[官方仓库次日权重讨论](https://github.com/Robbyant/lingbot-vision/issues/1) | **2026-07-06**，Giant `model.pt` 上传；2026-07-07 的官方仓库记录已讨论公开检查点。 |
| `metaclip-2-worldwide-huge-378` | [Meta 官方 378 权重上传](https://huggingface.co/facebook/metaclip-2-worldwide-huge-378/commit/e6444e13875fdbeb36513627313f86f9b7146d87)；[Meta 项目发布记录](https://github.com/facebookresearch/MetaCLIP#updates) | **2025-07-31**，权重上传；Meta 项目于 **2025-08-25** 明确公告 OpenCLIP / Hugging Face 可用。 |
| `MoEViE-H14-448` | [Meta 官方 checkpoint “Initial release”](https://huggingface.co/facebook/MoEViE-H14-448/commit/9c5a613df3855620dd3ac9c1eeef3de65962d90a)；[官方权重与代码说明](https://github.com/facebookresearch/moe_vie#model-performance) | **2026-08-19 00:55:13 UTC**，精确 H/14 448 权重的首发提交时间（[Hub 提交记录](https://huggingface.co/api/models/facebook/MoEViE-H14-448/commits/main)）。[论文](https://arxiv.org/abs/2608.17402)先于权重提交，不作为该版本的时间界线。 |
| `PE-Core-G14-448` | [Meta 官方模型发布公告](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/)；[具体权重上传](https://huggingface.co/facebook/PE-Core-G14-448/commit/be791fdce24f47792d3ff6c84e403182e9ee57d9) | **2025-04-17**，公开发布及权重上传均有记录。 |
| `siglip2-giant-opt-patch16-384` | [Google 官方模型仓库权重上传](https://huggingface.co/google/siglip2-giant-opt-patch16-384/commit/1c8015dd461630ba471a9e1a382c80dbb8d3a0a0)；[Hugging Face 发布公告，含确切 384 版本](https://huggingface.co/blog/siglip2#tldr) | **2025-02-17**，权重上传；**2025-02-21**，有明确公开公告。 |
| `vjepa2-vitg-fpc64-384` | [Meta 发布公告](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/)；[官方 384 权重初版文件树](https://huggingface.co/facebook/vjepa2-vitg-fpc64-384/tree/fcca0aab3758ed7a7b1053ae0253647aebc4edf3) | **2025-06-11**，发布公告与含 `model.safetensors` 的初次提交同日。此为 V-JEPA 2，并非后续 V-JEPA 2.1。 |
| `C-RADIOv4-H` | [NVIDIA 官方模型卡的 Release Date](https://huggingface.co/nvidia/C-RADIOv4-H#release-date)；[官方权重历史](https://huggingface.co/nvidia/C-RADIOv4-H/commits/main) | **2026-01-27**，模型卡明确给出的公开日期；已有 2026-01-26 权重上传记录。此为 H 基础模型，而非后续 H-AV。 |
| `PE-Spatial-G14-448` | [Meta 官方模型发布公告](https://ai.meta.com/blog/meta-fair-updates-perception-localization-reasoning/)；[具体权重初次上传](https://huggingface.co/facebook/PE-Spatial-G14-448/commit/f9a12ef5e2236390a3d289b0f663d95a4f9ded1e) | **2025-04-17**，初次发布；[2025-04-19 权重修复](https://huggingface.co/facebook/PE-Spatial-G14-448/commit/a951896f60ef2ed560a85c097ab20b577eacd6b1)亦早于时间界线。 |
| `tipsv2-g14` | [Google 官方精确权重提交历史](https://huggingface.co/google/tipsv2-g14/commits/main)；[Google DeepMind 官方项目权重链接](https://gdm-tipsv2.github.io/)；[官方论文](https://arxiv.org/abs/2604.12012) | **2026-04-09**，`model.safetensors` 上传（`593cb6c`）；2026-04-13 论文已指向权重，2026-08-17 是后续代码提交而非首发。 |

**时间上界：2026-08-19。** 13 个模型中，最新的上游权重发行记录是 MoEViE-H14-448。Flickr-Validation 真图应以逐样本拍摄/上传记录核对时间，假图应以本实验生成记录核对时间；不能用本仓库发布日期替代这些样本日期。由时间差排除的是这些固定发布权重的训练期内直接接触**这些确切样本**，不是相似内容、已见语义类别或可能在截止日之后更新的其他权重。

## 主表日期口径与 HybridDet

Linear 行的日期是**基础 VFM 权重的上游发布记录**，不是本实验线性头的训练或发布日期。MetaCLIP 2 与 SigLIP 2 在主表使用上表列出的明确公开公告日（分别为 2025-08-25、2025-02-21），而非更早的文件上传时间。

HybridDet：**2026-05-21**（UTC，[官方首发提交](https://github.com/graydove/HybridDet/commit/c0d59487d56909d51e986011236f252a12f0a211)，07:30:51 UTC）。该提交加入两份专家权重与路由代码，和本实验核对的版本一致。此日期是 GitHub 公开历史中的首发提交日，并非不可核验的仓库首次转为公开的时间。[ACM 论文](https://doi.org/10.1145/3799682.3840784)的在线出版日为 2026-11-06，与权重首发提交日不同。
