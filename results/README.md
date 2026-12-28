# FutureBench-Eval leaderboard

[Evaluation protocol](../PROTOCOL.md) · [Paper results](../paper/v6.3.3/eval.csv) · [Additional results](eval.csv) · [T2I leaderboards for all 22 configurations](t2i/)

The table combines the 14 main paper configurations with OmniAID-DINO v2, SICA (train), SimLBR (GenImage), RA-Det, SDAIE-BC, PoundNet (ProGAN), LTD (UFD ProGAN) and DGS-Net. It is sorted by unrounded Aligned balanced accuracy. All metrics are percentages, averaged equally over six VAEs. The paper's historical rank comparison and cross-detector means use only the original 14 configurations.

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC |
| :--- | ---: | ---: | ---: | ---: |
| DEAR-c | 86.64 | 95.54 | 68.58 | 87.46 |
| Stay-Positive (Corvi+) | 83.20 | 97.82 | 64.17 | 85.87 |
| DDA | 72.58 | 84.65 | 63.51 | 76.09 |
| ForensicConcept (DINOv3) | 66.54 | 72.29 | 62.61 | 66.94 |
| PROBE (DINOv2) | 63.66 | 82.66 | 62.10 | 81.74 |
| GAPL | 73.56 | 81.86 | 60.71 | 67.44 |
| B-Free | 58.67 | 71.35 | 58.18 | 72.04 |
| DEAR-r | 65.27 | 79.34 | 57.89 | 78.04 |
| RA-Det | 75.02 | 83.01 | 57.64 | 59.01 |
| DRCT (CLIP-L/14) | 58.62 | 63.45 | 54.47 | 57.16 |
| Stay-Positive (Rajan+) | 54.70 | 83.46 | 52.35 | 76.70 |
| AlignedForensics (Ours-Sync) | 53.63 | 63.39 | 51.88 | 71.08 |
| C2P-CLIP (GenImage) | 78.82 | 89.78 | 51.24 | 52.81 |
| SDAIE-BC | 97.23 | 99.58 | 50.46 | 58.26 |
| AIDE (SD v1.4) | 76.62 | 86.24 | 50.36 | 52.43 |
| OmniAID-DINO v2 | 50.30 | 52.85 | 50.33 | 52.97 |
| LTD (UFD ProGAN) | 69.50 | 82.88 | 50.27 | 50.09 |
| DGS-Net | 93.80 | 98.19 | 50.15 | 47.47 |
| SICA (train) | 56.81 | 63.35 | 50.06 | 51.44 |
| SimLBR (GenImage) | 50.44 | 50.70 | 49.73 | 49.65 |
| PoundNet (ProGAN) | 49.70 | 48.99 | 49.68 | 48.78 |
| FatFormer | 52.32 | 55.45 | 49.04 | 46.44 |

## Additional checkpoints

All eight detectors used the released weights and the same preprocessing in both views. Each view contains 5,000 Flickr photographs and 5,000 reconstructions per VAE. Each image was scored independently. We used no training or threshold selection on Eval.

- **OmniAID-DINO v2** ([ICML 2026](https://proceedings.mlr.press/v306/guo26ag.html), [inference code](https://github.com/yunncheng/OmniAID/blob/40749406fbcd8893c11a160edf4a72a2d4dc7056/reward/omniaid-dino.py), [weights](https://huggingface.co/Yunncheng/OmniAID/blob/279cae7398ac6636f46fc4668f755f11210b36bf/ckpt/checkpoint_omniaid_dino_v2.pth)). The v2 checkpoint uses DINOv3 ViT-L/16. We resized RGB images to 448 × 448 with bilinear interpolation and used ImageNet normalization. The synthetic score is the class-1 softmax probability. AUROC uses the class-1 minus class-0 logit.
- **SICA (train)** ([ICML 2026](https://proceedings.mlr.press/v306/du26g.html), [inference code](https://github.com/venus-guangjian/SICA_OpenMMSec/blob/def6e344ca3f18a2313adb6be3bd1f8fb8d27e7d/model.py), [weights](https://drive.google.com/drive/folders/1HQ2tj_1aeeoWP7meAf01fqVHmsAcEGPU)). We used the OpenMMSec training-split checkpoint with CLIP ViT-L/14. We resized the shorter side to 224 pixels with bicubic interpolation, center-cropped 224 × 224 and used CLIP normalization. The synthetic score is the sigmoid of the binary logit. AUROC uses that logit.
- **SimLBR (GenImage)** ([CVPR 2026](https://arxiv.org/abs/2602.20412), [inference code](https://github.com/mvrl/SimLBR/blob/ac90f86eafaaffdbce08e274d6b831e40d50887e/simlbr/predict.py), [weights](https://huggingface.co/MVRL/SimLBR/tree/d92b9a5c34c39ed2ea05ce164f85716bf7fa82c9/genimage)). We used the GenImage SD v1.4 classification head on the normalized CLS token of frozen DINOv3 ViT-L/16 (LVD-1689M). We converted the Hugging Face backbone tensors to the native DINOv3 layout, combining query, key and value projections and retaining the fixed key masks and rotary position frequencies. We resized RGB tensors to 256 × 256 with antialiased bilinear interpolation and applied the released mean (0.430, 0.411, 0.296) and standard deviation (0.213, 0.156, 0.143). The synthetic score is the sigmoid of the binary logit. AUROC uses the logit.
- **RA-Det** ([ICML 2026](https://proceedings.mlr.press/v306/wang26ad.html), [validation code](https://github.com/dongdongunique/RA-Det/blob/591d4c0d24798b49dc881af58093883c6fdf45f9/trainers/embedding_trainer.py#L540-L687), [weights](https://huggingface.co/dongdongunique/RA-Det-Checkpoints/tree/0dc6c271b513b9a5dc7a4fec8aa7f1223491a6b1)). We used the released four-branch ensemble, a 224 × 224 center crop at native resolution and ImageNet normalization. The frozen DINOv3 ViT-L/16 encoder uses BF16 autocast as in the authors' implementation. The perturbation budget is 16/255. The detector takes the maximum synthetic probability over the four branches. We used its fused logit for AUROC and the fixed FutureBench threshold of 0.5 for both views. We did not optimize thresholds on Eval.

  The decoder input includes random noise. We kept photo IDs in manifest order, used 500-image blocks and reset the PyTorch seed to 20261229 plus the zero-based block index within each group. Corresponding Raw and Aligned inputs therefore used the same noise draws. We checked the scoring path against the authors' evaluator on 32 held-out Val pairs.
- **SDAIE-BC** ([TPAMI 2026](https://doi.org/10.1109/TPAMI.2026.3654274), [binary evaluation](https://github.com/Ekko-zn/SDAIE/blob/532f0fe3773e591b73d5c28924a579707f789cc4/bc_eval.py), [weights](https://drive.google.com/drive/folders/10cMAWnlo6SFLdp5gR3ykiQHwRRbOJlT-)). We used the released binary classifier with adaptive, non-overlapping 64 × 64 patches and CLIP normalization. The checkpoint includes the EXIF teacher used in training. Its 67 backbone tensors matched the separate EXIF checkpoint. Inference uses the trained binary branch and the image pixels alone. The synthetic score is one minus the class-0 softmax probability. AUROC uses the class-1 minus class-0 logit.

  We preserved the [released crop order](https://github.com/Ekko-zn/SDAIE/blob/532f0fe3773e591b73d5c28924a579707f789cc4/utils.py#L366-L400). The loader rounds each dimension down to a multiple of 64 and passes width first to a center crop that expects height first. This can pad one dimension and crop the other on non-square images. Changing only the order flipped 3 of 64 decisions on a held-out Val sample. The leaderboard uses the original order.
- **PoundNet (ProGAN)** ([TPAMI 2026](https://doi.org/10.1109/TPAMI.2026.3664388), [evaluation recipe](https://github.com/iamwangyabin/PoundNet/blob/a504acf8c1cf5273128d8ce3278929b85a32bdd1/cfgs/poundnet.yaml#L59-L70), [weights](https://huggingface.co/nebula/PoundNet/blob/716359703f0039fb704581f84509a598a8487e4f/poundnet_ViTL_Progan_20240506_23_30_25/last.ckpt)). We used the default CLIP ViT-L/14 binary checkpoint. Its native pipeline **re-encodes both Raw and Aligned images as JPEG at quality 90** before resizing the shorter side to 256 pixels, center cropping to 224 × 224 and applying CLIP normalization. The view labels describe the input files. The detector sees a further JPEG compression step in both cases. We used the class-1 softmax probability for classification and the class-1 minus class-0 logit for AUROC.
- **LTD (UFD ProGAN)** ([CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Layer_Consistency_Matters_Elegant_Latent_Transition_Discrepancy_for_Generalizable_Synthetic_CVPR_2026_paper.html), [inference code](https://github.com/yywencs/LTD/blob/27a8a7e6acd97c1b50b584f85dcca47c1584614b/validate.py), [weights](https://drive.google.com/file/d/1JlOSTu_nJ-lnsoa0guA3N--KqQ_HUtCq/view)). We used the UFD recipe with a native-resolution 224 × 224 center crop and CLIP normalization. The released layer selector samples a window of five consecutive layers at inference. We reset the PyTorch seed to 0 for each 5,000-image group in manifest order, pairing the layer choices across views.
- **DGS-Net** ([ICML 2026](https://proceedings.mlr.press/v306/yan26h.html), [inference code](https://github.com/HorizonTEL/DGS-Net/blob/e7e0799b61014765c11c837506b772e7504198e3/test.py), [weights](https://drive.google.com/drive/folders/1_MznDWLcZDNCeWj6AeP8MrJBLoMomxe7)). The stage-two checkpoint includes the frozen branch. For inference the released image branch scores a 7 × 7 grid of 32 × 32 patches. The loader selects 24 low-entropy and 25 high-entropy patches by spectral entropy, shuffles them and applies ImageNet normalization. We seeded Python's shuffle with 100 plus the numeric Flickr photo ID to pair the permutation across views.

  Both detectors use CLIP ViT-L/14, a sigmoid applied to a single synthetic-class logit and the original logit for AUROC. We report one seeded run per configuration.

We decoded images in stored orientation with Pillow. Only PoundNet applies an additional JPEG encoding step among these eight configurations. We used an RTX 4090 with PyTorch 2.12.0 and TF32 disabled. We used FP32 with two exceptions. RA-Det uses BF16 encoder autocast, and PoundNet casts visual and text prompt tensors to FP16 before concatenation. Batch sizes were 1 for SDAIE-BC, up to 32 for OmniAID, SICA, RA-Det and DGS-Net, up to 64 for SimLBR and PoundNet, and up to 256 for LTD. On 32 held-out Val pairs, OmniAID and SICA matched all previous binary decisions. For SimLBR, the native DINOv3 implementation and the Hugging Face implementation agreed on all 64 decisions with the same backbone weights. PoundNet matched all 64 decisions from the released binary evaluation function.

## Reading the CSV

Each row in [eval.csv](eval.csv) compares one VAE with the shared real pool. The format is `png` for Raw and `jpg` for Aligned. A synthetic score of at least 0.5 predicts synthetic. Balanced accuracy is the mean of real recall `tn / (tn + fp)` and reconstruction recall `tp / (tp + fn)`. AUROC gives half credit to tied scores. Both metrics use fractions in the CSV.

| Checkpoint | SHA-256 |
| :--- | :--- |
| `checkpoint_omniaid_dino_v2.pth` | `8135cf83a7acbd3d88e457062f7ad693b1f2e27ffc8d5ae7ec73fcb5de806ea9` |
| `sica_weight_train.pth` | `0c6ebd56280d437576a573a6fcfe2c34b115ab9a7e1338cadde6ab4f1efafc60` |
| `genimage/model.safetensors` (SimLBR head) | `d829f60e91a8c8b7d1acbb99c59bb8271001401705d8cf73ce229fd91f46226b` |
| `model.safetensors` (SimLBR DINOv3 ViT-L/16 backbone) | `dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179` |
| `checkpoint_best.pt` (RA-Det) | `a9af9050fab46ce5d23ddd012cbe942a0c5327891cc61d1c1b03efe33c891fb3` |
| `pretrained_BC.pth` (SDAIE binary classifier) | `b944188ca2d7e059bb0d1102cb6888a69fae628c48ecaa95e1a59452767b2646` |
| `pretrained_EXIF.pth` (SDAIE teacher check) | `e5f12e8797ab3141c4a9b96f9a2ca9218918ca0a54e5557f1dde8a06790ebd89` |
| `last.ckpt` (PoundNet, ProGAN 20240506) | `a3f15593bf3a46d3ce318a5e160b33372a27d0712baf66906592065890edc9d4` |
| `ViT-L-14.pt` (CLIP backbone for PoundNet, LTD and DGS-Net) | `b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836` |
| `UFD_ProGAN.pth` (LTD) | `1dd0a4123d91203c6430f475596e9f13b6a4dd451a5f39403e959caee5faa243` |
| `model_epoch_step2.pth` (DGS-Net) | `89b96a586a6b9f2e5626b03aa27e8063bbe6aaae00f4d0cf97fd3ced2379c216` |
