# Experimental Protocol

## Dataset construction

Each split consists of 5,000 photo/reconstruction pairs. In MSCOCO-SD14 the photos are the same photographs as the previous local MSCOCO validation split. For Flickr-SD14, Flickr CC BY 4.0 photos were eligible if the reported EXIF capture date and Flickr taken date agree at day granularity, the capture dates are 2026-08-20 or later, and the recorded upload is no earlier than the capture day. The source metadata date is not a claim about the first-ever appearance of a near-duplicate. The sampler used seed 42, covered all 935 eligible photographers, selected at most seven photographs per photographer, and spread the selection across camera systems and capture days.

Photos were EXIF-oriented and decoded to RGB. The frozen Stable Diffusion 1.4 AutoencoderKL encoded each original-size photo, took the posterior mode, and decoded it directly (no diffusion denoising, text prompt, or U-Net). Replicate padding to a multiple of eight was cropped back after decoding. Both classes were written as same-size metadata-free RGB PNGs; this does not erase JPEG history in the downloaded source pixels. Both splits used the same VAE weights and recipe, full-frame (no tiling). Dataset summaries record the VAE weight hash, versions, protocol and manifest hash. Real photographs were not modified on Flickr.

## Frozen VFM

Six image–text models classify via FP32 cosine comparison between the normalized image feature and the two fixed pretrained text features `a real photograph` / `an AI-generated photograph`. Seven vision-only models use exact cosine 1-NN on the model-native frozen visual feature: 5,000 matched real/fake reference pairs drawn with Python `random.Random(42).sample(sorted(train_stems), 5000)` from the original 118,287 paired training examples. Reference labels are used only to return the selected neighbor's class. Both splits use that same reference pool; no test images are used as references. Native image preprocessing is used. Vision inference is BF16, with FP32 cosine; the TIPSv2 native text path is FP32. The full result records identify the method per backbone.

## Linear

A frozen backbone provides its native feature vector. Only a single FP32 affine binary head was optimized on the historical local training set (236,574 images, balanced classes) for one epoch with AdamW, constant LR `1e-4`, zero weight decay and binary cross-entropy with logits. No LoRA or backbone update is used. Results reuse the original trained checkpoints, checked against the historical replay hashes. Inference uses the native preprocessing, BF16 backbone and FP32 linear head; a logit ≥ 0 means fake. Neither validation split was used for training, checkpoint selection, or threshold calibration.

## HybridDet

The [official HybridDet release](https://github.com/graydove/HybridDet/tree/c0d59487d56909d51e986011236f252a12f0a211) provides the artifact-driven DINOv3-S/16 (9-channel DCT) and representation-driven DINOv3-H+/16 experts. Both released experts, their original DINOv3 bases, and native 336-pixel center-crop preprocessing without resize were used. The fixed raw-probability router selects the artifact score if it is ≥ 0.992167 and the representation score is < 0.5; otherwise it selects the representation score. The final fake threshold is 0.5, temperatures are 1, and no calibration is fit. FP32 inference, AMP and TF32 off. Both expert weight hashes and the pinned source revision are in the [Flickr metrics](runs/hybriddet-val-flickr/metrics.json) and [MSCOCO metrics](runs/hybriddet-val-mscoco/metrics.json). The detector is a task-trained external comparison, not a zero-shot VFM.

## Metrics and publication scope

For each split, both classes contain 5,000 images, so accuracy equals balanced accuracy. The reported class recalls are correct / 5,000. Cross-model averages are equal-weighted over the 13 checkpoints, not estimated from pooled predictions.

The two manifests are released without the image files. Flickr photo IDs, original URLs, credited public photographer names and license URLs are kept for attribution and provenance. Each listed Flickr photo carries [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per its source record. This repository does not relicense Flickr or COCO images, third-party model code or weights. HybridDet per-image scores refer to relative evaluation paths in the manifest; no trained weights, local credentials or internal logs are included.

Primary papers for all evaluated model families are listed in [References](README.md#references).
