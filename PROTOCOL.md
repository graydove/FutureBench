# Experimental Protocol

## FutureBench-Eval

Each input format contains 30,000 VAE reconstructions: 5,000 per generator, paired with a shared set of 5,000 real Flickr photos. The same fake images are evaluated as PNG and as JPEG re-encodings matched to the paired real JPEGs' quantization tables and sampling factors. Encoding preserves image dimensions and does not copy EXIF or ICC metadata. Each detector uses the same checkpoint, detector-native preprocessing policy, numerical settings, and fixed fake-score threshold of 0.5 across both formats, with no evaluation-set calibration.

[BCNet](https://github.com/rstao-bjtu/BCNet/tree/61fff5ec041dfa195cfe8f8d187cc30a4fac4f2e) uses the released test transform: bilinear resize to 256×256, 224×224 center crop, and ImageNet normalization, followed by the sigmoid of the detector logit. This uses the same checkpoint as Val, but the earlier Val run used bicubic resize. [MIRROR](README.md#ref-detector-mirror-nojpeg) bicubically downsizes images with a short side above 512 pixels, then center-crops to 224×224. Its official path-dependent preprocessing runs an in-memory Pillow JPEG round trip at QF=96 after the crop for Raw PNG inputs (real and fake), but skips it for Aligned JPEG inputs. MIRROR reports the softmax probability of the fake class. Both runs use 16 data loader workers and FP32 without AMP or TF32. See the [BCNet](runs/eval-detectors/bcnet.json) and [MIRROR](runs/eval-detectors/mirror.json) inference audits.

The [Eval records](eval_results.csv) contain one row per detector, input format, and generator. TN and FP refer to real photos; FN and TP refer to reconstructions. Each generator group is class-balanced, so its balanced accuracy equals its ordinary accuracy. Mean balanced accuracy and mean AUROC average the six groups equally; the real images are shared across groups and are not six independent sets. The verifier checks the published aggregate records and README tables; it does not rerun model inference or recompute Eval AUROC from per-image scores.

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
