# FutureBench evaluation protocol

[Paper](https://arxiv.org/html/2612.30021v1) · [Dataset revision](https://huggingface.co/datasets/Dove1996/FutureBench/tree/aa994c78348fb16c866c361067e29a4ffe8ba287) · [Result files](paper/v6.3.3/)

## Choose the cohort and view

The cutoff is **August 19, 2026 at 00:55:13 UTC**, the initial weight release of MoEViE-H14-448, the latest backbone surveyed. It applies to Flickr uploads, not capture dates or detector training dates. The [Val](FutureBench-Val/uploads.csv) and [Eval](paper/v6.3.3/eval_uploads.csv) timestamps join to the manifests by Flickr photo `id`. The 519 Val and 510 Eval uploader accounts are disjoint. Accounts serve as a proxy for photographers.

| Hugging Face configuration | Split | Source rows | Paths relative to the manifest directory |
| :--- | :--- | ---: | :--- |
| `val` | `validation` | 5,000 | `real_path`, `fake_path` |
| `eval-raw` | `test` | 5,000 | `real_path`, construct `<generator>/<id>.png` |
| `eval-aligned` | `test` | 5,000 | `real_path`, `fake_paths[generator]` |
| `t2i-closed-raw`, `t2i-closed-aligned` | `test` | 1,000 each | `real_path`, `fake_paths[generator]` |
| `t2i-open-raw`, `t2i-open-aligned` | `test` | 1,000 each | `real_path`, `fake_paths[generator]` |

Use one dataset revision. Extract each ZIP into its parent directory, then pair images across views by `id`, not row order. Do not convert the downloaded files from one format to the other.

- **Raw:** the source JPEG is decoded with EXIF orientation applied and saved as a lossless PNG. Synthetic images are also PNGs. Raw does not mean camera RAW.
- **Aligned:** the photograph is the original Flickr JPEG. The synthetic image is JPEG-encoded at its native dimensions using the source quantization tables, component assignments and chroma sampling. Matching these settings does not equalize compression histories.

## Score FutureBench-Eval (Tables 2–4)

1. Score each image independently, without showing the detector its counterpart. Keep the checkpoint and detector-native preprocessing fixed across views. Do not train or tune on Eval. See [Appendix A](https://arxiv.org/html/2612.30021v1#A1) for input and scoring policies.
2. For the main comparison, a synthetic score **≥ 0.5** predicts synthetic. For each VAE, compare 5,000 reconstructions with the same pool of 5,000 real photographs.
3. Compute real recall as `TN / (TN + FP)`, synthetic recall as `TP / (TP + FN)`, and balanced accuracy as their arithmetic mean. Compute AUROC per VAE using native logits when available, giving ties half credit.
4. Average each metric equally across `FLUX.1`, `FLUX.2`, `KVAE-2D-3.0`, `MiniMax-H3-Image`, `Qwen-Image-2.1` and `SD3.5-Large`. The real pool counts once. Do not compute ordinary accuracy over the pooled 35,000 images.
5. Report each view separately. Cross-detector means give each of the 14 main configurations equal weight. Compute differences before rounding. For paired confidence intervals, the paper resamples uploader accounts 20,000 times, retaining all their images together across conditions.

For the historical comparison, first average each configuration's balanced accuracy over the eight benchmarks, then rank the configurations. Compare this ranking with each Eval ranking using Spearman's ρ. The [results guide](paper/v6.3.3/) identifies the supplementary configuration and the historical score sources.

## Validation (Table 1)

FutureBench-Val pairs 5,000 photographs with SD v1.4 VAE reconstructions. The same PNG recipe applies to the COCO Val and held-out COCO Train query sets. Six encoders support a text comparison averaged over 20 prompt pairs. All 11 encoders also use frozen 1-nearest-neighbor classification over 20 shared draws of 1,000 labeled pairs from a 2,000-pair COCO Train reference bank. Neither probe fits weights or thresholds on the query sets. The COCO and Flickr samples differ in more than upload date.

## Text-to-image studies (Table 5 and Appendix J)

Generators receive descriptions of the photographs, not the photographs themselves. Each generator produces one output per source. Compare Raw and Aligned **within each study**, using the same scoring rule as Eval.

- `CloseSource_T2I`: GPT-Image-2.6 Sunburst and Nano-Banana-3 share 1,000 sources from 232 accounts.
- `OpenSource_T2I`: six local open-weight generators and the MiniMax-H3 API share 1,000 sources from 379 accounts.

The studies overlap by 329 photos and use different captioning procedures. For the five-family T2I versus VAE comparison, use the second study's paired subset, not the full Eval averages.

## Interpretation

The Flickr photographs were not independently authenticated. A later upload cannot exclude previous circulation or model exposure. The paired comparison measures sensitivity to encoding, not which cues caused a change in score. A detector score alone does not establish that an image is synthetic.
