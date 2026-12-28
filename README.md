# FutureBench

**[FutureBench: Temporal Generalization and Encoding Sensitivity in AI-Generated Image Detection](https://arxiv.org/abs/2612.30021)**

Xinghui Zhou · Heng Huang · Ming Mao · Weiming Zhang

[Paper (PDF)](https://arxiv.org/pdf/2612.30021) · [Dataset on Hugging Face](https://huggingface.co/datasets/Dove1996/FutureBench) · [Evaluation protocol](PROTOCOL.md) · [Results and CSVs](paper/v6.3.3/)

FutureBench tests how well AI-generated image detectors generalize to recent Flickr uploads and how much their predictions depend on image encoding. It contains **10,000 photographs** uploaded from August 20 to October 16, 2026 (UTC). Validation and evaluation share neither photo IDs nor uploader accounts. Upload dates do not establish when a photograph was taken or whether a model has seen it before.

## Main results

On FutureBench-Eval, all 14 detector configurations scored lower on Aligned JPEG than on Raw PNG when averaged over six VAEs. The **9.84 percentage point** drop in balanced accuracy came almost entirely from missed reconstructions. Yet the Aligned ranking agreed more closely with the ranking by mean balanced accuracy across eight historical benchmarks.

| Eval view | Real recall | Reconstruction recall | Balanced accuracy | Spearman ρ vs. historical ranking |
| :--- | ---: | ---: | ---: | ---: |
| Raw (PNG) | 86.92% | 48.06% | 67.49% | 0.204 |
| Aligned (JPEG) | 86.92% | 28.38% | 57.65% | 0.749 |

[![Balanced accuracy and AUROC by configuration, Raw versus Aligned (Tables 2 and 3)](figures/FutureBench-Comparison.png)](figures/FutureBench-Comparison.png)

The chart shows percentages from 40 to 100. Black ticks in the Aligned panel mark the corresponding Raw scores. See the [results for Tables 2–4](paper/v6.3.3/) for the configuration means and ranking comparison.

In two separate text-to-image (T2I) studies, mean balanced accuracy across detectors also fell on Aligned for each of the nine generators ([Table 5](https://arxiv.org/html/2612.30021v1#S6.T5)).

## Additional FutureBench-Eval results

Eight additional checkpoints evaluated on the same six VAEs. All values are percentages. The paper's 14-configuration averages above remain unchanged.

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC |
| :--- | ---: | ---: | ---: | ---: |
| OmniAID-DINO v2 | 50.30 | 52.85 | 50.33 | 52.97 |
| SICA (train) | 56.81 | 63.35 | 50.06 | 51.44 |
| SimLBR (GenImage) | 50.44 | 50.70 | 49.73 | 49.65 |
| RA-Det | 75.02 | 83.01 | 57.64 | 59.01 |
| SDAIE-BC | 97.23 | 99.58 | 50.46 | 58.26 |
| PoundNet (ProGAN) | 49.70 | 48.99 | 49.68 | 48.78 |
| LTD (UFD ProGAN) | 69.50 | 82.88 | 50.27 | 50.09 |
| DGS-Net | 93.80 | 98.19 | 50.15 | 47.47 |

[Full 22-configuration leaderboard and evaluation details](results/) · [Per-VAE results for all eight added checkpoints](results/eval.csv)

## FutureBench-T2I and FutureBench-T2I-Aligned

[Both T2I leaderboards](results/t2i/) · [All 396 detector, generator and view combinations](results/t2i/metrics.csv)

All 22 Eval configurations were tested on the same nine generators in two studies. Each comparison uses 1,000 photographs and 1,000 generated images. The two leaderboards keep the studies separate because the source sets and captioning procedures differ. The paper's Table 5 uses the original 14 configurations.

## Verify the results

From the repository root, run with Python 3.11 or later. No image downloads, model weights or third-party packages are needed.

```bash
python3 verify_release.py
python3 paper/v6.3.3/verify.py
```

The first command checks file integrity and the seven dataset manifests, then validates the additional Eval rows and all 396 T2I rows. The second recomputes mean balanced accuracy and rank correlations, checks the 340 validation settings against their means, and verifies 10,000 upload timestamps. It does not rerun detector inference. The [snapshot cited in Appendix A](https://github.com/graydove/FutureBench/tree/a64a34bb4ad8e87653f454078050401ce385c2c9/paper/v6.3.3) preserves the original result files.

## Get the data

GitHub contains the manifests and results. [Hugging Face](https://huggingface.co/datasets/Dove1996/FutureBench/tree/aa994c78348fb16c866c361067e29a4ffe8ba287) hosts the image ZIPs. Each manifest row describes one source photograph. Raw and Aligned are two views of the same pairs, and the T2I studies reuse Eval photographs.

| Task | Source photos | Synthetic counterparts per photo | Manifests |
| :--- | ---: | :--- | :--- |
| Validation | 5,000 | One SD v1.4 VAE reconstruction | [PNG](FutureBench-Val/manifest.jsonl) |
| Evaluation | 5,000 | Six VAE reconstructions | [Raw](FutureBench-Eval/manifest.jsonl) · [Aligned](FutureBench-Eval-Aligned/manifest.jsonl) |
| T2I: closed-source | 1,000 | Two text-to-image outputs | [Raw](FutureBench-T2I/CloseSource_T2I/manifest.jsonl) · [Aligned](FutureBench-T2I-Aligned/CloseSource_T2I/manifest.jsonl) |
| T2I: open weights and API | 1,000 | Six local model outputs and one MiniMax-H3 API output | [Raw](FutureBench-T2I/OpenSource_T2I/manifest.jsonl) · [Aligned](FutureBench-T2I-Aligned/OpenSource_T2I/manifest.jsonl) |

**Inspect a manifest** without downloading images, using the Hugging Face `datasets` library:

```python
from datasets import load_dataset

rows = load_dataset(
    "Dove1996/FutureBench", "eval-aligned", split="test",
    revision="aa994c78348fb16c866c361067e29a4ffe8ba287",
)
print(rows[0]["real_path"], rows[0]["fake_paths"]["FLUX.1"])
```

**Download one comparison** with the Hugging Face CLI. This Bash example selects the 5,000 original JPEGs and their paired FLUX.1 reconstructions (about 7.47 GB of ZIPs). Start with an empty `data/` directory.

```bash
set -euo pipefail
group=FutureBench-Eval-Aligned
hf download Dove1996/FutureBench --repo-type dataset --local-dir data \
  --revision aa994c78348fb16c866c361067e29a4ffe8ba287 \
  archives.json SHA256SUMS IMAGES.sha256 \
  "$group"/{manifest.jsonl,provenance.json,0_real.zip,FLUX.1.zip}

cd data
for name in 0_real FLUX.1; do
  awk -v file="$group/$name.zip" '$2 == file {print}' SHA256SUMS | sha256sum -c -
  unzip -q "$group/$name.zip" -d "$group"
done
```

For other generators, full image checksums and storage requirements, see the [dataset card](https://huggingface.co/datasets/Dove1996/FutureBench#choose-a-download). Read the [protocol](PROTOCOL.md) before scoring. Keep the original encodings, and report the dataset revision, cohort, encoding, threshold and both class recalls.

## Attribution

The Flickr records identify the source photographs as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain the photographer credit, photo page and license link in each manifest, and indicate changes when applicable. The source credits do not grant a blanket license for the dataset, generated images or third-party models. See [licensing and attribution](https://huggingface.co/datasets/Dove1996/FutureBench#licensing-and-attribution).

## Citation

```bibtex
@misc{zhou2026futurebench,
  title         = {{FutureBench}: Temporal Generalization and Encoding Sensitivity in AI-Generated Image Detection},
  author        = {Xinghui Zhou and Heng Huang and Ming Mao and Weiming Zhang},
  year          = {2026},
  eprint        = {2612.30021},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.30021}
}
```
