# FutureBench paper results

[arXiv:2612.30021](https://arxiv.org/abs/2612.30021) · [Evaluation protocol](../../PROTOCOL.md) · [Frozen snapshot cited in Appendix A](https://github.com/graydove/FutureBench/tree/a64a34bb4ad8e87653f454078050401ce385c2c9/paper/v6.3.3)

Run these commands from the repository root with Python 3.11+ (standard library only):

```sh
python3 verify_release.py
python3 paper/v6.3.3/verify.py
```

The first command checks the release checksums, split separation and pairing across views. The second recomputes the paper's rank correlations and mean balanced accuracies, checks validation aggregates and matches upload dates to manifests. Neither reruns inference or reconstructs uncertainty intervals from individual predictions.

## Do historical detector rankings transfer?

Each row reports balanced accuracy (%) for one configuration. The historical column weights the eight benchmarks equally. Raw and Aligned each weight the six VAEs equally at threshold 0.5. ForensicConcept (CLIP) is supplementary in the paper and is not included in these 14 rows.

| Configuration | Historical mean | Raw | Aligned |
| :--- | ---: | ---: | ---: |
| FatFormer | 64.86 | 52.32 | 49.04 |
| DRCT (CLIP-L/14) | 68.76 | 58.62 | 54.47 |
| C2P-CLIP (GenImage) | 64.96 | 78.82 | 51.24 |
| AIDE (SD v1.4) | 65.12 | 76.62 | 50.36 |
| AlignedForensics (Ours-Sync) | 69.64 | 53.63 | 51.88 |
| B-Free | 84.35 | 58.67 | 58.18 |
| Stay-Positive (Corvi+) | 76.34 | 83.20 | 64.17 |
| Stay-Positive (Rajan+) | 70.23 | 54.70 | 52.35 |
| DDA | 84.20 | 72.58 | 63.51 |
| GAPL | 85.47 | 73.56 | 60.71 |
| DEAR-c | 81.17 | 86.64 | 68.58 |
| DEAR-r | 77.86 | 65.27 | 57.89 |
| ForensicConcept (DINOv3) | 78.48 | 66.54 | 62.61 |
| PROBE (DINOv2) | 88.20 | 63.66 | 62.10 |

**Table 4.** Spearman’s ρ is the Pearson correlation of ranks (midranks for ties). Rank the configurations by their stored scores before display rounding, not by averaging their ranks across benchmarks. The historical mean uses all eight suites, including five reported or derived cells. The four-suite check keeps only suites with local scores for all 14 configurations.

| Historical score | Raw ρ | Aligned ρ |
| --- | ---: | ---: |
| AIGIBench | 0.108 | 0.670 |
| Chameleon | 0.204 | 0.745 |
| RRDataset | 0.429 | 0.767 |
| ForenSynths | −0.182 | 0.402 |
| GenImage | 0.218 | 0.763 |
| AIGCDB | 0.081 | 0.218 |
| AIGI-Holmes | 0.486 | 0.741 |
| LOKI | 0.411 | 0.741 |
| Mean of all eight | **0.204** | **0.749** |
| Mean of RRDataset, ForenSynths, AIGCDB and LOKI | 0.090 | 0.679 |

Rank agreement is higher on Aligned despite lower mean balanced accuracy (57.65% vs. 67.49% on Raw). These are descriptive comparisons, not estimates of temporal decay or predictions for unseen detectors. Two pairs of configurations share a method family. Historical protocols and splits differ, and DRCT was trained on GenImage.

## Data guide

- **Table 1:** [means](val.csv) and [340 individual settings](val_settings.csv), on a 0–1 scale. Six encoders use 20 text prompt pairs; all 11 use 20 shared 1-NN draws of 1,000 labeled pairs from a 2,000-pair MSCOCO Train bank. The held-out Train control has 1,000 disjoint pairs. COCO Val and FutureBench-Val each have 5,000 pairs. All three query sets use SD v1.4 and PNGs. The reference bank uses JPEG photos and PNG reconstructions.
- **[Appendix A](https://arxiv.org/html/2612.30021v1#A1), supplementary Val comparison:** ForensicConcept (CLIP) scored 74.06% B.Acc on COCO Val and 63.69% on FutureBench-Val. Real recall was 97.78% and 75.78%, respectively; synthetic recall was 50.34% and 51.60%.
- **Tables 2–4:** [Eval counts, B.Acc and AUROC](eval.csv) (fractions) and [historical B.Acc](historical.csv) (percentages). Both files contain 14 main configurations plus ForensicConcept (CLIP). The historical metric and source fields distinguish local scores from reported or derived values. Appendix G describes the historical protocols.
- **Table 5 and Appendix J:** [closed-source results](closed-source-bacc.csv), [open-weight models and MiniMax API comparison](metrics.csv) and [five-family paired comparisons](paired.csv). The two studies use different 1,000-photo samples. Scores are percentages; differences are percentage points. The VAE rows in these files refer to the second study's subset, not full Eval.
- **Figure 5:** [Flickr cohort summaries](flickr-dda-fpr.csv). These are aggregate DDA false-positive rates and confidence intervals, not individual predictions. The 2026 point uses the Eval subset with a 2,048-pixel long edge, not the mixed-resolution archive sample.
- **Cutoff:** join [Eval upload times](eval_uploads.csv) and [Val dates](../../FutureBench-Val/uploads.csv) by photo ID to the [Eval](../../FutureBench-Eval/manifest.jsonl) and [Val](../../FutureBench-Val/manifest.jsonl) manifests. All uploads postdate 2026-08-19 00:55:13 UTC. Upload dates are not capture dates or evidence of first publication.
