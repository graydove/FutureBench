# FutureBench-T2I and FutureBench-T2I-Aligned

[Download the 396 results](metrics.csv) · [Eval leaderboard and model settings](../) · [Protocol](../../PROTOCOL.md)

These tables cover all 22 configurations on the Eval leaderboard. **Raw** uses FutureBench-T2I (PNG) and **Aligned** uses FutureBench-T2I-Aligned (JPEG). Each generator is evaluated against the same 1,000 photographs within its study. The studies share 329 photographs and use different captioning procedures, so we report separate rankings.

Each row averages the per-generator metrics with equal weights. Tables are sorted by unrounded Aligned balanced accuracy, with alphabetical ordering for ties. B.Acc and AUROC are percentages. Δ is Aligned minus Raw B.Acc in percentage points, calculated before rounding. Expand the tables below each ranking to compare individual generators.

## Closed-source study

Two generators share the same 1,000 photographs from 232 accounts.

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC | Δ (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DEAR-c | 98.75 | 99.93 | 96.78 | 99.44 | -1.98 |
| Stay-Positive (Corvi+) | 99.35 | 99.97 | 95.78 | 99.15 | -3.58 |
| DEAR-r | 98.03 | 99.74 | 85.55 | 97.41 | -12.48 |
| PROBE (DINOv2) | 85.18 | 96.65 | 82.83 | 95.60 | -2.35 |
| DDA | 89.90 | 96.76 | 75.13 | 87.38 | -14.78 |
| RA-Det | 77.23 | 86.32 | 73.25 | 82.06 | -3.98 |
| ForensicConcept (DINOv3) | 76.85 | 88.04 | 69.63 | 77.41 | -7.23 |
| GAPL | 76.83 | 85.56 | 68.15 | 75.98 | -8.68 |
| Stay-Positive (Rajan+) | 73.98 | 98.92 | 67.33 | 97.43 | -6.65 |
| B-Free | 67.33 | 81.31 | 67.30 | 82.60 | -0.03 |
| AlignedForensics (Ours-Sync) | 72.20 | 95.36 | 63.53 | 94.51 | -8.68 |
| SICA (train) | 69.23 | 76.44 | 58.78 | 64.14 | -10.45 |
| DRCT (CLIP-L/14) | 61.55 | 68.78 | 55.63 | 58.96 | -5.93 |
| SimLBR (GenImage) | 55.48 | 57.28 | 55.05 | 56.46 | -0.43 |
| SDAIE-BC | 83.18 | 94.87 | 54.38 | 76.89 | -28.80 |
| OmniAID-DINO v2 | 52.35 | 62.06 | 52.53 | 63.27 | +0.18 |
| C2P-CLIP (GenImage) | 80.43 | 93.31 | 50.18 | 54.33 | -30.25 |
| DGS-Net | 75.95 | 92.03 | 50.10 | 43.61 | -25.85 |
| AIDE (SD v1.4) | 53.40 | 63.66 | 49.75 | 38.06 | -3.65 |
| LTD (UFD ProGAN) | 68.50 | 72.98 | 49.58 | 39.74 | -18.93 |
| FatFormer | 52.03 | 49.44 | 48.80 | 41.63 | -3.23 |
| PoundNet (ProGAN) | 48.55 | 43.52 | 48.48 | 43.49 | -0.08 |
| **Mean of 22** | 73.46 | 81.95 | 64.48 | 71.34 | -8.99 |

<details>
<summary>GPT-Image-2.6-Sunburst</summary>

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC | Δ (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DEAR-c | 99.10 | 99.99 | 97.65 | 99.79 | -1.45 |
| Stay-Positive (Corvi+) | 99.65 | 100.00 | 96.45 | 99.18 | -3.20 |
| DEAR-r | 99.20 | 99.96 | 82.75 | 98.32 | -16.45 |
| PROBE (DINOv2) | 92.95 | 98.64 | 94.30 | 98.86 | +1.35 |
| DDA | 92.10 | 97.74 | 78.95 | 88.92 | -13.15 |
| RA-Det | 94.25 | 99.99 | 85.00 | 90.76 | -9.25 |
| ForensicConcept (DINOv3) | 80.10 | 92.32 | 70.30 | 77.95 | -9.80 |
| GAPL | 89.45 | 98.50 | 77.10 | 85.62 | -12.35 |
| Stay-Positive (Rajan+) | 56.25 | 98.27 | 54.15 | 96.74 | -2.10 |
| B-Free | 61.00 | 73.62 | 65.75 | 80.23 | +4.75 |
| AlignedForensics (Ours-Sync) | 61.85 | 93.73 | 55.15 | 93.93 | -6.70 |
| SICA (train) | 75.60 | 83.51 | 61.90 | 68.54 | -13.70 |
| DRCT (CLIP-L/14) | 58.60 | 61.89 | 52.95 | 54.43 | -5.65 |
| SimLBR (GenImage) | 57.75 | 59.73 | 57.30 | 58.88 | -0.45 |
| SDAIE-BC | 98.40 | 99.78 | 54.05 | 72.95 | -44.35 |
| OmniAID-DINO v2 | 53.60 | 64.85 | 53.80 | 65.89 | +0.20 |
| C2P-CLIP (GenImage) | 81.25 | 96.73 | 48.00 | 51.88 | -33.25 |
| DGS-Net | 99.50 | 99.99 | 50.20 | 46.39 | -49.30 |
| AIDE (SD v1.4) | 54.55 | 66.72 | 49.75 | 41.03 | -4.80 |
| LTD (UFD ProGAN) | 88.35 | 97.06 | 50.75 | 53.00 | -37.60 |
| FatFormer | 52.10 | 46.95 | 48.35 | 36.81 | -3.75 |
| PoundNet (ProGAN) | 49.25 | 46.15 | 49.20 | 45.94 | -0.05 |

</details>

<details>
<summary>Nano-Banana-3</summary>

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC | Δ (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DEAR-c | 98.40 | 99.86 | 95.90 | 99.09 | -2.50 |
| Stay-Positive (Corvi+) | 99.05 | 99.94 | 95.10 | 99.13 | -3.95 |
| DEAR-r | 96.85 | 99.52 | 88.35 | 96.50 | -8.50 |
| PROBE (DINOv2) | 77.40 | 94.66 | 71.35 | 92.35 | -6.05 |
| DDA | 87.70 | 95.78 | 71.30 | 85.84 | -16.40 |
| RA-Det | 60.20 | 72.66 | 61.50 | 73.37 | +1.30 |
| ForensicConcept (DINOv3) | 73.60 | 83.77 | 68.95 | 76.88 | -4.65 |
| GAPL | 64.20 | 72.61 | 59.20 | 66.35 | -5.00 |
| Stay-Positive (Rajan+) | 91.70 | 99.57 | 80.50 | 98.13 | -11.20 |
| B-Free | 73.65 | 88.99 | 68.85 | 84.98 | -4.80 |
| AlignedForensics (Ours-Sync) | 82.55 | 96.99 | 71.90 | 95.09 | -10.65 |
| SICA (train) | 62.85 | 69.37 | 55.65 | 59.73 | -7.20 |
| DRCT (CLIP-L/14) | 64.50 | 75.66 | 58.30 | 63.48 | -6.20 |
| SimLBR (GenImage) | 53.20 | 54.84 | 52.80 | 54.05 | -0.40 |
| SDAIE-BC | 67.95 | 89.96 | 54.70 | 80.83 | -13.25 |
| OmniAID-DINO v2 | 51.10 | 59.27 | 51.25 | 60.65 | +0.15 |
| C2P-CLIP (GenImage) | 79.60 | 89.88 | 52.35 | 56.78 | -27.25 |
| DGS-Net | 52.40 | 84.06 | 50.00 | 40.83 | -2.40 |
| AIDE (SD v1.4) | 52.25 | 60.60 | 49.75 | 35.09 | -2.50 |
| LTD (UFD ProGAN) | 48.65 | 48.91 | 48.40 | 26.48 | -0.25 |
| FatFormer | 51.95 | 51.93 | 49.25 | 46.45 | -2.70 |
| PoundNet (ProGAN) | 47.85 | 40.90 | 47.75 | 41.04 | -0.10 |

</details>

## Open weights and API study

Six open-weight generators and the MiniMax-H3 API share 1,000 photographs from 379 accounts.

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC | Δ (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DEAR-c | 95.25 | 98.56 | 88.61 | 97.91 | -6.64 |
| Stay-Positive (Corvi+) | 95.15 | 99.69 | 79.30 | 97.37 | -15.85 |
| PROBE (DINOv2) | 79.57 | 91.68 | 78.17 | 90.05 | -1.40 |
| DEAR-r | 92.10 | 97.99 | 77.61 | 95.30 | -14.49 |
| GAPL | 87.71 | 95.44 | 76.73 | 84.00 | -10.99 |
| DDA | 89.21 | 96.01 | 76.21 | 87.59 | -13.01 |
| ForensicConcept (DINOv3) | 77.28 | 89.45 | 72.29 | 81.24 | -4.99 |
| SimLBR (GenImage) | 67.49 | 73.93 | 66.33 | 72.45 | -1.16 |
| OmniAID-DINO v2 | 61.94 | 82.26 | 65.96 | 84.86 | +4.02 |
| B-Free | 66.05 | 74.41 | 65.14 | 72.38 | -0.91 |
| RA-Det | 83.11 | 90.53 | 64.63 | 66.53 | -18.49 |
| AlignedForensics (Ours-Sync) | 68.88 | 89.00 | 59.01 | 88.32 | -9.87 |
| Stay-Positive (Rajan+) | 66.77 | 98.30 | 58.81 | 95.58 | -7.96 |
| SDAIE-BC | 97.79 | 99.63 | 56.62 | 69.61 | -41.17 |
| SICA (train) | 78.43 | 86.44 | 55.62 | 60.79 | -22.81 |
| AIDE (SD v1.4) | 87.47 | 95.50 | 52.54 | 61.77 | -34.94 |
| DGS-Net | 95.66 | 99.55 | 50.46 | 46.22 | -45.19 |
| LTD (UFD ProGAN) | 69.51 | 82.12 | 49.73 | 39.47 | -19.79 |
| DRCT (CLIP-L/14) | 54.79 | 58.64 | 49.68 | 50.55 | -5.11 |
| C2P-CLIP (GenImage) | 81.76 | 94.49 | 47.02 | 48.24 | -34.74 |
| PoundNet (ProGAN) | 47.06 | 32.28 | 46.91 | 31.18 | -0.15 |
| FatFormer | 49.46 | 45.08 | 46.11 | 28.80 | -3.36 |
| **Mean of 22** | 76.93 | 85.05 | 62.89 | 70.46 | -14.04 |

<details>
<summary>FLUX.1-dev</summary>

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC | Δ (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DEAR-c | 98.85 | 99.91 | 92.45 | 98.88 | -6.40 |
| Stay-Positive (Corvi+) | 96.60 | 99.84 | 71.55 | 97.71 | -25.05 |
| PROBE (DINOv2) | 58.25 | 78.92 | 54.00 | 72.68 | -4.25 |
| DEAR-r | 95.00 | 99.40 | 79.70 | 97.73 | -15.30 |
| GAPL | 87.75 | 94.87 | 78.40 | 85.74 | -9.35 |
| DDA | 89.45 | 96.22 | 76.75 | 88.36 | -12.70 |
| ForensicConcept (DINOv3) | 76.90 | 86.95 | 72.75 | 81.14 | -4.15 |
| SimLBR (GenImage) | 77.10 | 86.97 | 75.65 | 85.35 | -1.45 |
| OmniAID-DINO v2 | 68.30 | 87.05 | 70.30 | 88.06 | +2.00 |
| B-Free | 56.60 | 62.84 | 54.75 | 58.56 | -1.85 |
| RA-Det | 76.35 | 85.51 | 49.30 | 43.17 | -27.05 |
| AlignedForensics (Ours-Sync) | 61.80 | 93.25 | 51.60 | 92.61 | -10.20 |
| Stay-Positive (Rajan+) | 55.80 | 98.37 | 51.10 | 95.90 | -4.70 |
| SDAIE-BC | 97.90 | 99.78 | 64.15 | 83.31 | -33.75 |
| SICA (train) | 84.15 | 91.38 | 61.45 | 68.77 | -22.70 |
| AIDE (SD v1.4) | 87.35 | 95.20 | 56.15 | 75.87 | -31.20 |
| DGS-Net | 98.25 | 99.33 | 50.30 | 43.24 | -47.95 |
| LTD (UFD ProGAN) | 63.65 | 76.74 | 49.60 | 43.10 | -14.05 |
| DRCT (CLIP-L/14) | 57.90 | 62.41 | 54.20 | 56.45 | -3.70 |
| C2P-CLIP (GenImage) | 81.10 | 91.74 | 47.25 | 46.40 | -33.85 |
| PoundNet (ProGAN) | 46.45 | 26.75 | 46.35 | 25.75 | -0.10 |
| FatFormer | 48.05 | 41.51 | 45.45 | 23.46 | -2.60 |

</details>

<details>
<summary>FLUX.2-dev</summary>

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC | Δ (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DEAR-c | 98.85 | 99.91 | 70.55 | 94.92 | -28.30 |
| Stay-Positive (Corvi+) | 95.05 | 99.82 | 52.20 | 90.40 | -42.85 |
| PROBE (DINOv2) | 62.15 | 78.78 | 56.95 | 73.16 | -5.20 |
| DEAR-r | 95.40 | 99.54 | 58.35 | 89.51 | -37.05 |
| GAPL | 82.25 | 89.92 | 66.75 | 72.24 | -15.50 |
| DDA | 84.55 | 93.71 | 65.05 | 77.77 | -19.50 |
| ForensicConcept (DINOv3) | 71.75 | 82.18 | 63.05 | 69.31 | -8.70 |
| SimLBR (GenImage) | 70.55 | 78.13 | 69.65 | 76.51 | -0.90 |
| OmniAID-DINO v2 | 58.95 | 81.71 | 64.45 | 86.23 | +5.50 |
| B-Free | 57.00 | 62.47 | 53.85 | 54.16 | -3.15 |
| RA-Det | 79.30 | 87.27 | 60.55 | 61.81 | -18.75 |
| AlignedForensics (Ours-Sync) | 62.25 | 90.55 | 50.35 | 82.23 | -11.90 |
| Stay-Positive (Rajan+) | 54.90 | 97.93 | 50.00 | 90.44 | -4.90 |
| SDAIE-BC | 96.00 | 98.90 | 54.55 | 63.65 | -41.45 |
| SICA (train) | 81.85 | 89.57 | 55.50 | 60.23 | -26.35 |
| AIDE (SD v1.4) | 83.25 | 93.86 | 51.70 | 63.47 | -31.55 |
| DGS-Net | 93.20 | 99.46 | 50.05 | 40.77 | -43.15 |
| LTD (UFD ProGAN) | 54.55 | 70.95 | 48.45 | 29.76 | -6.10 |
| DRCT (CLIP-L/14) | 41.70 | 38.38 | 42.35 | 39.00 | +0.65 |
| C2P-CLIP (GenImage) | 81.90 | 93.23 | 45.40 | 45.66 | -36.50 |
| PoundNet (ProGAN) | 47.15 | 33.75 | 46.85 | 32.47 | -0.30 |
| FatFormer | 48.50 | 47.72 | 45.65 | 30.35 | -2.85 |

</details>

<details>
<summary>SD3.5-Large</summary>

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC | Δ (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DEAR-c | 99.20 | 100.00 | 97.85 | 99.78 | -1.35 |
| Stay-Positive (Corvi+) | 99.80 | 100.00 | 96.25 | 99.76 | -3.55 |
| PROBE (DINOv2) | 98.55 | 99.92 | 97.70 | 99.73 | -0.85 |
| DEAR-r | 99.65 | 100.00 | 94.60 | 99.38 | -5.05 |
| GAPL | 91.00 | 99.13 | 82.30 | 89.94 | -8.70 |
| DDA | 96.25 | 99.50 | 88.70 | 95.46 | -7.55 |
| ForensicConcept (DINOv3) | 81.15 | 96.24 | 77.55 | 89.32 | -3.60 |
| SimLBR (GenImage) | 73.50 | 81.77 | 72.40 | 80.46 | -1.10 |
| OmniAID-DINO v2 | 71.40 | 92.06 | 78.60 | 94.40 | +7.20 |
| B-Free | 95.00 | 98.96 | 92.25 | 97.57 | -2.75 |
| RA-Det | 70.60 | 79.81 | 56.70 | 59.73 | -13.90 |
| AlignedForensics (Ours-Sync) | 96.75 | 99.57 | 77.85 | 98.60 | -18.90 |
| Stay-Positive (Rajan+) | 94.85 | 99.93 | 75.70 | 98.83 | -19.15 |
| SDAIE-BC | 98.70 | 99.99 | 53.40 | 68.13 | -45.30 |
| SICA (train) | 76.45 | 84.48 | 50.75 | 52.40 | -25.70 |
| AIDE (SD v1.4) | 92.55 | 97.38 | 51.65 | 57.63 | -40.90 |
| DGS-Net | 99.55 | 99.96 | 50.05 | 51.40 | -49.50 |
| LTD (UFD ProGAN) | 68.30 | 86.82 | 48.25 | 37.29 | -20.05 |
| DRCT (CLIP-L/14) | 56.60 | 61.53 | 49.25 | 49.58 | -7.35 |
| C2P-CLIP (GenImage) | 81.90 | 95.90 | 44.30 | 46.52 | -37.60 |
| PoundNet (ProGAN) | 47.20 | 32.02 | 47.15 | 31.01 | -0.05 |
| FatFormer | 51.90 | 54.74 | 46.80 | 33.61 | -5.10 |

</details>

<details>
<summary>Qwen-Image-2.1</summary>

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC | Δ (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DEAR-c | 99.20 | 100.00 | 98.70 | 99.89 | -0.50 |
| Stay-Positive (Corvi+) | 99.65 | 100.00 | 93.55 | 99.27 | -6.10 |
| PROBE (DINOv2) | 71.70 | 91.68 | 73.90 | 92.85 | +2.20 |
| DEAR-r | 97.30 | 99.77 | 87.85 | 99.14 | -9.45 |
| GAPL | 89.10 | 96.91 | 80.60 | 88.28 | -8.50 |
| DDA | 90.50 | 97.04 | 80.25 | 91.33 | -10.25 |
| ForensicConcept (DINOv3) | 80.30 | 94.54 | 78.25 | 89.91 | -2.05 |
| SimLBR (GenImage) | 62.20 | 66.76 | 60.35 | 64.70 | -1.85 |
| OmniAID-DINO v2 | 57.20 | 81.20 | 60.80 | 84.63 | +3.60 |
| B-Free | 61.05 | 71.76 | 63.25 | 75.38 | +2.20 |
| RA-Det | 94.30 | 99.64 | 80.45 | 85.42 | -13.85 |
| AlignedForensics (Ours-Sync) | 57.90 | 88.93 | 50.40 | 89.58 | -7.50 |
| Stay-Positive (Rajan+) | 58.10 | 98.55 | 54.55 | 97.17 | -3.55 |
| SDAIE-BC | 97.45 | 99.38 | 57.05 | 70.11 | -40.40 |
| SICA (train) | 79.00 | 88.10 | 57.20 | 63.99 | -21.80 |
| AIDE (SD v1.4) | 84.65 | 95.40 | 54.20 | 72.42 | -30.45 |
| DGS-Net | 99.95 | 100.00 | 51.10 | 68.74 | -48.85 |
| LTD (UFD ProGAN) | 95.45 | 98.92 | 53.35 | 63.08 | -42.10 |
| DRCT (CLIP-L/14) | 64.75 | 76.30 | 57.90 | 64.05 | -6.85 |
| C2P-CLIP (GenImage) | 82.25 | 95.72 | 45.80 | 47.47 | -36.45 |
| PoundNet (ProGAN) | 47.90 | 40.23 | 47.65 | 38.39 | -0.25 |
| FatFormer | 53.80 | 56.73 | 47.50 | 37.36 | -6.30 |

</details>

<details>
<summary>Ming-Image-0.2-Design</summary>

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC | Δ (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DEAR-c | 99.20 | 100.00 | 99.15 | 99.99 | -0.05 |
| Stay-Positive (Corvi+) | 99.80 | 100.00 | 98.95 | 99.92 | -0.85 |
| PROBE (DINOv2) | 86.30 | 96.71 | 85.70 | 96.72 | -0.60 |
| DEAR-r | 99.70 | 100.00 | 98.85 | 99.96 | -0.85 |
| GAPL | 89.35 | 97.78 | 83.80 | 91.28 | -5.55 |
| DDA | 91.65 | 97.71 | 77.15 | 89.02 | -14.50 |
| ForensicConcept (DINOv3) | 80.60 | 96.09 | 77.50 | 89.39 | -3.10 |
| SimLBR (GenImage) | 68.45 | 75.34 | 67.10 | 73.69 | -1.35 |
| OmniAID-DINO v2 | 62.65 | 85.95 | 65.80 | 89.35 | +3.15 |
| B-Free | 60.85 | 69.90 | 62.10 | 72.22 | +1.25 |
| RA-Det | 94.65 | 99.76 | 84.45 | 89.55 | -10.20 |
| AlignedForensics (Ours-Sync) | 97.15 | 99.86 | 82.65 | 99.45 | -14.50 |
| Stay-Positive (Rajan+) | 97.40 | 99.98 | 79.55 | 99.63 | -17.85 |
| SDAIE-BC | 98.35 | 99.72 | 64.85 | 84.05 | -33.50 |
| SICA (train) | 85.55 | 92.72 | 58.40 | 66.13 | -27.15 |
| AIDE (SD v1.4) | 87.55 | 94.69 | 53.50 | 63.99 | -34.05 |
| DGS-Net | 99.95 | 100.00 | 51.35 | 52.08 | -48.60 |
| LTD (UFD ProGAN) | 93.25 | 98.38 | 51.50 | 48.28 | -41.75 |
| DRCT (CLIP-L/14) | 62.55 | 70.96 | 58.00 | 61.61 | -4.55 |
| C2P-CLIP (GenImage) | 82.25 | 96.45 | 58.50 | 63.80 | -23.75 |
| PoundNet (ProGAN) | 46.80 | 27.69 | 46.65 | 26.31 | -0.15 |
| FatFormer | 48.10 | 38.83 | 45.70 | 23.58 | -2.40 |

</details>

<details>
<summary>flux-3-image-klein</summary>

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC | Δ (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DEAR-c | 99.05 | 99.97 | 93.25 | 98.99 | -5.80 |
| Stay-Positive (Corvi+) | 99.50 | 99.97 | 78.60 | 98.94 | -20.90 |
| PROBE (DINOv2) | 91.65 | 98.51 | 89.95 | 97.81 | -1.70 |
| DEAR-r | 96.55 | 99.80 | 70.85 | 95.81 | -25.70 |
| GAPL | 86.85 | 94.23 | 67.80 | 75.33 | -19.05 |
| DDA | 91.65 | 97.38 | 71.05 | 85.05 | -20.60 |
| ForensicConcept (DINOv3) | 73.85 | 84.71 | 61.45 | 66.35 | -12.40 |
| SimLBR (GenImage) | 70.10 | 78.09 | 69.10 | 76.65 | -1.00 |
| OmniAID-DINO v2 | 62.50 | 88.67 | 69.10 | 92.29 | +6.60 |
| B-Free | 60.85 | 68.43 | 57.35 | 61.37 | -3.50 |
| RA-Det | 82.60 | 89.65 | 65.85 | 68.61 | -16.75 |
| AlignedForensics (Ours-Sync) | 56.15 | 87.92 | 50.10 | 81.28 | -6.05 |
| Stay-Positive (Rajan+) | 55.85 | 99.04 | 50.50 | 96.09 | -5.35 |
| SDAIE-BC | 97.60 | 99.66 | 53.10 | 61.00 | -44.50 |
| SICA (train) | 74.60 | 82.78 | 50.65 | 51.57 | -23.95 |
| AIDE (SD v1.4) | 89.60 | 96.37 | 49.60 | 41.74 | -40.00 |
| DGS-Net | 78.95 | 98.09 | 49.95 | 21.91 | -29.00 |
| LTD (UFD ProGAN) | 50.35 | 66.54 | 48.25 | 19.81 | -2.10 |
| DRCT (CLIP-L/14) | 41.10 | 37.25 | 34.40 | 29.45 | -6.70 |
| C2P-CLIP (GenImage) | 82.25 | 94.88 | 41.00 | 40.24 | -41.25 |
| PoundNet (ProGAN) | 46.95 | 29.87 | 46.80 | 28.94 | -0.15 |
| FatFormer | 48.70 | 40.50 | 45.85 | 25.82 | -2.85 |

</details>

<details>
<summary>MiniMax-H3-Image</summary>

| Detector | Raw B.Acc | Raw AUROC | Aligned B.Acc | Aligned AUROC | Δ (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DEAR-c | 72.40 | 90.15 | 68.30 | 92.89 | -4.10 |
| Stay-Positive (Corvi+) | 75.65 | 98.20 | 64.00 | 95.55 | -11.65 |
| PROBE (DINOv2) | 88.40 | 97.26 | 89.00 | 97.42 | +0.60 |
| DEAR-r | 61.10 | 87.38 | 53.10 | 85.59 | -8.00 |
| GAPL | 87.70 | 95.21 | 77.45 | 85.18 | -10.25 |
| DDA | 80.45 | 90.49 | 74.50 | 86.16 | -5.95 |
| ForensicConcept (DINOv3) | 76.40 | 85.47 | 75.50 | 83.27 | -0.90 |
| SimLBR (GenImage) | 50.50 | 50.47 | 50.05 | 49.82 | -0.45 |
| OmniAID-DINO v2 | 52.60 | 59.19 | 52.70 | 59.08 | +0.10 |
| B-Free | 71.00 | 86.55 | 72.40 | 87.43 | +1.40 |
| RA-Det | 84.00 | 92.10 | 55.10 | 57.40 | -28.90 |
| AlignedForensics (Ours-Sync) | 50.15 | 62.96 | 50.10 | 74.46 | -0.05 |
| Stay-Positive (Rajan+) | 50.50 | 94.27 | 50.25 | 90.99 | -0.25 |
| SDAIE-BC | 98.55 | 99.98 | 49.25 | 57.01 | -49.30 |
| SICA (train) | 67.40 | 76.03 | 55.40 | 62.46 | -12.00 |
| AIDE (SD v1.4) | 87.35 | 95.62 | 50.95 | 57.25 | -36.40 |
| DGS-Net | 99.75 | 100.00 | 50.45 | 45.42 | -49.30 |
| LTD (UFD ProGAN) | 61.05 | 76.52 | 48.70 | 35.00 | -12.35 |
| DRCT (CLIP-L/14) | 58.95 | 63.63 | 51.65 | 53.68 | -7.30 |
| C2P-CLIP (GenImage) | 80.65 | 93.53 | 46.90 | 47.62 | -33.75 |
| PoundNet (ProGAN) | 47.00 | 35.67 | 46.95 | 35.40 | -0.05 |
| FatFormer | 47.20 | 35.56 | 45.80 | 27.45 | -1.40 |

</details>

## How the results were computed

- The [CSV](metrics.csv) uses the exact generator directory names. Each row compares 1,000 generated images with 1,000 real images. A synthetic score of at least 0.5 predicts synthetic. Real recall is TN / 1,000 and synthetic recall is TP / 1,000. Balanced accuracy is the mean of those recalls. All CSV metrics are fractions.
- The original 14 configurations use the archived T2I predictions. We checked the input hashes and reproduced the published [closed-source counts](../../paper/v6.3.3/closed-source-bacc.csv) and [second-study T2I metrics](../../paper/v6.3.3/metrics.csv). We also calculated the previously unreported closed-source AUROCs. Both studies use archived synthetic scores for these 14 configurations to preserve the published convention. Where logits were available, reranking with them changed five AUROCs by at most 0.000001 on the 0–1 scale.
- The eight additional configurations use the same [weights, preprocessing and batch sizes as Eval](../#additional-checkpoints). Each scored both views after reproducing all 64 of its previous decisions on a separate sample from FutureBench-Val. We used the synthetic logit or class-1 minus class-0 logit for AUROC. All AUROCs are per generator, with half credit for ties.
- For each 1,000-image group in manifest order, LTD resets the PyTorch seed to 0. RA-Det uses seeds 20261229 and 20261230 for the two consecutive 500-image blocks. DGS-Net seeds its patch shuffle with 100 plus the numeric photo ID. These choices pair the random draws across views. Each configuration has one run per view. No threshold was tuned on these images.

These expanded leaderboards are separate from the 14-configuration averages in the paper.
