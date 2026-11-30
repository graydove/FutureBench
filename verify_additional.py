"""Verify published aggregate detector results and their result files."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = ("val_mscoco_sd14", "val_post_2026-08-19_sd14")


def main():
    with (ROOT / "additional_detector_results.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    dat = {(r["detector"], r["split"]): r for r in rows}
    names = {key[0] for key in dat}
    assert len(dat) == len(rows) == 2 * len(names) and names
    readme = (ROOT / "README.md").read_text()
    detail = (ROOT / "RESULTS_ADDITIONAL_DETECTORS.md").read_text()
    homepage = readme.split("## Additional Task-Trained Detectors", 1)[1].split("## References", 1)[0]
    for method in names:
        provenance = []
        for split in SPLITS:
            r = dat[method, split]
            p = f"runs/additional-detectors/{method}/{split}.json"
            assert p in homepage and p in detail
            d = json.loads((ROOT / p).read_text())
            assert d["detector"] == method and d["split"] == split and d["count"] == 10000
            assert d["threshold"] == 0.5 and d["test_calibration"] is False
            (tn, fp), (fn, tp) = d["confusion_rows_true_cols_pred_real_fake"]
            assert tn + fp == tp + fn == 5000 and d["correct"] == tn + tp
            assert (d["accuracy"], d["real_recall"], d["fake_recall"]) == (
                (tn + tp)/10000, tn/5000, tp/5000
            )
            assert isinstance(d["auroc"], float) and math.isfinite(d["auroc"]) and 0 <= d["auroc"] <= 1
            assert len(d["prediction_sha256"]) == 64
            sha = json.loads((ROOT / split / "summary.json").read_text())["verification"]["manifest_sha256"]
            assert d["dataset_manifest_sha256"] == r["dataset_manifest_sha256"] == sha
            for key in ("accuracy", "auroc", "real_recall", "fake_recall"):
                assert float(r[key]) == d[key]
            assert d["reference_url"] in readme and d["reference_url"] == r["reference_url"]
            provenance.append(d["assets"])
        assert provenance[0] == provenance[1]
    print(f"Verified {len(rows)} aggregate results for {len(names)} additional configurations.")


if __name__ == "__main__":
    main()
