"""Verify published aggregate detector results and their result files."""
import csv
import json
import math
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = ("val_mscoco_sd14", "val_post_2026-08-19_sd14")


def main():
    with (ROOT / "additional_detector_results.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    dat = {(r["detector"], r["split"]): r for r in rows}
    names = {key[0] for key in dat}
    assert len(dat) == len(rows) == 2 * len(names) and names
    release = json.loads((ROOT / "provenance/additional_detector_releases.json").read_text())
    venues = release["venues"]
    ordered = release["detectors"]
    sequence = [d["detector"] for d in ordered]
    assert len(sequence) == len(names) and set(sequence) == names
    assert list(dat) == [(method, split) for method in sequence for split in SPLITS]
    months = [venues[d["venue"]]["month"] for d in ordered]
    assert months == sorted(months)
    for v in venues.values():
        assert re.fullmatch(r"\d{4}-\d{2}", v["month"])
        date.fromisoformat(v["month"] + "-01")
        assert v["source"].startswith("https://")
    readme = (ROOT / "README.md").read_text()
    detail = (ROOT / "RESULTS_ADDITIONAL_DETECTORS.md").read_text()
    homepage = readme.split("## Additional Task-Trained Detectors", 1)[1].split("## References", 1)[0]
    tables = [[line for line in md.splitlines() if line.startswith("| `")] for md in (homepage, detail)]
    for table in tables:
        assert len(table) == len(ordered)
    for i, info in enumerate(ordered):
        method = info["detector"]
        day, source = (info["weights_upload_date_utc"], info["weights_date_evidence"])
        link_day, link_source = (info["download_link_commit_date_utc"], info["download_link_evidence"])
        announced, announcement = (info["announced_weights_month"], info["announcement_evidence"])
        archived, archive = (info["download_links_archived_date_utc"], info["download_links_archive"])
        assert (day is None) == (source is None)
        assert (link_day is None) == (link_source is None)
        assert (announced is None) == (announcement is None)
        assert (archived is None) == (archive is None)
        assert sum(x is not None for x in (day, link_day, announced)) <= 1
        if day is not None:
            assert date.fromisoformat(day).isoformat() == day and source.startswith("https://")
        if link_day is not None:
            assert date.fromisoformat(link_day).isoformat() == link_day and link_source.startswith("https://")
        if announced is not None:
            assert re.fullmatch(r"\d{4}-\d{2}", announced)
            date.fromisoformat(announced + "-01")
            assert announcement == "RESULTS_ADDITIONAL_DETECTORS.md#mirror-weight-release-evidence"
            assert "\n### MIRROR weight release evidence\n" in detail
        if archived is not None:
            assert day is None and date.fromisoformat(archived).isoformat() == archived
            assert archive.startswith("https://web.archive.org/")
        anchor = info["reference_anchor"]
        assert f'<a name="{anchor}"></a>' in readme
        home_row, detail_row = (t[i] for t in tables)
        for row in (home_row, detail_row):
            assert f"#{anchor})" in row and f"· {months[i]}" in row
            if day is not None:
                assert f"[{day}]({source})" in row
            elif announced is not None:
                assert f"[{announced} (author announcement)]({announcement}); upload day unverified" in row
            else:
                assert "| Not verified" in row
            if link_day is not None:
                assert f"[download link dated {link_day}]({link_source})" in row
            if archived is not None:
                assert f"[Download links archived {archived}]({archive})" in row
        provenance = []
        for split in SPLITS:
            r = dat[method, split]
            p = f"runs/additional-detectors/{method}/{split}.json"
            assert p in home_row and p in detail_row
            d = json.loads((ROOT / p).read_text())
            assert d["detector"] == method and d["split"] == split and d["count"] == 10000
            assert d["threshold"] == 0.5 and d["test_calibration"] is False
            assert d["display_name"] == r["display_name"]
            assert f"`{d['display_name']}`" in home_row and f"`{d['display_name']}`" in detail_row
            assert d["weights_upload_date_utc"] == (r["weights_upload_date_utc"] or None) == day
            assert d["weights_date_evidence"] == source
            (tn, fp), (fn, tp) = d["confusion_rows_true_cols_pred_real_fake"]
            assert tn + fp == tp + fn == 5000 and d["correct"] == tn + tp
            assert int(r["count"]) == d["count"] and int(r["correct"]) == d["correct"]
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
