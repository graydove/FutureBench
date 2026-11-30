"""Verify this image-free release with Python 3.11+ and the standard library."""
import csv
import hashlib
import itertools
import json
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FLICKR = "val_post_2026-08-19_sd14"
COCO = "val_mscoco_sd14"
HYBRID = "runs/hybriddet-val-flickr"


def path(name):
    return ROOT / name


def load(name):
    return json.loads(path(name).read_text())


def jsonl(name):
    return [json.loads(l) for l in path(name).read_bytes().splitlines()]


def digest(name):
    return hashlib.sha256(path(name).read_bytes()).hexdigest()


def matrix(d):
    a, b = d["confusion_rows_true_cols_pred_real_fake"]
    assert [sum(a), sum(b)] == [5000, 5000]
    assert d["count"] == 10000 and d["correct"] == a[0] + b[1]
    assert (d["accuracy"], d["real_recall"], d["fake_recall"]) == (
        d["correct"] / 10000, a[0] / 5000, b[1] / 5000
    )


def rank_auc(rows):
    positives = negatives = wins = 0
    for _, items in itertools.groupby(sorted(rows, key=lambda r: r["score"]), key=lambda r: r["score"]):
        labels = [r["label"] for r in items]
        p, n = labels.count(1), labels.count(0)
        wins += p * (negatives + n / 2)
        positives += p
        negatives += n
    return wins / (positives * negatives)


def main():
    for line in path("checksums.sha256").read_text().splitlines():
        sha, file = line.split("  ", 1)
        assert digest(file) == sha, file
    maps, hashes = {}, {}
    for split in (COCO, FLICKR):
        meta = load(f"{split}/summary.json")["verification"]
        hashes[split] = digest(f"{split}/manifest.jsonl")
        assert hashes[split] == meta["manifest_sha256"]
        manifests = jsonl(f"{split}/manifest.jsonl")
        maps[split] = {r["id"]: r for r in manifests}
        assert len(manifests) == len(maps[split]) == meta["pair_count"] == 5000
    assert load(f"{COCO}/summary.json")["verification"]["recipe_id"] == load(
        f"{FLICKR}/summary.json")["verification"]["recipe_id"]

    time = load("provenance/timeline_audit.json")
    assert time["latest_weights_release_utc"] == "2026-08-19T00:55:13Z"
    cutoff = datetime.fromisoformat(time["latest_weights_release_utc"])
    assert datetime.fromisoformat(time["conservative_earliest_capture_bound_utc"]) > cutoff
    with path("provenance/flickr_sample_dates.csv").open(newline="") as f:
        dates = list(csv.DictReader(f))
    assert len(dates) == 5000 and {r["id"] for r in dates} == set(maps[FLICKR])
    for r in dates:
        m = maps[FLICKR][r["id"]]
        assert r["capture_date_local"] == m["capture_date"] >= "2026-08-20"
        assert r["flickr_uploaded_utc"] == m["upload_datetime_utc"]
        for stamp in (r["flickr_uploaded_utc"], r["fake_generated_utc"]):
            assert datetime.fromisoformat(stamp) > cutoff
        assert r["fake_publication_date"] == ""
    assert min(r["flickr_uploaded_utc"] for r in dates) == time["earliest_verified_flickr_upload_utc"]
    assert min(r["fake_generated_utc"] for r in dates) == time["earliest_recorded_fake_generation_utc"]
    assert time["earliest_fake_publication_day_utc"] is None

    found = {}
    for f in path("runs/val-flickr-13/results").glob("*.json"):
        d = json.loads(f.read_text())
        assert d["method"] in {"1nn", "prompt"}
        found[d["model"], d["method"], d["split"]] = d
    for f in path("runs/linear-val-flickr/results").glob("*.json"):
        d = json.loads(f.read_text())
        assert d["method"] == "Linear" and d["split"] == FLICKR
        found[d["model"], d["method"], d["split"]] = d
    assert sum(d["method"] in {"1nn", "prompt"} for d in found.values()) == 26
    assert sum(d["method"] == "Linear" for d in found.values()) == 13

    h = load(f"{HYBRID}/metrics.json")
    samples = jsonl(f"{HYBRID}/predictions-0.jsonl") + jsonl(f"{HYBRID}/predictions-1.jsonl")
    labels = {f"{FLICKR}/{r[k]}": y for r in maps[FLICKR].values()
              for y, k in enumerate(("real_path", "fake_path"))}
    assert len(samples) == 10000 and {r["path"] for r in samples} == set(labels)
    assert sum(r["label"] == r["pred"] for r in samples) == h["correct"] == 9729
    assert all(r["label"] == labels[r["path"]] and r["pred"] == int(r["score"] >= 0.5) for r in samples)
    assert math.isclose(rank_auc(samples), h["auroc"], abs_tol=1e-12)
    found[h["model"], h["method"], h["split"]] = h

    assert len(found) == 40
    with path("results.csv").open(newline="") as f:
        report = list(csv.DictReader(f))
    assert len(report) == 40
    for row in report:
        d = found[row["model"], row["method"], row["split"]]
        assert d["dataset_manifest_sha256"] == row["dataset_manifest_sha256"] == hashes[row["split"]]
        matrix(d)
        assert int(row["count"]) == d["count"] and int(row["correct"]) == d["correct"]
        for k in ("accuracy", "real_recall", "fake_recall"):
            assert float(row[k]) == d[k]
    print("Verified: 2 paired dataset manifests, 5,000 Flickr timestamps, 40 result rows, 10,000 HybridDet scores.")


if __name__ == "__main__":
    main()
