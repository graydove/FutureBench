"""Verify this image-free release with Python 3.11+ and the standard library."""
import csv
import hashlib
import itertools
import json
import math
import re
import struct
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FLICKR = "val_post_2026-08-19_sd14"
COCO = "val_mscoco_sd14"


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

    dates_release = load("provenance/detector_release_dates.json")
    assert len(dates_release) == 14 and dates_release["HybridDet"]["date_utc"] == "2026-05-21"
    assert all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", d["date_utc"]) for d in dates_release.values())
    found = {}
    for f in path("runs/val-flickr-13/results").glob("*.json"):
        d = json.loads(f.read_text())
        assert d["method"] in {"1nn", "prompt"}
        found[d["model"], d["method"], d["split"]] = d
    assert len(found) == 26
    for split, folder in [(COCO, "mscoco"), (FLICKR, "flickr")]:
        fitted = path(f"runs/linear-val-{folder}/results")
        linear = set()
        for f in fitted.glob("*.json"):
            d = json.loads(f.read_text())
            assert d["method"] == "Linear" and d["split"] == split
            assert d["original_train_images"] == 236574 and d["original_epochs"] == 1
            assert d["original_lrs"] == [0.0001] and d["jpeg_reencode"] is False
            found[d["model"], d["method"], d["split"]] = d
            linear.add(d["model"])
        assert linear == set(dates_release) - {"HybridDet"}

        h = load(f"runs/hybriddet-val-{folder}/metrics.json")
        assert h["split"] == split and h["method"] == "HybridDet"
        samples = list(itertools.chain.from_iterable(jsonl(p) for p in h["prediction_files"]))
        labels = {f"{split}/{r[k]}": y for r in maps[split].values()
                  for y, k in enumerate(("real_path", "fake_path"))}
        assert len(samples) == 10000 and {r["path"] for r in samples} == set(labels)
        assert sum(r["label"] == r["pred"] for r in samples) == h["correct"]
        m = [[0, 0], [0, 0]]
        artifact_counts = [0, 0]
        min_artifact = struct.unpack("f", struct.pack("f", h["artifact_min"]))[0]
        for r in samples:
            expected_route = r["artifact"] >= min_artifact and r["representation"] < h["representation_below"]
            assert r["use_artifact"] == expected_route
            assert r["score"] == r["artifact" if expected_route else "representation"]
            assert r["label"] == labels[r["path"]] and r["pred"] == int(r["score"] >= h["threshold"])
            m[r["label"]][r["pred"]] += 1
            artifact_counts[r["label"]] += int(expected_route)
        assert m == h["confusion_rows_true_cols_pred_real_fake"]
        assert artifact_counts == [h["artifact_route_count"]["real"], h["artifact_route_count"]["fake"]]
        assert math.isclose(rank_auc(samples), h["auroc"], abs_tol=1e-12)
        found[h["model"], h["method"], h["split"]] = h

    assert len(found) == 54
    with path("results.csv").open(newline="") as f:
        report = list(csv.DictReader(f))
    keys = {(row["model"], row["method"], row["split"]) for row in report}
    assert len(report) == len(keys) == 54 and keys == set(found)
    for row in report:
        d = found[row["model"], row["method"], row["split"]]
        assert d["dataset_manifest_sha256"] == row["dataset_manifest_sha256"] == hashes[row["split"]]
        assert row["weights_release_date_utc"] == dates_release[row["model"]]["date_utc"]
        matrix(d)
        assert int(row["count"]) == d["count"] and int(row["correct"]) == d["correct"]
        for k in ("accuracy", "real_recall", "fake_recall"):
            assert float(row[k]) == d[k]
    for model in set(dates_release) - {"HybridDet"}:
        assert found[model, "Linear", COCO]["checkpoint_sha256"] == found[model, "Linear", FLICKR]["checkpoint_sha256"]
    readme = path("README.md").read_text()
    assert readme.startswith("# FutureBench: Benchmarking and Improving Temporal Generalization in AI-Generated Image Detection\n")
    visible = re.sub(r"<!--.*?-->", "", readme, flags=re.DOTALL)
    assert "## Results at a glance" not in visible
    assert re.search(r"<!--\s*## Results at a glance\b.*?-->", readme, re.DOTALL)
    section, frozen_section = visible.split("## FutureBench\n", 1)[1].split("### Frozen VFM baselines\n", 1)
    frozen_section = frozen_section.split("### Possible MSCOCO validation overlap\n", 1)[0]
    refs = visible.split("## References\n", 1)[1]
    anchors = set(re.findall(r'<a name="(ref-[a-z0-9-]+)"></a>', refs))
    assert len(anchors) >= 11
    assert "Flickr Correct" not in section and "| Reference |" not in section
    names = re.findall(r"^\| `([^`]+)`", section, re.MULTILINE)
    assert len(names) == len(set(names)) == 14 and names[-1] == "HybridDet"
    assert set(names) == set(dates_release)
    ordered_dates = [dates_release[n]["date_utc"] for n in names[:-1]]
    assert ordered_dates == sorted(ordered_dates)
    referenced = set()
    for model, release in dates_release.items():
        method = "HybridDet" if model == "HybridDet" else "Linear"
        rows = [r for r in section.splitlines() if r.startswith(f"| `{model}`")]
        assert len(rows) == 1 and release["date_utc"] in rows[0]
        assert " + Linear |" in rows[0] if model != "HybridDet" else " + Linear |" not in rows[0]
        links = re.findall(r"\(#(ref-[a-z0-9-]+)\)", rows[0])
        assert len(links) == 1 and links[0] in anchors
        assert rows[0].split("|")[1].strip().startswith(f"`{model}`[\\[")
        referenced.add(links[0])
        for split in (COCO, FLICKR):
            assert f"{found[model, method, split]['accuracy']:.2%}" in rows[0]
    assert len(referenced) == 11 and referenced <= anchors

    frozen_rows = [
        [cell.strip() for cell in line.split("|")[1:-1]]
        for line in frozen_section.splitlines()
        if line.startswith("| `")
    ]
    assert [row[0] for row in frozen_rows] == [f"`{model}`" for model in names[:-1]]
    for model, row in zip(names[:-1], frozen_rows, strict=True):
        method, = (m for m in ("prompt", "1nn") if (model, m, COCO) in found)
        label = "Text zero-shot" if method == "prompt" else "Frozen 1-NN"
        cells = [f"`{model}`", label]
        for split in (COCO, FLICKR):
            result = found[model, method, split]
            link = f"runs/val-flickr-13/results/{model}__{split}.json"
            cells.extend([
                f"[{result['accuracy']:.2%}]({link})",
                f"{result['real_recall']:.2%}",
                f"{result['fake_recall']:.2%}",
            ])
        gap = (found[model, method, FLICKR]["correct"] - found[model, method, COCO]["correct"]) / 100
        assert row == cells + [f"{gap:+.2f}"], row

    for p in (*ROOT.glob("*.md"), path("provenance/detector_release_dates.json")):
        assert not re.search(r"[\u3400-\u9fff]", p.read_text()), p
    print("Verified: 14 dated detectors, 11 linked references, 54 results, 13 homepage frozen rows, "
          "20,000 HybridDet scores, 5,000 Flickr timestamps.")


if __name__ == "__main__":
    main()
