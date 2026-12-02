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
from statistics import mean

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


EVAL_RANK_CAPTION = (
    "Within each metric column, **bold** marks the highest value and <ins>underlining</ins> "
    "marks the second-highest distinct value. Ties share the same rank."
)


def highlight_eval_rows(rows):
    values = [[float(score.removesuffix("%")) for score in row[2:]] for row in rows]
    styles = [
        dict(zip(sorted(set(column), reverse=True), ("**{}**", "<ins>{}</ins>")))
        for column in zip(*values, strict=True)
    ]
    return [
        row[:2] + [
            style.get(value, "{}").format(score)
            for score, value, style in zip(row[2:], scores, styles, strict=True)
        ]
        for row, scores in zip(rows, values, strict=True)
    ]


def verify_moevie_eval(run, sha256_pattern):
    assets = run["assets"]
    assert set(assets) == {
        "checkpoint", "backbone", "model_config", "training_contract",
        "backbone_adapter", "linear_forward", "historical_loader",
    }
    assert all(re.fullmatch(sha256_pattern, asset["sha256"]) for asset in assets.values())
    assert assets["backbone"]["sha256"] == "43ed30ed9e53c981a5a67157e0b34a1449ed70912a143fec3f8ac28d0e1d328c"
    assert run["backbone_revision"] == "9c5a613df3855620dd3ac9c1eeef3de65962d90a"
    assert re.fullmatch(r"[a-f0-9]{40}", run["source_revision"])
    assert run["precision"] == "BF16 backbone / FP32 head"
    assert run["autocast_dtype"] == "bf16" and run["tf32"] is False
    assert run["score_transform"] == "sigmoid_fp64" and run["test_calibration"] is False
    for shard in run["shards"]:
        assert shard["native_adapter_parity"] is True and 0 <= shard["parity_max_abs_difference"] <= 1e-3
        assert 0 <= shard["repeat_forward_max_abs_difference"] <= 1e-3
        assert shard["strict_tensor_coverage"] is True and shard["checkpoint_tensors"] == 2
    for split in ("mscoco", "flickr"):
        val = load(f"runs/linear-val-{split}/results/MoEViE-H14-448.json")
        assert assets["checkpoint"]["sha256"] == val["checkpoint_sha256"]
        assert run["logit_threshold"] == val["logit_threshold"] == 0.0
        assert run["backbone_dtype"] == val["model_dtype"] == "bf16"
        assert run["head_dtype"] == val["head_dtype"] == "fp32"
        assert run["train_images"] == val["original_train_images"] == 236574
        assert run["head_parameters"] == val["original_head_trainable_parameters"] == 1025


def verify_eval(readme, references):
    generators = ("FLUX.1", "FLUX.2", "KVAE-2D-3.0", "MiniMax-H3-Image", "Qwen-Image-2.1", "SD3.5-Large")
    formats = ("png", "jpg")
    anchors = {
        "HybridDet": "ref-hybriddet",
        "GenSign": "ref-detector-gensign",
        "DoU": "ref-detector-dou",
        "DDA": "ref-detector-dual-data-alignment",
        "ForensicConcept (DINOv3)": "ref-detector-forensicconcept-dino",
        "B-Free": "ref-detector-bfree",
    }
    extra = {
        "gapl": ("GAPL", "ref-detector-gapl"),
        "probe": ("PROBE (DINOv2)", "ref-detector-probe"),
        "forensicconcept_clip": ("ForensicConcept (CLIP)", "ref-detector-forensicconcept-dino"),
        "pgc": ("PGC (joint)", "ref-detector-pgc"),
        "bcnet": ("BCNet", "ref-detector-bcnet"),
        "mirror": ("MIRROR (official JPEG QF=96)", "ref-detector-mirror-nojpeg"),
        "moevie_linear": ("MoEViE-H14-448 + Linear", "ref-moevie"),
    }
    single_gpu = {"bcnet": 2, "mirror": 3}
    extra_asset_names = {
        "probe": {"dino_config", "dino_weights"},
        "pgc": {"dino_config", "dino_weights"},
        "bcnet": {"native_transform_source"},
        "mirror": {"backbone_config"},
    }
    required_audits = {*single_gpu, "moevie_linear"}
    sha256_pattern = r"[a-f0-9]{64}"
    audited_runs = {}
    for method, (detector, anchor) in extra.items():
        evidence = path(f"runs/eval-detectors/{method}.json")
        if not evidence.exists() and method not in required_audits:
            continue
        run = json.loads(evidence.read_text())
        assert run["detector"] == detector and run["variant"] == method
        assert run["manifest_sha256"] == "8328df75dc2935fb314169bc0622e6d1ac6f391de0eb4647f6bcdd7446a7cab6"
        assert run["num_workers"] >= 16 and run["threshold"] == 0.5
        if method == "moevie_linear":
            verify_moevie_eval(run, sha256_pattern)
        else:
            val_assets = load(f"runs/additional-detectors/{method}/{FLICKR}.json")["assets"]
            if method == "forensicconcept_clip":
                # The CLIP configuration inherits this DINOv3 option but never loads it.
                val_assets.pop("concept_matrix_path", None)
            extra_assets = extra_asset_names.get(method, set())
            assert set(run["assets"]) == set(val_assets) | extra_assets, method
            for key, value in val_assets.items():
                assert run["assets"][key]["sha256"] == value["sha256"], (method, key)
            for key in extra_assets:
                assert re.fullmatch(sha256_pattern, run["assets"][key]["sha256"]), (method, key)
        shards = run["shards"]
        keys = {(shard["format"], shard["cuda_index"]) for shard in shards}
        gpus = (single_gpu[method],) if method in single_gpu else (2, 3)
        assert len(shards) == len(formats) * len(gpus) and keys == set(itertools.product(formats, gpus)), method
        for shard in shards:
            assert shard["count"] == 35000 // len(gpus) and shard["num_workers"] == run["num_workers"], method
            assert re.fullmatch(sha256_pattern, shard["prediction_sha256"]), method
            assert re.fullmatch(sha256_pattern, shard["receipt_sha256"]), method
        if method in {"probe", "forensicconcept_clip", "pgc"} or method in single_gpu:
            assert all(shard["native_adapter_parity"] for shard in shards), method
            assert all(0 <= shard["parity_max_abs_difference"] <= 1.1e-5 for shard in shards), method
        if method in {"forensicconcept_clip", "pgc"} or method in single_gpu:
            assert run["precision"] == "FP32" and run["tf32"] is False, method
        if method in single_gpu:
            assert run["amp"] is False and re.fullmatch(r"[a-f0-9]{40}", run["source_revision"]), method
        if method == "bcnet":
            assert run["resize_interpolation"] == "bilinear"
            assert all(shard["checkpoint_tensors"] == 68 for shard in shards)
        if method == "mirror":
            assert run["png_jpeg_quality"] == 96
            assert re.fullmatch(sha256_pattern, run["inference_source_sha256"])
            for shard in shards:
                assert shard["checkpoint_tensors"] == 825 and shard["memory_tensors"] == 6
                assert shard["qf96_count"] == (shard["count"] if shard["format"] == "png" else 0)
        if method == "forensicconcept_clip":
            assert all(shard["strict_tensor_coverage"] for shard in shards), method
        anchors[detector] = anchor
        audited_runs[detector] = run
    metrics = {}
    real_counts = {}
    with path("eval_results.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            detector, fmt, gen = (row[k] for k in ("detector", "format", "generator"))
            key = (detector, fmt, gen)
            assert key not in metrics, key
            tn, fp, fn, tp = (int(row[k]) for k in ("tn", "fp", "fn", "tp"))
            assert min(tn, fp, fn, tp) >= 0 and tn + fp == fn + tp == 5000, key
            assert real_counts.setdefault((detector, fmt), tn) == tn, key
            accuracy, auc = (float(row[k]) for k in ("balanced_accuracy", "auroc"))
            assert math.isclose(accuracy, (tn + tp) / 10000, rel_tol=0, abs_tol=1e-12), key
            assert 0 <= auc <= 1 and float(row["threshold"]) == 0.5, key
            metrics[key] = (accuracy, auc)
    assert set(metrics) == set(itertools.product(anchors, formats, generators))

    def generator_scores(detector, fmt):
        return [metrics[detector, fmt, gen] for gen in generators]

    headings = [f"## FutureBench-Eval ({name} Version)\n" for name in ("Raw", "Aligned")]
    assert all(readme.count(h) == 1 for h in headings)
    assert readme.index(headings[0]) < readme.index(headings[1]) < readme.index("## FutureBench-Val\n")
    for fmt, heading in zip(formats, headings, strict=True):
        detector_order = sorted(anchors, key=lambda d: mean(acc for acc, _ in generator_scores(d, fmt)))
        section = readme.split(heading, 1)[1].split("\n## ", 1)[0]
        assert EVAL_RANK_CAPTION in section
        header, alignment, *rows = [
            [cell.strip() for cell in line.split("|")[1:-1]]
            for line in section.splitlines() if line.startswith("| ")
        ]
        assert header == ["Detector", "Venue", *generators, "Mean Balanced Acc"]
        assert len(alignment) == len(header) and len(rows) == len(detector_order)
        expected_rows = []
        for detector in detector_order:
            anchor = anchors[detector]
            ref_name = re.escape(detector.split(" (", 1)[0].removesuffix(" + Linear"))
            reference = re.search(
                rf'<a name="{anchor}"></a>\n\*\*\[(\d+)\] {ref_name}\.\*\* [^\n]+\*\. ([^\n]+)\.\n',
                references,
            )
            assert reference, anchor
            expected_detector = rf"`{detector}`[\[{reference[1]}\]](#{anchor})"
            accuracy, auc = zip(*generator_scores(detector, fmt), strict=True)
            mean_acc, mean_auc = mean(accuracy), mean(auc)
            if detector in audited_runs:
                macro = audited_runs[detector]["macro"][fmt]
                assert math.isclose(mean_acc, macro["balanced_accuracy"], rel_tol=0, abs_tol=1e-12)
                assert math.isclose(mean_auc, macro["auroc"], rel_tol=0, abs_tol=1e-12)
            venue = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", reference[2]).removesuffix(" (accepted)")
            expected_rows.append([
                expected_detector,
                venue,
                *(f"{score:.2%}" for score in accuracy),
                f"{mean_acc:.2%}",
            ])
        for actual, expected in zip(rows, highlight_eval_rows(expected_rows), strict=True):
            assert actual == expected, (fmt, actual)
    return len(metrics)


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
    section = visible.split("## FutureBench-Val\n", 1)[1].split("### Possible MSCOCO validation overlap\n", 1)[0]
    refs = visible.split("## References\n", 1)[1]
    eval_count = verify_eval(visible, refs)
    anchors = set(re.findall(r'<a name="(ref-[a-z0-9-]+)"></a>', refs))
    assert len(anchors) >= 11
    assert "Flickr Correct" not in section and "| Reference |" not in section
    rows = [
        [cell.strip() for cell in line.split("|")[1:-1]]
        for line in section.splitlines()
        if line.startswith("| `")
    ]
    names = re.findall(r"^\| `([^`]+)`", section, re.MULTILINE)
    assert len(rows) == len(names) == 27 and names[-1] == "HybridDet"
    backbones = names[:-1:2]
    assert backbones == names[1:-1:2] and len(set(backbones)) == 13
    assert set(backbones) == set(dates_release) - {"HybridDet"}
    ordered_dates = [dates_release[n]["date_utc"] for n in backbones]
    assert ordered_dates == sorted(ordered_dates)
    referenced = set()
    for i, (model, row) in enumerate(zip(names, rows, strict=True)):
        detector, date, *scores = row
        citation = re.fullmatch(
            rf"`{re.escape(model)}`(\[\\\[\d+\\\]\]\(#(ref-[a-z0-9-]+)\))(.*)", detector
        )
        assert citation, detector
        reference, anchor, suffix = citation.groups()
        referenced.add(anchor)
        release = dates_release[model]
        assert date == f"[{release['date_utc']}]({release['source']})"
        if model == "HybridDet":
            method, label = "HybridDet", ""
            links = [f"runs/hybriddet-val-{name}/metrics.json" for name in ("mscoco", "flickr")]
        elif i % 2 == 0:
            method, label = "Linear", " + Linear"
            links = [f"runs/linear-val-{name}/results/{model}.json" for name in ("mscoco", "flickr")]
        else:
            method, = (m for m in ("prompt", "1nn") if (model, m, COCO) in found)
            label = " + Text zero-shot" if method == "prompt" else " + Frozen 1-NN"
            links = [f"runs/val-flickr-13/results/{model}__{split}.json" for split in (COCO, FLICKR)]
            assert rows[i - 1][0] == f"`{model}`{reference} + Linear"
        assert suffix == label, detector
        coco, flickr = (found[model, method, split] for split in (COCO, FLICKR))
        assert scores == [
            f"[{coco['accuracy']:.2%}]({links[0]})",
            f"[{flickr['accuracy']:.2%}]({links[1]})",
            f"{flickr['real_recall']:.2%}",
            f"{flickr['fake_recall']:.2%}",
        ], row
    assert len(referenced) == 11 and referenced <= anchors

    for p in (*ROOT.glob("*.md"), path("provenance/detector_release_dates.json")):
        assert not re.search(r"[\u3400-\u9fff]", p.read_text()), p
    print(f"Verified: {eval_count} Eval records and both Eval tables, 27 FutureBench-Val rows, "
          "54 Val results, 14 dated detectors, 11 linked Val references, "
          "20,000 Val HybridDet scores, 5,000 Flickr timestamps.")


if __name__ == "__main__":
    main()
