"""Verify this image-free release with Python 3.11+ and the standard library."""
import csv
import gzip
import hashlib
import itertools
import json
import math
import re
import struct
from datetime import datetime
from pathlib import Path
from statistics import mean, variance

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


def verify_moevie_statistics(run, status, manifest_sha, generators, fields, metrics, close):
    stats = load("moevie_statistics.json")
    formats = ("png", "jpg")
    assert stats["protocol"] == run["protocol"] == "native-bf16-repeat-v1"
    assert (stats["expected_repeats_per_format"], stats["variance_ddof"]) == (10, 1)
    assert (stats["metrics_unit"], stats["variance_unit"]) == ("fraction", "fraction squared")
    assert stats["manifest_sha256"] == manifest_sha
    assert set(stats["formats"]) == set(run["passes"]) == set(formats)
    assert run["precision"] == "BF16 backbone / FP32 head" and run["batch_size"] == 128
    assets = stats.get("model_assets", {})
    assert run["assets"] == {k: {"sha256": value} for k, value in assets.items()}
    if assets:
        assert set(assets) == {"checkpoint", "backbone", "model_config", "training_contract",
                               "backbone_adapter", "linear_forward", "historical_loader"}
        assert all(re.fullmatch(r"[0-9a-f]{64}", value) for value in assets.values())
        assert assets["backbone"] == "43ed30ed9e53c981a5a67157e0b34a1449ed70912a143fec3f8ac28d0e1d328c"
        for split in ("mscoco", "flickr"):
            val = load(f"runs/linear-val-{split}/results/MoEViE-H14-448.json")
            assert assets["checkpoint"] == val["checkpoint_sha256"]
            assert (val["model_dtype"], val["head_dtype"], val["logit_threshold"]) == ("bf16", "fp32", 0.0)
            assert (val["original_train_images"], val["original_head_trainable_parameters"]) == (236574, 1025)

    def measured(values, evidence):
        assert set(evidence) == {"mean", "sample_variance"}
        assert close(evidence["mean"], mean(values))
        assert close(evidence["sample_variance"], variance(values))

    any_passes = False
    for fmt in formats:
        report = stats["formats"][fmt]
        passes = report["passes"]
        count = len(passes)
        any_passes |= bool(count)
        assert 0 <= count <= 10 and count == report["completed_passes"] == run["passes"][fmt]
        assert status[fmt] == ("passed" if count == 10 else "pending")
        assert [r["repeat"] for r in passes] == list(range(1, count + 1))
        assert len({r["physical_gpu"] for r in passes}) <= 1
        for result in passes:
            assert result["physical_gpu"] in (0, 2, 3)
            assert re.fullmatch(r"[0-9a-f]{64}", result["prediction_sha256"])
            start = datetime.fromisoformat(result["started"])
            end = datetime.fromisoformat(result["finished"])
            assert start.tzinfo is not None and end.tzinfo is not None and end > start
            elapsed = result["inference_seconds"]
            assert math.isfinite(elapsed) and elapsed > 0 and abs((end - start).total_seconds() - elapsed) < 2
            groups = result["per_generator"]
            assert set(groups) == set(generators)
            real_counts = set()
            for row in groups.values():
                (tn, fp), (fn, tp) = row["confusion_rows_true_cols_pred_real_fake"]
                assert all(type(v) is int and v >= 0 for v in (tn, fp, fn, tp))
                assert tn + fp == fn + tp == row["n_real"] == row["n_fake"] == 5000
                real_counts.add(tn)
                assert close(row["real_recall"], tn / 5000) and close(row["fake_recall"], tp / 5000)
                assert close(row["balanced_accuracy"], (tn + tp) / 10000) and 0 <= row["auroc"] <= 1
            macro = result["macro"]
            assert len(real_counts) == 1 and set(macro) == set(fields)
            assert all(close(macro[field], mean(groups[g][field] for g in generators)) for field in fields)
        if count != 10:
            assert not {"macro", "per_generator", "inference_seconds", "image_score_statistics"} & report.keys()
            continue
        measured([r["inference_seconds"] for r in passes], report["inference_seconds"])
        assert set(report["macro"]) == set(fields) and set(report["per_generator"]) == set(generators)
        for field in fields:
            measured([r["macro"][field] for r in passes], report["macro"][field])
            assert close(run["macro"][fmt][field], report["macro"][field]["mean"])
        for g in generators:
            per_pass = [r["per_generator"][g] for r in passes]
            published = report["per_generator"][g]
            csv_row = metrics["moevie_linear", fmt, g]
            totals = tuple(sum(row["confusion_rows_true_cols_pred_real_fake"][i][j] for row in per_pass)
                           for i, j in itertools.product((0, 1), repeat=2))
            assert set(published) == set(fields) and csv_row["cells"] == totals
            for field in fields:
                measured([row[field] for row in per_pass], published[field])
                assert close(csv_row[field], published[field]["mean"])
            for field, value in zip(("balanced_accuracy", "auroc"), csv_row["variances"], strict=True):
                assert close(float(value), published[field]["sample_variance"])
        if "image_score_statistics" in report:
            details = report["image_score_statistics"]
            name = f"moevie_image_score_stats_{fmt}.jsonl.gz"
            assert details["file"] == name and details["rows"] == 35000
            payload = gzip.decompress(path(name).read_bytes())
            assert hashlib.sha256(payload).hexdigest() == details["uncompressed_sha256"]
            values = [json.loads(line) for line in payload.splitlines()]
            eval_ids = {photo["id"] for photo in jsonl("FutureBench-Eval/manifest.jsonl")}
            assert len(values) == 35000
            assert {(r["group"], r["id"]) for r in values} == set(itertools.product(("real", *generators), eval_ids))
            for row in values:
                assert set(row) == {"group", "id", "mean", "sample_variance", "fake_calls"}
                assert 0 <= row["mean"] <= 1 and 0 <= row["sample_variance"] <= 1
                assert type(row["fake_calls"]) is int and 0 <= row["fake_calls"] <= 10
    assert bool(assets) == any_passes


def verify_eval(readme, references):
    generators = ("FLUX.1", "FLUX.2", "KVAE-2D-3.0", "MiniMax-H3-Image", "Qwen-Image-2.1", "SD3.5-Large")
    formats = ("png", "jpg")
    metrics_names = ("balanced_accuracy", "auroc", "real_recall", "fake_recall")
    methods = {
        "hybriddet": ("HybridDet", "ref-hybriddet"),
        "gensign": ("GenSign", "ref-detector-gensign"),
        "dou": ("DoU", "ref-detector-dou"),
        "dda": ("DDA", "ref-detector-dual-data-alignment"),
        "forensicconcept_dinov3": ("ForensicConcept (DINOv3)", "ref-detector-forensicconcept-dino"),
        "bfree": ("B-Free", "ref-detector-bfree"),
        "gapl": ("GAPL", "ref-detector-gapl"),
        "probe": ("PROBE (DINOv2)", "ref-detector-probe"),
        "forensicconcept_clip": ("ForensicConcept (CLIP)", "ref-detector-forensicconcept-dino"),
        "pgc": ("PGC (joint)", "ref-detector-pgc"),
        "bcnet": ("BCNet", "ref-detector-bcnet"),
        "mirror": ("MIRROR (official JPEG QF=96)", "ref-detector-mirror-nojpeg"),
        "moevie_linear": ("MoEViE-H14-448 + Linear", "ref-moevie"),
        "cptformer": ("CPTFormer", "ref-detector-cptformer"),
        "dear_c": ("DEAR-c", "ref-detector-dear"),
        "dear_r": ("DEAR-r", "ref-detector-dear"),
    }
    sha = r"[a-f0-9]{64}"
    inputs = load("runs/eval-detectors/inputs.json")
    provenance = load("provenance/rebuild.json")
    assert (inputs["real_count"], inputs["fake_count"]) == (5000, 30000)
    hashes = inputs["manifest_sha256_by_format"]
    assert hashes == {"png": provenance["raw_eval_pair_manifest_sha256"],
                      "jpg": provenance["eval_pair_manifest_sha256"]}
    assert inputs["encode_receipt_sha256"] == provenance["aligned_receipt_sha256"]
    assert all(re.fullmatch(sha, h) for h in (*hashes.values(), inputs["encode_receipt_sha256"]))
    aligned_path = "FutureBench-Eval-Aligned/manifest.jsonl"
    assert digest(aligned_path) == provenance["aligned_manifest_sha256"]
    aligned = jsonl(aligned_path)
    raw = jsonl("FutureBench-Eval/manifest.jsonl")
    assert len(aligned) == len(raw) == 5000
    by_id = {r["id"]: r for r in raw}
    assert len(by_id) == len({r["id"] for r in aligned}) == 5000
    for row in aligned:
        photo = row["id"]
        assert row["source_archive_sha256"] == by_id[photo]["source_archive_sha256"]
        assert row["real_path"] == f"0_real/{photo}.jpg"
        assert row["fake_paths"] == {g: f"{g}/{photo}.jpg" for g in generators}
        assert set(row["fake_sha256"]) == set(generators)
        assert all(re.fullmatch(sha, value) for value in row["fake_sha256"].values())
    status = inputs["status"]
    assert set(status) == set(methods)
    assert all(set(fmts) == set(formats) and set(fmts.values()) <= {"passed", "pending"}
               for fmts in status.values())
    pending = {(method, fmt) for method in methods for fmt in formats if status[method][fmt] == "pending"}
    assert pending <= {("probe", "jpg"), ("moevie_linear", "png"), ("moevie_linear", "jpg")}

    def close(a, b):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)

    def verify_vector(values, expected):
        assert set(values) == set(expected)
        assert all(close(values[k], expected[k]) for k in expected)

    dear_policy = {
        "source_revision": "5e0dc665eee24b632c03be09a27a05319abc9e7f",
        "preprocessing": "original resolution full frame; no resize or crop",
        "normalization": "ImageNet",
        "exif_transpose": False,
        "size_bucketing": True,
        "pixel_budget": 16 * 1024 * 1024,
        "score_transform": "fp64 sigmoid",
        "auroc_score": "fp32 logit",
        "logit_threshold": 0.0,
        "cudnn_tf32": True,
        "matmul_tf32": False,
        "encode_receipt_sha256": inputs["encode_receipt_sha256"],
    }
    audited = {}
    added_audits = {'cptformer': {'blur_prob': 1.0,
                   'blur_sig': [0, 3],
                   'checkpoint': 'e4a33994b3819b3c63c29331d2b76e08a84de2f66b472249570040f43297d18e',
                   'checkpoint_tensors': 1004,
                   'exif_transpose': True,
                   'preprocessing': 'bilinear resize 256x256; center crop 224x224',
                   'preprocessing_seed': 'first32bits(image_sha256)',
                   'resize_interpolation': 'bilinear',
                   'score_transform': 'softmax_fake',
                   'source_revision': 'a7fae60f2b72890eb92a2a4f4c164a90967c5e92'},
     'dear_c': {'checkpoint': 'c8fa321d0cac86d36def6508f787f65bf22420d4648722956ad00375a347c7bc',
                'checkpoint_tensors': 321,
                **dear_policy},
     'dear_r': {'checkpoint': '430fde11debe1850ab24af43945b4d68f2bb3ee52a837d84cf525eb603ccde97',
                'checkpoint_tensors': 321,
                **dear_policy}}
    extra_assets = {
        "probe": {"dino_config", "dino_weights"},
        "pgc": {"dino_config", "dino_weights"},
        "bcnet": {"native_transform_source"},
        "mirror": {"backbone_config"},
    }
    for method, (detector, _) in methods.items():
        run = load(f"runs/eval-detectors/{method}.json")
        audited[method] = run
        variant = {"dda": "dual_data_alignment", "forensicconcept_dinov3": "forensicconcept_dino"}.get(method, method)
        is_dear = method in {"dear_c", "dear_r"}
        assert (run["detector"], run["variant"], run["threshold"]) == (detector, variant, 0.5), method
        assert run["num_workers"] >= 16 and run["tf32"] is is_dear, method
        verified = {fmt for fmt in formats if (method, fmt) not in pending}
        macros = run["macro"]
        assert set(macros) == verified | ({"delta_jpg_minus_png"} if verified == set(formats) else set()), method
        if verified == set(formats):
            verify_vector(macros["delta_jpg_minus_png"],
                          {key: macros["jpg"][key] - macros["png"][key] for key in metrics_names})
        if method == "moevie_linear":
            assert run["manifest_sha256_by_format"] == dict.fromkeys(formats, hashes["jpg"])
            assert run["protocol"] == "native-bf16-repeat-v1" and run["shards"] == []
            continue
        assert run["manifest_sha256_by_format"] == hashes, method
        shards = run["shards"]
        assert {s["format"] for s in shards} == verified, method
        image_count = inputs["real_count"] + inputs["fake_count"]
        per_format = 3 if is_dear else 1
        assert len(shards) == per_format * len(verified), method
        for fmt in verified:
            format_shards = [s for s in shards if s["format"] == fmt]
            assert len(format_shards) == per_format, (method, fmt)
            if is_dear:
                ordered = sorted(format_shards, key=lambda s: s["shard_index"])
                assert [s["shard_index"] for s in ordered] == list(range(per_format)), (method, fmt)
                assert len({s["cuda_index"] for s in ordered}) == per_format, (method, fmt)
                assert [s["count"] for s in ordered] == [
                    len(range(index, image_count, per_format)) for index in range(per_format)
                ], (method, fmt)
            else:
                assert format_shards[0]["count"] == image_count, (method, fmt)
        for shard in shards:
            assert shard["num_workers"] == run["num_workers"], method
            assert shard["manifest_sha256"] == hashes[shard["format"]]
            assert shard["cuda_index"] in (0, 2, 3), method
            assert all(re.fullmatch(sha, shard[k]) for k in ("prediction_sha256", "receipt_sha256")), method
        assets = run["assets"]
        assert assets and all(re.fullmatch(sha, asset["sha256"]) for asset in assets.values()), method
        if method in {"gapl", "probe", "forensicconcept_clip", "pgc", "bcnet", "mirror"}:
            val = load(f"runs/additional-detectors/{method}/{FLICKR}.json")["assets"]
            if method == "forensicconcept_clip":
                val.pop("concept_matrix_path", None)
            assert set(assets) == set(val) | extra_assets.get(method, set()), method
            assert all(assets[k]["sha256"] == v["sha256"] for k, v in val.items()), method
        if method in {"probe", "forensicconcept_clip", "pgc", "bcnet", "mirror"}:
            assert all(s["native_adapter_parity"] is True and 0 <= s["parity_max_abs_difference"] <= 1.1e-5
                       for s in shards), method
        if method in {"forensicconcept_clip", "pgc", "bcnet", "mirror"}:
            assert run["precision"] == "FP32", method
        if method in {"bcnet", "mirror"}:
            assert run["amp"] is False and re.fullmatch(r"[a-f0-9]{40}", run["source_revision"]), method
        if method == "bcnet":
            assert run["resize_interpolation"] == "bilinear"
            assert all(s["checkpoint_tensors"] == 68 for s in shards)
        if method == "mirror":
            assert run["png_jpeg_quality"] == 96 and re.fullmatch(sha, run["inference_source_sha256"])
            for shard in shards:
                assert shard["checkpoint_tensors"] == 825 and shard["memory_tensors"] == 6
                assert shard["qf96_count"] == (35000 if shard["format"] == "png" else 0)
        if method == "forensicconcept_clip":
            assert all(s["strict_tensor_coverage"] is True for s in shards)
        if method in added_audits:
            expected = added_audits[method]
            assert run["precision"] == "FP32" and run["parameter_dtype"] == "float32", method
            assert run["amp"] is False and run["test_calibration"] is False and run["jpeg_reencoded"] is False, method
            assert set(assets) == {"checkpoint"} and assets["checkpoint"]["sha256"] == expected["checkpoint"], method
            if method == "cptformer":
                val = load(f"runs/additional-detectors/cptformer/{FLICKR}.json")["assets"]
                assert assets == val, method
            if is_dear:
                assert run["n_exact_zero_logits"] == dict.fromkeys(verified, 0), method
            assert all(run[k] == v for k, v in expected.items() if k not in {"checkpoint", "checkpoint_tensors"}), method
            assert all(s["strict_tensor_coverage"] is True and s["checkpoint_tensors"] == expected["checkpoint_tensors"]
                       for s in shards), method

    metrics, real_counts = {}, {}
    method_by_name = {display: key for key, (display, _) in methods.items()}
    with path("eval_results.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "detector", "format", "generator", "tn", "fp", "fn", "tp", "balanced_accuracy",
            "auroc", "threshold", "passes", "balanced_accuracy_variance", "auroc_variance",
        ]
        for row in reader:
            detector, fmt, gen = (row[k] for k in ("detector", "format", "generator"))
            method = method_by_name[detector]
            key = method, fmt, gen
            assert key not in metrics and status[method][fmt] == "passed", key
            passes = int(row["passes"])
            assert passes == (10 if method == "moevie_linear" else 1), key
            tn, fp, fn, tp = cells = tuple(int(row[k]) for k in ("tn", "fp", "fn", "tp"))
            assert min(cells) >= 0 and tn + fp == fn + tp == 5000 * passes, key
            assert real_counts.setdefault((method, fmt), tn) == tn, key
            accuracy, auc = (float(row[k]) for k in ("balanced_accuracy", "auroc"))
            assert close(accuracy, (tn + tp) / (10000 * passes)), key
            assert 0 <= auc <= 1 and float(row["threshold"]) == 0.5, key
            vars_ = [row[k] for k in ("balanced_accuracy_variance", "auroc_variance")]
            if passes == 1:
                assert vars_ == ["", ""], key
            else:
                assert all(0 <= float(v) <= 1 for v in vars_), key
            metrics[key] = {
                "balanced_accuracy": accuracy, "auroc": auc, "real_recall": tn / (5000 * passes),
                "fake_recall": tp / (5000 * passes), "cells": cells, "variances": vars_,
            }
    assert set(metrics) == {(method, fmt, gen) for method in methods for fmt in formats for gen in generators
                            if (method, fmt) not in pending}
    for method in methods:
        for fmt in formats:
            if (method, fmt) not in pending:
                verify_vector(audited[method]["macro"][fmt],
                              {m: mean(metrics[method, fmt, g][m] for g in generators) for m in metrics_names})

    verify_moevie_statistics(audited["moevie_linear"], status["moevie_linear"], hashes["jpg"],
                             generators, metrics_names, metrics, close)

    headings = [f"## FutureBench-Eval ({name} Version)\n" for name in ("Raw", "Aligned")]
    assert all(readme.count(h) == 1 for h in headings)
    assert readme.index(headings[0]) < readme.index(headings[1]) < readme.index("## FutureBench-Val\n")
    # MoEViE remains in the audit records but is not displayed in the Eval rankings.
    leaderboard_methods = methods.keys() - {"moevie_linear"}
    for fmt, heading in zip(formats, headings, strict=True):
        ranked = sorted((method for method in leaderboard_methods if (method, fmt) not in pending),
                        key=lambda m: (mean(metrics[m, fmt, g]["balanced_accuracy"] for g in generators), methods[m][0]))
        unranked = sorted((method for method in leaderboard_methods if (method, fmt) in pending),
                          key=lambda m: methods[m][0])
        section = readme.split(heading, 1)[1].split("\n## ", 1)[0]
        assert EVAL_RANK_CAPTION in section
        assert "moevie" not in section.casefold()
        header, alignment, *rows = [[cell.strip() for cell in line.split("|")[1:-1]]
                                    for line in section.splitlines() if line.startswith("| ")]
        assert header == ["Detector", "Venue", *generators, "Mean Balanced Acc"]
        assert len(alignment) == len(header) and len(rows) == len(leaderboard_methods)
        expected_rows = []
        for method in ranked + unranked:
            detector, anchor = methods[method]
            ref_name = "DEAR" if anchor == "ref-detector-dear" else detector.split(" (", 1)[0].removesuffix(" + Linear")
            ref_name = re.escape(ref_name)
            reference = re.search(
                rf'<a name="{anchor}"></a>\n\*\*\[(\d+)\] {ref_name}\.\*\* [^\n]+\*\. ([^\n]+)\.\n',
                references,
            )
            assert reference, anchor
            name = rf"`{detector}`[\[{reference[1]}\]](#{anchor})"
            venue = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", reference[2]).removesuffix(" (accepted)")
            if method in ranked:
                accuracies = [metrics[method, fmt, g]["balanced_accuracy"] for g in generators]
                scores = [f"{v:.2%}" for v in (*accuracies, mean(accuracies))]
            else:
                scores = ["—"] * (len(generators) + 1)
            expected_rows.append([name, venue, *scores])
        assert rows == highlight_eval_rows(expected_rows[:len(ranked)]) + expected_rows[len(ranked):], fmt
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
    rebuilt = load("provenance/rebuild.json")
    assert time["latest_weights_release_utc"] == "2026-08-19T00:55:13Z"
    cutoff = datetime.fromisoformat(time["latest_weights_release_utc"])
    with path("provenance/flickr_sample_dates.csv").open(newline="") as f:
        dates = list(csv.DictReader(f))
    assert len(dates) == 5000 and {r["id"] for r in dates} == set(maps[FLICKR])
    assert time["flickr_manifest_sha256"] == rebuilt["val_manifest_sha256"] == hashes[FLICKR]
    for r in dates:
        for stamp in (r["flickr_uploaded_utc"], r["fake_generated_utc"]):
            assert datetime.fromisoformat(stamp) > cutoff
        assert not r["fake_publication_date"]
    captures = [r["capture_date_local"] for r in dates]
    assert min(captures) == time["earliest_reported_real_capture_day"]
    assert max(captures) == time["latest_reported_real_capture_day"]
    assert sum(d < cutoff.date().isoformat() for d in captures) == time["reported_captures_day_before_latest_vfm"]
    assert sum(r["capture_date_local"] != r["exif_capture_date_local"] for r in dates) == time["flickr_exif_day_mismatches"]
    assert sum(r["capture_date_local"] > r["flickr_uploaded_utc"][:10] for r in dates) == time["reported_capture_day_after_utc_upload_day"]
    for key, earliest, latest in (
        ("flickr_uploaded_utc", "earliest_verified_flickr_upload_utc", "latest_verified_flickr_upload_utc"),
        ("fake_generated_utc", "earliest_recorded_fake_generation_utc", "latest_recorded_fake_generation_utc"),
    ):
        assert min(r[key] for r in dates) == time[earliest]
        assert max(r[key] for r in dates) == time[latest]
    assert time["earliest_fake_publication_day_utc"] is None
    eval_path = "FutureBench-Eval/manifest.jsonl"
    eval_photos = jsonl(eval_path)
    assert digest(eval_path) == rebuilt["eval_manifest_sha256"]
    eval_ids, eval_owners = ({r[k] for r in eval_photos} for k in ("id", "owner_id"))
    val_owners = {r["owner_id"] for r in maps[FLICKR].values()}
    assert len(eval_photos) == len(eval_ids) == 5000 and not (eval_ids & maps[FLICKR].keys())
    assert len(eval_owners) == rebuilt["eval_owner_count"] and len(val_owners) == rebuilt["val_owner_count"]
    assert not (eval_owners & val_owners) and rebuilt["owner_overlap"] == 0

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
    assert readme.startswith("# FutureBench: Benchmarking Temporal Generalization and Encoding Sensitivity in AI-Generated Image Detection\n")
    visible = re.sub(r"<!--.*?-->", "", readme, flags=re.DOTALL)
    assert "## Inference Timing" not in visible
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
