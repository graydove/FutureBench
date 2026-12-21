"""Recompute FutureBench v6.3.3 rank agreement and check the paper snapshot."""

import csv
import json
from collections import defaultdict
from datetime import datetime
from math import isclose
from pathlib import Path
from statistics import correlation, mean

HERE = Path(__file__).resolve().parent
SUITES = (
    "AIGIBench Chameleon RRDataset ForenSynths GenImage AIGCDB AIGI-Holmes LOKI".split()
)
VAES = "FLUX.1 FLUX.2 KVAE-2D-3.0 MiniMax-H3-Image Qwen-Image-2.1 SD3.5-Large".split()
SUPPLEMENT = "ForensicConcept (CLIP)"


def rows(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(newline="", encoding="utf-8") as src:
        return list(csv.DictReader(src))


def ranks(values: list[float]) -> list[float]:
    """Use midranks for ties; each vector has only 14 elements."""
    ordered = sorted(values)
    return [ordered.index(x) + (ordered.count(x) + 1) / 2 for x in values]


def check_rankings() -> None:
    history: dict[str, dict[str, float]] = defaultdict(dict)
    local = set(SUITES)
    for r in rows("historical.csv"):
        name, suite = r["detector"], r["dataset"]
        assert suite in SUITES and suite not in history[name]
        score = float(r["score_percent"])
        assert 0 <= score <= 100
        history[name][suite] = score
        if name != SUPPLEMENT and r["metric"] in {"published_bacc", "derived_bacc"}:
            local.discard(suite)
    assert all(set(scores) == set(SUITES) for scores in history.values())
    assert local == {"RRDataset", "ForenSynths", "AIGCDB", "LOKI"}

    correct: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    real_counts: dict[tuple[str, str], int] = {}
    for r in rows("eval.csv"):
        key = r["detector"], r["format"]
        vae = r["generator"]
        assert vae not in correct[key] and float(r["threshold"]) == 0.5
        tn, fp, fn, tp = (int(r[k]) for k in ("tn", "fp", "fn", "tp"))
        assert tn + fp == fn + tp == 5000 and min(tn, fp, fn, tp) >= 0
        assert real_counts.setdefault(key, tn) == tn, key
        assert isclose(float(r["balanced_accuracy"]), (tn + tp) / 10000)
        correct[key][vae] = tn + tp
    assert set(correct) == {(n, f) for n in history for f in ("png", "jpg")}
    assert all(set(group) == set(VAES) for group in correct.values())
    assert len(history) == 15 and SUPPLEMENT in history
    names = sorted(set(history) - {SUPPLEMENT})
    # Equal class and group sizes make the sum of correct counts rank-equivalent
    # to the mean balanced accuracy. Convert to percentages only after summing.
    raw, aligned = [
        [sum(correct[n, fmt].values()) / 600 for n in names] for fmt in ("png", "jpg")
    ]
    assert all(a > b for a, b in zip(raw, aligned, strict=True))
    assert isclose(mean(raw), 67.4875) and isclose(mean(aligned), 57.64916666666667)
    print(f"Mean B.Acc (%): Raw {mean(raw):.2f}, Aligned {mean(aligned):.2f}")
    print("Historical score     Raw  Aligned")
    groups = {s: [s] for s in SUITES}
    groups.update({"All eight": SUITES, "Four local": sorted(local)})
    for label, suites in groups.items():
        h = ranks([mean(history[n][s] for s in suites) for n in names])
        pair = tuple(round(correlation(h, ranks(view)), 3) for view in (raw, aligned))
        print(f"{label:17} {pair[0]:6.3f}  {pair[1]:6.3f}")
        if label == "All eight":
            assert pair == (0.204, 0.749)
        if label == "Four local":
            assert pair == (0.090, 0.679)


def check_validation() -> None:
    settings: dict[tuple[str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for r in rows("val_settings.csv"):
        group = settings[r["checkpoint"], r["method"]]
        assert r["setting"] not in group
        group[r["setting"]] = r
    assert len(settings) == 17
    for r in rows("val.csv"):
        group = settings.pop((r["checkpoint"], r["method"]))
        assert len(group) == int(r["settings"]) == 20
        for split in ("coco_train", "coco", "flickr"):
            key = split + "_bacc"
            assert isclose(
                mean(float(v[key]) for v in group.values()), float(r[key + "_mean"])
            )
    assert not settings


def check_uploads() -> None:
    cutoff = datetime.fromisoformat("2026-08-19T00:55:13Z")
    for manifest, dates in [
        ("FutureBench-Eval", "eval_uploads.csv"),
        ("FutureBench-Val", "../../FutureBench-Val/uploads.csv"),
    ]:
        with (HERE.parents[1] / manifest / "manifest.jsonl").open() as src:
            ids = {json.loads(line)["id"] for line in src}
        records = rows(dates)
        assert len(records) == len(ids) == 5000 and {r["id"] for r in records} == ids
        assert all(
            datetime.fromisoformat(r["flickr_uploaded_utc"]) > cutoff for r in records
        )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable data checks.")
    check_rankings()
    check_validation()
    check_uploads()
    print("Verified: 14 main configurations, 340 Val settings and 10,000 upload dates.")
