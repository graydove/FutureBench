"""Check the FutureBench release without downloading the image archives."""

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIES = {
    "CloseSource_T2I": (232, {"GPT-Image-2.6-Sunburst", "Nano-Banana-3"}),
    "OpenSource_T2I": (
        379,
        {
            "FLUX.1-dev",
            "FLUX.2-dev",
            "SD3.5-Large",
            "Qwen-Image-2.1",
            "Ming-Image-0.2-Design",
            "flux-3-image-klein",
            "MiniMax-H3-Image",
        },
    ),
}
VAES = {
    "FLUX.1",
    "FLUX.2",
    "KVAE-2D-3.0",
    "MiniMax-H3-Image",
    "Qwen-Image-2.1",
    "SD3.5-Large",
}


def check_files() -> None:
    # Define coverage independently of the index so a partial index cannot pass.
    required = {
        ".gitignore",
        "README.md",
        "PROTOCOL.md",
        "verify_release.py",
        "results/README.md",
        "results/eval.csv",
        "figures/FutureBench-Comparison.png",
        "FutureBench-Val/uploads.csv",
        "FutureBench-Val/manifest.jsonl",
        "FutureBench-Eval/manifest.jsonl",
        "FutureBench-Eval-Aligned/manifest.jsonl",
    }
    for study in STUDIES:
        for view in ("FutureBench-T2I", "FutureBench-T2I-Aligned"):
            required.add(f"{view}/{study}/manifest.jsonl")
    for file in (
        "README.md",
        "verify.py",
        "closed-source-bacc.csv",
        "eval.csv",
        "eval_uploads.csv",
        "flickr-dda-fpr.csv",
        "historical.csv",
        "metrics.csv",
        "paired.csv",
        "val.csv",
        "val_settings.csv",
    ):
        required.add(f"paper/v6.3.3/{file}")

    for entry in (ROOT / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = entry.split("  ", 1)
        if name not in required:
            raise ValueError(f"Unexpected or repeated checksum: {name}")
        required.remove(name)
        with (ROOT / name).open("rb") as src:
            actual = hashlib.file_digest(src, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
    if required:
        raise ValueError(f"Missing checksums: {sorted(required)}")


def manifest(
    folder: str,
    size: int,
    accounts: int,
    generators: set[str] | None = None,
) -> dict[str, tuple[str, str]]:
    """Map each photo ID to its uploader and source digest for cross-view checks."""
    sources = {}
    extension = "jpg" if "-Aligned" in folder else "png"
    with (ROOT / folder / "manifest.jsonl").open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            photo = row["id"]
            assert photo not in sources, f"{folder}: duplicate photo {photo}"
            assert row["attribution"] and row["photo_page_url"] and row["license_url"]
            assert row["real_path"] == f"0_real/{photo}.{extension}"
            if folder == "FutureBench-Val":
                assert row["fake_path"] == f"1_fake/{photo}.png"
            elif generators is not None:
                assert row["fake_paths"] == {
                    g: f"{g}/{photo}.{extension}" for g in generators
                }
                assert set(row["fake_sha256"]) == generators
                assert all(
                    re.fullmatch("[0-9a-f]{64}", h) for h in row["fake_sha256"].values()
                )
            sources[photo] = row["owner_id"], row["source_archive_sha256"]
    assert len(sources) == size and len({o for o, _ in sources.values()}) == accounts, (
        folder
    )
    return sources


def check_cohorts() -> None:
    val = manifest("FutureBench-Val", 5000, 519)
    evaluation = manifest("FutureBench-Eval", 5000, 510)
    assert evaluation == manifest("FutureBench-Eval-Aligned", 5000, 510, VAES)
    assert val.keys().isdisjoint(evaluation)
    assert {o for o, _ in val.values()}.isdisjoint(o for o, _ in evaluation.values())

    studies = []
    for cohort, (accounts, generators) in STUDIES.items():
        raw = manifest(f"FutureBench-T2I/{cohort}", 1000, accounts, generators)
        assert raw == manifest(
            f"FutureBench-T2I-Aligned/{cohort}", 1000, accounts, generators
        )
        assert raw.items() <= evaluation.items()
        studies.append(raw.keys())
    assert len(studies[0] & studies[1]) == 329


def check_additional_eval() -> None:
    methods = {"OmniAID-DINO v2", "SICA (train)", "SimLBR (GenImage)", "RA-Det", "SDAIE-BC", "PoundNet (ProGAN)", "LTD (UFD ProGAN)", "DGS-Net"}
    expected = {(m, f, v) for m in methods for f in ("png", "jpg") for v in VAES}
    real: dict[tuple[str, str], int] = {}
    with (ROOT / "results/eval.csv").open(newline="", encoding="utf-8") as src:
        for row in csv.DictReader(src):
            key = row["detector"], row["format"], row["generator"]
            assert key in expected and float(row["threshold"]) == 0.5, key
            expected.remove(key)
            tn, fp, fn, tp = (int(row[k]) for k in ("tn", "fp", "fn", "tp"))
            assert min(tn, fp, fn, tp) >= 0 and tn + fp == fn + tp == 5000, key
            assert real.setdefault(key[:2], tn) == tn, key
            assert float(row["balanced_accuracy"]) == (tn + tp) / 10000, key
            assert 0 <= float(row["auroc"]) <= 1, key
    assert not expected, expected


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable data checks.")
    check_files()
    check_cohorts()
    check_additional_eval()
    print("Verified: checksums, cohort separation, paired views and additional Eval rows.")
