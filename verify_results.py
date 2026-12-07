"""Verify the submitted predictions and recompute global metrics from the per-image counts."""
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
WIDTHS = ("le_2", "2_to_4", "4_to_8", "gt_8")
MODELS = ("cswin", "convnext", "swin")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_one(model):
    directory = ROOT / "results" / model
    rows = read_rows(directory / "test_per_image.csv")
    totals, = read_rows(directory / "test_metrics.csv")
    completion = json.loads((directory / "test_complete.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "prediction_manifest.json").read_text(encoding="utf-8"))

    names = [Path(row["filename"]).stem for row in rows]
    assert len(names) == len(set(names)) == int(totals["n_images"]) == 1098, model
    assert completion["count"] == manifest["test_count"] == 1098, model
    assert completion["checkpoint_sha256"] == manifest["checkpoint_sha256"], model

    masks = directory / "masks.zip"
    assert hashlib.sha256(masks.read_bytes()).hexdigest() == manifest["zip_sha256"], model
    with ZipFile(masks) as archive:
        entries = [item.filename for item in archive.infolist() if not item.is_dir()]
        assert len(entries) == len(names), model
        assert set(entries) == {f"{name}.png" for name in names}, model
        assert archive.testzip() is None, model

    count_keys = ["tp", "fp", "fn", "tn", "skeleton_gt_total", "skeleton_hit_total",
                  "cldice_pred_skel_hits", "cldice_pred_skel_total",
                  "cldice_gt_skel_hits", "cldice_gt_skel_total"]
    count_keys.extend(f"skeleton_{suffix}_{width}" for width in WIDTHS for suffix in ("gt", "hit"))
    counts = {key: sum(int(row[key]) for row in rows) for key in count_keys}
    for key in counts:
        assert counts[key] == int(totals[key]), (model, key)
    tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
    assert tp + fp + fn + tn == 1098 * 256 * 256, model
    metrics = {
        "dice": 2 * tp / (2 * tp + fp + fn),
        "iou": tp / (tp + fp + fn),
        "precision": tp / (tp + fp),
        "recall": tp / (tp + fn),
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
    }
    precision = counts["cldice_pred_skel_hits"] / counts["cldice_pred_skel_total"]
    sensitivity = counts["cldice_gt_skel_hits"] / counts["cldice_gt_skel_total"]
    metrics["cldice"] = 2 * precision * sensitivity / (precision + sensitivity)
    for width in (*WIDTHS, "total"):
        metrics[f"skeleton_recall_{width}"] = (
            counts[f"skeleton_hit_{width}"] / counts[f"skeleton_gt_{width}"]
        )
    for key, value in metrics.items():
        assert math.isclose(value, float(totals[key]), abs_tol=1e-10), (model, key)

    reference_bins = read_rows(directory / "skeleton_recall_by_width.csv")
    width_codes = (*WIDTHS, "total")
    assert len(reference_bins) == len(width_codes), model
    for width, row in zip(width_codes, reference_bins):
        assert int(row["gt_skeleton_pixels"]) == counts[f"skeleton_gt_{width}"], (model, width)
        assert int(row["hit_skeleton_pixels"]) == counts[f"skeleton_hit_{width}"], (model, width)
        assert math.isclose(float(row["skeleton_recall"]), metrics[f"skeleton_recall_{width}"]), (model, width)
    print(f"{model:8}  masks={len(names)}  Dice={metrics['dice']:.2%}  <=2px={metrics['skeleton_recall_le_2']:.2%}")
    gt_keys = [f"skeleton_gt_{width}" for width in WIDTHS]
    return {Path(row["filename"]).stem: (int(row["tp"]) + int(row["fn"]), *(int(row[key]) for key in gt_keys))
            for row in rows}


def main():
    results = [verify_one(model) for model in MODELS]
    assert results[0] == results[1] == results[2], "The image IDs and per-image GT counts must match"
    print("PASS: identical Test IDs and GT counts across the three models")


if __name__ == "__main__":
    main()
