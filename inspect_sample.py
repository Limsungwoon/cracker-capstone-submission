"""Render a verified comparison from the three stored BCL256 predictions."""

import argparse
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
MODELS = (("cswin", "CSWin"), ("convnext", "ConvNeXt"), ("swin", "Swin"))
SAMPLES = ("c326", "c3295", "c2715")


def reference_row(model_dir, sample_id):
    with (model_dir / "test_per_image.csv").open(encoding="utf-8-sig", newline="") as stream:
        return next(row for row in csv.DictReader(stream) if Path(row["filename"]).stem == sample_id)


def inspect(sample_id):
    source = ROOT / "dataset" / "sample" / "test"
    with Image.open(source / "img" / f"{sample_id}.jpg") as image:
        rgb = image.convert("RGB")
    with Image.open(source / "lbl" / f"{sample_id}.png") as label:
        truth = np.asarray(label.convert("L")) > 127
    if rgb.size != (256, 256) or truth.shape != (256, 256):
        raise ValueError("The sample image and mask must both be 256×256.")

    results = []
    for directory, display_name in MODELS:
        folder = ROOT / "results" / directory
        with ZipFile(folder / "masks.zip") as archive:
            with Image.open(BytesIO(archive.read(f"{sample_id}.png"))) as pred:
                mask = np.asarray(pred.convert("L")) > 127
        tp_mask, fp_mask, fn_mask = mask & truth, mask & ~truth, ~mask & truth
        counts = {"tp": int(tp_mask.sum()), "fp": int(fp_mask.sum()), "fn": int(fn_mask.sum())}
        counts["tn"] = truth.size - sum(counts.values())
        row = reference_row(folder, sample_id)
        for key, value in counts.items():
            if value != int(row[key]):
                raise ValueError(f"{sample_id} {display_name} {key} differs from the test CSV.")

        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        overlay = np.asarray(rgb).copy()
        overlay[tp_mask] = (24, 205, 109)
        overlay[fp_mask] = (247, 144, 33)
        overlay[fn_mask] = (238, 64, 62)
        results.append({
            "model": display_name,
            "overlay": Image.fromarray(overlay),
            "dice": 2 * tp / (2 * tp + fp + fn),
            "thin_hits": int(row["skeleton_hit_le_2"]),
            "thin_gt": int(row["skeleton_gt_le_2"]),
            **counts,
        })
    return rgb, Image.fromarray((truth * 255).astype(np.uint8)).convert("RGB"), results


def save_comparison(rgb, label, results, path):
    panel = Image.new("RGB", (5 * 256 + 6 * 12, 338), "#f3f5f7")
    draw = ImageDraw.Draw(panel)
    cards = [("Input", rgb, ""), ("Ground truth", label, "255 = crack")]
    cards.extend(
        (row["model"], row["overlay"],
         f"Dice {row['dice']:.2%} | thin SR {row['thin_hits']}/{row['thin_gt']}")
        for row in results
    )
    for i, (title, image, metrics) in enumerate(cards):
        x = 12 + 268 * i
        panel.paste(image, (x, 32))
        draw.text((x, 12), title, fill="#142d42")
        draw.text((x, 298), metrics, fill="#142d42")
    draw.text((12, 320), "Green = TP    Orange = FP    Red = FN", fill="#142d42")
    panel.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", choices=SAMPLES, default="c326")
    parser.add_argument("--output", type=Path, default=Path("bcl256_comparison.png"))
    args = parser.parse_args()
    rgb, label, results = inspect(args.id)
    for row in results:
        print(f"{args.id} {row['model']:8} Dice {row['dice']:.2%} "
              f"thin SR {row['thin_hits']}/{row['thin_gt']} "
              f"FP {row['fp']} FN {row['fn']}")
    save_comparison(rgb, label, results, args.output)
    print(f"PASS: the three saved masks match the test CSV. Saved {args.output}")


if __name__ == "__main__":
    main()
