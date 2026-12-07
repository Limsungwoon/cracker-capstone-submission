"""Rebuild the team's BCL256 folders from the original ZIP and split manifest."""

import argparse
import csv
from collections import Counter
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageOps


def relative_path(value):
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid archive path: {value}")
    return path


def locate_original(member_by_path, expected):
    if expected in member_by_path:
        return member_by_path[expected]
    tail = PurePosixPath(*expected.parts[1:])
    if tail in member_by_path:
        return member_by_path[tail]
    raise KeyError(f"Original BCL ZIP member not found: {expected}")


def save_row(archive, members, row, destination):
    image_path = relative_path(row["image"])
    mask_path = relative_path(row["mask"])
    original_image = locate_original(members, relative_path(row["original_image"]))
    original_mask = locate_original(members, relative_path(row["original_mask"]))
    image = archive.read(original_image)
    with Image.open(BytesIO(image)) as decoded:
        if decoded.size != (256, 256) or decoded.format != "JPEG":
            raise ValueError(f"Expected original 256×256 JPG: {row['id']}")
    with Image.open(BytesIO(archive.read(original_mask))) as label:
        grayscale = label.convert("L")
        if grayscale.size != (256, 256):
            raise ValueError(f"Invalid mask dimensions: {row['id']}")
        histogram = grayscale.histogram()
        if sum(histogram[1:255]) or histogram[0] != int(row["crack_pixels"]):
            raise ValueError(f"Unexpected mask polarity or crack pixel count: {row['id']}")
        inverted = ImageOps.invert(grayscale)
    for path in (image_path,mask_path):
        (destination / path).parent.mkdir(parents=True, exist_ok=True)
    (destination / image_path).write_bytes(image)
    inverted.save(destination / mask_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_zip", type=Path, help="Bridge Crack Library.zip from Dataverse")
    parser.add_argument("destination", type=Path, help="Parent directory for BridgeCrack_256")
    parser.add_argument("--ids", nargs="+", help="Optional subset of original image IDs.")
    args = parser.parse_args()
    manifest = Path(__file__).with_name("metadata") / "split_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if args.ids:
        requested = set(args.ids)
        rows = [row for row in rows if row["id"] in requested]
        if {row["id"] for row in rows} != requested:
            parser.error("At least one requested ID is absent from the manifest.")
    with ZipFile(args.raw_zip) as archive:
        members = {relative_path(info.filename): info for info in archive.infolist() if not info.is_dir()}
        for row in rows:
            save_row(archive, members, row, args.destination)
    counts = Counter(row["split"] for row in rows)
    print("Images written by split:", dict(counts))


if __name__ == "__main__":
    main()
