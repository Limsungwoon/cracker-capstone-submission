from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_config(path: str | Path = "configs/swin_upernet.yaml") -> tuple[dict[str, Any], Path]:
    config_path = resolve_project_path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return config, config_path


def manifest_path(config: dict[str, Any]) -> Path:
    return resolve_project_path(config["data"]["manifest"])


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "sample_id", "dataset", "subset", "role", "split", "width", "height",
        "image_path_abs", "mask_path_abs", "gt_reference_abs",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest is empty or missing columns: {sorted(required)}")
    for row in rows:
        row["width"] = int(row["width"])
        row["height"] = int(row["height"])
        row["subset"] = str(row.get("subset", "") or "")
    return rows


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def subset_name(row: dict[str, Any]) -> str:
    return str(row.get("subset", "") or "").strip().lower()
