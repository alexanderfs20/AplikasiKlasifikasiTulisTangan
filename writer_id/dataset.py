from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

JPEG_EXT = {".jpg", ".jpeg", ".jpe", ".jfif"}
PAGE_MIN_HEIGHT = 1000


def scan_dataset(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(root)
    entries = []                                       
    for writer in sorted(os.listdir(root)):
        folder = root / writer
        if not folder.is_dir():
            continue
        for fname in sorted(os.listdir(folder)):
            p = folder / fname
            e = {"label": writer, "file": fname, "path": str(p), "status": "ok",
                 "width": None, "height": None, "note": "", "md5": None}
            entries.append(e)
            if p.is_dir():
                e["status"] = "skip_subfolder"; continue
            if p.suffix.lower() not in JPEG_EXT:
                e["status"] = "skip_not_jpeg_ext"; continue
            try:
                with Image.open(p) as im:
                    fmt, (e["width"], e["height"]) = im.format, im.size
                    im.verify()
            except Exception:
                e["status"] = "skip_unreadable"; continue
            if fmt != "JPEG":
                e["status"] = "skip_not_jpeg_content"; e["note"] = fmt; continue
            if e["height"] >= PAGE_MIN_HEIGHT and e["height"] > e["width"]:
                e["status"] = "skip_full_page"; continue
            e["md5"] = hashlib.md5(p.read_bytes()).hexdigest()

    groups = defaultdict(list)
    for e in entries:
        if e["status"] == "ok":
            groups[e["md5"]].append(e)
    for dup in groups.values():
        if len(dup) == 1:
            continue
        if len({e["label"] for e in dup}) > 1:
            for e in dup:
                e["status"] = "skip_duplicate_cross_writer"
                e["note"] = ", ".join(f"{d['label']}/{d['file']}" for d in dup if d is not e)
            continue
        keep = min(dup, key=lambda e: (len(e["file"]), e["file"]))
        for e in dup:
            if e is not keep:
                e["status"] = "skip_duplicate"; e["note"] = f"sama dengan {keep['file']}"

    report = pd.DataFrame(entries).drop(columns="md5")
    data = report.loc[report["status"] == "ok", ["path", "label"]].reset_index(drop=True)
    return data, report.drop(columns="path")
