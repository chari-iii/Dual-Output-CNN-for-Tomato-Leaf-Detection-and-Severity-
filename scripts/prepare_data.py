"""Phase 1: Download tomato PlantVillage subset, deduplicate, split, and generate severity pseudo-labels."""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys
import zipfile
import zlib
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from remotezip import RemoteZip
from sklearn.model_selection import train_test_split
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.severity import (
    DEFAULT_HUE_GREEN_HIGH,
    DEFAULT_HUE_GREEN_LOW,
    DEFAULT_SAT_MIN,
    DEFAULT_VAL_MIN,
    estimate_severity,
)

PLANTVILLAGE_ZIP_URL = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/data.zip"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SEED = 42


def clean_class_name(raw_folder: str) -> str:
    """Convert PlantVillage folder name like 'Tomato___Early_blight' to 'Early_blight'."""
    name = raw_folder
    if name.startswith("Tomato___"):
        name = name[len("Tomato___"):]
    return name.replace(" ", "_")


def coalesce_ranges(infos: list[zipfile.ZipInfo], max_gap: int = 65536, max_chunk: int = 32 * 1024 * 1024):
    """Group sorted ZipInfos into contiguous HTTP byte-range clusters."""
    sorted_infos = sorted(infos, key=lambda i: i.header_offset)
    clusters: list[tuple[int, int, list[zipfile.ZipInfo]]] = []
    for info in sorted_infos:
        est_end = info.header_offset + 30 + len(info.filename.encode("utf-8")) + info.compress_size + 1024
        if not clusters:
            clusters.append((info.header_offset, est_end, [info]))
            continue
        c_start, c_end, c_items = clusters[-1]
        if info.header_offset - c_end <= max_gap and (est_end - c_start) <= max_chunk:
            clusters[-1] = (c_start, max(c_end, est_end), c_items + [info])
        else:
            clusters.append((info.header_offset, est_end, [info]))
    return clusters


def download_tomato_subset(data_dir: Path, force: bool = False) -> None:
    """Stream only raw/color/Tomato___* entries from PlantVillage data.zip via HTTP range requests."""
    existing_jpgs = list(data_dir.glob("*/*.jpg")) if data_dir.exists() else []
    if len(existing_jpgs) >= 17000 and not force:
        print(f"Found {len(existing_jpgs)} existing .jpg files in {data_dir}; skipping download.")
        return

    print(f"Fetching zip index from {PLANTVILLAGE_ZIP_URL} ...")
    with RemoteZip(PLANTVILLAGE_ZIP_URL) as rz:
        tomato_infos = [
            i for i in rz.infolist()
            if "raw/color/Tomato" in i.filename and not i.is_dir()
        ]

    clusters = coalesce_ranges(tomato_infos)
    total_bytes = sum(end - start for start, end, _ in clusters)
    print(f"Downloading {len(tomato_infos)} images across {len(clusters)} byte-range clusters ({total_bytes / 1e6:.1f} MB)...")

    session = requests.Session()
    extracted = 0
    with tqdm(total=len(tomato_infos), unit="img") as pbar:
        for start, end, items in clusters:
            headers = {"Range": f"bytes={start}-{end}"}
            resp = session.get(PLANTVILLAGE_ZIP_URL, headers=headers, timeout=120)
            resp.raise_for_status()
            buf = resp.content

            for info in items:
                rel_off = info.header_offset - start
                sig = buf[rel_off : rel_off + 4]
                if sig != b"PK\x03\x04":
                    raise ValueError(f"Bad local header signature for {info.filename}: {sig!r}")
                fname_len, extra_len = struct.unpack_from("<HH", buf, rel_off + 26)
                payload_start = rel_off + 30 + fname_len + extra_len
                payload = buf[payload_start : payload_start + info.compress_size]
                if info.compress_type == zipfile.ZIP_DEFLATED:
                    raw_bytes = zlib.decompress(payload, -zlib.MAX_WBITS)
                elif info.compress_type == zipfile.ZIP_STORED:
                    raw_bytes = payload
                else:
                    raise ValueError(f"Unsupported compression {info.compress_type} for {info.filename}")

                if (zlib.crc32(raw_bytes) & 0xFFFFFFFF) != info.CRC:
                    raise ValueError(f"CRC mismatch for {info.filename}")

                parts = info.filename.split("/")
                cls_name = clean_class_name(parts[-2])
                stem = Path(parts[-1]).stem
                out_dir = data_dir / cls_name
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"{stem}.jpg"
                out_path.write_bytes(raw_bytes)
                extracted += 1
                pbar.update(1)

    print(f"Extracted {extracted} images to {data_dir}.")


def find_and_remove_duplicates(data_dir: Path) -> pd.DataFrame:
    """Check file SHA-256 and decoded pixel MD5; remove duplicates to prevent data leakage."""
    all_files = sorted(data_dir.glob("*/*.jpg"))
    seen_sha: dict[str, Path] = {}
    seen_px: dict[str, Path] = {}
    exact_dups = []
    pixel_dups = []
    cross_class_dups = []
    records = []

    for path in tqdm(all_files, desc="Hashing & checking duplicates", unit="img"):
        cls_name = path.parent.name
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()

        if sha in seen_sha:
            orig = seen_sha[sha]
            exact_dups.append((str(path.relative_to(data_dir)), str(orig.relative_to(data_dir))))
            if orig.parent.name != cls_name:
                cross_class_dups.append((str(path.relative_to(data_dir)), str(orig.relative_to(data_dir))))
            path.unlink()
            continue

        img = cv2.imread(str(path))
        if img is None:
            print(f"WARNING: unreadable image removed: {path}")
            path.unlink()
            continue
        px_hash = hashlib.md5(img.tobytes()).hexdigest()

        if px_hash in seen_px:
            orig = seen_px[px_hash]
            pixel_dups.append((str(path.relative_to(data_dir)), str(orig.relative_to(data_dir))))
            if orig.parent.name != cls_name:
                cross_class_dups.append((str(path.relative_to(data_dir)), str(orig.relative_to(data_dir))))
            path.unlink()
            continue

        seen_sha[sha] = path
        seen_px[px_hash] = path
        records.append({
            "filepath": path.relative_to(PROJECT_ROOT).as_posix(),
            "class_name": cls_name,
            "sha256": sha,
            "pixel_md5": px_hash,
        })

    print("\n=== Duplicate Check Result ===")
    print(f"Total scanned: {len(all_files)}")
    print(f"Exact file SHA-256 duplicates removed: {len(exact_dups)}")
    print(f"Decoded pixel-identical duplicates removed: {len(pixel_dups)}")
    print(f"Cross-class duplicates found: {len(cross_class_dups)}")
    print(f"Unique images kept: {len(records)}")
    for dup, orig in (exact_dups + pixel_dups)[:10]:
        print(f"  removed {dup} (duplicate of {orig})")

    return pd.DataFrame(records)


def print_class_counts(df: pd.DataFrame) -> None:
    """Print class distribution table and flag imbalance."""
    counts = df["class_name"].value_counts().sort_index()
    total = len(df)
    max_c, min_c = int(counts.max()), int(counts.min())
    ratio = max_c / max(min_c, 1)

    print("\n=== Class Counts ===")
    print(f"{'Class':<38} {'Count':>7} {'Share':>8}")
    print("-" * 55)
    for cls, cnt in counts.items():
        print(f"{cls:<38} {cnt:>7d} {100.0 * cnt / total:>7.2f}%")
    print("-" * 55)
    print(f"{'Total':<38} {total:>7d} {100.0:>7.2f}%")
    print(f"\nImbalance flag: max/min ratio = {ratio:.2f}x ({counts.idxmax()}={max_c} vs {counts.idxmin()}={min_c}).")
    if ratio >= 3.0:
        print("WARNING: Significant class imbalance detected (>=3x). Stratified splitting is required; class weights or macro-F1 reporting recommended.")


def assign_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Stratified 70/15/15 train/val/test split with fixed random seed."""
    classes = sorted(df["class_name"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    df = df.copy()
    df["label"] = df["class_name"].map(class_to_idx)

    train_idx, temp_idx = train_test_split(
        df.index, test_size=0.30, stratify=df["label"], random_state=seed
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=df.loc[temp_idx, "label"], random_state=seed
    )
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"

    # Leakage sanity check
    tr_px = set(df.loc[train_idx, "pixel_md5"])
    va_px = set(df.loc[val_idx, "pixel_md5"])
    te_px = set(df.loc[test_idx, "pixel_md5"])
    assert not (tr_px & va_px) and not (tr_px & te_px) and not (va_px & te_px), "Leakage across splits!"
    print(f"\nSplit counts (seed={seed}): train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)} (0 shared hashes).")
    return df


def compute_and_plot_severity(
    df: pd.DataFrame, sat_min: int, val_min: int, hue_low: int, hue_high: int, results_dir: Path
) -> pd.DataFrame:
    """Compute severity pseudo-labels and save histogram + 12-image sample grid."""
    results_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    severities = []
    for rel in tqdm(
        df["filepath"], desc=f"Computing severity (S>{sat_min}, V>{val_min}, H:{hue_low}-{hue_high})", unit="img"
    ):
        img = cv2.imread(str(PROJECT_ROOT / rel))
        severities.append(
            estimate_severity(img, sat_min=sat_min, val_min=val_min, hue_low=hue_low, hue_high=hue_high)
        )
    df["severity"] = severities

    print(f"\n=== Severity Pseudo-Label Stats (sat>{sat_min}, val>{val_min}, hue in [{hue_low}, {hue_high}]) ===")
    stats = df.groupby("class_name")["severity"].agg(["count", "mean", "median", "std", "min", "max"]).round(3)
    print(stats.to_string())

    # Plot per-class histograms (2x5 grid)
    classes = sorted(df["class_name"].unique())
    fig, axes = plt.subplots(2, 5, figsize=(18, 7), sharex=True, sharey=False)
    for ax, cls in zip(axes.flat, classes):
        vals = df.loc[df["class_name"] == cls, "severity"]
        color = "#2e8b57" if cls == "healthy" else "#d95f02"
        ax.hist(vals, bins=25, range=(0, 10), color=color, edgecolor="white", alpha=0.85)
        ax.axvline(vals.mean(), color="black", linestyle="--", linewidth=1.2, label=f"mean={vals.mean():.2f}")
        ax.set_title(cls.replace("_", " "), fontsize=9)
        ax.legend(fontsize=7)
        ax.set_xlim(0, 10)
    fig.suptitle(
        f"Severity Pseudo-Label Distribution per Class (HSV: S>{sat_min}, V>{val_min}, Green H={hue_low}-{hue_high})",
        fontsize=12,
        fontweight="bold",
    )
    fig.supxlabel("Severity Score (0 = healthy green, 10 = fully non-green leaf)")
    fig.supylabel("Image Count")
    plt.tight_layout()
    hist_path = results_dir / "severity_histogram.png"
    plt.savefig(hist_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved severity histogram to {hist_path}")

    # Sample grid of 12 images (covering healthy + varied diseases & low/mid/high severity)
    rng = np.random.default_rng(SEED)
    samples = []
    # Pick 2 healthy + 10 across the 9 disease classes (sorted by severity spread)
    healthy_df = df[df["class_name"] == "healthy"]
    samples.append(healthy_df.nsmallest(1, "severity").iloc[0])
    samples.append(healthy_df.sample(1, random_state=SEED).iloc[0])
    disease_classes = [c for c in classes if c != "healthy"]
    for i, cls in enumerate(disease_classes):
        sub = df[df["class_name"] == cls].sort_values("severity")
        q_idx = [int(0.2 * len(sub)), int(0.5 * len(sub)), int(0.85 * len(sub))][i % 3]
        samples.append(sub.iloc[min(q_idx, len(sub) - 1)])
    # Add 1 extra high-severity disease sample to reach 12
    high_row = df[df["class_name"] != "healthy"].nlargest(5, "severity").iloc[int(rng.integers(0, 5))]
    samples.append(high_row)

    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for ax, row in zip(axes.flat, samples[:12]):
        img_bgr = cv2.imread(str(PROJECT_ROOT / row["filepath"]))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(
            f"{row['class_name'].replace('_', ' ')}\nSeverity: {row['severity']:.2f} / 10",
            fontsize=8.5,
        )
        ax.axis("off")
    fig.suptitle("12 Sample Images with HSV Severity Pseudo-Labels", fontsize=12, fontweight="bold")
    plt.tight_layout()
    grid_path = results_dir / "sample_grid.png"
    plt.savefig(grid_path, dpi=150)
    plt.close(fig)
    print(f"Saved sample grid to {grid_path}")

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PlantVillage tomato dataset (Phase 1).")
    parser.add_argument("--force-download", action="store_true", help="Re-download even if data/ exists.")
    parser.add_argument("--sat-min", type=int, default=DEFAULT_SAT_MIN)
    parser.add_argument("--val-min", type=int, default=DEFAULT_VAL_MIN)
    parser.add_argument("--hue-low", type=int, default=DEFAULT_HUE_GREEN_LOW)
    parser.add_argument("--hue-high", type=int, default=DEFAULT_HUE_GREEN_HIGH)
    args = parser.parse_args()

    download_tomato_subset(DATA_DIR, force=args.force_download)
    df = find_and_remove_duplicates(DATA_DIR)
    print_class_counts(df)
    df = assign_splits(df, seed=SEED)
    df = compute_and_plot_severity(
        df,
        sat_min=args.sat_min,
        val_min=args.val_min,
        hue_low=args.hue_low,
        hue_high=args.hue_high,
        results_dir=RESULTS_DIR,
    )
    meta_path = DATA_DIR / "metadata.csv"
    df.to_csv(meta_path, index=False)
    print(f"Saved dataset metadata to {meta_path}")


if __name__ == "__main__":
    main()
