#!/usr/bin/env python3
"""
Preprocess 2025 cotton trial raw TIFFs → Arrow IPC shards compatible with
preprocessed_dataset.py (state.json + data-NNNNN.arrow format).

Data layout
-----------
  MS session1 (PCM4/JOLINTP4)  : 9-band uint16 TIFF, W=19718 H=134460
  MS session2 (PCM3/JOLINT05)  : 9-band uint16 TIFF, W=32770 H=134671
  LiDAR stack (both sessions)  : 10-band float32 TIFF, W=13240 H=21744
  Groundtruth PCM4              : 168 plots, cols 2-7,  ranges 2-29
  Groundtruth PCM3              : 840 plots, cols 3-38, ranges 2-29
  SDCYLD column index           : 100 (0-based in raw DataFrame)

Band stack written per tile: [H, R, G, B, N, E]  (6 channels = HRGBNR)
  H = LiDAR band 1 (height above ground)
  R,G,B,N,E = MS bands 1-5

Output
------
  s3://bay-biotech-cv-np-cvdata-511690853002/
    PBT-AI-CV-poc/cottonFT/ARD/PREPROCESSED/2025_HRGBNR/
      state.json
      data-00000.arrow  …  data-XXXXX.arrow

Usage
-----
  python scripts/preprocess_2025.py [--target-height 1276] [--target-width 214]
                                    [--shard-size 64] [--dry-run]
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.windows import Window
from rasterio.warp import reproject, calculate_default_transform

# ---------------------------------------------------------------------------
# S3 bucket / key constants
# ---------------------------------------------------------------------------
BUCKET = "bay-biotech-cv-np-cvdata-511690853002"
BASE_PREFIX = "PBT-AI-CV-poc/cotton_yield_prediction/dataset/2025"

SESSIONS: dict[str, dict[str, Any]] = {
    "PCM4": {
        "ms_key": f"{BASE_PREFIX}/multispectral/session1/9yrshc_Monsanto-JOLINTP4_202511062153-rgbRGBNE.tif",
        "gt_key": f"{BASE_PREFIX}/groundtruth/Ground Truth_PCM4_Planting Session_ 2025 JOLI.NT.P4.xlsx",
        "ms_bands": [1, 2, 3, 4, 5],  # R, G, B, NIR, RedEdge from 9-band TIFF
    },
    "PCM3": {
        "ms_key": f"{BASE_PREFIX}/multispectral/session2/9yrshc_Monsanto-JOLINT05_202511062240-rgbRGBNE.tif",
        "gt_key": f"{BASE_PREFIX}/groundtruth/Ground Truth_PCM3 Planting Session_ 2025 JOLI.NT.05.xlsx",
        "ms_bands": [1, 2, 3, 4, 5],
    },
}
LIDAR_KEY = f"{BASE_PREFIX}/LIDAR/9yrshc_Monsanto_JOLI.NT.05-JOLI.NT.P4_STACK_202511061854.tif"
LIDAR_BAND = 1  # height above ground

OUTPUT_PREFIX = "PBT-AI-CV-poc/cottonFT/ARD/PREPROCESSED/2025_HRGBNR"

# GT Excel structure (row/col indices, 0-based, header=None read)
GT_DATA_START_ROW = 14   # First row containing numeric Set Entry IDs
GT_COL_COLUMN    = 1     # field Column position
GT_COL_RANGE     = 5     # field Range position
GT_COL_SDCYLD    = 100   # Seed Cotton Yield


# ---------------------------------------------------------------------------
# Ground-truth parsing
# ---------------------------------------------------------------------------

def parse_groundtruth(gt_key: str) -> pd.DataFrame:
    """Return DataFrame with columns: set_entry_id, field_col, field_range, sdcyld."""
    s3 = boto3.client("s3")
    data = s3.get_object(Bucket=BUCKET, Key=gt_key)["Body"].read()
    df = pd.read_excel(io.BytesIO(data), sheet_name="Set Entry Table", header=None)

    data_rows = df.iloc[GT_DATA_START_ROW:, :].reset_index(drop=True)
    valid_mask = data_rows.iloc[:, 0].apply(lambda x: str(x).strip().isdigit())
    plots = data_rows[valid_mask].copy()

    result = pd.DataFrame({
        "set_entry_id": plots.iloc[:, 0].astype(str),
        "field_col":    pd.to_numeric(plots.iloc[:, GT_COL_COLUMN],  errors="coerce"),
        "field_range":  pd.to_numeric(plots.iloc[:, GT_COL_RANGE],   errors="coerce"),
        "sdcyld":       pd.to_numeric(plots.iloc[:, GT_COL_SDCYLD],  errors="coerce"),
    }).reset_index(drop=True)

    # Drop rows where yield or position is missing
    before = len(result)
    result = result.dropna(subset=["field_col", "field_range", "sdcyld"]).reset_index(drop=True)
    dropped = before - len(result)
    if dropped:
        print(f"  Dropped {dropped} plots with missing col/range/sdcyld")

    return result


# ---------------------------------------------------------------------------
# Tile-grid helpers
# ---------------------------------------------------------------------------

def compute_tile_grid(plots: pd.DataFrame, img_width: int, img_height: int) -> dict[str, Any]:
    """
    Map field (Column, Range) integers to pixel offsets.

    Columns increase left→right in the image (x / width axis).
    Ranges  increase top→bottom in the image (y / height axis).
    """
    sorted_cols   = sorted(plots["field_col"].unique().astype(int).tolist())
    sorted_ranges = sorted(plots["field_range"].unique().astype(int).tolist())

    n_cols   = len(sorted_cols)
    n_ranges = len(sorted_ranges)

    tile_w = img_width  // n_cols
    tile_h = img_height // n_ranges

    col_to_idx   = {c: i for i, c in enumerate(sorted_cols)}
    range_to_idx = {r: i for i, r in enumerate(sorted_ranges)}

    return {
        "n_cols":       n_cols,
        "n_ranges":     n_ranges,
        "tile_w":       tile_w,
        "tile_h":       tile_h,
        "col_to_idx":   col_to_idx,
        "range_to_idx": range_to_idx,
    }


# ---------------------------------------------------------------------------
# Per-tile extraction
# ---------------------------------------------------------------------------

def read_ms_tile(
    src: rasterio.DatasetReader,
    bands: list[int],
    col_off: int,
    row_off: int,
    tile_w: int,
    tile_h: int,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """Read and resize an MS TIFF window → float32 array [len(bands), target_h, target_w]."""
    window = Window(col_off, row_off, tile_w, tile_h)
    data = src.read(
        indexes=bands,
        window=window,
        out_shape=(len(bands), target_h, target_w),
        resampling=Resampling.bilinear,
    ).astype(np.float32)

    # Handle NoData (very large negative or zero based on uint16)
    nodata = src.nodata
    if nodata is not None:
        data[data == nodata] = 0.0
    data = np.clip(data, 0, None)  # clip negatives

    return data


def read_lidar_tile(
    lidar_src: rasterio.DatasetReader,
    ms_src: rasterio.DatasetReader,
    col_off: int,
    row_off: int,
    tile_w: int,
    tile_h: int,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """
    Extract LiDAR height tile aligned to the MS window.

    Strategy: compute geographic bounds of the MS window, then
    read LiDAR at those geographic bounds, resampling to target_h×target_w.
    """
    # Geographic bounds of this MS plot window
    ms_window = Window(col_off, row_off, tile_w, tile_h)
    ms_transform = rasterio.windows.transform(ms_window, ms_src.transform)
    # Upper-left and lower-right in geographic coords
    ul_x = ms_transform.c
    ul_y = ms_transform.f
    lr_x = ul_x + ms_transform.a * tile_w
    lr_y = ul_y + ms_transform.e * tile_h  # e is negative

    west  = min(ul_x, lr_x)
    east  = max(ul_x, lr_x)
    north = max(ul_y, lr_y)
    south = min(ul_y, lr_y)

    # Map geographic bounds → LiDAR pixel window
    lidar_window = rasterio.windows.from_bounds(
        west, south, east, north,
        transform=lidar_src.transform,
    )
    lidar_window = lidar_window.intersection(
        Window(0, 0, lidar_src.width, lidar_src.height)
    )

    # If intersection is empty or trivially small, return zeros
    if lidar_window.width < 1 or lidar_window.height < 1:
        return np.zeros((1, target_h, target_w), dtype=np.float32)

    lidar_data = lidar_src.read(
        indexes=[LIDAR_BAND],
        window=lidar_window,
        out_shape=(1, target_h, target_w),
        resampling=Resampling.bilinear,
    ).astype(np.float32)

    # Replace NoData with 0
    nodata = lidar_src.nodata
    if nodata is not None:
        lidar_data[lidar_data == nodata] = 0.0

    # Replace extreme negative values (common nodata pattern: -999, -3.4e38)
    lidar_data[lidar_data < -100] = 0.0
    lidar_data = np.clip(lidar_data, 0, None)

    return lidar_data


# ---------------------------------------------------------------------------
# Arrow shard writer
# ---------------------------------------------------------------------------

def write_arrow_shard(records: list[tuple[float, np.ndarray]]) -> bytes:
    """
    Serialize (label, image[C,H,W]) records to Arrow IPC stream bytes.

    Schema: label: float64, image: list<list<list<float32>>>
    """
    labels = [float(lbl) for lbl, _ in records]
    # Store images as nested Python lists [C][H][W]
    images = [img.tolist() for _, img in records]

    label_arr = pa.array(labels, type=pa.float64())
    image_arr = pa.array(images)  # pyarrow infers nested list type

    table = pa.table({"label": label_arr, "image": image_arr})

    buf = io.BytesIO()
    with ipc.new_stream(buf, table.schema) as writer:
        writer.write_table(table)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main preprocessing
# ---------------------------------------------------------------------------

def preprocess_session(
    session_name: str,
    session_cfg: dict[str, Any],
    lidar_src: rasterio.DatasetReader,
    target_h: int,
    target_w: int,
    shard_size: int,
    dry_run: bool,
) -> list[tuple[float, np.ndarray]]:
    """Process one session; returns list of (label, image_array) tuples."""
    s3 = boto3.client("s3")

    print(f"\n{'='*70}")
    print(f"Session: {session_name}")

    # Parse groundtruth
    print(f"  Parsing groundtruth: {session_cfg['gt_key']}")
    plots = parse_groundtruth(session_cfg["gt_key"])
    print(f"  Plots with valid data: {len(plots)}")

    # Open MS TIFF
    ms_uri = f"s3://{BUCKET}/{session_cfg['ms_key']}"
    print(f"  Opening MS TIFF: {ms_uri}")
    ms_src = rasterio.open(ms_uri)
    print(f"  TIFF dimensions: W={ms_src.width} H={ms_src.height} bands={ms_src.count}")

    # Compute tile grid
    grid = compute_tile_grid(plots, ms_src.width, ms_src.height)
    print(f"  Grid: {grid['n_cols']} cols × {grid['n_ranges']} ranges")
    print(f"  Native tile size: {grid['tile_w']} × {grid['tile_h']} → target: {target_w} × {target_h}")

    records: list[tuple[float, np.ndarray]] = []
    skipped = 0

    for i, row in plots.iterrows():
        fc = int(row["field_col"])
        fr = int(row["field_range"])
        yield_val = float(row["sdcyld"])

        if fc not in grid["col_to_idx"] or fr not in grid["range_to_idx"]:
            skipped += 1
            continue

        col_idx   = grid["col_to_idx"][fc]
        range_idx = grid["range_to_idx"][fr]
        col_off   = col_idx   * grid["tile_w"]
        row_off   = range_idx * grid["tile_h"]

        if dry_run:
            records.append((yield_val, np.zeros((6, target_h, target_w), dtype=np.float32)))
            continue

        try:
            ms_tile = read_ms_tile(
                ms_src,
                session_cfg["ms_bands"],
                col_off, row_off,
                grid["tile_w"], grid["tile_h"],
                target_w, target_h,
            )
            lidar_tile = read_lidar_tile(
                lidar_src, ms_src,
                col_off, row_off,
                grid["tile_w"], grid["tile_h"],
                target_w, target_h,
            )
            # Stack: [H, R, G, B, N, E]
            tile = np.concatenate([lidar_tile, ms_tile], axis=0)  # [6, H, W]
            records.append((yield_val, tile))

        except Exception as exc:
            print(f"  WARNING: skipping plot col={fc} range={fr}: {exc}")
            skipped += 1

        if (len(records) % 50) == 0 and len(records) > 0:
            print(f"  Processed {len(records)}/{len(plots)} plots ...", end="\r")

    ms_src.close()
    print(f"\n  Done: {len(records)} tiles extracted, {skipped} skipped")
    return records


def upload_dataset(
    all_records: list[tuple[float, np.ndarray]],
    shard_size: int,
    output_prefix: str,
    dry_run: bool,
) -> None:
    """Write Arrow shards + state.json to S3."""
    s3 = boto3.client("s3")
    shards = [all_records[i:i + shard_size] for i in range(0, len(all_records), shard_size)]
    data_files = []

    print(f"\nWriting {len(shards)} shards ({shard_size} tiles each) → s3://{BUCKET}/{output_prefix}/")

    for shard_idx, shard in enumerate(shards):
        filename = f"data-{shard_idx:05d}.arrow"
        s3_key = f"{output_prefix}/{filename}"

        if not dry_run:
            arrow_bytes = write_arrow_shard(shard)
            s3.put_object(Bucket=BUCKET, Key=s3_key, Body=arrow_bytes)

        data_files.append({"filename": filename})
        print(f"  Shard {shard_idx+1}/{len(shards)}: {filename} ({len(shard)} records)", end="\r")

    print()

    # Write state.json
    state = {"_data_files": data_files}
    state_key = f"{output_prefix}/state.json"
    if not dry_run:
        s3.put_object(
            Bucket=BUCKET,
            Key=state_key,
            Body=json.dumps(state, indent=2).encode(),
        )
    print(f"  state.json written: {state_key} ({len(data_files)} shards listed)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess 2025 cotton trial data for model training")
    parser.add_argument("--target-height", type=int, default=1276, help="Output tile height in pixels")
    parser.add_argument("--target-width",  type=int, default=214,  help="Output tile width in pixels")
    parser.add_argument("--shard-size",    type=int, default=64,   help="Arrow records per shard file")
    parser.add_argument("--output-prefix", default=OUTPUT_PREFIX,  help="S3 output prefix (no s3://bucket/)")
    parser.add_argument("--sessions",      nargs="+", default=list(SESSIONS.keys()),
                        choices=list(SESSIONS.keys()), help="Which sessions to process")
    parser.add_argument("--dry-run",       action="store_true",
                        help="Parse and grid-compute only; skip S3 TIFF reads and writes")
    args = parser.parse_args()

    print(f"Target tile size : {args.target_height} H × {args.target_width} W")
    print(f"Shard size       : {args.shard_size}")
    print(f"Output prefix    : s3://{BUCKET}/{args.output_prefix}")
    print(f"Sessions         : {args.sessions}")
    print(f"Dry run          : {args.dry_run}")

    # Open LiDAR once for all sessions
    lidar_uri = f"s3://{BUCKET}/{LIDAR_KEY}"
    print(f"\nOpening LiDAR TIFF: {lidar_uri}")
    lidar_src = rasterio.open(lidar_uri)
    print(f"  LiDAR dimensions: W={lidar_src.width} H={lidar_src.height} bands={lidar_src.count}")

    all_records: list[tuple[float, np.ndarray]] = []

    for session_name in args.sessions:
        records = preprocess_session(
            session_name,
            SESSIONS[session_name],
            lidar_src,
            args.target_height,
            args.target_width,
            args.shard_size,
            args.dry_run,
        )
        all_records.extend(records)

    lidar_src.close()

    print(f"\nTotal tiles collected: {len(all_records)}")

    # Summary statistics
    if all_records:
        labels = np.array([r[0] for r in all_records])
        print(f"SDCYLD stats: min={labels.min():.2f}  max={labels.max():.2f}  mean={labels.mean():.2f}  std={labels.std():.2f}")

    if not args.dry_run:
        upload_dataset(all_records, args.shard_size, args.output_prefix, args.dry_run)
        print(f"\nPreprocessing complete → s3://{BUCKET}/{args.output_prefix}/")
        print(f"\nTo train on this dataset:")
        print(f"  python scripts/train.py \\")
        print(f"    --architecture vit \\")
        print(f"    --s3-prefix s3://{BUCKET}/PBT-AI-CV-poc/cottonFT/ARD/PREPROCESSED/ \\")
        print(f"    --dataset 2025_HRGBNR \\")
        print(f"    --channels hrgbnr \\")
        print(f"    --target-height {args.target_height} \\")
        print(f"    --target-width  {args.target_width} \\")
        print(f"    --execution-mode sagemaker-submit")
    else:
        print("\nDry run complete — no data written.")


if __name__ == "__main__":
    main()
