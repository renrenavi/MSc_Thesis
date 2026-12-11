"""
fetch_worldpop.py
------------------
REAL data-collection script -- run on a machine with normal internet
access (blocked from inside this project's original sandbox, same as
fetch_osm_data.py).

Downloads the WorldPop 2020, 100m-resolution, constrained population
count GeoTIFF for Nepal, then clips it to the Kathmandu Valley bbox and
converts it to a flat CSV of (lon, lat, population) grid-cell records --
so it can be read by anyone even without rasterio/geopandas installed.

Verified download URL (checked at the time this script was written --
WorldPop occasionally reorganises its file paths, so if the request
fails, go to https://hub.worldpop.org/geodata/summary?id=49839 and grab
the current direct .tif link, then pass it via --url):

    https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/NPL/npl_ppp_2020_UNadj_constrained.tif

This is the UN-adjusted version (cell values scaled so the national total
matches the UN estimate), the project's default since 2026-10-13 (see
docs/decisions.md). The version without the adjustment is the same file
name without "_UNadj"; in every cell it is exactly 1.4034 times larger.
Neither total matches the census, so quote the 2021 census for absolute
population figures, not this raster.

Each raster is saved under its own name, and the clipped CSV is named
after it (kathmandu_valley_<raster name>.csv), so the two versions never
overwrite each other.

Usage:
    pip install requests tifffile numpy
    python fetch_worldpop.py
    # or, if the URL above has moved:
    python fetch_worldpop.py --url https://.../some_other_file.tif
"""

import argparse
import os
import struct
import time
from pathlib import Path

import numpy as np
import requests
import tifffile

DEFAULT_URL = ("https://data.worldpop.org/GIS/Population/"
               "Global_2000_2020_Constrained/2020/BSGM/NPL/"
               "npl_ppp_2020_UNadj_constrained.tif")

BBOX = dict(lon_min=85.22, lon_max=85.53, lat_min=27.60, lat_max=27.80)  # Kathmandu Valley

OUT_DIR = Path("data/raw/worldpop")


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} ...")
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        written = 0
        # download to a temp name and rename only when complete: the main
        # block skips the download if the .tif exists, so a half-written
        # file must never be left under the final name
        tmp = dest.with_name(dest.name + ".part")
        try:
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    written += len(chunk)
                    if total:
                        print(f"\r  {written / 1e6:6.1f} / {total / 1e6:.1f} MB", end="")
            print()
            if total and written != total:
                raise RuntimeError(f"incomplete download: {written} of {total} bytes")
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"Saved to {dest}")


def read_geotiff_transform(path):
    """
    Parse just enough of the GeoTIFF tags (ModelPixelScaleTag=33550,
    ModelTiepointTag=33922) to build an affine transform, without gdal/
    rasterio. Returns (origin_lon, origin_lat, pixel_size_lon, pixel_size_lat).
    """
    with tifffile.TiffFile(path) as tf:
        page = tf.pages[0]
        tags = page.tags
        pixel_scale = tags[33550].value  # (scale_x, scale_y, scale_z)
        tiepoint = tags[33922].value      # (i, j, k, x, y, z) raster->model
        arr = page.asarray()
    scale_x, scale_y = pixel_scale[0], pixel_scale[1]
    origin_lon, origin_lat = tiepoint[3], tiepoint[4]
    return arr, origin_lon, origin_lat, scale_x, scale_y


def clip_and_export_csv(tif_path, out_csv):
    print("Reading GeoTIFF and parsing georeferencing tags ...")
    arr, origin_lon, origin_lat, px, py = read_geotiff_transform(tif_path)
    n_rows, n_cols = arr.shape
    print(f"  raster shape: {arr.shape}, pixel size ~{px:.5f} x {py:.5f} deg")

    col_min = max(0, int((BBOX["lon_min"] - origin_lon) / px))
    col_max = min(n_cols, int((BBOX["lon_max"] - origin_lon) / px))
    row_min = max(0, int((origin_lat - BBOX["lat_max"]) / py))
    row_max = min(n_rows, int((origin_lat - BBOX["lat_min"]) / py))

    sub = arr[row_min:row_max, col_min:col_max].astype(np.float64)
    nodata_mask = sub < 0
    sub[nodata_mask] = 0.0

    rows, cols = np.meshgrid(np.arange(row_min, row_max), np.arange(col_min, col_max), indexing="ij")
    lons = origin_lon + (cols + 0.5) * px
    lats = origin_lat - (rows + 0.5) * py

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    flat_lon, flat_lat, flat_pop = lons.ravel(), lats.ravel(), sub.ravel()
    tmp_csv = out_csv.with_name(out_csv.name + ".part")
    try:
        with open(tmp_csv, "w") as f:
            f.write("lon,lat,population\n")
            for lo, la, p in zip(flat_lon, flat_lat, flat_pop):
                if p > 0:
                    f.write(f"{lo:.6f},{la:.6f},{p:.4f}\n")
        os.replace(tmp_csv, out_csv)
    finally:
        tmp_csv.unlink(missing_ok=True)
    print(f"Wrote clipped population grid to {out_csv} "
          f"({(flat_pop > 0).sum()} populated cells)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--study-area", action="store_true",
                    help="clip to the study-area box (geo_utils.STUDY_AREA_BBOX, the three valley "
                         "districts) instead of the original rectangle; writes study_area_<raster>.csv")
    args = ap.parse_args()
    print("Access date/time (record this in data/SOURCES.md):",
          time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))

    tif_name = args.url.rsplit("/", 1)[-1]
    tif_path = OUT_DIR / tif_name
    if not tif_path.exists():
        download(args.url, tif_path)
    else:
        print(f"{tif_path} already downloaded, skipping.")

    if args.study_area:
        import sys
        sys.path.insert(0, "src")
        from geo_utils import STUDY_AREA_BBOX
        south, west, north, east = STUDY_AREA_BBOX
        BBOX.update(lon_min=west, lon_max=east, lat_min=south, lat_max=north)
        print(f"Clipping to the study-area box: {STUDY_AREA_BBOX}")
    prefix = "study_area" if args.study_area else "kathmandu_valley"
    clip_and_export_csv(tif_path, OUT_DIR / f"{prefix}_{Path(tif_name).stem}.csv")
    print("\nNext: replace synthetic_data population layer in run_pipeline.py "
          "with a loader over this CSV, reprojected via src/geo_utils.wgs84_to_utm45n.")
