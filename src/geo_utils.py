"""
geo_utils.py
------------
Minimal-dependency geospatial helpers, written from scratch because this
execution environment cannot install pyproj / shapely / geopandas.

Everything here is standard, well-established math (Snyder's transverse
Mercator formulas for UTM projection; the haversine formula for
great-circle distance; a standard ray-casting point-in-polygon test), not
approximations invented for this project. If you later run this on a
machine with pyproj/shapely available, you can swap these functions for
`pyproj.Transformer` / `shapely` equivalents with no change to anything
downstream — the function signatures here were kept deliberately close to
what those libraries return (x, y in metres; boolean masks).

Target CRS: EPSG:32645 (WGS84 / UTM zone 45N), matching the thesis
methodology (Section 9).
"""

import numpy as np

# WGS84 ellipsoid constants
_A = 6378137.0  # semi-major axis (m)
_F = 1 / 298.257223563  # flattening
_E2 = _F * (2 - _F)  # eccentricity squared
_K0 = 0.9996  # UTM scale factor
_UTM_ZONE = 45
_LON0 = np.radians(-183 + _UTM_ZONE * 6)  # central meridian for zone 45 = 87°E
_FALSE_EASTING = 500000.0
_FALSE_NORTHING = 0.0  # northern hemisphere


def wgs84_to_utm45n(lon, lat):
    """
    Project WGS84 lon/lat (degrees, scalars or numpy arrays) to
    EPSG:32645 (UTM zone 45N) x/y in metres, using Snyder's transverse
    Mercator series formulas (the same formulas PROJ implements under the
    hood for this projection family).
    """
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    dlon = lon_r - _LON0

    e2 = _E2
    ep2 = e2 / (1 - e2)
    N = _A / np.sqrt(1 - e2 * np.sin(lat_r) ** 2)
    T = np.tan(lat_r) ** 2
    C = ep2 * np.cos(lat_r) ** 2
    A_ = dlon * np.cos(lat_r)

    M = _A * (
        (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * lat_r
        - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * lat_r)
        + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * lat_r)
        - (35 * e2 ** 3 / 3072) * np.sin(6 * lat_r)
    )

    x = _K0 * N * (
        A_
        + (1 - T + C) * A_ ** 3 / 6
        + (5 - 18 * T + T ** 2 + 72 * C - 58 * ep2) * A_ ** 5 / 120
    ) + _FALSE_EASTING

    y = _K0 * (
        M
        + N * np.tan(lat_r) * (
            A_ ** 2 / 2
            + (5 - T + 9 * C + 4 * C ** 2) * A_ ** 4 / 24
            + (61 - 58 * T + T ** 2 + 600 * C - 330 * ep2) * A_ ** 6 / 720
        )
    ) + _FALSE_NORTHING

    return x, y


def haversine_m(lon1, lat1, lon2, lat2):
    """Great-circle distance in metres between WGS84 point(s)."""
    lon1, lat1, lon2, lat2 = map(lambda v: np.radians(np.asarray(v, dtype=np.float64)),
                                  (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    R = 6371008.8  # mean Earth radius, m
    return R * c


def point_in_polygon(px, py, poly_x, poly_y):
    """
    Standard ray-casting point-in-polygon test (Jordan curve theorem).
    poly_x, poly_y: 1-D arrays of the polygon's vertices (planar coords,
    e.g. already projected with wgs84_to_utm45n). Works for a single
    point (px, py scalars).
    """
    n = len(poly_x)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly_x[i], poly_y[i]
        xj, yj = poly_x[j], poly_y[j]
        intersect = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / (yj - yi + 1e-15) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


def points_in_polygon_mask(px, py, poly_x, poly_y):
    """Vectorised-ish wrapper of point_in_polygon over arrays of points."""
    px = np.asarray(px)
    py = np.asarray(py)
    mask = np.zeros(len(px), dtype=bool)
    for k in range(len(px)):
        mask[k] = point_in_polygon(px[k], py[k], poly_x, poly_y)
    return mask


def grid_over_bbox(xmin, ymin, xmax, ymax, cell_size):
    """
    Build cell-centre coordinates for a regular square grid over a
    projected bounding box (metres). Mirrors what you'd get iterating
    cell centres of a rasterio-style raster of the same resolution.
    Returns (xs, ys, n_cols, n_rows) where xs/ys are 1-D arrays of every
    cell centre (row-major, same order a flattened raster array would be).
    """
    n_cols = int(np.ceil((xmax - xmin) / cell_size))
    n_rows = int(np.ceil((ymax - ymin) / cell_size))
    col_idx, row_idx = np.meshgrid(np.arange(n_cols), np.arange(n_rows))
    xs = xmin + (col_idx.ravel() + 0.5) * cell_size
    ys = ymax - (row_idx.ravel() + 0.5) * cell_size  # raster-style: row 0 = top
    return xs, ys, n_cols, n_rows


# Study area for the real-data runs (docs/decisions.md, 2026-10-13): the
# municipalities of the three Kathmandu Valley districts (Kathmandu,
# Lalitpur, Bhaktapur). This box is the envelope of those three districts
# in OpenStreetMap (south 27.403, west 85.188, north 27.818, east 85.566),
# rounded outwards; data are fetched for the box and the loader then keeps
# only the cells inside the municipalities. Order: south, west, north, east.
STUDY_AREA_BBOX = (27.40, 85.18, 27.83, 85.57)
STUDY_AREA_DISTRICTS = ("Kathmandu", "Lalitpur", "Bhaktapur")
