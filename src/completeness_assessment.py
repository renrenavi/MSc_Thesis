"""
completeness_assessment.py
---------------------------
Objective 1 of the thesis requires "formally assess[ing] the
completeness and reliability of each layer in a low-resource urban
context." This module does that assessment generically -- per-zone
feature density and a simple completeness flag -- so it can run
unchanged over either the synthetic demo layers or the real OSM/WorldPop
data once fetched.

On real data, swap the synthetic point layers below for the real ones
loaded from data/raw/osm/*.csv (fetch_osm_data.py) and report this
table in Section 10 of the thesis alongside each source's access date.
"""

import numpy as np


def zone_feature_density(point_xy, zone_id, n_zones, zone_area_km2):
    """
    point_xy: (x, y) not actually used except for count; kept for API
        symmetry with a version that might weight by distance-to-zone-edge.
    zone_id: (n_points,) zone index (0..n_zones-1) each point falls in,
        as computed against the demand-grid's zone assignment.
    zone_area_km2: (n_zones,) area of each zone.
    Returns a dict: zone -> features_per_km2
    """
    counts = np.bincount(zone_id, minlength=n_zones)
    density = counts / np.maximum(zone_area_km2, 1e-9)
    return counts, density


def flag_low_completeness(density, low_threshold_pct=25):
    """
    Zones below the given percentile of feature density are flagged as
    'low completeness' -- i.e. likely under-mapped rather than genuinely
    feature-sparse. This is exactly the caveat the thesis's Limitations
    section (Section 16) already names for OSM/WorldPop coverage in
    peripheral districts -- this function is what would let you show it
    numerically rather than just asserting it.
    """
    threshold = np.percentile(density, low_threshold_pct)
    return density <= threshold, threshold


def report(zone_id, n_zones, zone_area_km2, layer_name="feature"):
    counts, density = zone_feature_density(None, zone_id, n_zones, zone_area_km2)
    flagged, threshold = flag_low_completeness(density)
    print(f"\n{layer_name} completeness by zone:")
    for z in range(n_zones):
        marker = "  <-- LOW COMPLETENESS" if flagged[z] else ""
        print(f"  zone {z:2d}: {counts[z]:5d} features, "
              f"{density[z]:7.2f} /km2{marker}")
    print(f"  ({flagged.sum()}/{n_zones} zones flagged below the "
          f"{threshold:.2f}/km2 completeness threshold)")
    return dict(counts=counts, density=density, flagged=flagged, threshold=threshold)
