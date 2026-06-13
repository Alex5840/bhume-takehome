from bhume import load, patch_for_plot, write_predictions, score
from bhume.baseline import global_median_shift
from bhume.geo import open_imagery
import rasterio
from rasterio.windows import from_bounds
import numpy as np
import geopandas as gpd
from shapely.geometry import mapping, shape
from shapely.affinity import translate
import pyproj
import math

VILLAGE = "data/34855_vadnerbhairav_chandavad_nashik"

print("Loading village...")
data = load(VILLAGE)
plots = data.plots

# ── Step 1: global shift is our base for every plot ──────────────────────
print("Computing global median shift...")
global_preds = global_median_shift(data)
global_lookup = {row["plot_number"]: row.geometry 
                 for _, row in global_preds.iterrows()}

# ── helpers ───────────────────────────────────────────────────────────────

def get_simple_geom(geom):
    if geom.geom_type == "MultiPolygon":
        return max(geom.geoms, key=lambda g: g.area)
    return geom

transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

def get_edge_signal(geom):
    """Sample the edge raster under a plot. Returns mean strength."""
    simple = get_simple_geom(geom)
    minx, miny, maxx, maxy = simple.bounds
    left, bottom = transformer.transform(minx, miny)
    right, top   = transformer.transform(maxx, maxy)
    pad = 20
    try:
        with rasterio.open(data.boundaries_path) as src:
            window = from_bounds(left-pad, bottom-pad, right+pad, top+pad, src.transform)
            arr = src.read(1, window=window).astype(float)
        return float(arr.mean()) if arr.size > 0 else 0.0
    except Exception:
        return 0.0

def find_edge_shift(geom, max_shift_m=20, steps=9):
    """
    Search for dx,dy that maximises boundary alignment with edge raster.
    Only called when edge signal is already strong.
    Returns (dx, dy, improvement_ratio).
    """
    simple = get_simple_geom(geom)
    minx, miny, maxx, maxy = simple.bounds
    left_b, bottom_b = transformer.transform(minx, miny)
    right_b, top_b   = transformer.transform(maxx, maxy)
    pad = 50

    try:
        with rasterio.open(data.boundaries_path) as src:
            window = from_bounds(
                left_b-pad, bottom_b-pad, right_b+pad, top_b+pad,
                src.transform
            )
            edge_img = src.read(1, window=window).astype(float)
    except Exception:
        return 0, 0, 0

    if edge_img.size == 0:
        return 0, 0, 0

    left  = left_b  - pad
    bottom= bottom_b- pad
    right = right_b + pad
    top   = top_b   + pad
    H, W  = edge_img.shape
    px_x  = (right - left) / W
    px_y  = (top - bottom) / H

    # Pre-convert coords to mercator once
    coords_merc = [
        transformer.transform(lon, lat)
        for lon, lat in list(simple.exterior.coords)
    ]

    def score_shift(dx, dy):
        total, count = 0.0, 0
        for mx, my in coords_merc:
            px = int((mx + dx - left) / px_x)
            py = int((top - (my + dy)) / px_y)
            if 0 <= px < W and 0 <= py < H:
                total += edge_img[py, px]
                count += 1
        return total / count if count > 0 else 0

    baseline = score_shift(0, 0)
    best_score, best_dx, best_dy = baseline, 0, 0

    for dx in np.linspace(-max_shift_m, max_shift_m, steps):
        for dy in np.linspace(-max_shift_m, max_shift_m, steps):
            s = score_shift(dx, dy)
            if s > best_score:
                best_score, best_dx, best_dy = s, dx, dy

    improvement = (best_score - baseline) / (baseline + 1e-6)
    return best_dx, best_dy, improvement

def shift_geom_metres(geom, dx_m, dy_m):
    c = geom.centroid
    lat_rad = math.radians(c.y)
    dlon = dx_m / (111320 * math.cos(lat_rad))
    dlat = dy_m / 111320
    return translate(geom, xoff=dlon, yoff=dlat)

# ── main loop ─────────────────────────────────────────────────────────────

print(f"Processing {len(plots)} plots...")
results = []

for count, (i, row) in enumerate(plots.iterrows()):
    if count % 200 == 0:
        print(f"  {count}/{len(plots)}...")

    geom     = row.geometry
    plot_num = row["plot_number"]

    # Always start from globally-shifted geometry
    base_geom = global_lookup.get(plot_num, geom)
    simple    = get_simple_geom(base_geom)

    # ── area ratio ────────────────────────────────────────────────────
    recorded = row.get("recorded_area_sqm")
    drawn    = row.get("map_area_sqm")
    if recorded and drawn and drawn > 0:
        ratio = recorded / drawn
    else:
        ratio = 1.0

    # Bad area ratio → flag, moving won't help
    if ratio < 0.4 or ratio > 2.5:
        results.append({
            "plot_number": plot_num,
            "status":      "flagged",
            "confidence":  None,
            "method_note": f"area ratio {ratio:.2f} — area problem",
            "geometry":    mapping(geom),
        })
        continue

    # ── edge signal strength ──────────────────────────────────────────
    strength = get_edge_signal(simple)

    # Very weak signal → flag, we can't see the real boundary
    if strength < 6:
        results.append({
            "plot_number": plot_num,
            "status":      "flagged",
            "confidence":  None,
            "method_note": f"edge signal too weak ({strength:.1f})",
            "geometry":    mapping(base_geom),
        })
        continue

    # ── decide: refine with edge shift or keep global shift ──────────
    # Only attempt edge refinement when signal is strong enough
    if strength > 25:
        dx, dy, improvement = find_edge_shift(simple)
        # Only accept the edge shift if it clearly improved alignment
        if improvement > 0.15:
            corrected = shift_geom_metres(base_geom, dx, dy)
            note = f"global+edge ({dx:.1f}m,{dy:.1f}m) imp={improvement:.2f}"
        else:
            corrected = base_geom
            note = f"global shift only (edge gain small)"
    else:
        corrected = base_geom
        note = f"global shift (moderate signal {strength:.1f})"

  # ── confidence: signals that actually track correctness ───────────
    # Area ratio close to 1.0 = placement problem = fixable
    area_conf = max(0.0, 1.0 - abs(1.0 - ratio) * 2.0)

    # Global-shift-only plots are MORE reliable (edge shift adds noise)
    # So reward plots where we didn't need to apply a risky edge shift
    if strength > 25:
        dx, dy, improvement = find_edge_shift(simple)
        # Fix: properly bound improvement to 0-1
        improvement = min(1.0, max(0.0, (improvement - 1) / 10.0)) if improvement > 1 else improvement
        if improvement > 0.15:
            method_conf = 0.5  # edge shift applied — less certain
        else:
            method_conf = 0.8  # stayed with global shift — more certain
    else:
        method_conf = 0.85  # moderate signal → global shift → reliable

    confidence = (
        0.4 * area_conf   +
        0.6 * method_conf
    )
    confidence = round(min(0.95, max(0.05, confidence)), 3)

    results.append({
        "plot_number": plot_num,
        "status":      "corrected",
        "confidence":  confidence,
        "method_note": note,
        "geometry":    mapping(corrected),
    })

# ── save and score ────────────────────────────────────────────────────────

print("Saving predictions...")
gdf = gpd.GeoDataFrame(
    {
        "plot_number": [r["plot_number"] for r in results],
        "status":      [r["status"]      for r in results],
        "confidence":  [r["confidence"]  for r in results],
        "method_note": [r["method_note"] for r in results],
        "geometry":    [shape(r["geometry"]) for r in results],
    },
    crs="EPSG:4326"
)

write_predictions(f"{VILLAGE}/predictions.geojson", gdf)
print("Saved predictions.geojson")

result = score(gdf, data)
print(result)