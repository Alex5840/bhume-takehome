from bhume import load, patch_for_plot
from bhume.geo import open_imagery
import rasterio
from rasterio.windows import from_bounds
import numpy as np
from PIL import Image, ImageDraw
import json
import math
import pyproj
from shapely.geometry import shape

VILLAGE = "data/34855_vadnerbhairav_chandavad_nashik"

data = load(VILLAGE)
truths = data.example_truths

# Load predictions
with open(f"{VILLAGE}/predictions.geojson") as f:
    preds = json.load(f)

pred_lookup = {}
for feat in preds["features"]:
    pn = feat["properties"]["plot_number"]
    pred_lookup[pn] = {
        "geom": shape(feat["geometry"]),
        "conf": feat["properties"]["confidence"],
        "note": feat["properties"]["method_note"],
    }

transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

def geom_to_pixels(geom, bounds, W, H):
    """Convert a shapely geometry to pixel coords within a patch."""
    left, bottom, right, top = bounds
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda g: g.area)
    coords = list(geom.exterior.coords)
    pixels = []
    for lon, lat in coords:
        mx, my = transformer.transform(lon, lat)
        px = int((mx - left) / (right - left) * W)
        py = int((top - my) / (top - bottom) * H)
        pixels.append((px, py))
    return pixels

def get_patch_bounds(geom, pad=80):
    """Get mercator bounds around a geometry with padding."""
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda g: g.area)
    minx, miny, maxx, maxy = geom.bounds
    left, bottom = transformer.transform(minx, miny)
    right, top   = transformer.transform(maxx, maxy)
    return left-pad, bottom-pad, right+pad, top+pad

print("Generating comparison images for all 6 example plots...")

for idx, (_, truth_row) in enumerate(truths.iterrows()):
    pn = truth_row["plot_number"]
    true_geom = truth_row.geometry
    
    if pn not in pred_lookup:
        print(f"Plot {pn} not in predictions, skipping")
        continue

    pred_geom = pred_lookup[pn]["geom"]
    conf      = pred_lookup[pn]["conf"]
    
    # Get original (official) geometry from plots
    orig_row  = data.plots[data.plots["plot_number"] == pn].iloc[0]
    orig_geom = orig_row.geometry

    # Compute IoU
    iou = pred_geom.intersection(true_geom).area / pred_geom.union(true_geom).area

    # Get bounds around the truth geometry
    bounds = get_patch_bounds(true_geom, pad=80)
    left, bottom, right, top = bounds

    # Read satellite image patch
    with rasterio.open(data.imagery_path) as src:
        window = from_bounds(left, bottom, right, top, src.transform)
        rgb = src.read([1, 2, 3], window=window)  # (3, H, W)
        rgb = np.moveaxis(rgb, 0, -1)             # (H, W, 3)

    H, W = rgb.shape[:2]
    img = Image.fromarray(rgb.astype(np.uint8))

    # Make it bigger so we can see it clearly
    scale = 2
    img = img.resize((W * scale, H * scale), Image.NEAREST)
    W2, H2 = img.size
    draw = ImageDraw.Draw(img)

    def draw_geom(geom, color, width=2):
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        coords = list(geom.exterior.coords)
        pixels = []
        for lon, lat in coords:
            mx, my = transformer.transform(lon, lat)
            px = int((mx - left) / (right - left) * W2)
            py = int((top - my) / (top - bottom) * H2)
            pixels.append((px, py))
        draw.line(pixels + [pixels[0]], fill=color, width=width)

    # Draw all 3 boundaries
    draw_geom(orig_geom, color="red",   width=2)  # official (wrong)
    draw_geom(pred_geom, color="yellow",width=2)  # our prediction
    draw_geom(true_geom, color="lime",  width=2)  # ground truth

    # Add legend text
    draw.text((5, 5),  "RED    = official (wrong)", fill="red")
    draw.text((5, 20), "YELLOW = our prediction",   fill="yellow")
    draw.text((5, 35), "GREEN  = ground truth",     fill="lime")
    draw.text((5, 55), f"Plot {pn}  IoU={iou:.3f}  conf={conf}", fill="white")

    fname = f"check_plot_{pn}.png"
    img.save(fname)
    print(f"Saved {fname}  (IoU={iou:.3f})")

print("\nDone! Open the check_plot_*.png files to see results.")