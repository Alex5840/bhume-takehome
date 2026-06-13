from bhume import load, patch_for_plot
import rasterio
import numpy as np
from PIL import Image, ImageDraw
import math

# Load the village
data = load("data/34855_vadnerbhairav_chandavad_nashik")
plots = data.plots

# Pick the first plot, handle both Polygon and MultiPolygon
row = plots.iloc[0]
geom_raw = row.geometry

# If MultiPolygon, take the largest part
if geom_raw.geom_type == "MultiPolygon":
    geom = max(geom_raw.geoms, key=lambda g: g.area)
    print("MultiPolygon — using largest part")
else:
    geom = geom_raw
    print("Polygon — using directly")

print(f"Plot: {row['plot_number']}")

# Open imagery
with rasterio.open(data.imagery_path) as src:
    patch = patch_for_plot(src, geom)

img_array = patch.image
img = Image.fromarray(img_array.astype(np.uint8))
draw = ImageDraw.Draw(img)

def geom_to_patch_pixels(geom, bounds, img_w, img_h):
    left, bottom, right, top = bounds
    coords = list(geom.exterior.coords)
    pixels = []
    for lon, lat in coords:
        x = lon * 20037508.34 / 180
        y = math.log(math.tan((90 + lat) * math.pi / 360)) / (math.pi / 180)
        y = y * 20037508.34 / 180
        px = int((x - left) / (right - left) * img_w)
        py = int((top - y) / (top - bottom) * img_h)
        pixels.append((px, py))
    return pixels

pixel_coords = geom_to_patch_pixels(geom, patch.bounds, img.width, img.height)

draw.polygon(pixel_coords, outline="red")
draw.line(pixel_coords, fill="red", width=2)

img.save("boundary_example.png")
print("Saved boundary_example.png!")