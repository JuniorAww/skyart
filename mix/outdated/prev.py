from PIL import Image
import numpy as np
import cv2
import math

PANORAMA_FN = "panoramas/5.jpg"
PLANE_FN = "751.png"
OUT_FN = "pano_pixel_art.png"

plane_height = 7.0
meters_per_pixel = 0.07
yaw_deg = 0.0
blend_strength = 1.0
max_blur_sigma = 2.0  # reduced blur

# --- load images
pano_img = Image.open(PANORAMA_FN).convert("RGBA")
plane_img = Image.open(PLANE_FN).convert("RGBA")

pano_w, pano_h = pano_img.size
plane_w, plane_h = plane_img.size

pano_np = np.array(pano_img).astype(np.float32)
plane_np = np.array(plane_img).astype(np.float32)

# --- compute projection
xs = np.arange(pano_w)
ys = np.arange(pano_h)
X, Y = np.meshgrid(xs, ys)

theta = (X / pano_w) * 2.0 * math.pi - math.pi
phi = (0.5 - Y / pano_h) * math.pi

cos_phi = np.cos(phi)
sin_phi = np.sin(phi)
cos_theta = np.cos(theta)
sin_theta = np.sin(theta)

dx = cos_phi * cos_theta
dy = sin_phi
dz = cos_phi * sin_theta

valid_dir = dy > 1e-6
t = np.zeros_like(dy, dtype=np.float32)
t[valid_dir] = plane_height / (dy[valid_dir] + 1e-9)

px = t * dx
pz = t * dz

yaw = math.radians(yaw_deg)
cosy = math.cos(yaw)
siny = math.sin(yaw)

u = px * cosy + pz * siny
v = -px * siny + pz * cosy

tx = (u / meters_per_pixel) + (plane_w / 2.0)
ty = (-v / meters_per_pixel) + (plane_h / 2.0)

in_tex = (tx >= 0) & (tx < plane_w) & (ty >= 0) & (ty < plane_h) & valid_dir
tx_i = np.clip(np.round(tx).astype(int), 0, plane_w - 1)
ty_i = np.clip(np.round(ty).astype(int), 0, plane_h - 1)

# --- distance factor for blur
dist_factor = np.zeros_like(t)
dist_factor[in_tex] = np.clip(t[in_tex] / 50.0, 0.0, 1.0)

tex_rgb = plane_np[..., :3]
tex_a = plane_np[..., 3:4] / 255.0

blurred_tex = cv2.GaussianBlur(tex_rgb, (0, 0), sigmaX=max_blur_sigma)

# --- fully vectorized blending
result = np.zeros_like(pano_np, dtype=np.float32)

src_colors = (1 - dist_factor[..., None]) * tex_rgb[ty_i, tx_i] + dist_factor[..., None] * blurred_tex[ty_i, tx_i]
src_alpha = tex_a[ty_i, tx_i] * blend_strength

mask = in_tex[..., None]
result[..., :3] = (1 - src_alpha * mask) * result[..., :3] + src_alpha * mask * src_colors
result[..., 3] = 255 * mask[..., 0]

out_img = Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))
out_img.save(OUT_FN, quality=90)
print("Saved optimized pixel-art panorama:", OUT_FN)
