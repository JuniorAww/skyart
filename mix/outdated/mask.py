from PIL import Image
import numpy as np
import cv2
import math
from skimage.segmentation import slic
from skimage.color import rgb2lab

PANORAMA_FN = "vladik"
PLANE_FN = "629.png"
OUT_FN = "pano_with_pixel_art.png"

plane_height = 15.0
meters_per_pixel = 0.05
yaw_deg = 0.0
blend_strength = 1.0
use_depth_blur = True

pano_img = Image.open(PANORAMA_FN).convert("RGB")
plane_img = Image.open(PLANE_FN).convert("RGBA")

pano_w, pano_h = pano_img.size
plane_w, plane_h = plane_img.size

pano_np = np.array(pano_img)
plane_np = np.array(plane_img)

hsv = cv2.cvtColor(pano_np, cv2.COLOR_RGB2HSV)
lower_blue = np.array([85, 30, 100])
upper_blue = np.array([160, 255, 255])
sky_mask = cv2.inRange(hsv, lower_blue, upper_blue)
v = hsv[:,:,2]
sky_mask = cv2.bitwise_and(sky_mask, (v>80).astype(np.uint8)*255)
sky_bool = sky_mask > 0

lab = rgb2lab(pano_np)
labels = slic(pano_np, n_segments=600, compactness=10, start_label=0)
num_labels = labels.max() + 1
superpixel_mask = np.zeros((pano_h, pano_w), dtype=bool)

for label in range(num_labels):
    mask = labels == label
    L_mean = lab[:,:,0][mask].mean()
    sat_mean = cv2.cvtColor(pano_np, cv2.COLOR_RGB2HSV)[:,:,1][mask].mean()
    if L_mean > 20 and sat_mean < 60:
        superpixel_mask[mask] = True

apply_mask = sky_bool | superpixel_mask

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
t[valid_dir] = plane_height / (dy[valid_dir])
px = t * dx
pz = t * dz

yaw = math.radians(yaw_deg)
cosy = math.cos(yaw)
siny = math.sin(yaw)
u = px * cosy + pz * siny
v = -px * siny + pz * cosy

tex_width_m = plane_w * meters_per_pixel
tex_height_m = plane_h * meters_per_pixel
tx = (u / meters_per_pixel) + (plane_w / 2.0)
ty = (-v / meters_per_pixel) + (plane_h / 2.0)

in_tex = (tx >= 0) & (tx < plane_w) & (ty >= 0) & (ty < plane_h) & valid_dir
apply_mask = apply_mask & in_tex

result = pano_np.astype(np.float32)
tex_rgb = plane_np[:,:,0:3].astype(np.float32)
tex_a = plane_np[:,:,3].astype(np.float32) / 255.0
tx_i = np.clip(np.round(tx).astype(int), 0, plane_w-1)
ty_i = np.clip(np.round(ty).astype(int), 0, plane_h-1)

ys_idx, xs_idx = np.nonzero(apply_mask)

for yi, xi in zip(ys_idx, xs_idx):
    sx = tx_i[yi, xi]
    sy = ty_i[yi, xi]
    a = tex_a[sy, sx] * blend_strength
    if a <= 0.001:
        continue
    src_col = tex_rgb[sy, sx]
    dst_col = result[yi, xi, :3]
    out = (1.0 - a) * dst_col + a * src_col
    if use_depth_blur:
        blur = min(10, t[yi, xi]*2)
        out = cv2.GaussianBlur(np.expand_dims(out,0).astype(np.float32), (0,0), sigmaX=blur, sigmaY=blur)[0,0]
        result[yi, xi, :3] = out

out_img = Image.fromarray(np.clip(result.astype(np.uint8), 0, 255))
out_img.save(OUT_FN)
print("Готово:", OUT_FN)
