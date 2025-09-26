from PIL import Image
import numpy as np
import cv2
import math
from skimage.segmentation import slic
from skimage.color import rgb2lab
from skimage.util import img_as_float

PANORAMA_FN = "panoramas/3.jpg"
PLANE_FN = "629.png"
OUT_FN = "pano_with_pixel_art.png"

plane_height = 15.0
meters_per_pixel = 0.05
yaw_deg = 0.0
blend_strength = 1.0
enable_distance_blur = True

pano_img = Image.open(PANORAMA_FN).convert("RGB")
plane_img = Image.open(PLANE_FN).convert("RGBA")
pano_w, pano_h = pano_img.size
plane_w, plane_h = plane_img.size

pano_np = np.array(pano_img)
plane_np = np.array(plane_img)

lab_img = rgb2lab(img_as_float(pano_np))
segments = slic(lab_img, n_segments=800, compactness=20, start_label=1)

region_stats = {}
for seg_id in np.unique(segments):
    mask = segments == seg_id
    region = pano_np[mask]
    lab_region = lab_img[mask]
    L_std = np.std(lab_region[:,0])
    ab_std = np.std(lab_region[:,1:3])
    mean_size = np.sum(mask)
    lab = cv2.cvtColor(pano_np, cv2.COLOR_RGB2LAB)
    L_img = lab[:,:,0].astype(np.float32)  # яркостный канал всего изображения
    L_crop = (L_img * mask_superpixel).astype(np.float32)  # маска применяется к изображению
    grad = cv2.Laplacian(L_crop, cv2.CV_64F)
    grad_std = np.std(grad[mask_superpixel])
    region_stats[seg_id] = {
        "L_std": L_std,
        "ab_std": ab_std,
        "size": mean_size,
        "grad_std": grad_std,
        "mean_L": np.mean(lab_region[:,0]),
        "mean_ab": np.mean(lab_region[:,1:3], axis=0)
    }

largest_region = max(region_stats.items(), key=lambda x: x[1]["size"])[0]
ref_L = region_stats[largest_region]["mean_L"]
ref_ab = region_stats[largest_region]["mean_ab"]

sky_mask = np.zeros((pano_h, pano_w), dtype=bool)
for seg_id, stats in region_stats.items():
    dL = abs(stats["mean_L"] - ref_L)
    dab = np.linalg.norm(stats["mean_ab"] - ref_ab)
    if stats["grad_std"] < 8 and stats["ab_std"] < 5 and (dL < 35 and dab < 25):
        sky_mask[segments == seg_id] = True

hsv = cv2.cvtColor(pano_np, cv2.COLOR_RGB2HSV)
v_channel = hsv[:,:,2]
sky_mask &= v_channel > 30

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

eps = 1e-9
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
apply_mask = sky_mask & in_tex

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
    if enable_distance_blur:
        a *= 1.0 - min(1.0, t[yi, xi] / 200.0)
    if a <= 0.001:
        continue
    src_col = tex_rgb[sy, sx]
    dst_col = result[yi, xi, :3]
    out = (1.0 - a) * dst_col + a * src_col
    result[yi, xi, :3] = out

out_img = Image.fromarray(np.clip(result.astype(np.uint8), 0, 255))
out_img.save(OUT_FN)
print("Готово:", OUT_FN)
