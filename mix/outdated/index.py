from PIL import Image
import numpy as np
import cv2
import math

PANORAMA_FN = "panoramas/3.jpg"
PLANE_FN = "629.png"
OUT_FN = "pano_with_pixel_art.png"

plane_height = 15.0 # высота плоскости над камерой (единицы условные)
meters_per_pixel = 0.2 # масштаб: сколько метров = 1 пиксель текстуры
yaw_deg = 0.0 # поворот плоскости вокруг вертикали в градусах
blend_strength = 1.0 # 0..1: сила наложения (1 = полная замена по alpha)

UPSCALE_FACTOR = 2 # во сколько раз заранее увеличить изображение текстуры
ALPHA_BLUR_KSIZE = (1, 1) # размытие alpha для более гладкого наложения (легкая нагрузка)
WINDOW_EDGE_DENSITY_THR = 0.015 # порог плотности краев внутри компонента неба для распознавания окна
WINDOW_AREA_RATIO_MAX = 0.20 # не будем считать окно слишком большие компоненты неба
SUN_MASK_RADIUS_RATIO = 0.01 # радиус маски солнца от ширины панорамы
SUN_MASK_FALLOFF = 0.2 # насколько сильно вырезать из неба (0..1) — 1 = полностью убрать

pano_img = Image.open(PANORAMA_FN).convert("RGB")
plane_img = Image.open(PLANE_FN).convert("RGBA")

orig_plane_w, orig_plane_h = plane_img.size
plane_img = plane_img.resize((orig_plane_w * UPSCALE_FACTOR, orig_plane_h * UPSCALE_FACTOR), Image.LANCZOS)
plane_w, plane_h = plane_img.size
meters_per_pixel = meters_per_pixel / UPSCALE_FACTOR 

pano_w, pano_h = pano_img.size

pano_np = np.array(pano_img) # RGB uint8
plane_np = np.array(plane_img) # RGBA uint8

hsv = cv2.cvtColor(pano_np, cv2.COLOR_RGB2HSV)

lower_blue = np.array([85, 30, 100])
upper_blue = np.array([160, 255, 255])
mask = cv2.inRange(hsv, lower_blue, upper_blue)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

v = hsv[:, :, 2]
mask = cv2.bitwise_and(mask, (v > 80).astype(np.uint8) * 255)

sky_bool = mask > 0 # boolean mask

gray = cv2.cvtColor(pano_np, cv2.COLOR_RGB2GRAY)
edges = cv2.Canny(gray, 50, 150) # 0/255

sky_u8 = (sky_bool.astype(np.uint8) * 255)
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(sky_u8, connectivity=8)

pano_area = pano_w * pano_h

for lab in range(1, num_labels):
    x, y, w, h, area = stats[lab]
    if area <= 0:
        continue
    # ограничение по размеру: не удаляем слишком большие области (например весь небосвод)
    if area > pano_area * WINDOW_AREA_RATIO_MAX:
        continue
    # вычислим плотность краев внутри bounding box компоненты
    comp_mask = (labels == lab)
    # edge density: доля пикселей в bbox, где есть edge & в компоненте
    bbox_edges = edges[y:y + h, x:x + w] > 0
    bbox_comp = comp_mask[y:y + h, x:x + w]
    edge_count = int(np.count_nonzero(bbox_edges & bbox_comp))
    comp_area = int(np.count_nonzero(bbox_comp))
    if comp_area == 0:
        continue
    edge_density = edge_count / float(comp_area)
    # heuristics: если много краев — вероятно окно/фасад
    if edge_density > WINDOW_EDGE_DENSITY_THR:
        # удаляем из sky_bool те пиксели в компоненте, где есть краевые структуры (расширим краевые пиксели чтобы убрать рамки)
        erode_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        # расширим edges немного, чтобы захватить рамки
        bbox_edges_dilated = cv2.dilate(bbox_edges.astype(np.uint8) * 255, erode_k, iterations=2) > 0
        # Обновляем глобальную маску: выключаем те пиксели (в компоненте) которые имеют edges_dilated = True
        global_bbox_slice = (slice(y, y + h), slice(x, x + w))
        comp_inds = np.nonzero(bbox_comp & bbox_edges_dilated)
        # comp_inds - coordinates inside bbox; set corresponding sky_bool to False
        if comp_inds[0].size > 0:
            yy = comp_inds[0] + y
            xx = comp_inds[1] + x
            sky_bool[yy, xx] = False

sky_mask_u8 = (sky_bool.astype(np.uint8) * 255)
sky_mask_u8 = cv2.morphologyEx(sky_mask_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
sky_mask_u8 = cv2.morphologyEx(sky_mask_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
sky_bool = sky_mask_u8 > 0

v_img = v # HSV value channel
if np.any(sky_bool):
    masked_v = v_img.copy()
    masked_v[~sky_bool] = 0
    # позиция максимума
    flat_idx = np.argmax(masked_v)
    sun_y, sun_x = np.unravel_index(flat_idx, masked_v.shape)
    # создадим мягкую круговую маску вокруг солнца и вырежем из sky_bool
    max_dim = max(pano_w, pano_h)
    sun_radius = int(max_dim * SUN_MASK_RADIUS_RATIO)
    # создаем расстояние и плавную маску
    Yc, Xc = np.ogrid[:pano_h, :pano_w]
    dist = np.sqrt((Xc - sun_x) ** 2 + (Yc - sun_y) ** 2)
    sun_falloff = np.clip(1.0 - (dist / (sun_radius + 1e-9)), 0.0, 1.0) # 1 at center -> 0 at radius
    # Apply soft removal: полностью убрать центр и частично края
    remove_thresh = SUN_MASK_FALLOFF * 0.5
    remove_mask = sun_falloff > remove_thresh
    # выключаем пиксели в sky_bool в зоне remove_mask
    sky_bool[remove_mask] = False
else:
# если не найдено небо, просто ничего не делаем
    sun_x = sun_y = None

xs = np.arange(pano_w)
ys = np.arange(pano_h)
X, Y = np.meshgrid(xs, ys)

theta = (X / pano_w) * 2.0 * math.pi - math.pi
phi = (0.5 - Y / pano_h) * math.pi # y=0 -> phi=pi/2

cos_phi = np.cos(phi)
sin_phi = np.sin(phi)
cos_theta = np.cos(theta)
sin_theta = np.sin(theta)

dx = cos_phi * cos_theta
dy = sin_phi
dz = cos_phi * sin_theta

eps = 1e-9
valid_dir = dy > 1e-6 # только если луч смотрит вверх (dy>0)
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
ty = (-v / meters_per_pixel) + (plane_h / 2.0) # минус чтобы положительные v шли вверх по текстуре

in_tex = (tx >= 0) & (tx < plane_w) & (ty >= 0) & (ty < plane_h) & valid_dir

apply_mask = sky_bool & in_tex

result = pano_np.astype(np.float32)

tex_rgba = plane_np.astype(np.float32) # RGBA
tex_rgb = tex_rgba[:, :, 0:3] # R,G,B
tex_a = tex_rgba[:, :, 3] / 255.0 # alpha [0..1]

map_x = tx.astype(np.float32)
map_y = ty.astype(np.float32)

map_x[~in_tex] = 0.0
map_y[~in_tex] = 0.0

src_rgb = tex_rgb # R,G,B float32

sampled_r = cv2.remap(src_rgb[:, :, 0], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
sampled_g = cv2.remap(src_rgb[:, :, 1], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
sampled_b = cv2.remap(src_rgb[:, :, 2], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
sampled_rgb = np.stack([sampled_r, sampled_g, sampled_b], axis=2) # float32

sampled_a = cv2.remap(tex_a, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

#sampled_a_blurred = cv2.GaussianBlur(sampled_a, ALPHA_BLUR_KSIZE, 0)

#alpha_presence = (sampled_a_blurred > 0.02).astype(np.float32)

#rgb_blurred = cv2.GaussianBlur(sampled_rgb, (3, 3), 0)
#sampled_rgb = sampled_rgb * (1.0 - 0.35 * alpha_presence[..., None]) + rgb_blurred * (0.35 * alpha_presence[..., None])

if sun_x is not None:
    Yc, Xc = np.ogrid[:pano_h, :pano_w]
    dist = np.sqrt((Xc - sun_x) ** 2 + (Yc - sun_y) ** 2)
    sun_radius = int(max(pano_w, pano_h) * SUN_MASK_RADIUS_RATIO)
    sun_falloff = np.clip(1.0 - (dist / (sun_radius + 1e-9)), 0.0, 1.0) # 1 at center
    # мягкая вырезка — чем ближе к центру, тем сильнее уменьшаем alpha
    sun_cut = sun_falloff * SUN_MASK_FALLOFF
    #sampled_a_blurred = sampled_a_blurred * (1.0 - sun_cut)

apply_mask_f = (apply_mask.astype(np.float32))

alpha_final = (blend_strength * apply_mask_f)

dst_rgb = result[:, :, :3]
out_rgb = dst_rgb * (1.0 - alpha_final[..., None]) + sampled_rgb * (alpha_final[..., None])
result[:, :, :3] = out_rgb

out_img = Image.fromarray(np.clip(result.astype(np.uint8), 0, 255))
out_img.save(OUT_FN)
print("Готово:", OUT_FN)
