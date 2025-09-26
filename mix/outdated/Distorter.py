from PIL import Image
import numpy as np
import cv2
import math
import sys
import uuid

def createPanorama(PLANE_FN):
    OUT_FN = "images/" + uuid.uuid4().hex + ".png"
    
    plane_height = 7.0         # высота плоскости над камерой
    meters_per_pixel = 0.12    # масштаб: сколько метров в 1 пикселе текстуры
    yaw_deg = 0.0              # поворот плоскости (в градусах)
    blend_strength = 1.0       # сила наложения (0..1)
    max_blur_sigma = 4.0       # макс. размытие для дальних пикселей

    # --- 1) загрузка текстуры плоскости
    plane_img = Image.open(PLANE_FN).convert("RGBA")
    
    # optional code!
    super_scale = 4  # во сколько раз увеличить детализацию
    plane_img = plane_img.resize(
        (plane_img.width * super_scale, plane_img.height * super_scale),
        Image.NEAREST  # важно для пиксель-арта
    )
    plane_w, plane_h = plane_img.size
    meters_per_pixel /= super_scale
    
    plane_w, plane_h = plane_img.size
    plane_np = np.array(plane_img).astype(np.float32)  # RGBA

    tex_rgb = plane_np[..., :3]
    tex_a = plane_np[..., 3] / 255.0

    # --- 2) подготовка проекции на панораму
    # используем условно "панораму" размера текстуры
    pano_w, pano_h = 2048, 1024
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

    # --- 3) размытие текстуры
    #blurred_tex = cv2.GaussianBlur(tex_rgb, (0,0), sigmaX=max_blur_sigma)

    # --- 4) вычисление дистанционного фактора для смешивания
    dist_factor = np.zeros_like(t)
    dist_factor[in_tex] = np.clip(t[in_tex] / 50.0, 0.0, 1.0)  # 0..1

    # --- 5) выборка и смешивание без циклов
    result = np.zeros((pano_h, pano_w, 4), dtype=np.float32)

    ys_idx, xs_idx = np.nonzero(in_tex)
    sy = ty_i[ys_idx, xs_idx]
    sx = tx_i[ys_idx, xs_idx]
    a = tex_a[sy, sx] * blend_strength
    #factor = dist_factor[ys_idx, xs_idx][:, None]

    src_col = tex_rgb[sy, sx]# + factor * blurred_tex[sy, sx]

    result[ys_idx, xs_idx, :3] = src_col
    result[ys_idx, xs_idx, 3] = a * 255
    
    #sampled_tex = cv2.remap(
    #    tex_rgb, tx.astype(np.float32), ty.astype(np.float32),
    #    interpolation=cv2.INTER_NEAREST  # или INTER_LINEAR для мягкости
    #)
    #sampled_alpha = cv2.remap(
    #    tex_a, tx.astype(np.float32), ty.astype(np.float32),
    #    interpolation=cv2.INTER_NEAREST
    #)

    # смешивание с размытой версией по дальности
    #factor = dist_factor[..., None]  # 3 канала
    #src_col = (1 - factor) * sampled_tex + factor * blurred_tex
    #result[..., :3] = src_col
    #result[..., 3] = sampled_alpha * blend_strength * 255

    # --- 6) сохранение
    out_img = Image.fromarray(np.clip(result, 0, 255).astype(np.uint8), mode="RGBA")
    scale_factor = 2
    out_img = out_img.resize((out_img.width*scale_factor, out_img.height*scale_factor), Image.LANCZOS)
    out_img.save(OUT_FN)
    print("Saved pixel-art plane:", OUT_FN)
    return OUT_FN

if __name__ == "__main__":
    createPanorama(sys.argv[1])
