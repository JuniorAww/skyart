import os
import cv2 as cv
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
import py360convert

# -----------------------
# Load SegFormer model
# -----------------------
model_id = "nvidia/segformer-b0-finetuned-ade-512-512"
processor = AutoImageProcessor.from_pretrained(model_id)
model = AutoModelForSemanticSegmentation.from_pretrained(model_id)
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

sky_class_id = 2  # ADE20K: sky

def run_segformer(image):
    """image: numpy array HxWx3 (RGB)"""
    img_pil = Image.fromarray(image)
    inputs = processor(images=img_pil, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        # Upsample to original image size
        logits = torch.nn.functional.interpolate(
            logits, size=image.shape[:2], mode="bilinear", align_corners=False
        )
        pred = logits.argmax(dim=1)[0].cpu().numpy()
        mask = (pred == sky_class_id).astype(np.uint8) * 255
    return mask

def undistort_ud(face):
    h, w = face.shape[:2]
    center = (w//2, h//2)
    max_radius = w//2
    polar = cv.warpPolar(face, (w, h), center, max_radius, cv.WARP_POLAR_LINEAR)
    return polar

def distort_ud(mask):
    h, w = mask.shape[:2]
    center = (w//2, h//2)
    max_radius = w//2
    return cv.warpPolar(mask, (w, h), center, max_radius, cv.WARP_POLAR_LINEAR + cv.WARP_INVERSE_MAP)


# -----------------------
# Paths & parameters
# -----------------------
input_dir = "panoramas/"
faces_dir = "dataset/images/"
masks_dir = "dataset/masks/"
os.makedirs(faces_dir, exist_ok=True)
os.makedirs(masks_dir, exist_ok=True)

face_size = 512  # cubemap face
tile_size = face_size // 2  # split faces into 4 tiles


for file_name in os.listdir(input_dir):
    if not file_name.lower().endswith((".jpg", ".png")):
        continue

    pano_path = os.path.join(input_dir, file_name)
    pano = Image.open(pano_path).convert("RGB")
    pano_np = np.array(pano)

    # Equirectangular → cubemap
    faces = py360convert.e2c(
        pano_np,
        face_w=face_size,
        mode='bilinear',
        cube_format='dict'
    )

    base_name = os.path.splitext(file_name)[0]
    mask_faces = {}

    for face_name, face_img in faces.items():
        image = np.array(face_img)

        # Растягиваем верх/низ вертикально для корректной сегментации
        if face_name in ['U', 'D']:
            image_proc = cv.resize(image, (face_size*2, face_size*2), interpolation=cv.INTER_LINEAR)  # делаем квадрат
            step = face_size // 2
            row_splits = [0, step, step*2, step*3, step*4]  # 4 ряда
            col_splits = [0, step, step*2, step*3, step*4]  # 4 колонки
        else:
            image_proc = image
            row_splits = np.linspace(0, face_size, 3, dtype=int)
            col_splits = np.linspace(0, face_size, 3, dtype=int)

        # Создаём плитки
        tiles = []
        for r in range(len(row_splits)-1):
            for c in range(len(col_splits)-1):
                tiles.append(image_proc[row_splits[r]:row_splits[r+1], col_splits[c]:col_splits[c+1]])

        mask_tiles = []
        for idx, t in enumerate(tiles):
            # Save original tile for debugging
            tile_path = os.path.join(faces_dir, f"{base_name}_{face_name}_tile{idx}.png")
            Image.fromarray(t).save(tile_path)

            # Run SegFormer
            mask_t = run_segformer(t)
            mask_tiles.append(mask_t)

            # Save mask tile for debugging
            mask_tile_path = os.path.join(masks_dir, f"{base_name}_{face_name}_tile{idx}_mask.png")
            Image.fromarray(mask_t).save(mask_tile_path)

        # Stitch back to full face
        rows = []
        for r in range(len(row_splits)-1):
            start = r * (len(col_splits)-1)
            end = start + (len(col_splits)-1)
            rows.append(np.hstack(mask_tiles[start:end]))
        mask_full = np.vstack(rows)

        # Сжимаем обратно до исходного размера для верх/низ
        if face_name in ['U', 'D']:
            mask_full = cv.resize(mask_full, (face_size, face_size), interpolation=cv.INTER_NEAREST)

        mask_faces[face_name] = mask_full
        Image.fromarray(mask_full).save(os.path.join(masks_dir, f"{base_name}_{face_name}.png"))

    # Ensure order: F,R,B,L,U,D
    ordered_faces = [mask_faces[name] for name in ['F','R','B','L','U','D']]
    pano_h, pano_w = pano_np.shape[:2]
    ordered_faces_rgb = [cv.cvtColor(f, cv.COLOR_GRAY2RGB) for f in ordered_faces]

    # Cubemap → equirectangular
    pano_mask = py360convert.c2e(
        ordered_faces_rgb,
        h=pano_h,
        w=pano_w,
        mode='bilinear',
        cube_format='list'
    )

    pano_mask_path = f"{base_name}_mask.png"
    Image.fromarray(pano_mask[:,:,0]).save(pano_mask_path)
    print(f"Saved pano mask: {pano_mask_path}")

