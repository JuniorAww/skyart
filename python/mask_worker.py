# web server
from flask import Flask, jsonify, request
# image processors
import os
import cv2 as cv
import cv2
import math
import numpy as np
from PIL import Image
import torch
from transformers import OneFormerProcessor, OneFormerForUniversalSegmentation
import py360convert

#############
# WEB SERVER
#############

app = Flask(__name__)

TILE_DIR = "/var/www/html/images/"
PUBLIC_URL = "http://localhost:80/images/"

@app.route("/mask", methods=["GET"])
def mask():
    file = request.args.get("image")
    
    image_name = request.args.get("mlyId") + "_mask.png"
    createMaskSeparately(image_name, file)
    
    return jsonify({"images": [ PUBLIC_URL + image_name ]})

###################
# IMAGE PROCESSING
###################

sky_class_id = 2  # ADE20K: sky = 2

model_id = "shi-labs/oneformer_ade20k_swin_tiny"
processor = OneFormerProcessor.from_pretrained(model_id)
model = OneFormerForUniversalSegmentation.from_pretrained(model_id)
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

#####################
# ЗАПРОС К НЕЙРОСЕТИ
#####################

def run_segformer(image: np.ndarray, tile_size: int = 512) -> np.ndarray:
    image = np.asarray(image)
    orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
    resized = cv.resize(image, (tile_size, tile_size), interpolation=cv.INTER_LINEAR)
    inputs = processor(images=[resized], task_inputs=["semantic"], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)

    pred = processor.post_process_semantic_segmentation(outputs, target_sizes=[(tile_size, tile_size)])[0]
    mask_small = (pred.cpu().numpy() == sky_class_id).astype(np.uint8) * 255
    mask_full = cv.resize(mask_small, (orig_w, orig_h), interpolation=cv.INTER_NEAREST)
    return mask_full

###################
# ОСНОВНАЯ ФУНКЦИЯ
###################

# ВНИМАНИЕ
# Для обработки панорамы нейросетью, панорама преобразуется в cubemap формат
# Cubemap - это 6 граней куба, тоесть 6 изображений
# Нижняя и верхние грани раскладываются еще на 2 (изначально, они искажены)
# Для качества МОЖНО БЫЛО БЫ обрабатывать каждое изображение отдельно
# Но для производительности каждая грань (изображение) уменьшается до 256х256 и обрабатывается в группах 2х2
# После обработки происходит увеличение масок 256х256 до 512х512 и обратно формируется панорама
# Это позволяет ускорить обработку в 3-5 раз

face_size = 512

def createMask(image_name, pano_path):
    if not pano_path.lower().endswith((".jpg", ".png")):
        return
    
    base_dir = os.path.dirname(pano_path)
    final_path = os.path.join(base_dir, image_name)
    
    if os.path.exists(final_path):
        return
    
    pano = Image.open(pano_path).convert("RGB")
    pano_np = np.array(pano)

    # Equirectangular → cubemap
    faces = py360convert.e2c(
        pano_np,
        face_w=face_size,
        mode='bilinear',
        cube_format='dict'
    )
    
    mask_faces = {}

    for face_name, face_img in faces.items():
        face_np = np.array(face_img)

        # Обработка U/D с делением на 2 тайла
        if face_name in ['U', 'D']:
            face_proc = cv.resize(face_np, (face_size, face_size*2), interpolation=cv.INTER_LINEAR)
            half = face_size
            t1 = face_proc[0:half, :]
            t2 = face_proc[half:half*2, :]

            if face_name == 'U':
                t1 = np.rot90(t1, 2)
                t2 = np.rot90(t2, 3)
            else:
                t1 = np.rot90(t1, 0)
                t2 = np.rot90(t2, 0)

            tiles = [t1, t2]
        else:
            tiles = [face_np]

        # Инференция по каждому тайлу
        masks = [run_segformer(tile, tile_size=tile.shape[0]) for tile in tiles]

        # Объединяем тайлы обратно для U/D
        if face_name in ['U', 'D']:
            combined_mask = np.vstack(masks)
            combined_mask = cv.resize(combined_mask, (face_size, face_size), interpolation=cv.INTER_NEAREST)
        else:
            combined_mask = masks[0]

        mask_faces[face_name] = combined_mask

        # Сохраняем отдельную маску для грани (опционально)
        face_mask_name = f"{os.path.splitext(image_name)[0]}_{face_name}.png"
        face_mask_path = os.path.join(base_dir, face_mask_name)
        #Image.fromarray(combined_mask).save(face_mask_path)
        print(f"Done {face_name} mask: {face_mask_path}")

    # -------------------------
    # Финальное склеивание в equirectangular
    # -------------------------
    ordered_faces = [mask_faces[name] for name in ['F','R','B','L','U','D']]
    ordered_faces_rgb = [cv.cvtColor(f, cv.COLOR_GRAY2RGB) for f in ordered_faces]

    pano_h, pano_w = pano_np.shape[:2]
    pano_mask = py360convert.c2e(
        ordered_faces_rgb,
        h=pano_h,
        w=pano_w,
        mode='bilinear',
        cube_format='list'
    )
    
    Image.fromarray(pano_mask[:,:,0]).save(final_path)
    print(f"Saved final pano mask: {final_path}")

def createMaskSeparately(image_name, pano_path):
    if not pano_path.lower().endswith((".jpg", ".png")):
        return undefined
    
    pano = Image.open(pano_path).convert("RGB")
    pano_np = np.array(pano)

    # Equirectangular → cubemap
    faces = py360convert.e2c(
        pano_np,
        face_w=face_size,
        mode='bilinear',
        cube_format='dict'
    )
    
    base_name = os.path.dirname(pano_path) + '/' + image_name

    # -------------------------
    # Создаем tiles для каждой грани
    # -------------------------
    tiles_U = []
    tiles_D = []

    for face_name in ['U', 'D']:
        image = np.array(faces[face_name])
        image_proc = cv.resize(image, (face_size, face_size*2), interpolation=cv.INTER_LINEAR)
        half = face_size
        t1 = image_proc[0:half, :]
        t2 = image_proc[half:half*2, :]
        if face_name == 'U':
            #t1, t2 = t2, t1  # меняем порядок
            #t1 = np.rot90(t1, 2)
            t1 = np.rot90(t1, 2)
            t2 = np.rot90(t2, 3)
            tiles_U = [t1, t2]
        else:
            D_tiles = [t1, t2]
            tiles_D = [t1, t2]

    # Остальные faces (L, F, B, R)
    tiles_L = np.array(faces['L'])
    tiles_F = np.array(faces['F'])
    tiles_B = np.array(faces['B'])
    tiles_R = np.array(faces['R'])

    # -------------------------
    # Формируем группы 2x2
    # -------------------------
    
    def make_group_image(up_tiles, down_tiles):
        group_img = np.zeros((face_size*2, face_size*2, 3), dtype=np.uint8)
        group_img[0:face_size, 0:face_size] = up_tiles[0]
        group_img[0:face_size, face_size:face_size*2] = up_tiles[1]
        group_img[face_size:face_size*2, 0:face_size] = down_tiles[0]
        group_img[face_size:face_size*2, face_size:face_size*2] = down_tiles[1]
        return group_img

    up_group_img = make_group_image([tiles_U[1], tiles_D[1]], [tiles_L, tiles_F])
    down_group_img = make_group_image([tiles_D[0], tiles_U[0]], [tiles_R, tiles_B])
    
    #Image.fromarray(up_group_img).save("./up.png")
    #Image.fromarray(down_group_img).save("./down.png")

    # -------------------------
    # Инференция
    # -------------------------
    
    mask_up_group = run_segformer(up_group_img, tile_size=face_size*2)
    mask_down_group = run_segformer(down_group_img, tile_size=face_size*2)

    # -------------------------
    # Делим обратно на отдельные faces
    # -------------------------
    
    def split_group_mask(mask_group):
        up1 = mask_group[0:face_size, 0:face_size]
        up2 = mask_group[0:face_size, face_size:face_size*2]
        down1 = mask_group[face_size:face_size*2, 0:face_size]
        down2 = mask_group[face_size:face_size*2, face_size:face_size*2]
        return up1, up2, down1, down2

    U2_mask, _, L_mask, F_mask = split_group_mask(mask_up_group)
    __, U1_mask, R_mask, B_mask = split_group_mask(mask_down_group)
    
    #Image.fromarray(up_group_img).save("./up.png")
    #Image.fromarray(down_group_img).save("./down.png")
    
    # Поворот для U и D обратно
    U1_mask = np.rot90(U1_mask, 2)
    U2_mask = np.rot90(U2_mask, 1)
    U_mask = np.vstack([ U1_mask, U2_mask ])
    U_mask = cv.resize(U_mask, (face_size, face_size), interpolation=cv.INTER_NEAREST)
    D_mask = np.zeros((face_size, face_size), dtype=np.uint8)

    mask_faces = {
        'U': U_mask,
        'D': D_mask,
        'L': L_mask,
        'F': F_mask,
        'B': B_mask,
        'R': R_mask
    }
    
    # -------------------------
    # Cubemap → equirectangular
    # -------------------------
    
    ordered_faces = [mask_faces[name] for name in ['F','R','B','L','U','D']]
    ordered_faces_rgb = [cv.cvtColor(f, cv.COLOR_GRAY2RGB) for f in ordered_faces]

    pano_h, pano_w = pano_np.shape[:2]
    pano_mask = py360convert.c2e(
        ordered_faces_rgb,
        h=pano_h,
        w=pano_w,
        mode='bilinear',
        cube_format='list'
    )
    
    Image.fromarray(pano_mask[:,:,0]).save(base_name)
    print(f"Saved pano mask: {base_name}")

if __name__ == "__main__":
    app.run(port=5000)
