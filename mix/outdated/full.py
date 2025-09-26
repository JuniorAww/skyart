import os
import copy
import cv2 as cv
import numpy as np
from PIL import Image
import onnxruntime
import py360convert

def run_inference(onnx_session, input_size, image):
    resize_image = cv.resize(image, dsize=(input_size[0], input_size[1]))
    x = cv.cvtColor(resize_image, cv.COLOR_BGR2RGB)
    x = (x / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    x = x.transpose(2,0,1).astype('float32')
    x = x.reshape(1,3,input_size[0],input_size[1])

    input_name = onnx_session.get_inputs()[0].name
    output_name = onnx_session.get_outputs()[0].name
    onnx_result = onnx_session.run([output_name], {input_name: x})

    onnx_result = np.array(onnx_result).squeeze()
    onnx_result = ((onnx_result - onnx_result.min()) / (onnx_result.max() - onnx_result.min()) * 255).astype('uint8')
    return onnx_result

input_dir = "panoramas/"
faces_dir = "dataset/images/"
masks_dir = "dataset/masks/"
os.makedirs(faces_dir, exist_ok=True)
os.makedirs(masks_dir, exist_ok=True)

onnx_session = onnxruntime.InferenceSession("skyseg.onnx")
input_size = [320, 320]
face_size = 512  # грани куба

for file_name in os.listdir(input_dir):
    if not file_name.lower().endswith((".jpg", ".png")):
        continue

    pano_path = os.path.join(input_dir, file_name)
    pano = Image.open(pano_path).convert("RGB")
    pano_np = np.array(pano)

    # Convert equirectangular → cubemap dict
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

        # Split into 4 tiles of 256×256
        tile_size = face_size // 2
        tiles = [
            image[0:tile_size, 0:tile_size],             # top-left
            image[0:tile_size, tile_size:face_size],     # top-right
            image[tile_size:face_size, 0:tile_size],     # bottom-left
            image[tile_size:face_size, tile_size:face_size]  # bottom-right
        ]

        mask_tiles = []
        for idx, t in enumerate(tiles):
            # Save original tile for debugging
            tile_path = os.path.join(faces_dir, f"{base_name}_{face_name}_tile{idx}.png")
            Image.fromarray(t).save(tile_path)

            # Process tile → mask
            mask_t = run_inference(onnx_session, input_size, t)
            mask_resized = cv.resize(mask_t, (tile_size, tile_size))
            mask_tiles.append(mask_resized)

            # Save mask tile for debugging
            mask_tile_path = os.path.join(masks_dir, f"{base_name}_{face_name}_tile{idx}_mask.png")
            Image.fromarray(mask_resized).save(mask_tile_path)

        # Stitch back to full face
        top_row = np.hstack((mask_tiles[0], mask_tiles[1]))
        bottom_row = np.hstack((mask_tiles[2], mask_tiles[3]))
        mask_full = np.vstack((top_row, bottom_row))

        mask_faces[face_name] = mask_full
        Image.fromarray(mask_full).save(os.path.join(masks_dir, f"{base_name}_{face_name}.png"))

    # Ensure order: F,R,B,L,U,D
    ordered_faces = [mask_faces[name] for name in ['F','R','B','L','U','D']]

    pano_h, pano_w = pano_np.shape[:2]
    ordered_faces_rgb = [cv.cvtColor(f, cv.COLOR_GRAY2RGB) for f in ordered_faces]

    pano_mask = py360convert.c2e(
        ordered_faces_rgb,
        h=pano_h,
        w=pano_w,
        mode='bilinear',
        cube_format='list'
    )

    pano_mask_path = os.path.join(masks_dir, f"{base_name}_pano.png")
    Image.fromarray(pano_mask[:,:,0]).save(pano_mask_path)
    print(f"Saved pano mask: {pano_mask_path}")
