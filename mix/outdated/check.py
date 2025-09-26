import os

image_dir = "dataset/images/"
mask_dir = "dataset/masks/"

images = sorted(os.listdir(image_dir))
masks = sorted(os.listdir(mask_dir))

for img_file, mask_file in zip(images, masks):
    img_base = os.path.splitext(img_file)[0]
    mask_base = os.path.splitext(mask_file)[0]
    if img_base != mask_base:
        print(f"Mismatch: {img_file} vs {mask_file}")
