from PIL import Image
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

# Load model and processor
model_id = "nvidia/segformer-b0-finetuned-ade-512-512"
processor = AutoImageProcessor.from_pretrained(model_id)
model = AutoModelForSemanticSegmentation.from_pretrained(model_id)
model.eval()

# Load your input image
img = Image.open("dataset/images/6_B_tile0.png").convert("RGB")

# Preprocess the image
inputs = processor(images=img, return_tensors="pt")

# Forward pass
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    # Upsample logits to match original image size
    logits = torch.nn.functional.interpolate(
        logits, size=img.size[::-1], mode="bilinear", align_corners=False
    )
    pred = logits.argmax(dim=1)[0].cpu().numpy()

# ADE20K SceneParse150: sky class id = 2
sky_id = 2
sky_mask = (pred == sky_id).astype(np.uint8) * 255

# Save binary sky mask
Image.fromarray(sky_mask, mode="L").save("sky_mask.png")

print("Sky mask saved as sky_mask.png")
