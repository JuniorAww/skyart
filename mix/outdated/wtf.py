import onnxruntime as ort
import cv2
import numpy as np

# Путь к модели
model_path = "skyseg.onnx"

# Загружаем ONNX модель
session = ort.InferenceSession(model_path)
for i in session.get_inputs():
    print(i.name, i.shape, i.type)
for o in session.get_outputs():
    print(o.name, o.shape, o.type)

A = "1/3_F.png"

# Загружаем изображение
img = cv2.imread(A)  # BGR
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (320, 320))
img = img.astype(np.float32) / 255.0  # [H,W,C]

# Нормализация
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
img = (img - mean) / std

# Транспонируем в [C,H,W] и добавляем batch
img = np.transpose(img, (2, 0, 1))  # [3,H,W]
img = np.expand_dims(img, 0)         # [1,3,H,W]

input_name = session.get_inputs()[0].name
outputs = session.run(None, {input_name: img})

# Объединяем все выходы в один логит-тензор
logits = np.concatenate([o for o in outputs], axis=1)  # [1, num_heads, H, W]

print("Logits shape:", logits.shape)
print("Logits min/max:", logits.min(), logits.max())

# Получаем предсказанную маску
mask = np.argmax(logits, axis=1)[0]  # [H,W]
print("Unique classes in mask:", np.unique(mask))

img = cv2.imread(A)  # BGR
img = cv2.resize(img, (mask.shape[1], mask.shape[0]))  # подгоняем под маску

# Создаем булеву маску: True там, где маска > 0
mask_bool = mask > 0

# Применяем маску
masked_img = np.zeros_like(img)
masked_img[mask_bool] = img[mask_bool]

cv2.imwrite("masked_image.png", masked_img)




