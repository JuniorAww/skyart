# web server
from flask import Flask, jsonify, request
import base64
import mapbox_vector_tile
import requests
from PIL import Image, ImageDraw
import cv2
import math
import numpy as np

token = ""

TILE_DIR = "/var/www/html/images/"
PUBLIC_URL = "http://localhost:80/images/"

def get_mask(image_id, image_name):
    print(image_id)
    url = "https://graph.mapillary.com/" + image_id + "/detections?access_token=" + token + "&fields=image,value,geometry"
    path = TILE_DIR + image_name
    print(path)
    masks = go(url)
    print('Result', masks, 'Path', path)
    work(path, masks)
    return path

def go(url):
    result = []
    
    response = requests.get(url)
    segments = set()
    print(response)

    # Проверяем, что запрос успешный
    if response.status_code == 200:
        data = response.json()  # Парсим JSON
        # Пример: вывод всех сегментов
        for segment in data.get('data', []):
            segments.add(segment.get('value'))
            if not segment.get('value') == "nature--sky":
                continue
            # vegetation отметки - сделать тоже парсинг, и затем голубые места (где просвечивает небо) добавить в маску
            
            geometry = segment.get("geometry")
            
            result.append(geometry)
    else:
        print(f'Ошибка запроса: {response.status_code} {response.text}')
    
    print('All segments', segments)
    return result

def work(path, base64_masks):
    img_width = 2048
    img_height = 1024

    # Создаем пустую черно-белую маску
    mask_image = Image.new('L', (img_width, img_height), 0)  # 'L' = grayscale, 0 = черный
    draw = ImageDraw.Draw(mask_image)

    for b64 in base64_masks:
        decoded_data = base64.b64decode(b64.encode('utf-8'))
        geometries = mapbox_vector_tile.decode(decoded_data)
        
        for feature in geometries['mpy-or']['features']:
            coords = feature['geometry']['coordinates'][0]  # полигон
            extent = geometries['mpy-or']['extent']
            
            # нормализация + масштабирование + инверсия по Y
            scaled_coords = [(x / extent * img_width, img_height - y / extent * img_height) for x, y in coords]
        
            # рисуем полигон белым цветом
            draw.polygon(scaled_coords, fill=255)

    # Сохраняем маску в PNG
    mask_image.save(path)

app = Flask(__name__)

@app.route("/mask", methods=["GET"])
def mask():
    image_id = request.args.get("mlyId")
    image_name = image_id + "_mask.png"
    
    file = get_mask(image_id, image_name)
    
    print(file)
    
    roll, pitch = estimate_roll_pitch(
        file,
        num_views=12,         # больше видов — надёжнее (8..12 разумно)
        fov_v_deg=45,        # вертикальный FOV виртуальной камеры
        out_w=1024, out_h=576
    )
    
    return jsonify({"images": [ PUBLIC_URL + image_name ], "roll": roll, "pitch": pitch})

if __name__ == "__main__":
    app.run(port=5000)
