from flask import Flask, jsonify, request
from botasaurus import request as botrequest
from PIL import Image
from datetime import datetime, timedelta
import base64
import uuid
from math import floor, tan, log, cos, pi
import os

app = Flask(__name__)

TILE_DIR = "/var/www/html/images/"
PUBLIC_URL = "http://localhost:80/images/"

# Проверка, свежий ли файл (не старше 1 часа)
def is_fresh(path):
    if not os.path.exists(path):
        return False
    mtime = datetime.fromtimestamp(os.path.getmtime(path))
    return datetime.now() - mtime < timedelta(hours=1)

# Функция скачивания тайла через botrequest
@botrequest.request()
def scrape_image(request, data):
    image_url, save_path = data['image_url'], data['save_path']
    print(request)
    response = request.get(image_url)
    print(response)

    if response.status_code == 200:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(response.content)
        print(f"Saved image to {save_path}")
    else:
        print(f"Empty tile {save_path}")

@app.route("/scrape", methods=["GET"])
def scrape():
    lat = float(request.args.get("lat"))
    lon = float(request.args.get("lng"))
    edgeLen = int(request.args.get("edgeLen", 1))  # длина стороны куба
    z = 11  # zoom level
    n = 2 ** z

    # координаты в tile space
    x = (lon + 180) / 360 * n
    y = (1 - log(tan(lat * pi/180) + 1/cos(lat * pi/180)) / pi) / 2 * n

    xtile_center = floor(x)
    ytile_center = floor(y)
    offset = edgeLen // 2

    # собираем тайлы
    tiles = []
    rebuild = False
    for dx in range(-offset, offset+1):
        for dy in range(-offset, offset+1):
            xtile = xtile_center + dx
            ytile = ytile_center + dy
            image_name = f"{xtile}_{ytile}.png"
            save_path = os.path.join(TILE_DIR, image_name)
            url = f"https://backend.wplace.live/files/s0/tiles/{xtile}/{ytile}.png"

            if not is_fresh(save_path):
                scrape_image({"image_url": url, "save_path": save_path})
                rebuild = True
            tiles.append((save_path, dx, dy))

    # проверка merged
    merged_name = f"merged_{xtile_center}_{ytile_center}.png"
    merged_path = os.path.join(TILE_DIR, merged_name)
    if not rebuild and os.path.exists(merged_path):
        pass
    else:
        # создаём merged image
        # создаём merged image
        tile_img_sample = Image.open(tiles[0][0]).convert("RGBA")
        tile_w, tile_h = tile_img_sample.size
        merged_w, merged_h = tile_w * edgeLen, tile_h * edgeLen
        merged_img = Image.new("RGBA", (merged_w, merged_h))

        for path, dx, dy in tiles:
            if not os.path.exists(path):
                continue
            img = Image.open(path).convert("RGBA")
            merged_img.paste(img, ((dx + offset) * tile_w, (dy + offset) * tile_h))

        # масштабирование всего merged изображения до 2000x2000 пикселей
        max_size = 2000
        scale = min(max_size / merged_w, max_size / merged_h, 1.0)
        if scale < 1.0:
            new_w = int(merged_w * scale)
            new_h = int(merged_h * scale)
            merged_img = merged_img.resize((new_w, new_h), resample=Image.NEAREST)

        merged_img.save(merged_path)
        print(f"Saved merged image: {merged_path}")



    # сдвиг в lat/lng
    #lat_shift = (y - ytile_center) * 360 / n
    #lng_shift = (x - xtile_center) * 360 / n
    x_shift = x - xtile_center
    y_shift = y - ytile_center

    return jsonify({
        "images": [ PUBLIC_URL + merged_name ],
        "center": [x, y],
        "shift": {"x": x_shift, "y": y_shift}
    })


if __name__ == "__main__":
    app.run(port=5001)
