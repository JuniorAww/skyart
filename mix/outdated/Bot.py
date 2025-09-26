from flask import Flask, jsonify, request
from botasaurus import request as botrequest
from AIMask import createMask
import base64
import uuid
from math import floor, tan, log, cos, pi
import os

app = Flask(__name__)

@botrequest.request()
def scrape_image(request, data):
    image_url, save_path = data['image_url'], data['save_path']
    # Make a direct request through Botasaurus (bypasses Cloudflare)
    print(request)
    response = request.get(image_url)
    print(response)
    
    # Save the image to disk
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        f.write(response.content)
    
    print(f"Saved image to {save_path}")

global I
I = 0

@app.route("/scrape", methods=["GET"])
def scrape():
    image_name = request.args.get("base") + "_art" + ".png"
    
    #images = scrape_responses_task(data)
    #if len(images) == 0:
    #    return jsonify({"images": []})
    #print('===' + images[0].request_id, len(images[0].content))
    #image_bytes = base64.b64decode(images[0].content)
    
    # TODO handle all images
    
    #global I
    #i = I
    #I += 1
    
    lat = float(request.args.get("lat"))
    lon = float(request.args.get("lng"))
    z = 11 # wplace zoom level
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - log(tan(lat * pi/180) + 1/cos(lat * pi/180)) / pi) / 2 * n
    
    xtile = str(floor(x))
    ytile = str(floor(y))
    
    url = "https://backend.wplace.live/files/s0/tiles/" + xtile + "/" + ytile + ".png"
    pth = "/var/www/nginx/images/" + image_name
    
    data = { "image_url": url, "save_path": pth }
    scrape_image(data)
    
    #print(f"[{i}] Writing image from web {pth}")
    #final = createPanorama(pth)
    #print(f"[{i}] Created panorama {final}")
    
    return jsonify({"images": [ image_name ], "center": [ x, y ]})

@app.route("/mask", methods=["GET"])
def mask():
    file = request.args.get("image")
    
    image_name = request.args.get("base") + "_mask" + ".png"
    createMask(image_name, file)
    
    return jsonify({"images": [ image_name ]})

if __name__ == "__main__":
    app.run(port=5000)
