import 'dotenv/config'
import cp from 'node:child_process'
import { serve } from 'bun'
import { readFile } from "node:fs/promises";
import { join, normalize } from "node:path";

const API_PORT = 3000
const API_REDIRECTED_BY = 'nginx'
const MAPILLARY_TOKEN = process.env.MAPILLARY_TOKEN

const UPLOAD_DIR = "/var/www/html/images/"
const PUBLIC_URL = "http://localhost:80/images/"

// TODO response caching
const loaded = []

//const client = redis.createClient()
//client.connect()

async function nginxHandler(request, server) {
    const { pathname, searchParams } = new URL(request.url);
    const method = request.method;
    
    console.log(method, pathname)
    
    if (method === 'GET') {
        if (pathname === "/load") {
            const mlyId = searchParams.get('mlyId')
            
            console.log('mlyId', mlyId)
            
            server.upgrade(request, {
                data: { mlyId }
            })
        }
        else if (pathname === "/search") {
            const query = searchParams.get("query")
            
            console.log('query', query)
            
            if(query.length < 3 || query.length > 32) return getJsonResp({ error: 'Wrong Length' })
            
            let bbox
            try {
                const response = await fetch('https://nominatim.openstreetmap.org/search?format=json&q=' + query)
                const data = await response.json()
                bbox = await data[0].boundingbox
            } catch (e) {
                console.error(e)
                return getJsonResp({ error: 'OSM Error' })
            }
            
            console.log('OSM', bbox)
            
            let imageKey
            try {
                const mpyBbox = `${bbox[2]},${bbox[0]},${bbox[3]},${bbox[1]}`
                const response = await fetch(`https://graph.mapillary.com/images?access_token=${MAPILLARY_TOKEN}&bbox=${mpyBbox}&limit=1&is_pano=true`)
                const data = await response.json()
                imageKey = data.data[0].id;
            } catch (e) {
                console.error(e)
                return getJsonResp({ error: 'MPY Error' })
            }
            
            return getJsonResp({ success: true, imageKey })
        }
    }
    else return new Response('Method Not Allowed', { status: 405 });
    
    // TODO if 404 is too frequent, block user with rust proxy
    return new Response('Not Found', { status: 404 });
}

/*
// Удаленные (или локальные) обработчики
// IP, Functions
*/

const workers = {
    0: {
        name: "Local",
        addr: "localhost:5000",
        task: 'mask',
        enabled: true,
    },
    1: {
        name: "Local2",
        addr: "localhost:5001",
        task: 'art',
        enabled: true,
    }
}

const workersConfig = {
    art: [],
    mask: []
};

Object.entries(workers).forEach(([id, worker]) => {
    workersConfig[worker.task].push(+id)
})

console.log(workersConfig)

const WORKER_TIMEOUT = 10 * 1000;

// Простейший round-robin пул
const workerPools = {
    art: { workers: workersConfig.art, idx: 0 },
    mask: { workers: workersConfig.mask, idx: 0 },
};

function getNextWorker(type) {
    const pool = workerPools[type];
    const worker = pool.workers[pool.idx];
    pool.idx = (pool.idx + 1) % pool.workers.length;
    return workers[worker];
}

function fetchWithTimeout(url, options = {}, timeout = WORKER_TIMEOUT) {
    return new Promise((resolve, reject) => {
        console.log(url)
        const timer = setTimeout(() => reject(new Error('Timeout')), timeout);
        fetch(url, options)
            .then(res => res.json())
            .then(data => {
                clearTimeout(timer);
                resolve(data);
            })
            .catch(err => {
                clearTimeout(timer);
                reject(err);
            });
    });
}

async function getArtMap(lat, lng, client) {
    const worker = getNextWorker('art');
    try {
        const data = await fetchWithTimeout(`http://${worker.addr}/scrape?lat=${lat}&lng=${lng}&edgeLen=3`);
        sendJson(client, { type: 'art', uri: data.images, shift: data.shift });
    } catch (e) {
        sendJson(client, { type: 'art', uri: "" });
    }
}

async function getPanoMask(mlyId, client, imgPath, maskBuffers) {
    const worker = getNextWorker('mask');
    try {
        const data = await fetchWithTimeout(`http://${worker.addr}/mask?mlyId=${mlyId}&image=${imgPath}`);
        sendJson(client, { type: 'mask', uri: data.images });
    } catch (e) {
        sendJson(client, { type: 'mask', uri: "" });
    }
}

async function handleLoad(client, mlyId) {
    try {
        console.log('Got request for ID', mlyId);
        const mlyURL = `https://graph.mapillary.com/${mlyId}?access_token=${MAPILLARY_TOKEN}&fields=thumb_2048_url,thumb_original_url,geometry,computed_geometry,detections,computed_geometry,computed_rotation,computed_compass_angle`;
        const response = await fetch(mlyURL);
        const data = await response.json();
        
        console.log('Got data')
        console.log(data)

        const { thumb_2048_url, geometry, detections, computed_rotation } = data;
        const [ lng, lat ] = geometry.coordinates;

        const imgPath = `${UPLOAD_DIR}${mlyId}.png`;
        const imgResp = await fetch(thumb_2048_url || thumb_original_url);
        await Bun.write(imgPath, imgResp);

        sendJson(client, { type: 'panorama', uri: [ `${PUBLIC_URL}${mlyId}.png` ] });
        // TODO разделить воркеры маски
        const requireMaskGeneration = detections?.data?.find(x => x.value === 'nature--sky') === undefined
        let maskBuffers = []
        if(!requireMaskGeneration) {
            detections.map(det => {
                if(det.value === 'nature--sky') maskBuffers.push(det.geometry)
            })
            console.log(maskBuffers)
        }

        const tasks = [
            getArtMap(lat, lng, client),
            getPanoMask(mlyId, client, imgPath, maskBuffers)
        ];
        
        await Promise.all(tasks);

        sendJson(client, { type: 'coordinates', lat, lng, rotation: computed_rotation });

    } catch (e) {
        console.error(e);
        sendJson(client, { type: 'error', message: e.message });
    } finally {
        client.close();
        console.log('Closed connection for', mlyId);
    }
}

const websocket = {
    open(ws, request) {
        const { mlyId } = ws.data
        
        if (!mlyId) {
            ws.close(1008, 'Missing mlyId');
            return;
        }

        handleLoad(ws, mlyId);
    }
};

serve({
    port: API_PORT,
    fetch: nginxHandler,
    websocket,
    development: false,
})

const sendJson = (client, json) => client.send(JSON.stringify(json));
const getJsonResp = json => new Response(JSON.stringify(json), { headers: { 'Content-Type': 'application/json' } });

console.log('Serving on port', API_PORT)
