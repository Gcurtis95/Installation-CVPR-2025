import base64
import json
from io import BytesIO
from fastapi import FastAPI, WebSocket
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from fastapi.responses import HTMLResponse
from PIL import Image
import asyncio
import cv2 as cv

app = FastAPI()
templates = Jinja2Templates(directory="templates")
connected_clients = set()

@app.get("/viewer")
async def viewer(request: Request):
    return templates.TemplateResponse("viewer.html", {"request": request})

@app.websocket("/ws")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)
    try:
        while True:
            await asyncio.sleep(1)
    except:
        connected_clients.remove(websocket)
        await websocket.close()

async def broadcast_bgra_image(bgra_np):
    # Convert BGRA to RGB for JPEG
    rgb_np = cv.cvtColor(bgra_np, cv.COLOR_BGRA2RGB)
    img = Image.fromarray(rgb_np)
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=80)
    b64_data = base64.b64encode(buffer.getvalue()).decode()

    message = json.dumps({
        "type": "image",
        "data": b64_data
    })

    for client in connected_clients.copy():
        try:
            await client.send_text(message)
        except:
            connected_clients.remove(client)
