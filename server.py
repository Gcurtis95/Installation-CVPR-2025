import torch
from diffusers import AutoencoderTiny, StableDiffusionPipeline
from diffusers.utils import load_image


from utils.wrapper import StreamDiffusionWrapper
from streamdiffusion.image_utils import postprocess_image
#from streamdiffusion.acceleration.tensorrt import accelerate_with_tensorrt

import time
import numpy as np
import cv2 as cv
import asyncio

from pythonosc import dispatcher, osc_server, udp_client
from threading import Thread




from typing import List, Any, Tuple
import json
from perlin_noise_gpu import generate_perlin_noise_rgb
from FBM_noise_gpu import generate_fbm_perlin_rgb
# from fbm_noise_gpu2 import generate_fbm_perlin_rgb
import base64
import json
from io import BytesIO
from fastapi import FastAPI, WebSocket
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from fastapi.responses import HTMLResponse
from PIL import Image
import asyncio
from fastapi.responses import FileResponse




app = FastAPI()
templates = Jinja2Templates(directory="templates")
connected_clients = set()

@app.get("/viewer")
async def viewer(request: Request):
    return templates.TemplateResponse("viewer.html", {"request": request})

@app.get("/control")
async def control_panel(request: Request):
    return FileResponse("static/control_panel.html")


@app.websocket("/ws/controls")
async def websocket_controls(websocket: WebSocket):
    await websocket.accept()
    print(" WebSocket control connected.")
    try:
        while True:
            message = await websocket.receive_text()
            t_received = time.time()
            print(f"[{t_received:.3f}] Raw WebSocket received: {message}")
            
            try:
                data = json.loads(message)
                address = data.get("address")
                value = data.get("value")
                osc_forward_client.send_message(address, value)
                
                
                
                if address == "/noise/scale":
                    global noise_scale
                    noise_scale = value
                    print(f"[WS] Noise scale set to: {noise_scale}")

                elif address == "/noise/multiplier":
                    global noise_speed
                    noise_speed = value
                    print(f"[WS] Noise multiplier set to: {noise_speed}")
                    
                else:
                    osc_forward_client.send_message(address, value)
    
    

            except Exception as e:
                print(" Error parsing WebSocket data:", e)

    except Exception as e:
        print(f" WebSocket control error: {e}")
        await websocket.close()
        
        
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
        
        
        
@app.get("/sliders", response_class=HTMLResponse)
async def get_sliders(request: Request):
    return templates.TemplateResponse("sliders.html", {"request": request})




async def broadcast_bgra_image(bgra_np):
    # Convert BGRA to RGB for JPEG
    rgb_np = cv.cvtColor(bgra_np, cv.COLOR_BGRA2RGB)
    img = Image.fromarray(rgb_np)
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=100)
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

def show_noise_tensor(noise_tensor: torch.Tensor):
    # Assume noise_tensor shape: [1, 3, H, W] or [3, H, W]
    noise_np = noise_tensor.squeeze().detach().cpu().permute(1, 2, 0).numpy()  # [H, W, 3]
    noise_img = (noise_np * 255).astype(np.uint8)
    cv.imshow("GPU Perlin Noise", noise_img)
    cv.waitKey(1)


shared_message = None
seed_message = 0



def process_image(image_np: np.ndarray, range: Tuple[int, int] = (-1, 1)) -> Tuple[torch.Tensor, np.ndarray]:
    image = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
    r_min, r_max = range[0], range[1]
    image = image * (r_max - r_min) + r_min
    return image.unsqueeze(0), image_np


def np2tensor(image_np: np.ndarray) -> torch.Tensor:
    height, width, _ = image_np.shape
    imgs = []
    img, _ = process_image(image_np)
    imgs.append(img)
    imgs = torch.vstack(imgs)
    images = torch.nn.functional.interpolate(
        imgs, size=(height, width), mode="bilinear", align_corners=False
    )
    image_tensors = images.to(torch.float32)
    return image_tensors


def stylize_noise(tensor, contrast=3, gamma=1):
    tensor = tensor ** gamma
    mean = tensor.mean()
    return torch.clamp((tensor - mean) * contrast + mean, 0, 1)







noise_speed = 100
noise_scale = 2


def load_config(file_path):
    with open(file_path, 'r') as file:
        config = json.load(file)
    return config

# Load config
config_data = load_config('settings.json')
sd_model = config_data['sd_model']
t_index_list = config_data['t_index_list']
engine = config_data['engine']
min_batch_size = config_data['min_batch_size']
max_batch_size = config_data['max_batch_size']
ndi_name = config_data['ndi_name']
osc_out_adress = config_data['osc_out_adress']
osc_out_port = config_data['osc_out_port']
osc_in_adress = config_data['osc_in_adress']
osc_in_port = config_data['osc_in_port']
print(config_data)

analogDiffusion = "./models/Model/analogDiffusion_10Safetensors.safetensors"


# # You can load any models using diffuser's StableDiffusionPipeline
# pipe = StableDiffusionPipeline.from_pretrained(sd_model).to(
#     device=torch.device("cuda"),
#     dtype=torch.float16,
# )

frame_buffer_size = 1
SEED = 56655
#[0, 16, 32, 45]
[8, 21, 32, 37, 42, 44]

stream = StreamDiffusionWrapper(
        model_id_or_path=analogDiffusion,
        use_lcm_lora =True,
        t_index_list=[0, 16, 32, 45],
        frame_buffer_size=1,
        width=640,
        height=470,
        warmup=10,
        acceleration="none",
        do_add_noise=True,
        mode="img2img",
        use_tiny_vae=False,
        output_type="np",
        enable_similar_image_filter=True,
        similar_image_filter_threshold=1.00,
        use_denoising_batch=True,
        seed= SEED,
        cfg_type='none')


# Wrap the pipeline in StreamDiffusion


prompt = "analog style portrait of a person"
# Prepare the stream

osc_forward_client = udp_client.SimpleUDPClient("127.0.0.1", 5000)
  

stream.prepare(
    prompt=prompt,
    num_inference_steps=50,
    negative_prompt = "blur, haze, naked, nude",
)

timeBegin = time.time()


noise_scale = 0.9

noise_speed = 5


# Run the stream infinitely
async def run_stream_loop():
    
    prompt = "analog style portrait of a person"  
    global shared_message, SEED

    while True:
        if seed_message != 0:
            SEED = seed_message

        if shared_message is not None:
            prompt = str(shared_message)
            print(f"Prompt: {prompt}")
            shared_message = None


        t = (time.time() - timeBegin) * 0.04
        noise_tensor = generate_perlin_noise_rgb(470, 640, t=t, scale=noise_scale)
        noise_tensor = stylize_noise(noise_tensor)
        input_batch = noise_tensor

        # show_noise_tensor(noise_tensor)

        output_images = stream(image=input_batch, prompt=prompt, seed=SEED)
        if frame_buffer_size == 1:
            output_images = [output_images]

        for output_image in output_images:
            open_cv_image = (output_image * 255).round().astype("uint8")
            bgr_image = cv.cvtColor(open_cv_image, cv.COLOR_RGB2BGR)
            bgra_image = cv.cvtColor(bgr_image, cv.COLOR_BGR2BGRA)


            await broadcast_bgra_image(bgra_image)

        await asyncio.sleep(0) 
        
        



@app.on_event("startup")
async def startup_event():
    asyncio.create_task(run_stream_loop())
