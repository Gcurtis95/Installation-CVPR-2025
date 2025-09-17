import asyncio
import websockets
import json
import time
import joblib
from pythonosc.udp_client import SimpleUDPClient

# Load all 7 models
models = [joblib.load(f"model_output{i}.pkl") for i in range(2, 8)]

# OSC client
osc = SimpleUDPClient("127.0.0.1", 5000)

# OSC address mapping (must match output targets)
osc_address_map = [
    "/v2",   # output2 → Add full
    "/v4",   # output3 → Add noise
    "/v5",   # output4 → Subtract full
    "/v6",   # output5 → Thresh_vall
    "/v18",  # output6 → Dilation
    "/v19"   # output7 → Erosion
]

async def control_handler(websocket):
    print(" WebSocket client connected.")
    async for message in websocket:
        now = time.time()
        print(f"[{now:.3f}] Raw WebSocket received: {message}")

        try:
            data = json.loads(message)
            address = data.get("address")
            value = data.get("value")


            
                    
                    
            if address == "/xy":
                x, y = value
                for i, model in enumerate(models):
                    print(x, y)
                    raw_output = model.predict([[x, y]])[0]  # raw value in [0, 1]
                    osc_address = osc_address_map[i]

                    # Apply value remapping
                    if osc_address == "/v2":   # Add full
                        value = raw_output * 10 - 5        # [0,1] → [-5, 5]
                    elif osc_address == "/v4": # Add noise
                        value = raw_output * 5             # [0,1] → [0, 5]
                    elif osc_address == "/v5": # Subtract full
                        value = raw_output * 5             # [0,1] → [0, 5]
                    elif osc_address == "/v6": # Thresh_val
                        value = raw_output * 10 - 5        # [0,1] → [-5, 5]
                    elif osc_address == "/v18": # Dilation
                        value = max(1, int(round(raw_output * 5)))  # [0,1] → [1, 20]
                    elif osc_address == "/v19": # Erosion
                        value = max(1, int(round(raw_output * 15)))  # [0,1] → [1, 15]
                    else:
                        value = raw_output  # default fallback

                    osc.send_message(osc_address, float(value))
                    print(f"Sent: {osc_address} = {value}")



            else:
                osc.send_message(address, value)
                print(f"Forwarded: {address} = {value}")

        except Exception as e:
            print(" Error processing message:", e)

async def main():
    print(" Fast WebSocket-OSC proxy running on ws://localhost:8765")
    async with websockets.serve(control_handler, "0.0.0.0", 8765):
        await asyncio.Future()

asyncio.run(main())