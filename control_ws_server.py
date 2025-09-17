# control_ws_server.py
import asyncio
import websockets
import json
import time
from pythonosc.udp_client import SimpleUDPClient

# Setup OSC forwarding
osc = SimpleUDPClient("127.0.0.1", 5000)

async def control_handler(websocket):
    async for message in websocket:
        now = time.time()
        print(f"[{now:.3f}] WebSocket received: {message}")
        try:
            data = json.loads(message)
            address = data.get("address")
            value = data.get("value")
            osc.send_message(address, value)
        except Exception as e:
            print("Failed to parse WebSocket message:", e)

async def main():
    print("🔌 WebSocket Control Server running on ws://localhost:8765")
    async with websockets.serve(control_handler, "0.0.0.0", 8765):
        await asyncio.Future()

asyncio.run(main())
