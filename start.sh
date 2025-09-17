#!/bin/bash

# Start the FastAPI app
uvicorn server:app --host 0.0.0.0 --port 8000 &

# Start the WebSocket proxy
python3 fast_ws_proxy.py &


# Start NGINX (in the foreground, keeps the container alive)
nginx -g 'daemon off;'
