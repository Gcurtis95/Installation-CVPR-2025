FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda-11.8 \
    TORCH_CUDA_ARCH_LIST="8.6" \
    PIP_PREFER_BINARY=1

# Use bash as default shell
RUN rm /bin/sh && ln -s /bin/bash /bin/sh

# Install dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    make \
    wget \
    tar \
    build-essential \
    libgl1-mesa-dev \
    libsm6 \
    libxrender1 \
    libxext6 \
    libavahi-common3 \
    libavahi-client3 \
    libglib2.0-0 \
    ffmpeg \
    curl \
    unzip \
    git \
    nginx \
    python3-dev \
    python3-pip \
    && apt-get clean && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3 /usr/bin/python

# Install PyTorch + xformers
RUN pip install --upgrade pip \
    && pip install torch==2.1.0 torchvision==0.16.0 xformers \
    --index-url https://download.pytorch.org/whl/cu118

# Set working directory and copy project
WORKDIR /app
COPY . .


# Copy NGINX config
COPY nginx.conf /etc/nginx/nginx.conf

# Install required numpy version early (before heavy requirements)
RUN pip install numpy==1.26.4

# Install the package using setup.py
RUN python setup.py develop easy_install streamdiffusion[tensorrt]

# Install Python dependencies
RUN pip install -r requirements.txt




# Make start.sh executable
RUN chmod +x start.sh


# Expose ports: 
# - 80: RunPod proxy
# - 8000: FastAPI (internally)
# - 8765: Fast WS Proxy (internally)
EXPOSE 80 8000 8765

# Set the entrypoint
CMD ["bash", "start.sh"]
