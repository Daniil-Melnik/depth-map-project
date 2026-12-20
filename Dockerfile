FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir timm>=0.9.0 opencv-python-headless>=4.8.0 numpy>=1.24.0 matplotlib>=3.7.0

COPY . /app

RUN python -c "import torch; orig = torch.hub.load; torch.hub.load = lambda *a, **k: orig(*a, **{**k, 'trust_repo': True}); torch.hub.load('intel-isl/MiDaS', 'MiDaS_small'); print('MiDaS cached OK')"

ENV PYTHONPATH=/app/src
CMD ["python", "src/infer.py", "--input", "examples/input.png", "--output", "examples/depth_output.png"]