FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    LIBGL_ALWAYS_SOFTWARE=1 \
    PYTHONUNBUFFERED=1

# Unity needs an X server (Xvfb) plus the usual GL/X libraries. Vulkan is
# deliberately omitted so the controller selects the Linux64/X11 platform
# instead of CloudRendering.
RUN apt-get update && apt-get install -y --no-install-recommends \
        xvfb xauth \
        libgl1 libgl1-mesa-dri libglu1-mesa libegl1 libgbm1 \
        libxcursor1 libxrandr2 libxinerama1 libxi6 libx11-6 libxext6 \
        libxcomposite1 libxdamage1 libxfixes3 libxrender1 libxtst6 libnss3 \
        libfreetype6 libfontconfig1 libasound2 libpulse0 libsm6 libice6 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir ai2thor pillow numpy pyyaml

WORKDIR /app
