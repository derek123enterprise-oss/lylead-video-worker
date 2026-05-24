# Usar la imagen oficial de PyTorch con soporte para CUDA 12.1 (Crucial para GPUs modernas en RunPod)
FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive

# 1. Instalar dependencias del sistema (FFmpeg es indispensable para MoviePy, WhisperX y Audiocraft)
RUN apt-get update && apt-get install -y \
    git \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    wget \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# 2. Configurar el directorio de trabajo
WORKDIR /app

# 3. Copiar e instalar las librerías de Python (WhisperX, Rembg, OpenCV, etc)
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# 4. Descargar el motor de LivePortrait (Versión ultra-rápida)
RUN git clone https://github.com/warmshao/FasterLivePortrait.git /app/faster-liveportrait

# 5. Instalar los requerimientos específicos de LivePortrait
WORKDIR /app/faster-liveportrait
RUN pip install --no-cache-dir -r requirements.txt

# 6. Descargar los modelos base de LivePortrait (esto hace que la imagen pese más, pero arranque instantáneamente en RunPod)
RUN python scripts/download_models.py

# 7. Volver a la raíz y copiar el orquestador principal
WORKDIR /app
COPY handler.py /app/handler.py

# 8. Comando de arranque para el Servidor RunPod
CMD [ "python", "-u", "/app/handler.py" ]
