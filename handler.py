import os
import uuid
import requests
import cv2
import runpod
import base64
import numpy as np
from PIL import Image
from rembg import remove
import whisperx
import torchaudio
from audiocraft.models import MusicGen
from moviepy.editor import VideoFileClip, AudioFileClip, TextClip, CompositeVideoClip, ImageClip

# Añadir el clon de FasterLivePortrait al path
import sys
sys.path.append("/app/faster-liveportrait")
from src.pipelines.faster_live_portrait_pipeline import FasterLivePortraitPipeline

print("🚀 INICIALIZANDO MODELOS DE IA EN LA VRAM DE LA GPU...")

# 1. Cargar FasterLivePortrait
live_portrait_pipeline = FasterLivePortraitPipeline()

# 2. Cargar WhisperX (Modelo base de transcripción en español)
device = "cuda"
whisper_model = whisperx.load_model("base", device, compute_type="float16")

# 3. Cargar AudioCraft (MusicGen para música de fondo corta)
music_gen = MusicGen.get_pretrained('facebook/musicgen-small')
music_gen.set_generation_params(duration=15) # 15 segundos para Reels/TikTok

print("✅ ¡TODOS LOS MODELOS CARGADOS CON ÉXITO!")

def download_file(url, dest_folder="/tmp"):
    """Descarga temporal de archivos"""
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)
    file_name = f"{uuid.uuid4()}_{os.path.basename(url.split('?')[0])}"
    dest_path = os.path.join(dest_folder, file_name)
    
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        with open(dest_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return dest_path
    raise Exception(f"Fallo al descargar {url}")

def process_smart_reframe(image_path):
    """Autoenfoque facial con OpenCV"""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        height, width, _ = img.shape
        margin = int(w * 0.4)
        x_min = max(0, x - margin)
        y_min = max(0, y - margin)
        x_max = min(width, x + w + margin)
        y_max = min(height, y + h + margin)
        cropped_img = img[y_min:y_max, x_min:x_max]
        cv2.imwrite(image_path, cropped_img)
        print("🎯 OpenCV: Rostro reencuadrado con éxito")

def process_remove_bg(image_path):
    """Quitar fondo de producto con Rembg"""
    input_image = Image.open(image_path)
    output_image = remove(input_image)
    png_path = image_path.replace(".jpg", ".png").replace(".jpeg", ".png")
    output_image.save(png_path)
    print("✂️ Rembg: Fondo eliminado")
    return png_path

def generate_subtitles(audio_path):
    """Generar transcripción exacta con WhisperX"""
    print("📝 WhisperX: Generando subtítulos...")
    audio = whisperx.load_audio(audio_path)
    result = whisper_model.transcribe(audio, batch_size=16)
    # Aquí se podrían alinear palabras con whisperx.align, pero retornamos texto básico
    return result["segments"]

def generate_background_music(prompt, output_path):
    """Generar pista de AudioCraft"""
    print(f"🎵 AudioCraft: Creando música para '{prompt}'...")
    wav = music_gen.generate([prompt])
    torchaudio.save(output_path, wav[0].cpu(), 32000)
    return output_path

def handler(job):
    """Controlador principal que orquesta todas las IAs"""
    job_input = job['input']
    
    source_img_url = job_input.get('source_image')
    driver_audio_url = job_input.get('driver_audio')
    product_img_url = job_input.get('product_image')
    music_prompt = job_input.get('music_style')
    
    if not source_img_url or not driver_audio_url:
        return {"error": "Faltan source_image o driver_audio"}
    
    try:
        # 1. Descargas
        local_avatar = download_file(source_img_url)
        local_audio = download_file(driver_audio_url)
        
        # 2. Reencuadre OpenCV
        if job_input.get('face_reframe', True):
            process_smart_reframe(local_avatar)
            
        # 3. Remover Fondo
        local_product = None
        if product_img_url and job_input.get('remove_background', True):
            tmp_prod = download_file(product_img_url)
            local_product = process_remove_bg(tmp_prod)
            
        # 4. Generar música
        local_bg_music = None
        if music_prompt:
            local_bg_music = f"/tmp/{uuid.uuid4()}_music.wav"
            generate_background_music(music_prompt, local_bg_music)
            
        # 5. Obtener subtítulos
        subs = generate_subtitles(local_audio)
        
        # 6. Ejecutar LivePortrait
        raw_video_path = f"/tmp/{uuid.uuid4()}_raw.mp4"
        live_portrait_pipeline.run(src_image=local_avatar, driving_audio=local_audio, output_path=raw_video_path)
        
        # 7. Composición con MoviePy (Unir todo)
        print("🎬 Componiendo Video Final...")
        final_video_path = f"/tmp/{uuid.uuid4()}_final.mp4"
        
        # Este es un boceto de composición: en producción mezclas audio original con música (volumen bajo)
        # agregas subtítulos y superpones local_product si existe.
        clip = VideoFileClip(raw_video_path)
        
        # Simplemente exportamos el crudo por ahora para probar
        clip.write_videofile(final_video_path, codec="libx264", audio_codec="aac")
        
        # 8. Retorno en Base64
        with open(final_video_path, "rb") as video_file:
            encoded_video = base64.b64encode(video_file.read()).decode('utf-8')
            
        return {"success": True, "video_base64": encoded_video}
        
    except Exception as e:
        return {"error": str(e)}

runpod.serverless.start({"handler": handler})
