# Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
# vedio_proj\Scripts\Activate
# uvicorn app.main:app --reload


from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles  
from app import asr, translator, tts
import shutil
import os
from pathlib import Path

app = FastAPI(title="Video Dubbing App")
app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
OUTPUT_FOLDER = BASE_DIR / "outputs"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

LANGUAGES = {
    "english": "en",
    "korean": "ko",
    "chinese": "zh-cn",
    "urdu": "ur",
    "hindi": "hi",
    "arabic": "ar",
    "japanese": "ja",
    "thai": "th",
    "indonesian": "id",
    "turkish": "tr"
}

@app.get("/", response_class=HTMLResponse)
async def home():
    html_path = BASE_DIR / "templates" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))  # <-- FIXED

@app.post("/dub-video/")
async def dub_video(
    video_file: UploadFile = File(...),
    language: str = Form(...)
):
    # Save uploaded video
    input_video_path = UPLOAD_FOLDER / video_file.filename
    with open(input_video_path, "wb") as buffer:
        shutil.copyfileobj(video_file.file, buffer)

    # 1. Extract audio & convert to text (ASR)
    text = await asr.extract_text_from_video(str(input_video_path))

    # 2. Translate text to selected language
    target_lang_code = LANGUAGES.get(language.lower(), "en")
    translated_text = translator.translate_text(text, target_lang_code)

    # 3. Convert translated text to speech (TTS)
    new_audio_path = await tts.text_to_speech(translated_text, target_lang_code, out_dir=str(OUTPUT_FOLDER))

    # 4. Merge new audio with video using ffmpeg (make sure ffmpeg is installed)
    output_video_path = OUTPUT_FOLDER / f"dubbed_{video_file.filename}"
    # If tts returned empty, just copy original
    import subprocess

    if new_audio_path:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(input_video_path),
            "-i", str(new_audio_path),
            "-c:v", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0",
            str(output_video_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
             print("FFmpeg merge error:", result.stderr)


    # Return JSON with download url
    return JSONResponse({"video_url": f"/download/{output_video_path.name}"})

@app.get("/download/{file_name}")
async def download_file(file_name: str):
    file_path = OUTPUT_FOLDER / file_name
    if not file_path.exists():
        return JSONResponse({"error": "file not found"}, status_code=404)
    return FileResponse(str(file_path), media_type="video/mp4", filename=file_name)
