import whisper
import os

# load model once (this may download on first run)
MODEL_NAME = "small"  # change to "medium" or "large" if you want and have GPU
model = whisper.load_model(MODEL_NAME)

async def extract_text_from_video(video_path: str) -> str:
   
    # whisper.transcribe accepts a path to video or audio
    result = model.transcribe(video_path)
    text = result.get("text", "")
    return text