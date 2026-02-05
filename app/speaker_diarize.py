# app/speaker_diarize.py

from pathlib import Path
import subprocess
from pyannote.audio import Pipeline

# Pretrained diarization pipeline
pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization")

def diarize_speakers(input_file):
    """
    Returns list of speaker segments:
    [{'speaker': 'SPEAKER_00', 'start': 0.0, 'end': 2.3}, ...]
    """
    input_path = Path(input_file)

    # If video, extract audio first
    if input_path.suffix.lower() in [".mp4", ".mov", ".mkv", ".avi"]:
        audio_path = input_path.with_suffix(".wav")
        subprocess.run([
            "ffmpeg", "-y", "-i", str(input_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            str(audio_path)
        ], capture_output=True)
    else:
        audio_path = input_path

    diarization = pipeline(audio_path)
    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            "speaker": speaker,
            "start": turn.start,
            "end": turn.end
        })
    return segments
