from gtts import gTTS
import uuid
from pathlib import Path
import os
import random

# Placeholder male/female voices
MALE_VOICES = ["male1", "male2", "male3", "male4", "male5"]
FEMALE_VOICES = ["female1", "female2", "female3", "female4", "female5"]

async def text_to_speech(text: str, lang_code: str, gender: str = "male", out_dir: str = "outputs") -> str:
    """
    Convert text -> speech for a specific gender.
    Returns path to generated MP3 file.
    
    Parameters:
    - text: Text to convert
    - lang_code: Language code like 'en', 'ur', 'hi'
    - gender: 'male' or 'female' (voice selection)
    - out_dir: Output directory
    """

    os.makedirs(out_dir, exist_ok=True)

    if not text.strip():
        return ""

    # Choose random voice based on gender
    if gender.lower() == "male":
        voice = random.choice(MALE_VOICES)
    else:
        voice = random.choice(FEMALE_VOICES)

    # Generate output path
    output_path = Path(out_dir) / f"tts_{voice}_{uuid.uuid4().hex}.mp3"

    try:
        # gTTS engine (lightweight, online)
        tts = gTTS(text=text, lang=lang_code)
        tts.save(str(output_path))
        return str(output_path)
    except Exception as e:
        print("TTS error:", e)
        return ""
