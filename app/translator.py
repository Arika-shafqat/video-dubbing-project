import logging
from typing import Dict

# Try googletrans (lightweight, but can time out)
try:
    from googletrans import Translator as GoogleTranslator
    _gt = GoogleTranslator()
except Exception:
    _gt = None

# Try transformers fallback
try:
    from transformers import MarianMTModel, MarianTokenizer
except Exception:
    MarianMTModel = None
    MarianTokenizer = None

# Mapping: target_lang -> Marian model name (english <-> target)
# You can expand this mapping as needed.
_MARIAN_MODELS = {
    # english <-> urdu
    "ur": "Helsinki-NLP/opus-mt-en-ur",
    "en": "Helsinki-NLP/opus-mt-ur-en",  # if source was ur->en; but we'll usually translate en->X
    "hi": "Helsinki-NLP/opus-mt-en-hi",
    "ko": "Helsinki-NLP/opus-mt-en-ko",
    "zh-cn": "Helsinki-NLP/opus-mt-en-zh",
    "zh": "Helsinki-NLP/opus-mt-en-zh",
    "ja": "Helsinki-NLP/opus-mt-en-ja",
    "th": "Helsinki-NLP/opus-mt-en-th",
    "id": "Helsinki-NLP/opus-mt-en-id",
    "tr": "Helsinki-NLP/opus-mt-en-tr",
    "ar": "Helsinki-NLP/opus-mt-en-ar",
}

# Cache for loaded HF (tokenizer, model)
_hf_cache: Dict[str, tuple] = {}

def _translate_with_google(text: str, target_lang: str) -> str:
    if not _gt:
        raise RuntimeError("googletrans not available")
    # googletrans expects language codes like 'en','ur','zh-cn' etc.
    res = _gt.translate(text, dest=target_lang)
    return res.text

def _load_hf_model(model_name: str):
    """Load and cache Marian tokenizer+model for model_name."""
    if model_name in _hf_cache:
        return _hf_cache[model_name]
    if MarianTokenizer is None or MarianMTModel is None:
        raise RuntimeError("transformers not available for fallback translation")
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    _hf_cache[model_name] = (tokenizer, model)
    return tokenizer, model

def _translate_with_hf(text: str, target_lang: str) -> str:
    # Find a model for the target_lang
    model_name = _MARIAN_MODELS.get(target_lang)
    if not model_name:
        # no HF model mapping, return original text as fallback
        return text
    tokenizer, model = _load_hf_model(model_name)
    batch = tokenizer([text], return_tensors="pt", padding=True)
    translated = model.generate(**batch)
    tgt_text = tokenizer.batch_decode(translated, skip_special_tokens=True)[0]
    return tgt_text

def translate_text(text: str, target_lang: str) -> str:
    """
    Public function used by main.py:
        translated_text = translator.translate_text(text, target_lang_code)

    target_lang should be a language code like 'en','ur','hi','ko','zh-cn', etc.
    """
    if not text:
        return ""

    # Try googletrans first (fast, network-based)
    try:
        if _gt:
            return _translate_with_google(text, target_lang)
    except Exception as e:
        logging.warning("googletrans failed or timed out: %s", e)

    # Fallback to offline HF Marian models (if available)
    try:
        return _translate_with_hf(text, target_lang)
    except Exception as e:
        logging.error("HF translation fallback failed: %s", e)

    # Last resort: return original text
    return text
