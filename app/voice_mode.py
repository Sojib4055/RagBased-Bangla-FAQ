"""
Voice helpers: local gTTS (Bangla) + local faster-whisper STT.

Env vars:
- VOICE_OUTPUT_DIR: where to store generated audio (default: outputs)
- WHISPER_MODEL_SIZE: faster-whisper model size (default: small)
- WHISPER_DEVICE: device for whisper (cpu|cuda) default cpu
- WHISPER_COMPUTE_TYPE: compute_type for whisper (e.g., int8, int8_float32) default int8
"""
import os
import io
import logging
import tempfile
from pathlib import Path
from typing import Optional

import torch
import whisper
import numpy as np
from gtts import gTTS

VOICE_DIR = Path(os.getenv("VOICE_OUTPUT_DIR", "outputs"))
VOICE_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger(__name__)
_whisper_model: Optional[whisper.Whisper] = None

def _get_whisper_model() -> whisper.Whisper:
    global _whisper_model
    if _whisper_model is None:
        size = os.getenv("WHISPER_MODEL_SIZE", "small")
        preferred_device = os.getenv("WHISPER_DEVICE", "cuda")
        if preferred_device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available; falling back to CPU for whisper.")
            device = "cpu"
        else:
            device = preferred_device
        _whisper_model = whisper.load_model(size, device=device)
        logger.info("Loaded whisper model '%s' on %s", size, device)
    return _whisper_model

def tts_speak_bn(text_bn: str, filename: Optional[str] = None) -> Optional[str]:
    """
    Convert Bangla text to speech locally via gTTS; saves mp3 and returns path.
    """
    try:
        out_path = VOICE_DIR / (filename or "tts_output.mp3")
        tts = gTTS(text=text_bn, lang="bn")
        tts.save(out_path)
        return str(out_path)
    except Exception as exc:
        logger.exception("TTS failed: %s", exc)
        return None

def stt_listen_bn(audio_bytes: bytes, file_name: str = "audio.wav") -> Optional[str]:
    """
    Transcribe Bangla speech to text using local Whisper (PyTorch).
    """
    try:
        import wave
        import io
        audio_np = None
        sr = None

        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                sr = wf.getframerate()
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                frames = wf.readframes(wf.getnframes())

            dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(sampwidth)
            if dtype is None:
                raise ValueError("Unsupported sample width")
            audio_np = np.frombuffer(frames, dtype=dtype).astype(np.float32)
            if n_channels > 1:
                audio_np = audio_np.reshape(-1, n_channels).mean(axis=1)
            max_val = float(np.iinfo(dtype).max)
            audio_np = audio_np / max_val
        except Exception:
            # Fallback: try torchaudio to decode (e.g., webm/opus)
            try:
                import torchaudio
                audio_tensor, sr = torchaudio.load(io.BytesIO(audio_bytes), format="webm")
                if audio_tensor.dim() == 2 and audio_tensor.size(0) > 1:
                    audio_tensor = audio_tensor.mean(dim=0, keepdim=True)
                audio_np = audio_tensor.squeeze().numpy()
            except Exception as exc2:
                logger.exception("STT decode failed: %s", exc2)
                return None

        audio_tensor = torch.from_numpy(audio_np).unsqueeze(0)
        if sr != 16000:
            import torchaudio
            audio_tensor = torchaudio.transforms.Resample(sr, 16000)(audio_tensor)
            sr = 16000
        audio_np = audio_tensor.squeeze().numpy()

        model = _get_whisper_model()
        audio = whisper.pad_or_trim(audio_np)
        mel = whisper.log_mel_spectrogram(audio).to(model.device)
        result = model.transcribe(mel, language="bn", fp16=torch.cuda.is_available())
        text = (result.get("text") or "").strip()
        return text if text else None
    except Exception as exc:
        logger.exception("STT failed: %s", exc)
        return None
