import os
import tempfile


def text_to_speech(text: str) -> str | None:
    """
    Convert text to speech using gTTS.
    Returns path to mp3 file, or None on failure.
    Works on HuggingFace Spaces (requires internet, but HF has it).
    """
    if not text or not text.strip():
        return None

    try:
        from gtts import gTTS
        tts = gTTS(text=text.lower(), lang="en", slow=False)
        tmp = tempfile.NamedTemporaryFile(
            delete=False, suffix=".mp3", prefix="sign_tts_"
        )
        tts.save(tmp.name)
        tmp.close()
        return tmp.name
    except ImportError:
        print("gTTS not installed. Run: pip install gtts")
        return None
    except Exception as e:
        print(f"TTS error: {e}")
        return _fallback_tts(text)


def _fallback_tts(text: str) -> str | None:
    """
    Fallback: pyttsx3 for offline local use only.
    Will NOT work on HuggingFace Spaces.
    """
    try:
        import pyttsx3
        import uuid
        path = os.path.join(tempfile.gettempdir(), f"sign_tts_{uuid.uuid4().hex}.mp3")
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        engine.save_to_file(text, path)
        engine.runAndWait()
        return path if os.path.exists(path) else None
    except Exception:
        return None


def cleanup_audio(path: str | None):
    """Delete temp audio file after playback."""
    if path and os.path.exists(path):
        try:
            os.unlink(path)
        except Exception:
            pass
