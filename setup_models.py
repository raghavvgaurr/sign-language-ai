"""Downloads the Kokoro-82M voice (115 MB, Apache-2.0) into models/tts. Too big for git.  python setup_models.py"""
import os, urllib.request

BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "tts")
os.makedirs(DIR, exist_ok=True)
for name in ("kokoro-v1.0.int8.onnx", "voices-v1.0.bin"):
    path = os.path.join(DIR, name)
    if os.path.exists(path):
        print("already there:", name); continue
    print("downloading", name, "...")
    urllib.request.urlretrieve(BASE + name, path + ".part")
    os.replace(path + ".part", path)  # no half-written file if the download stops
print("done:", DIR)
