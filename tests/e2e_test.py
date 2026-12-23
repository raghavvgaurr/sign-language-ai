"""End-to-end check without a webcam: held-out Kaggle test images -> MediaPipe -> features -> live server WebSocket.

Run (server must be running on :8000):  .venv\\Scripts\\python tests\\e2e_test.py
"""
import asyncio, glob, json, os, sys, zipfile
import cv2, numpy as np, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
import websockets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.features import to_features  # noqa: E402

det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=os.path.join(ROOT, "models", "hand_landmarker.task")),
    running_mode=vision.RunningMode.IMAGE, num_hands=1, min_hand_detection_confidence=0.3))
zf = zipfile.ZipFile(glob.glob(os.path.join(ROOT, "data", "raw", "kaggle_asl", "*.zip"))[0])
tests = [n for n in zf.namelist() if "asl_alphabet_test/" in n and n.endswith(".jpg")]


async def main():
    ok = total = 0
    async with websockets.connect("ws://127.0.0.1:8000/ws") as ws:
        for model in ["ensemble", "mlp", "xgb", "rf"]:
            ok = total = 0
            for n in sorted(tests):
                truth = os.path.basename(n).split("_")[0]
                truth = truth if truth in ("space", "del") else truth.upper()
                img = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
                r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                if not r.hand_landmarks or truth == "nothing":
                    continue
                f = to_features([[p.x, p.y, p.z] for p in r.hand_landmarks[0]], img.shape[1] / img.shape[0])
                await ws.send(json.dumps({"f": f.tolist(), "task": "alphabet", "model": model}))
                top = json.loads(await ws.recv())["top"]
                total += 1; ok += top[0][0] == truth
                if top[0][0] != truth and model == "ensemble":
                    print(f"  miss {truth} -> {top[0]}")
            print(f"{model:9s}: {ok}/{total} held-out test images correct")
        await ws.send(json.dumps({"f": [0] * 5}))
        assert "error" in json.loads(await ws.recv()), "server must reject malformed input"
    print("bad-input rejection OK")


asyncio.run(main())
