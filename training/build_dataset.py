"""Merge public datasets into one clean A-Z landmark dataset (+ Raghav's own word signs).

Sources
  1. Kaggle  grassknoted/asl-alphabet  (87k images, 29 classes)  -> run MediaPipe Hand Landmarker on a sample
  2. HF      sid220/asl-now-fingerspelling (MIT, landmarks from many people via MediaPipe Web)
  3. Own     sign_data/*.csv  (yes / no / hello / bathroom / none) from the original Gesture_Ai project

Run:  .venv\\Scripts\\python training\\build_dataset.py
"""
import glob, json, os, random, sys, zipfile, io
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.features import to_features  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
PER_CLASS = int(os.environ.get("PER_CLASS", 600))  # shortcut: sample of Kaggle's 3000/class keeps CPU time ~10 min; raise for more data
WEBCAM_ASPECT = 4 / 3  # HF data + own data were recorded on 640x480-style webcams
LETTERS = [chr(c) for c in range(65, 91)]
KAGGLE_KEEP = set(LETTERS) | {"space", "del"}  # 'nothing' has no hand, dropped


def load_hf():
    X, y = [], []
    for path in glob.glob(os.path.join(RAW, "hf_aslnow", "*", "*.json")):
        label = os.path.basename(os.path.dirname(path)).upper()
        if label not in LETTERS:
            continue
        pts = json.load(open(path))
        if isinstance(pts, dict):
            pts = pts.get("landmarks", pts)
        if len(pts) != 21:
            continue
        f = to_features([[p["x"], p["y"], p.get("z", 0.0)] for p in pts], WEBCAM_ASPECT)
        if f is not None:
            X.append(f); y.append(label)
    print(f"HF asl-now: {len(X)} samples")
    return X, y


def load_kaggle():
    zips = glob.glob(os.path.join(RAW, "kaggle_asl", "*.zip"))
    if not zips:
        print("Kaggle zip missing, skipping"); return [], []
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(ROOT, "models", "hand_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_hands=1, min_hand_detection_confidence=0.3))
    zf = zipfile.ZipFile(zips[0])
    by_cls = {}
    for n in zf.namelist():
        parts = n.split("/")
        if n.lower().endswith(".jpg") and "asl_alphabet_train" in n and len(parts) >= 2:
            c = parts[-2] if parts[-2] in KAGGLE_KEEP else parts[-2].upper()
            if c in KAGGLE_KEEP:
                by_cls.setdefault(c, []).append(n)
    random.seed(42)
    X, y = [], []
    import cv2
    ref_dir = os.path.join(ROOT, "web", "ref")
    os.makedirs(ref_dir, exist_ok=True)
    for c, names in sorted(by_cls.items()):
        ok = 0
        with open(os.path.join(ref_dir, f"{c}.jpg"), "wb") as fh:  # reference picture for Learn mode
            fh.write(zf.read(sorted(names)[0]))
        for n in random.sample(names, min(PER_CLASS, len(names))):
            img = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            if not res.hand_landmarks:
                continue
            f = to_features([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], w / h)
            if f is not None:
                X.append(f); y.append(c); ok += 1
        print(f"  kaggle {c:>5}: {ok} hands found")
    print(f"Kaggle: {len(X)} samples")
    return X, y


def load_own():
    X, y = [], []
    for path in glob.glob(os.path.join(ROOT, "sign_data", "*.csv")):
        label = os.path.basename(path)[:-4]
        if " " in label:  # 'python gesture_ai_data.py.csv' is an empty accidental file
            continue
        df = pd.read_csv(path)
        if df.shape[1] != 63:
            continue
        for row in df.to_numpy():
            f = to_features(row.reshape(21, 3), WEBCAM_ASPECT)
            if f is not None:
                X.append(f); y.append(label.upper())
    print(f"Own word signs: {len(X)} samples")
    return X, y


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    hx, hy = load_hf()
    kx, ky = load_kaggle()
    X = np.array(hx + kx, dtype=np.float32)
    y = np.array(hy + ky)
    src = np.array(["hf"] * len(hx) + ["kaggle"] * len(kx))
    np.savez_compressed(os.path.join(OUT, "alphabet.npz"), X=X, y=y, src=src)
    print("alphabet.npz:", X.shape, "classes:", len(set(y)))
    wx, wy = load_own()
    np.savez_compressed(os.path.join(OUT, "words.npz"), X=np.array(wx, np.float32), y=np.array(wy), src=np.array(["own"] * len(wx)))
    print("words.npz:", len(wx))
