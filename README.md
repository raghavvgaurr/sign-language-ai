# Sign Language AI: Real-time Sign Language → Text → Speech

**🔴 Live demo:** https://huggingface.co/spaces/RaghavvGG/sign-language-ai (open on laptop or phone, allow the camera)
· **Report:** [Capstone-II report (PDF)](report/Capstone_II_Report_Sign_Language_AI.pdf)
· **What changed from Capstone-I:** [CHANGES.md](CHANGES.md)

A web app that lets a deaf or speech-impaired person **speak a whole sentence with one sign, fingerspell A–Z, or use everyday gestures** in front of a webcam (laptop or phone).
The app turns the signs into text, an **LLM turns the raw letters into a proper sentence**, and a **natural neural voice (Kokoro TTS) speaks it out loud**.
The hearing person can **reply by voice**, and the reply shows up as text. That makes it a two-way conversation tool.

AI helpers: **next-word suggestions** while spelling, **3 suggested replies** to what the hearing person said, **Hindi output** (EN | हिं switch, Hindi voice), and an **AI phrase board** written for any situation (e.g. "hospital visit").

Capstone Project-II. Built on our Capstone-I project (the earlier version of this repository, still in the git history: MediaPipe landmarks + Random Forest; YES / NO / HELLO / BATHROOM / NONE), extended
with public datasets, three model families, an LLM layer and a full web UI.

---

## Run it (demo day)

1. Double-click **`start.bat`**. The server starts and the browser opens at http://localhost:8000.
2. Use **Chrome or Edge**. Allow camera access. For the voice reply, also allow the microphone.

```powershell
.venv\Scripts\python -m uvicorn server.app:app --port 8000
```

First-time setup on a new computer (Python 3.11):

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python setup_models.py
```

`setup_models.py` downloads the voice model (115 MB). For AI sentences, put `GROQ_API_KEY=...` in a `.env` file (free key from console.groq.com).
See [CHANGES.md](CHANGES.md) for what was built on top of the original Gesture_Ai and why, and `report/` for the Capstone-II report.

Works offline, except two features:
- **AI Compose** uses the Groq LLM. Without internet it falls back to built-in rules.
- **Voice reply** uses Chrome's speech recognition, which needs internet.

Hand tracking, all the models and the natural voice (Kokoro, ~1 s per sentence on this CPU) run locally. If the voice model is unavailable, the browser's own voice is used.

**On a phone:** the phone and laptop must be on the same Wi-Fi, and phone browsers only allow the camera on HTTPS. The page itself is responsive (camera on top, big output, tap-to-speak tiles).

### Rebuild from scratch (optional, ~20 min on this laptop)
```powershell
.venv\Scripts\python training\build_dataset.py   # merge Kaggle + HuggingFace + own data -> landmarks (~10 min)
.venv\Scripts\python training\train.py           # train RF, XGBoost, PyTorch NN (~7 min)
.venv\Scripts\python tests\e2e_test.py           # end-to-end check against the running server
```

---

## What it does

One scrolling page: hero → **Studio** (Talk / Learn A–Z tabs, **Sign charts** button) → **How it works** → **Models**. Smooth scroll is Lenis; fonts and libraries are vendored in `web/vendor/`, so the page works without internet.


| Part | What you show |
|---|---|
| **Talk** | Live webcam with hand skeleton, top-3 prediction chips, a hold-to-commit ring, a big **Output** card (word-by-word reveal, sound-wave while speaking, Replay), a message builder with **Speak sentence** (LLM), **voice reply**, and a conversation log. Modes: **Phrases** (default: one sign or one tap speaks a full sentence, 15 editable phrases), **A–Z spelling**, **Gestures** (Google's pretrained gesture model), **Our 5 signs** (Capstone-I). Voice, model (Ensemble / NN / XGBoost / RF) and hold time are under **Settings**. |
| **Sign charts** | `/chart.html`: phrases, gestures and the A–Z alphabet with photos. Printable. |
| **Learn A–Z** | Practice game: the app shows a letter and a reference photo, you sign it, and it scores and speaks "Correct". |
| **Models** | Pipeline diagram, dataset stats, model comparison table (accuracy, F1, per-source accuracy, speed), confusion matrix. |

Signing controls:
- Phrases: hold a sign ~0.6 s and the sentence is spoken at once. Holding longer does not repeat it; drop or change the hand first.
- Hold a sign steady for about 0.9 s (adjustable) to type it.
- The Kaggle `space` and `del` signs add a space and delete a letter.
- Dropping your hand for over 1.2 s ends the word.
- Keyboard (spelling modes): Space ends the word, Backspace deletes, Enter speaks the sentence.

---

## How it works

```
Webcam ─► MediaPipe Gesture Recognizer (browser, on-device DL) ─► 21 hand landmarks (x,y,z)
       ─► feature engineering (63 numbers) ─► WebSocket ─► FastAPI server
       ─► RF / XGBoost / PyTorch NN / soft-voting ensemble ─► top-5 probabilities
       ─► stabiliser (hold-to-commit) ─► letters/words ─► LLM (Groq) ─► sentence ─► GET /api/tts (Kokoro-82M neural voice) ─► audio
```

**1. Data (no manual recording needed)**

| Source | What | Samples |
|---|---|---|
| Kaggle `grassknoted/asl-alphabet` | 87k images, A–Z + space/del | 600 sampled per class → MediaPipe found a hand in **13,208** |
| HuggingFace `sid220/asl-now-fingerspelling` (MIT) | landmarks from many different people (MediaPipe Web) | **2,122** |
| Own `sign_data/` (original Gesture_Ai) | YES / NO / HELLO / BATHROOM / NONE | **3,316** |

**2. Feature engineering (`core/features.py`, mirrored in `web/app.js`).**
The old model used raw x,y,z, so a hand moved across the frame looked like a new hand to it.
Now the features are:
- **aspect-corrected**, so a 16:9 vs 4:3 camera doesn't stretch the hand,
- **wrist-relative**, so the hand's position in the frame doesn't matter,
- **scale-normalised**, so distance from the camera doesn't matter.

**Augmentation:** mirror (left or right hand), ±15° rotation, stretch and noise. This turns 12k training rows into 73k.

**3. Models (`training/train.py`), A–Z test set of 3,066 samples**

| Model | Type | Accuracy | Macro F1 | Accuracy on HF (other people) |
|---|---|---|---|---|
| Random Forest | Classic ML | 95.96% | 0.959 | 92.6% |
| XGBoost | Gradient boosting | 97.59% | 0.974 | 94.3% |
| **Neural Net (PyTorch MLP)** | Deep learning | **98.43%** | **0.984** | **97.7%** |

Word signs (own data, 5 classes): RF 98.0%, XGBoost 97.7%, NN 99.3%.
On top of that, Google's **pretrained Gesture Recognizer CNN** handles the Quick-gesture mode (👍 👎 ✋ ✊ ✌️ 🤟 ☝️).

**4. GenAI layer (`/api/compose`).** Fingerspelling is slow and full of typos ("HELO BATHRUM").
An LLM (Groq, `openai/gpt-oss-20b`) uses the conversation context to fix spelling and infer intent:
**"HELLO BATHROOM" becomes "Hello, where is the bathroom?"**.
It falls back to template rules if there's no internet, so the demo never breaks.

**5. Voice (`/api/tts`).** Kokoro-82M (open-source, Apache-2.0, from Hugging Face `hexgrad/Kokoro-82M`), int8 ONNX, runs on the CPU. Each sentence is synthesised once and cached; the 15 phrases are pre-warmed when the page opens, so they play instantly.

**6. Speed on this laptop (i5-1145G7, 8 GB, no GPU).**
Hand tracking runs in a Web Worker on the Iris Xe GPU (~20 ms/frame), so the page stays at 60 fps. Server inference takes about 2 ms (NN) or about 40 ms (ensemble).

---

## Project structure

```
core/features.py           feature engineering (+ self-test: python core/features.py)
core/mlp.py                PyTorch neural network
training/build_dataset.py  download-merge-extract pipeline
training/train.py          trains + evaluates 3 models, writes models/*_metrics.json
server/app.py              FastAPI: WebSocket inference, /api/metrics, /api/compose (LLM), /api/tts (voice)
web/                       index.html, style.css, app.js (UI), vision_worker.js (MediaPipe off the main thread), ui.js (scroll/animations), board.js (phrases), chart.html (sign charts), vendor/ (MediaPipe JS, offline), ref/ (A–Z photos)
models/                    trained models, MediaPipe .task file, tts/ (Kokoro voice, 120 MB)
tests/e2e_test.py          held-out images → MediaPipe → live server
Gesture_Ai_*.py, sign_data/, gesture_data/   original project, kept as-is
```

## Honest limits
- J and Z are moving signs. They are recognised from a single frame, so they are less reliable; Learn mode skips them.
- The Kaggle images come from one signer. That's why the HF data from many people was merged in. The per-source column shows how the models do on unseen people.
- `.env` holds the Groq key and is git-ignored. Don't commit it.
