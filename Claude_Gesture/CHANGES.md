# What changed: from Gesture_Ai to Claude Gesture

This file explains what was built on top of the original `Gesture_Ai` project, how each part was done, and why.
The original code (`Gesture_Ai_*.py`, `predictor.py`, `sentence_builder.py`, `tts_engine.py`, `app.py`) stays unchanged at the root of the `sign-language-ai` repository; this app lives in `Claude_Gesture/`. Our Capstone-I recordings are reused from `sign_data/`.

---

## 1. The starting point (Gesture_Ai / Capstone-I)

| Part | Original |
|---|---|
| Signs | 5: YES, NO, HELLO, BATHROOM, NONE |
| Data | 3,316 samples recorded by us (`Gesture_Ai_data.py`) |
| Features | Raw MediaPipe x, y, z (63 numbers) |
| Model | Random Forest, 200 trees (`Gesture_Ai_train.py`); XGBoost in the Capstone-I report (97.44%) |
| App | OpenCV desktop window (`Gesture_Ai_Final.py`), Gradio in the report |
| Output | The word printed on the video; gTTS voice in the report |

## 2. What is new, at a glance

| Area | Before | Now |
|---|---|---|
| Vocabulary | 5 signs | A–Z + space + delete (28), the 5 signs, 7 everyday gestures, 15 one-sign phrases |
| Data | 3,316 own samples | 18,646 samples: Kaggle ASL Alphabet + HuggingFace ASL-Now + own data. No new recording |
| Features | Raw coordinates | Wrist-relative, aspect-corrected, scale-normalised |
| Models | 1 (RF or XGBoost) | Random Forest, XGBoost, PyTorch neural net, soft-voting ensemble, all measured |
| Best accuracy | 97.44% (5 signs) | 99.25% (5 signs), 98.43% (A–Z), 97.70% on other people's hands |
| Sentences | None | LLM (Groq gpt-oss-20b) writes a proper sentence; offline rules if no internet |
| Voice | gTTS (online, robotic) | Kokoro-82M neural voice, offline, two voices, cached |
| Two-way | No | Hearing person replies by voice, shown as text |
| App | Desktop Python window | Web app (FastAPI + browser), works on laptop and phone width |
| Speed | ~10 FPS loop | Hand tracking 15–22 FPS in a Web Worker, page stays at 60 FPS |

## 3. How each part was done

### Data, without recording anything new
- `training/build_dataset.py` downloads the Kaggle ASL Alphabet (87k images) and the HuggingFace `sid220/asl-now-fingerspelling` landmarks.
- 600 images per letter are sampled and run through the same MediaPipe hand landmarker; images with no hand found are dropped (13,208 kept).
- HuggingFace gives 2,122 samples from many different people. This matters: Kaggle is mostly one signer, so the HF part shows how the model does on new hands.
- Our own 3,316 Capstone-I samples are reused for the 5-sign model.
- **Why:** the brief was "no manual data collection", and more signers means a model that works on people other than us.

### Features (`core/features.py`, mirrored in `web/app.js`)
1. Multiply x by the camera aspect ratio, so a 16:9 and a 4:3 camera give the same hand shape.
2. Subtract the wrist point, so the hand's position in the frame doesn't matter.
3. Divide by the hand's size, so distance from the camera doesn't matter.

**Why:** with raw coordinates, the old model saw the same sign at a different place in the frame as a new sign.
The browser and the server use exactly the same maths, which is checked by a self-test (`python core/features.py`).

### Augmentation
Mirror (left-handed signers), rotate ±15°, stretch, add jitter. 12,264 training rows become 73,584. Only training data is augmented; test data stays real.

### Three models, compared fairly (`training/train.py`)
Same features, same 80/20 split, same test set:

| Model | A–Z accuracy | On other signers | 5 signs |
|---|---|---|---|
| Random Forest | 95.96% | 92.64% | 98.04% |
| XGBoost | 97.59% | 94.25% | 97.74% |
| Neural net (PyTorch, 63→256→128→classes) | **98.43%** | **97.70%** | **99.25%** |

The ensemble averages the three models' probabilities. All numbers are written to `models/*_metrics.json` and shown live on the app's Models page.

### Server (`server/app.py`, FastAPI)
- `WebSocket /ws`: receives 63 numbers, returns the top-5 classes. It checks the input length (a trust boundary).
- `POST /api/compose`: sends the signed tokens to the LLM with a few-shot prompt ("HELLO BATHROOM → Hello, where is the bathroom?").
  If the request fails, simple template rules are used. Groq's free tier allows 10 requests a minute, so a rate-limit reply is retried once after the wait time Groq asks for.
- `GET /api/tts`: Kokoro-82M (Hugging Face `hexgrad/Kokoro-82M`, Apache-2.0) as int8 ONNX on the CPU, about 1–2.5 s per sentence. Each sentence is cached, and the 15 phrases are pre-made when the page opens, so they play instantly.
- `/api/metrics` for the Models page; no-cache headers so the browser always loads the newest page.

### Browser
- **MediaPipe in a Web Worker** (`web/vision_worker.js`): the model takes ~20 ms a frame. On the main thread that made the page lag; in a worker the video and UI stay at 60 FPS. The model also pauses when the studio is scrolled out of view or the tab is hidden.
- **Stabiliser:** a sign counts only after it is held (0.6 s for phrases, 0.9 s for letters), shown by a ring. A phrase is not repeated while the hand is held; lower the hand or change the sign first.
- **Phrase Board:** gestures come from Google's pretrained recogniser; letters W F H C B I L Y come from our A–Z model. These letters were picked because they are very accurate and don't look like the gestures (A and S look like a fist, K and V like ✌️). Phrases are editable and saved in the browser.
- **Output card:** the sentence appears word by word, a small sound wave shows while it speaks, and Replay says it again.
- **Phone:** single-column layout, big touch targets, front camera, settings tucked into one collapsed panel.
- **Sign charts** (`web/chart.html`): phrases, gestures and A–Z photos on one printable page, opened from the "Sign charts" button.

### AI helpers (second round, all using the same LLM call `llm()` in `server/app.py`)
| Feature | Endpoint | Tested with the live model |
|---|---|---|
| Next-word suggestions while spelling | `POST /api/suggest` | "WAT" → water, watch · "HOS" → hospital, host, hospice |
| 3 reply suggestions after the hearing person speaks (or types) | `POST /api/replies` | "Do you want tea or coffee?" → "I'll have tea, please." / "Coffee sounds good." / "Just water, thanks." |
| Hindi output: EN / हिं switch on the Output card, female/male voice in Settings | `POST /api/translate` + Kokoro Hindi voices | "Please help me." → "कृपया मेरी मदद करें।" |
| AI phrase board: type a situation, get 15 phrases | `POST /api/board` | "hospital visit" → "I need a doctor, please.", "Can you call my family?" … |

LLM replies are checked before use (must be a JSON list of the right length). Suggestions reuse the last answer while it still fits, to stay under Groq's 10 requests a minute. The board prompt forbids personal facts (an early version invented an allergy).

### Deployment
Live at https://huggingface.co/spaces/RaghavvGG/sign-language-ai (Docker, free CPU, HTTPS so phone cameras work). It replaced the Capstone-I Gradio app in the same Space; that version is in the Space history and at the root of the GitHub repo. New free Docker Spaces need HF PRO, so the existing Space was reused. `GROQ_API_KEY` is a Space secret. Round trip from India is about 270 ms (server in the US), so the laptop version is faster for a live demo.

## 4. Things tried and removed (and why)

| Tried | Result | Decision |
|---|---|---|
| 250 dynamic word signs (Kaggle ISLR 1st-place model + MediaPipe Holistic) | Worked on test clips, but full-body tracking was heavy on this laptop and made the app slow | Removed. The app stays fast and simple |
| Microsoft Edge online voices (edge-tts) | Good voice but needs internet and is a Microsoft service | Replaced by Kokoro, which runs offline |
| Running MediaPipe on the main thread | UI lag while scrolling | Moved to a Web Worker |

## 5. Bugs found and fixed along the way
- The browser kept an old `app.js` in cache: added no-cache headers and version numbers on files.
- "HELLO WATER" became "Where is the water?": the LLM prompt now says a bare object means the person needs it.
- `start.bat` opened the browser before the server was ready: it now waits 12 s.
- On phones the layout was wider than the screen: grid columns can now shrink.
- The live prediction chip flickered on every frame: removed its animation.

## 6. Files

```
core/        features.py (shared maths), mlp.py (neural net)
training/    build_dataset.py, train.py
server/      app.py (FastAPI: WebSocket, LLM, TTS, metrics)
web/         index.html, style.css, app.js, vision_worker.js, ui.js, board.js, chart.html, ref/ (A–Z photos), vendor/
models/      trained models, MediaPipe gesture model, tts/ (Kokoro, downloaded by setup)
report/      Capstone-II report (.docx and .pdf) and the scripts that build it and its figures
tests/       e2e_test.py
```
