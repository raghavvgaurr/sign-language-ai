---
title: Sign Language AI
emoji: 🤟
colorFrom: green
colorTo: teal
sdk: gradio
sdk_version: 4.28.0
app_file: app.py
pinned: false
---

# Sign Language AI — Real-Time Gesture Recognition

> **Capstone Project-II upgrade → [`Claude_Gesture/`](Claude_Gesture/)** · Live: https://huggingface.co/spaces/RaghavvGG/sign-language-ai
> The full sign-to-speech web app: A–Z fingerspelling (98.4%), one-sign phrases, everyday gestures and our 5 signs;
> Random Forest vs XGBoost vs PyTorch neural network; LLM sentences; natural offline voice (Kokoro); voice reply; works on laptop and phone browsers.
> What changed and why: [`Claude_Gesture/CHANGES.md`](Claude_Gesture/CHANGES.md) · Report: [`Claude_Gesture/report/`](Claude_Gesture/report/).
> The files below are the Capstone-I version, kept as they were.

Real-time hand gesture recognition system that converts sign language into text and speech.

## Demo

Show one of the supported gestures to your webcam → it auto-builds a sentence → click Speak to hear it.

**Supported gestures:** YES · NO · HELLO · BATHROOM · (NONE = neutral)

## How it works

1. **MediaPipe Hands** extracts 21 hand landmarks (63 features: x, y, z per landmark) from every webcam frame
2. **XGBoost classifier** predicts the gesture with confidence scores
3. **Sentence builder** uses a rolling buffer — a gesture must be stable for ~25 frames before being added
4. **gTTS** converts the built sentence to speech

## Tech stack

- MediaPipe 0.10 — landmark extraction
- XGBoost — gesture classifier (>97% accuracy on 5-class dataset)
- Gradio 4+ — real-time webcam streaming UI
- gTTS — text-to-speech
- HuggingFace Spaces — deployment

## Local setup

```bash
git clone https://github.com/raghavvgaurr/sign-language-ai
cd sign-language-ai
pip install -r requirements.txt

# Train the model (if not already done)
python train_xgb.py

# Run the app
python app.py
```

## Add more gestures

```bash
# Collect new gesture data
python Gesture_Ai_data.py  # enter new gesture name when prompted

# Retrain
python train_xgb.py
```

## Author

Raghav Gaur · [GitHub](https://github.com/raghavvgaurr) · B.Tech AI & Robotics, Manav Rachna University
