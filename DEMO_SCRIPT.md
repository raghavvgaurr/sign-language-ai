# Capstone demo script (~7 min)

**Before you start:** run `start.bat` 5 minutes early and open it in Chrome or Edge. Allow camera and mic, then press Ctrl+F5 once.
Use a plain background with good light on your hand. Check the internet (AI sentences need it; everything else works offline).
The app opens in **Phrases** mode. Keep the chart paper (or the **Sign charts** button) ready.

---

**1. Problem (30 s)**
"More than 70 million deaf people worldwide, and most hearing people don't know sign language.
Our app turns signs into speech in real time, on a normal laptop with no GPU, and the other person replies by voice."

**2. Live: Phrases, one sign = one sentence (1 min)** · mode *Phrases*
Hold ✋: the app says "Hello! How are you?" in a natural voice. Lower your hand. Then **W**: "I need some water, please." Then **H**: "Please help me."
Point at the chart: "One sign speaks a whole sentence in about half a second. The sentences are editable (Edit button) and you can also just tap a tile."
"Gestures use Google's pretrained model in the browser; letters use our own A–Z model on the server. I picked letters that are 98%+ accurate and don't look like the gestures (A and S look like a fist, so they're not on the board)."

**3. The voice (20 s)**
Open **Settings**, switch the voice to Michael, tap a tile. "This is Kokoro, an open-source neural voice from Hugging Face. It runs offline on this laptop's CPU, so no voice data leaves the device."

**4. Live: Gestures (30 s)** · mode *Gestures*
Show 👍, ✋, 🤟. YES, HELLO, I LOVE YOU appear in the message. Tap **Speak sentence**.
"Google's pretrained gesture CNN, running in the browser."

**5. Live: Our 5 signs, Capstone-I work (30 s)** · mode *Our 5 signs*
Sign HELLO, then BATHROOM. Tap **Speak sentence**: "Hello, where is the bathroom?"
"These come from our own Capstone-I dataset: 3,316 samples, now 99% with the neural network."

**6. Live: A–Z spelling (1 min)** · mode *A–Z spelling*
Spell **H-I** or your name. Point at the ring: "I hold a letter about one second and it types."
Lower your hand to end the word, then tap **Speak sentence**.
"Raw output is telegraphic, like 'HELO WATR'. The LLM fixes spelling and intent before it is spoken."

**7. Two-way (30 s)**
Tap **Reply by voice** and say "It's on the left." The text appears in the conversation.
"So the hearing person never needs to know sign language."

**8. Models (1.5 min)** · scroll to *Under the hood*
- "MediaPipe gives 21 3-D points. We normalise them so position, distance and camera shape don't matter."
- "No manual recording: Kaggle ASL Alphabet + a HuggingFace dataset from many signers, 15,330 samples, augmented to 73k."
- "Classic ML (Random Forest, XGBoost) vs deep learning (PyTorch). The NN wins: 98.4% overall, 97.7% on other people's hands."
- Confusion matrix: "Mistakes are between look-alike letters, mainly N↔M and U↔R."

**9. Learn tab (30 s, if time)**
A letter with its photo. Sign it, it scores and says "Correct".

**10. Close (15 s)**
"ML, deep learning and generative AI in one assistive tool that also works on a phone browser. Next: dynamic word signs and an offline mobile app."

---

## If something goes wrong
- **"live" pill is grey:** restart `start.bat`.
- **Phrase repeats or doesn't fire:** lower your hand between phrases; to say the same phrase twice, drop the hand and sign again. Or tap the tile.
- **Letter flickers:** better light, hand at chest height, or raise Hold time to 1.2 s in Settings.
- **No sound:** click anywhere on the page once (browsers block audio until you interact), then Replay.
- **No internet:** sentences still work (shows "offline rules"); the voice still works. Skip the voice reply.
- **Camera blocked:** click the camera icon in the address bar and choose Allow.

## Likely viva questions
- *Why landmarks, not raw images?* 63 numbers instead of 900k pixels: fast on a CPU, robust to background and lighting.
- *Why the NN beats XGBoost?* Landmark coordinates are continuous and correlated; an MLP learns smooth combinations, trees split one feature at a time.
- *Ensemble?* Soft voting: average of the three models' probabilities.
- *What does the GenAI do?* Error-correcting, intent-inferring language model on noisy classifier output, with a rule-based fallback.
- *Which TTS and why?* Kokoro-82M: open-weights, 82M parameters, near-commercial quality, runs ~real time on a CPU, offline. Browser voice is the fallback.
- *Why a Web Worker?* Hand tracking takes ~20 ms a frame; off the main thread the video and UI stay at 60 fps.
- *Limits?* J and Z need motion; single-frame signs only (no dynamic word signs yet).
