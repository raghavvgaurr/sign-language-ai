# Fixed `app.py` (Compatible with New Gradio Versions)
"""
Sign Language AI — Real-Time Recognition
=========================================
Stack: MediaPipe Hands + XGBoost + Gradio + gTTS
Deploy: HuggingFace Spaces (Gradio SDK)

Run locally:  python app.py
Deploy:       Push to HuggingFace Space
"""

import cv2
import numpy as np
import gradio as gr

from predictor import GesturePredictor
from sentence_builder import SentenceBuilder
from tts_engine import text_to_speech, cleanup_audio

# ── Global instances ─────────────────────────────────────────────────────────
predictor = GesturePredictor(
    model_path="sign_xgb_model.json",
    encoder_path="sign_label_encoder.pkl",
    det_confidence=0.6,
    track_confidence=0.6,
)

builder = SentenceBuilder(
    buffer_size=25,
    stability_threshold=0.72,
    cooldown=2.0,
    min_confidence=0.60,
)

_last_audio_path = None


# ── Core streaming function ──────────────────────────────────────────────────
def process_frame(frame: np.ndarray):
    """
    Called by Gradio on every webcam frame.
    Returns: (annotated_frame_rgb, sentence_str, status_str)
    """

    if frame is None:
        return None, builder.get_sentence(), "No camera input"

    # Mirror webcam manually
    frame = cv2.flip(frame, 1)

    # Run prediction
    frame_bgr, prediction, confidence, conf_dict = predictor.predict(frame)

    # Update sentence builder
    new_word = builder.update(prediction, confidence)

    # Convert back to RGB for Gradio
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    sentence = builder.get_sentence()

    status = (
        f"✅ Added: {prediction.upper()} ({confidence:.2f})"
        if new_word
        else builder.status()
    )

    return frame_rgb, sentence, status


# ── Button handlers ──────────────────────────────────────────────────────────
def speak_sentence():
    global _last_audio_path

    cleanup_audio(_last_audio_path)

    sentence = builder.get_sentence()

    if not sentence:
        return None, "Nothing to speak yet — build a sentence first."

    _last_audio_path = text_to_speech(sentence)

    return _last_audio_path, f"🔊 Speaking: {sentence}"



def remove_last_word():
    removed = builder.remove_last()
    sentence = builder.get_sentence()

    if removed:
        return sentence, f"Removed last word. {builder.get_word_count()} word(s) left."

    return sentence, "Sentence is already empty."



def clear_sentence():
    global _last_audio_path

    cleanup_audio(_last_audio_path)

    builder.clear()

    return "", None, "Sentence cleared."


# ── Custom CSS ───────────────────────────────────────────────────────────────
CSS = """
.sentence-display textarea {
    font-size: 1.5rem !important;
    font-weight: 500 !important;
    text-align: center !important;
    letter-spacing: 0.04em !important;
    min-height: 60px !important;
}

.status-box textarea {
    font-size: 0.85rem !important;
    color: #888 !important;
}

footer {
    display: none !important;
}
"""


# ── Supported gestures ───────────────────────────────────────────────────────
GESTURES = ["yes", "no", "hello", "bathroom", "none (neutral)"]
GESTURE_TIPS = "\n".join([f"• **{g}**" for g in GESTURES])


# ── Gradio UI ────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="Sign Language AI", css=CSS, theme=gr.themes.Base(primary_hue="emerald")
) as demo:

    # Header
    gr.Markdown(
        """
        # 🤟 Sign Language AI
        Real-time gesture recognition → text → speech
        """
    )

    with gr.Row():

        # Webcam section
        with gr.Column(scale=3):

            webcam = gr.Image(
                sources=["webcam"],
                streaming=True,
                type="numpy",
                label="Live Camera Feed",
                height=400,
            )

        # Info section
        with gr.Column(scale=1):

            gr.Markdown(
                f"""
                ### Supported gestures
                {GESTURE_TIPS}

                ### How it works
                1. Allow camera access
                2. Hold a gesture steady (~2s)
                3. It auto-adds to your sentence
                4. Click **Speak** to hear it

                ### Tips
                - Good lighting = better accuracy
                - Keep hand in frame center
                - "None" gesture = neutral/reset
                """
            )


    # Sentence display
    sentence_display = gr.Textbox(
        label="📝 Sentence",
        interactive=False,
        placeholder="Gesture to build your sentence...",
        elem_classes=["sentence-display"],
    )


    # Status display
    status_display = gr.Textbox(
        label="Status",
        interactive=False,
        value="Show a gesture to start...",
        elem_classes=["status-box"],
    )


    # Buttons
    with gr.Row():

        speak_btn = gr.Button(
            "🔊 Speak",
            variant="primary",
            scale=2,
        )

        remove_btn = gr.Button(
            "⌫ Remove last word",
            scale=1,
        )

        clear_btn = gr.Button(
            "🗑️ Clear all",
            variant="stop",
            scale=1,
        )


    # Audio output
    audio_output = gr.Audio(
        label="Voice Output",
        autoplay=True,
    )


    # ── Webcam streaming ─────────────────────────────────────────────────────
    webcam.stream(
        fn=process_frame,
        inputs=[webcam],
        outputs=[webcam, sentence_display, status_display],
        stream_every=0.1,
        show_progress="hidden",
    )


    # ── Speak button ─────────────────────────────────────────────────────────
    speak_btn.click(
        fn=speak_sentence,
        inputs=[],
        outputs=[audio_output, status_display],
    )


    # ── Remove last word ─────────────────────────────────────────────────────
    remove_btn.click(
        fn=remove_last_word,
        inputs=[],
        outputs=[sentence_display, status_display],
    )


    # ── Clear sentence ───────────────────────────────────────────────────────
    clear_btn.click(
        fn=clear_sentence,
        inputs=[],
        outputs=[sentence_display, audio_output, status_display],
    )


# ── Launch ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )