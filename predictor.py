import cv2
import numpy as np
import mediapipe as mp
from xgboost import XGBClassifier
import joblib


class GesturePredictor:
    def __init__(
        self,
        model_path="sign_xgb_model.json",
        encoder_path="sign_label_encoder.pkl",
        det_confidence=0.6,
        track_confidence=0.6,
    ):
        self.model = XGBClassifier()
        self.model.load_model(model_path)
        self.le = joblib.load(encoder_path)
        self.classes = list(self.le.classes_)

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_style = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=det_confidence,
            min_tracking_confidence=track_confidence,
        )

        # Custom landmark drawing spec (thinner, cleaner)
        self.lm_spec = self.mp_draw.DrawingSpec(
            color=(0, 255, 120), thickness=2, circle_radius=3
        )
        self.conn_spec = self.mp_draw.DrawingSpec(
            color=(255, 255, 255), thickness=1
        )

    def extract_features(self, landmarks):
        row = []
        for p in landmarks.landmark:
            row += [p.x, p.y, p.z]
        return np.array(row).reshape(1, -1)

    def predict(self, frame_rgb):
        """
        Args:
            frame_rgb: numpy array in RGB (from Gradio webcam)
        Returns:
            frame_bgr: annotated frame (BGR)
            prediction: str label
            confidence: float 0-1
            conf_dict: {label: prob}
        """
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        result = self.hands.process(frame_rgb)

        if not result.multi_hand_landmarks:
            self._draw_no_hand(frame_bgr)
            return frame_bgr, "none", 0.0, {}

        lm = result.multi_hand_landmarks[0]

        # Draw landmarks
        self.mp_draw.draw_landmarks(
            frame_bgr, lm, self.mp_hands.HAND_CONNECTIONS,
            self.lm_spec, self.conn_spec
        )

        feat = self.extract_features(lm)
        proba = self.model.predict_proba(feat)[0]
        pred_idx = int(np.argmax(proba))
        prediction = self.classes[pred_idx]
        confidence = float(proba[pred_idx])
        conf_dict = {cls: float(proba[i]) for i, cls in enumerate(self.classes)}

        # Draw overlays on frame
        self._draw_prediction(frame_bgr, prediction, confidence)
        self._draw_confidence_bars(frame_bgr, conf_dict, prediction)

        return frame_bgr, prediction, confidence, conf_dict

    def _draw_prediction(self, frame, prediction, confidence):
        h, w = frame.shape[:2]
        label = f"{prediction.upper()}  {confidence:.0%}"
        color = (0, 220, 100) if confidence > 0.7 else (0, 180, 220)

        # Background pill for text
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.rectangle(frame, (8, 60), (tw + 24, th + 76), (0, 0, 0), -1)
        cv2.rectangle(frame, (8, 60), (tw + 24, th + 76), color, 2)
        cv2.putText(frame, label, (16, th + 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    def _draw_confidence_bars(self, frame, conf_dict, prediction):
        if not conf_dict:
            return
        h, w = frame.shape[:2]

        # Semi-transparent dark panel bottom-left
        panel_w, panel_h = 210, len(conf_dict) * 22 + 16
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - panel_h), (panel_w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        sorted_items = sorted(conf_dict.items(), key=lambda x: x[1], reverse=True)
        y = h - panel_h + 14
        for label, prob in sorted_items:
            is_pred = label == prediction
            bar_color = (0, 220, 100) if is_pred else (80, 80, 80)
            bar_w = int(prob * 190)
            cv2.rectangle(frame, (8, y - 10), (8 + bar_w, y + 4), bar_color, -1)
            txt = f"{label} {prob:.0%}"
            font_scale = 0.38
            cv2.putText(frame, txt, (10, y + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        (255, 255, 255), 1, cv2.LINE_AA)
            y += 22

    def _draw_no_hand(self, frame):
        h, w = frame.shape[:2]
        cv2.putText(frame, "No hand detected", (10, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)

    def close(self):
        self.hands.close()
