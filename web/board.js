// Phrase Board: one sign -> one full sentence. Shared by app.js and chart.html.
// Letters chosen = high F1 (>=0.98) AND not confused with MediaPipe gestures (A,S look like Closed_Fist, K/V like Victory).
export const GESTURE_ICON = { Open_Palm: "✋", Thumb_Up: "👍", Thumb_Down: "👎", Victory: "✌️", ILoveYou: "🤟", Closed_Fist: "✊", Pointing_Up: "☝️" };

export const DEFAULT_BOARD = {
  Open_Palm: "Hello! How are you?",
  Thumb_Up: "Yes, I agree.",
  Thumb_Down: "No, thank you.",
  Victory: "Thank you so much!",
  ILoveYou: "I love you.",
  Closed_Fist: "Please stop.",
  Pointing_Up: "Please wait a moment.",
  W: "I need some water, please.",
  F: "I am hungry. I need food.",
  H: "Please help me.",
  C: "Please call a doctor.",
  B: "Where is the bathroom?",
  I: "I am not feeling well.",
  L: "Sorry, I did not understand. Please say it again.",
  Y: "Goodbye, see you later!",
};

const KEY = "cg_phrase_board";
export function loadBoard() {
  try { return { ...DEFAULT_BOARD, ...JSON.parse(localStorage.getItem(KEY) || "{}") }; } catch { return { ...DEFAULT_BOARD }; }
}
export function saveBoard(b) { localStorage.setItem(KEY, JSON.stringify(b)); }
export function resetBoard() { localStorage.removeItem(KEY); return { ...DEFAULT_BOARD }; }
export const isGesture = (k) => k in GESTURE_ICON;
export const icon = (k) => GESTURE_ICON[k] || k;
