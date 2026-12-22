"""Report charts from the real metrics files.  python report/figures.py"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "fig")
M = {t: json.load(open(os.path.join(ROOT, "models", f"{t}_metrics.json"))) for t in ("alphabet", "words")}
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "mlp": "Neural Net (MLP)"}
C = {"rf": "#9aa5b1", "xgb": "#5b7fa6", "mlp": "#1f3b5c"}


def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(OUT, name), dpi=200); plt.close()


# 1. model comparison: overall vs unseen signers (A–Z) and 5-sign accuracy
fig, ax = plt.subplots(figsize=(7.2, 3.6))
groups = ["A–Z: all test data", "A–Z: other people (HF)", "Our 5 signs"]
x = np.arange(len(groups)); w = 0.26
for i, k in enumerate(("rf", "xgb", "mlp")):
    a, w5 = M["alphabet"]["models"][k], M["words"]["models"][k]
    vals = [a["accuracy"] * 100, a["accuracy_hf"] * 100, w5["accuracy"] * 100]
    bars = ax.bar(x + (i - 1) * w, vals, w, label=NAMES[k], color=C[k])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x, groups); ax.set_ylim(90, 100.8); ax.set_ylabel("Test accuracy (%)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
save("model_comparison.png")

# 2. confusion matrix of the best A–Z model, row-normalised
m = M["alphabet"]; cm = np.array(m["models"]["mlp"]["confusion"], dtype=float)
cm = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(7, 6.3))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
cls = m["classes"]; ax.set_xticks(range(len(cls)), cls, rotation=90, fontsize=8); ax.set_yticks(range(len(cls)), cls, fontsize=8)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
for i in range(len(cls)):
    for j in range(len(cls)):
        if i != j and cm[i, j] >= 0.02:
            ax.text(j, i, f"{cm[i, j] * 100:.0f}", ha="center", va="center", fontsize=6.5, color="#b00020")
fig.colorbar(im, fraction=0.04, pad=0.02)
save("confusion_alphabet.png")

# 3. dataset composition
fig, ax = plt.subplots(figsize=(6.4, 2.6))
parts = [("Kaggle ASL Alphabet\n(A–Z, space, del)", m["sources"]["kaggle"], "#1f3b5c"),
         ("HuggingFace ASL-Now\n(many signers)", m["sources"]["hf"], "#5b7fa6"),
         ("Own Capstone-I data\n(5 signs)", M["words"]["n_total"], "#9aa5b1")]
for i, (n, v, c) in enumerate(parts):
    ax.barh(i, v, color=c); ax.text(v + 150, i, f"{v:,}", va="center")
ax.set_yticks(range(3), [p[0] for p in parts]); ax.invert_yaxis(); ax.set_xlabel("Samples (after hand detection)")
ax.set_xlim(0, 15500)
save("dataset.png")

# 4. per-class F1, A–Z, three models
fig, ax = plt.subplots(figsize=(7.4, 3))
for k in ("rf", "xgb", "mlp"):
    f = m["models"][k]["per_class_f1"]
    ax.plot(cls, [f[c] for c in cls], marker="o", ms=3.5, lw=1.4, color=C[k], label=NAMES[k])
ax.set_ylim(0.8, 1.01); ax.set_ylabel("F1-score"); ax.tick_params(axis="x", labelsize=8, rotation=90)
ax.legend(frameon=False, ncol=3, loc="lower center"); ax.grid(axis="y", alpha=0.3)
save("per_class_f1.png")

# 5. system architecture
fig, ax = plt.subplots(figsize=(7.6, 4.2)); ax.set_xlim(0, 100); ax.set_ylim(4, 64); ax.axis("off")
def box(x, y, w, h, title, sub, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", fc=fc, ec="#1f3b5c", lw=1.1))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=9.6, weight="bold")
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.6)
def arrow(x1, y1, x2, y2, label="", dx=1, dy=0):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#1f3b5c", lw=1.2))
    if label: ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, label, fontsize=7.6, style="italic")
ax.text(1, 60, "BROWSER  (laptop or phone)", fontsize=9, weight="bold", color="#5b7fa6")
ax.text(1, 28.5, "SERVER  (FastAPI, Python)", fontsize=9, weight="bold", color="#5b7fa6")
ax.plot([0, 100], [31.5, 31.5], ls="--", color="#9aa5b1", lw=0.8)
W = 17.5
box(1, 42, W, 13, "Webcam", "phone or laptop", "#eef2f7")
box(21, 42, W, 13, "MediaPipe", "Web Worker, 21 points\n+ 7 gestures", "#eef2f7")
box(41, 42, W, 13, "Features", "63 values,\nnormalised", "#eef2f7")
box(61, 42, W, 13, "Stabiliser", "hold-to-commit\nphrase / letters", "#eef2f7")
box(81, 42, W, 13, "Output", "big caption, audio,\nchat + voice reply", "#eef2f7")
box(41, 9, W, 14, "Classifier", "RF · XGBoost · MLP\nsoft-voting", "#dfe7f1")
box(61, 9, W, 14, "LLM compose", "Groq gpt-oss-20b\n+ offline rules", "#dfe7f1")
box(81, 9, W, 14, "Kokoro TTS", "82M neural voice\noffline, cached", "#dfe7f1")
for x in (18.5, 38.5, 58.5, 78.5): arrow(x + 0.3, 48.5, x + 2.4, 48.5)
arrow(49.75, 41.6, 49.75, 23.4, "WebSocket", dx=-9.5)
arrow(56, 23.4, 64, 41.6, "top-5", dx=0.6, dy=-3)
arrow(73, 41.6, 73, 23.4, "words", dx=0.8)
arrow(78.8, 16, 80.7, 16)
arrow(89.75, 23.4, 89.75, 41.6, "audio", dx=0.8)
save("architecture.png")
print("figures written to", OUT)
