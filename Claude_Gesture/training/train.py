"""Train 3 model families on the merged data and save metrics for the Model Lab page.

  Classic ML : Random Forest, XGBoost
  Deep Learning : PyTorch MLP (3-layer neural net with BatchNorm + Dropout)

Run:  .venv\\Scripts\\python training\\train.py
"""
import json, os, sys, time
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.features import mirror  # noqa: E402
from core.mlp import MLP  # noqa: E402

MODELS = os.path.join(ROOT, "models")
rng = np.random.default_rng(42)
torch.manual_seed(42)


def augment(X, y, copies=2):
    """Mirror (left/right hand) + small in-plane rotation, stretch and jitter."""
    xs, ys = [X, np.array([mirror(f) for f in X])], [y, y]
    base = np.concatenate(xs); yb = np.concatenate(ys)
    out, outy = [base], [yb]
    for _ in range(copies):
        p = base.reshape(-1, 21, 3).copy()
        a = rng.uniform(-0.26, 0.26, len(p))  # +-15 degrees
        c, s = np.cos(a)[:, None], np.sin(a)[:, None]
        x, yy = p[:, :, 0].copy(), p[:, :, 1].copy()
        p[:, :, 0], p[:, :, 1] = c * x - s * yy, s * x + c * yy
        p[:, :, 0] *= rng.uniform(0.9, 1.1, (len(p), 1))
        p += rng.normal(0, 0.012, p.shape)
        out.append(p.reshape(-1, 63)); outy.append(yb)
    return np.concatenate(out).astype(np.float32), np.concatenate(outy)


def train_mlp(Xtr, ytr, n_cls, epochs=60):
    model = MLP(63, n_cls)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X, Y = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.long)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = lossf(model(X[idx]), Y[idx])
            loss.backward(); opt.step()
        sched.step()
    model.eval()
    return model


def evaluate(name, proba_fn, Xte, yte, src_te, classes):
    t = time.perf_counter(); pred = proba_fn(Xte).argmax(1); ms = (time.perf_counter() - t) / len(Xte) * 1000
    res = {"accuracy": round(float(accuracy_score(yte, pred)), 4),
           "macro_f1": round(float(f1_score(yte, pred, average="macro")), 4),
           "ms_per_sample": round(ms, 4),
           "per_class_f1": dict(zip(classes, [round(float(v), 3) for v in f1_score(yte, pred, average=None, labels=range(len(classes)))])),
           "confusion": confusion_matrix(yte, pred, labels=range(len(classes))).tolist()}
    for s in sorted(set(src_te)):
        m = src_te == s
        res[f"accuracy_{s}"] = round(float(accuracy_score(yte[m], pred[m])), 4)
    print(f"  {name:8s} acc={res['accuracy']:.4f} f1={res['macro_f1']:.4f} {ms:.3f} ms/sample")
    return res


def run(task):
    d = np.load(os.path.join(ROOT, "data", "processed", f"{task}.npz"))
    X, y, src = d["X"], d["y"], d["src"]
    if len(X) == 0:
        print(f"{task}: no data, skipped"); return
    classes = sorted(set(y.tolist()))
    yi = np.array([classes.index(v) for v in y])
    Xtr, Xte, ytr, yte, _, src_te = train_test_split(X, yi, src, test_size=0.2, random_state=42, stratify=yi)
    Xa, ya = augment(Xtr, ytr)
    print(f"\n[{task}] {len(classes)} classes | train {len(Xtr)} (augmented {len(Xa)}) | test {len(Xte)}")
    metrics = {"classes": classes, "n_total": int(len(X)), "n_train": int(len(Xtr)), "n_train_aug": int(len(Xa)),
               "n_test": int(len(Xte)), "sources": {s: int((src == s).sum()) for s in sorted(set(src))},
               "per_class_count": {c: int((y == c).sum()) for c in classes}, "models": {}}

    t = time.time(); rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42).fit(Xa, ya)
    metrics["models"]["rf"] = evaluate("RF", rf.predict_proba, Xte, yte, src_te, classes) | {"train_s": round(time.time() - t, 1)}
    joblib.dump(rf, os.path.join(MODELS, f"{task}_rf.joblib"), compress=3)

    t = time.time(); xgb = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8,
                                         colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42).fit(Xa, ya)
    metrics["models"]["xgb"] = evaluate("XGBoost", xgb.predict_proba, Xte, yte, src_te, classes) | {"train_s": round(time.time() - t, 1)}
    xgb.save_model(os.path.join(MODELS, f"{task}_xgb.json"))

    t = time.time(); mlp = train_mlp(Xa, ya, len(classes))
    with torch.no_grad():
        proba = lambda A: torch.softmax(mlp(torch.tensor(A)), 1).numpy()
        metrics["models"]["mlp"] = evaluate("MLP", proba, Xte, yte, src_te, classes) | {"train_s": round(time.time() - t, 1)}
    torch.save(mlp.state_dict(), os.path.join(MODELS, f"{task}_mlp.pt"))

    json.dump(metrics, open(os.path.join(MODELS, f"{task}_metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    for task in sys.argv[1:] or ["alphabet", "words"]:
        run(task)
    print("\nSaved models + metrics to models/")
