"""Landmark -> feature vector. The SAME math runs in the browser (web/app.js: toFeatures).

Raw MediaPipe x,y are fractions of image width/height, so the old project's model
changed its answer when the hand moved or the camera aspect changed. Here we:
  1. undo the aspect ratio (x * w/h) so the hand shape is not stretched,
  2. make everything relative to the wrist (translation invariant),
  3. divide by hand size (scale invariant: near or far from camera).
"""
import numpy as np


def to_features(lm, aspect=1.0):
    """lm: (21,3) array of MediaPipe image landmarks. aspect: image width / height."""
    p = np.asarray(lm, dtype=np.float32).reshape(21, 3).copy()
    p[:, 0] *= aspect
    p -= p[0]
    scale = np.linalg.norm(p[:, :2], axis=1).max()
    if scale < 1e-6:
        return None
    return (p / scale).reshape(-1)


def mirror(feat):
    """Left hand <-> right hand (also undoes a mirrored webcam)."""
    f = feat.reshape(21, 3).copy()
    f[:, 0] *= -1
    return f.reshape(-1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    lm = rng.random((21, 3))
    a = to_features(lm)
    moved = lm.copy(); moved[:, :2] = moved[:, :2] * 0.5 + 0.2  # smaller + shifted hand
    moved[:, 2] *= 0.5
    assert np.allclose(a, to_features(moved), atol=1e-5), "must be translation/scale invariant"
    assert np.allclose(mirror(mirror(a)), a)
    print("features self-check OK")
