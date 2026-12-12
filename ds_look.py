"""crispz-dataset-studio - the look score: how close a card is to the reference photos
when there is no face to compare (style, object and concept datasets, 2026-12-12).

ArcFace answers "is this the same person". A style, an object or a concept needs a
global image similarity instead. Two methods, one 0-100 scale:

  "pillow" (always there, no download): colour (hue / saturation histogram), tone
           (luminance histogram) and texture (edge strength histogram) compared by
           histogram intersection. It measures the PALETTE, the LIGHT and the GRAIN of
           a rendering: a fair proxy for a style, weak for an object (a mug on a beach
           shares little colour with the same mug on white). A floor, not a judge.
  "dino"   DINOv2-small (facebook/dinov2-small, 88 MB, Apache-2.0), cosine of the
           CLS features. It sees shapes and parts: the method for objects and
           concepts. Needs torch and transformers in Dataset Studio's Python (they are
           not in requirements.txt: a CPU torch alone is 200 MB); when they are
           missing the score falls back to "pillow" and says so once.

  "auto"   (the default) pillow for a style, dino for an object or a concept when
           torch is there (else pillow, said).

A card is compared to EVERY reference photo and keeps the best match (an outfit
seen from the back on photo 2 still counts). Measured on 2026-12-12 (CPU, crops of
docs/lora-klein4b-renders.jpg turned into a posterized ink "style", and flat
synthetic objects), to calibrate on real runs:
  style, pillow: same style, other content 57 to 81; same content as photos 36 to 55
  style, dino:   same style 33 to 74; photos 9 to 44
  object, pillow: the same mug on two other backgrounds 31; ANOTHER shape on the
                 reference's background 91 (the background wins: do not use it for
                 objects)
  object, dino:  the same mug elsewhere 84 and 89; another shape, same background 79
The project's look threshold defaults to 0: the score is shown, nothing is re-rolled
until the user picks a floor after a first batch.
"""

import os
import math
import threading

METHODS = ("auto", "pillow", "dino")
DINO_REPO = "facebook/dinov2-small"
_SIZE = 128

_DINO = {"model": None, "proc": None, "error": None}
_DINO_LOCK = threading.Lock()


# ------------------------------------------------------------------ pillow
def _hist_norm(h):
    t = float(sum(h)) or 1.0
    return [x / t for x in h]


def _features(path):
    """(colour hist 12x4, tone hist 16, texture hist 16), each summing to 1."""
    from PIL import Image, ImageFilter
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((_SIZE, _SIZE))
        hsv = im.convert("HSV").tobytes()
        grey = im.convert("L")
        tone = grey.histogram()
        edges = grey.filter(ImageFilter.FIND_EDGES).histogram()
    col = [0] * (12 * 4)
    for i in range(0, len(hsv), 3):
        h, s, v = hsv[i], hsv[i + 1], hsv[i + 2]
        if v < 24:                      # near black: the hue means nothing
            s = 0
        col[(h * 12 // 256) * 4 + s * 4 // 256] += 1
    tone16 = [sum(tone[i:i + 16]) for i in range(0, 256, 16)]
    # edge strengths on a log-like scale: most pixels are flat, the tail is the grain
    bins = [0, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256]
    tex = [sum(edges[bins[k]:bins[k + 1]]) for k in range(len(bins) - 1)] + [0]
    return _hist_norm(col), _hist_norm(tone16), _hist_norm(tex)


def _intersect(a, b):
    return sum(min(x, y) for x, y in zip(a, b))


def pillow_similarity(fa, fb):
    """0..1 from two _features tuples: colour weighs most, then tone, then texture."""
    return (0.5 * _intersect(fa[0], fb[0]) + 0.25 * _intersect(fa[1], fb[1])
            + 0.25 * _intersect(fa[2], fb[2]))


# ------------------------------------------------------------------ dino
def dino_installed():
    """torch and transformers present, without importing them (the start banner, the
    page): importing torch takes seconds."""
    import importlib.util
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))


def status_text():
    return ("DINOv2 + colour and texture" if dino_installed()
            else "colour and texture only ("
            + ("install.bat look" if os.name == "nt" else "./install.sh look") + " adds DINOv2)")


def dino_available():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def _dino_load():
    with _DINO_LOCK:
        if _DINO["model"] is None and _DINO["error"] is None:
            try:
                from transformers import AutoImageProcessor, AutoModel
                _DINO["proc"] = AutoImageProcessor.from_pretrained(DINO_REPO)
                _DINO["model"] = AutoModel.from_pretrained(DINO_REPO).eval()
            except Exception as e:
                _DINO["error"] = f"{type(e).__name__}: {e}"
        return _DINO["model"] is not None


def _dino_vec(path):
    import torch
    from PIL import Image
    with Image.open(path) as im:
        x = _DINO["proc"](images=im.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        out = _DINO["model"](**x)
    v = out.last_hidden_state[0, 0].float().tolist()      # the CLS token
    n = math.sqrt(sum(t * t for t in v)) or 1.0
    return [t / n for t in v]


# ------------------------------------------------------------------ the scorer
class Scorer:
    """Caches the reference features of one run; score(card) -> (0-100, detail)."""

    def __init__(self, ref_paths, method="pillow", say=None, dataset_type=None):
        self.refs = [p for p in ref_paths if p]
        method = method if method in METHODS else "pillow"
        if method == "auto":
            method = "pillow" if dataset_type == "style" else "dino"
        self.method = method
        self.note = None
        if self.method == "dino":
            if not dino_available():
                self.note = ("look score: DINOv2 needs torch and transformers in Dataset "
                             "Studio's .venv (install.bat look): using the "
                             "colour and texture score instead")
                self.method = "pillow"
            elif not _dino_load():
                self.note = (f"look score: DINOv2 could not load ({_DINO['error']}): using "
                             f"the colour and texture score instead")
                self.method = "pillow"
        if self.note and dataset_type in ("object", "concept"):
            self.note += (": it follows colours and backgrounds, a weak judge of an "
                          f"{dataset_type}, check the cards by eye")
        if self.note and say:
            say(self.note)
        self._ref = [self._feat(p) for p in self.refs]

    def _feat(self, path):
        return _dino_vec(path) if self.method == "dino" else _features(path)

    def _sim(self, a, b):
        if self.method == "dino":
            return max(0.0, sum(x * y for x, y in zip(a, b)))
        return pillow_similarity(a, b)

    def score(self, path):
        if not self._ref:
            return 0, {"reason": "no reference photo to compare with"}
        try:
            f = self._feat(path)
        except Exception as e:
            return 0, {"reason": f"look score failed: {type(e).__name__}: {e}"}
        sims = [self._sim(f, r) for r in self._ref]
        best = max(range(len(sims)), key=lambda i: sims[i])
        return (int(round(max(0.0, min(1.0, sims[best])) * 100)),
                {"look": round(sims[best], 4), "method": self.method,
                 "closest_photo": best + 1})
