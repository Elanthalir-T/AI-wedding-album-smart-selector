"""Photo analysis: faces, smiles, quality scores and duplicate grouping."""
import hashlib
import io
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL = Path(__file__).resolve().parent.parent / "models" / "yunet.onnx"
MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")


def _cascade(name):
    return cv2.CascadeClassifier(cv2.data.haarcascades + name)


class Detector:
    """YuNet neural face detector, with a Haar cascade fallback when offline."""

    def __init__(self):
        self.yunet = None
        try:
            if not MODEL.exists():
                MODEL.parent.mkdir(exist_ok=True)
                with urllib.request.urlopen(MODEL_URL, timeout=20) as r:
                    MODEL.write_bytes(r.read())
            self.yunet = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), 0.75)
        except Exception:
            MODEL.unlink(missing_ok=True)  # remove a broken download
        self.face = _cascade("haarcascade_frontalface_default.xml")
        self.smile = _cascade("haarcascade_smile.xml")

    @property
    def name(self):
        return "YuNet neural network" if self.yunet else "Haar cascade (offline fallback)"

    def faces(self, bgr, gray):
        h, w = gray.shape
        if self.yunet:
            self.yunet.setInputSize((w, h))
            _, found = self.yunet.detect(bgr)
            boxes = [] if found is None else [f[:4].astype(int) for f in found]
        else:
            boxes = self.face.detectMultiScale(gray, 1.1, 6, minSize=(40, 40))
        out = []
        for x, y, bw, bh in boxes:
            x2, y2 = min(x + bw, w), min(y + bh, h)
            x, y = max(x, 0), max(y, 0)
            if x2 - x > 20 and y2 - y > 20:
                out.append((int(x), int(y), int(x2 - x), int(y2 - y)))
        return out

    def is_smiling(self, gray, box):
        x, y, w, h = box
        mouth = gray[y + h // 2:y + h, x:x + w]
        mouth = cv2.equalizeHist(cv2.resize(mouth, (200, 100)))
        return len(self.smile.detectMultiScale(mouth, 1.2, 22, minSize=(50, 25))) > 0


def _clip(v):
    return float(np.clip(v, 0, 100))


def _sharpness(gray, faces):
    """Focus on faces if present, otherwise on the sharpest tiles."""
    def lap(region):
        return cv2.Laplacian(cv2.resize(region, (256, 256)), cv2.CV_64F).var()

    if faces:
        big = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[:3]
        value = np.mean([lap(gray[y:y + h, x:x + w]) for x, y, w, h in big])
    else:
        tiles = [t for row in np.array_split(gray, 3) for t in np.array_split(row, 3, axis=1)]
        value = np.mean(sorted(map(lap, tiles))[-3:])
    return _clip((np.log10(value + 1) - 1) * 55)


def _composition(shape, faces):
    """Rule of thirds / centring, headroom, and faces cut off at the edges."""
    if not faces:
        return 60.0
    h, w = shape
    areas = np.array([f[2] * f[3] for f in faces], float)
    cx = np.average([(f[0] + f[2] / 2) / w for f in faces], weights=areas)
    cy = np.average([(f[1] + f[3] / 2) / h for f in faces], weights=areas)
    dx = min(abs(cx - p) for p in (1 / 3, 0.5, 2 / 3))
    score = 100 - dx * 150 - abs(cy - 0.38) * 90
    cut = sum(x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2
              for x, y, bw, bh in faces)
    return _clip(score - 30 * cut / len(faces))


def _phash(gray):
    d = cv2.dct(np.float32(cv2.resize(gray, (32, 32))))[:8, :8]
    return (d > np.median(d)).flatten()


def analyze(name, data, detector):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((1280, 1280))
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = detector.faces(bgr, gray)
    smiles = sum(detector.is_smiling(gray, f) for f in faces)

    mean = gray.mean()
    clipped = np.mean((gray < 5) | (gray > 250))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)

    scores = {
        "Sharpness": _sharpness(gray, faces),
        "Brightness": _clip(100 - max(abs(mean - 125) - 20, 0) * 1.3),
        "Clarity": _clip(gray.std() * 1.7 - clipped * 120),
        "Composition": _composition(gray.shape, faces),
        "Smiles": 40 + 60 * smiles / len(faces) if faces else 50.0,
    }
    weights = (0.35, 0.15, 0.15, 0.15, 0.20)
    total = sum(v * k for v, k in zip(scores.values(), weights))

    for x, y, w, h in faces:
        cv2.rectangle(bgr, (x, y), (x + w, y + h), (60, 170, 212), 3)
    preview = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    preview.thumbnail((600, 600))

    return {"id": hashlib.sha1(data).hexdigest(), "name": name, "data": data,
            "preview": preview, "faces": len(faces), "smiles": smiles,
            "scores": scores, "total": total, "hash": _phash(gray), "hist": hist}


def group_duplicates(photos, max_bits=10):
    """Label near-identical shots; the best one in each group is kept."""
    best_first = sorted(photos, key=lambda p: p["total"], reverse=True)
    keepers = []
    for p in best_first:
        p["duplicate_of"] = None
        for k in keepers:
            if (np.count_nonzero(p["hash"] != k["hash"]) <= max_bits and
                    cv2.compareHist(p["hist"], k["hist"], cv2.HISTCMP_CORREL) > 0.75):
                p["duplicate_of"] = k["name"]
                break
        else:
            keepers.append(p)
    return best_first


def auto_select(ranked, count, min_sharp, min_bright):
    chosen = 0
    for p in ranked:
        if p["duplicate_of"]:
            p["reason"] = f"Duplicate of {p['duplicate_of']}"
        elif p["scores"]["Sharpness"] < min_sharp:
            p["reason"] = "Too blurry"
        elif p["scores"]["Brightness"] < min_bright:
            p["reason"] = "Too dark or too bright"
        elif chosen >= count:
            p["reason"] = "Ranked below the album size"
        else:
            p["reason"] = ""
            chosen += 1
        p["auto"] = not p["reason"]
