"""N1 fixed geometry and colour transforms. No labels or inference state."""
from contextlib import contextmanager
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 224
FILL = (124, 116, 104)
GEOMETRIES = ("direct", "pad", "align")
COLORS = ("plain", "wb", "gamma", "both")
CONFIGS = tuple(f"{g}_{c}" for g in GEOMETRIES for c in COLORS)
MODEL_SHA = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
BICUBIC = Image.Resampling.BICUBIC


@contextmanager
def landmarker(path):
    import mediapipe as mp

    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA:
        raise ValueError("Unexpected Face Landmarker asset")
    vision = mp.tasks.vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=data),
        running_mode=vision.RunningMode.IMAGE, num_faces=2,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5)
    with vision.FaceLandmarker.create_from_options(opts) as detector:
        def detect(image):
            frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(image))
            faces = detector.detect(frame).face_landmarks
            return [np.array([(p.x, p.y) for p in face]) * image.size for face in faces]
        yield detect


def similarity(faces, size):
    """Return Pillow's inverse map. Shrink the target eye span to retain the mesh."""
    if len(faces) != 1:
        return None, {"status": "multiple" if faces else "missing"}
    points = faces[0]
    if points.shape != (478, 2) or not np.isfinite(points).all():
        return None, {"status": "invalid"}
    left, right = points[[33, 133]].mean(0), points[[362, 263]].mean(0)
    center = (left + right) / 2
    x, y = right - left
    span = np.hypot(x, y)
    angle = float(np.degrees(np.arctan2(y, x)))
    info = dict(roll=angle, relative_span=float(span / max(size)))
    if not 0.16 <= info["relative_span"] <= 0.35 or abs(angle) > 30:
        return None, dict(info, status="pose_or_scale")
    # Row-vector rotation into eye coordinates. All lengths are in eye spans.
    rotation = np.array([[x, -y], [y, x]]) / span
    local = (points - center) @ rotation / span
    target = np.array([0.50, 0.42])
    usage = np.maximum(local / (0.97 - target), -local / (target - 0.03))
    fraction = min(0.24, 1 / usage.max())
    info["target_span"] = float(fraction)
    if fraction < 0.18:
        return None, dict(info, status="margin")
    inverse = rotation * (span / (SIZE * fraction))
    offset = center - inverse @ (target * SIZE)
    return tuple(np.column_stack((inverse, offset)).ravel()), dict(info, status="aligned")


def geometry(image, mode, detect=None):
    """RGB image, valid-pixel mask (None for full frame), geometry diagnostics."""
    square = (SIZE, SIZE)
    if mode == "direct":
        return image.resize(square, BICUBIC), None, {"status": "direct"}
    if mode == "pad":
        w, h = image.size
        dims = tuple(max(1, round(n * SIZE / max(w, h))) for n in (w, h))
        origin = tuple((SIZE - n) // 2 for n in dims)
        result = Image.new("RGB", square, FILL)
        result.paste(image.resize(dims, BICUBIC), origin)
        mask = Image.new("L", square)
        mask.paste(Image.new("L", dims, 1), origin)
        return result, np.asarray(mask, dtype=bool), {"status": "pad"}
    if mode != "align" or detect is None:
        raise ValueError("Expected direct, pad or align with a detector")
    matrix, info = similarity(detect(image), image.size)
    if matrix is not None:
        args = (square, Image.Transform.AFFINE, matrix)
        mask = np.asarray(Image.new("L", image.size, 1).transform(*args), dtype=bool)
        info["proposed_padding"] = float(1 - mask.mean())
        if info["proposed_padding"] <= 0.30:
            return image.transform(*args, resample=BICUBIC, fillcolor=FILL), mask, info
        info["status"] = "padding"
    return image.resize(square, BICUBIC), None, info


def gains(image):
    """Saturation-screened gray world on original, unpadded RGB pixels."""
    pixels = np.asarray(image).reshape(-1, 3).astype(np.int16)
    high = pixels.max(1)
    valid = (high > 0) & (10 * (high - pixels.min(1)) <= 9 * high)
    if not valid.any():
        return np.ones(3), False
    means = pixels[valid].mean(0)
    return np.clip(means.mean() / means, 0.90, 1.10), True


def lighting(image, mask, mode, gain):
    if mode not in COLORS:
        raise ValueError("Unknown lighting")
    if mode == "plain":
        return image
    # Fuse both mappings into one lookup table and round only once.
    values = np.arange(256, dtype=float)[:, None] / 255
    values = np.broadcast_to(values, (256, 3))
    if mode in ("wb", "both"):
        values = np.minimum(values * gain, 1)
    if mode in ("gamma", "both"):
        values = values ** 0.90
    lut = np.rint(255 * values).astype(np.uint8)
    result = image.point(lut.T.ravel().tolist())
    if mask is not None:
        result.paste(FILL, (0, 0, SIZE, SIZE), Image.fromarray(~mask))
    return result
