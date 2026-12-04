"""
foundation.py - full-face, skin-tone-aware foundation.

Two problems with the first version (step5):
  1. MediaPipe's face mesh stops partway up the forehead (point 10), so the
     upper forehead got no foundation.
  2. A flat beige colour only suits light skin, and pasting a flat colour
     also flattens the skin texture.

What this module does instead:
  1. Extends the face outline upwards towards the hairline, then keeps only
     the pixels in that extra band that look like the person's own skin,
     so the foundation stops at the hair instead of painting it.
  2. Reads the person's skin tone from the cheeks/forehead, picks the closest
     shade from an inclusive shade range (fair -> deep), and recolours in
     LAB colour space while keeping the skin texture.

Usage:
    from foundation import Foundation
    foundation = Foundation()
    frame = foundation.apply(frame, pts)   # pts = (478, 2) pixel positions
"""
import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp

# ---------------- Skin segmentation model (like ModiFace: AI says which pixel is skin) ----
# MediaPipe "selfie multiclass" labels every pixel:
# 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 accessories (glasses...)
SEGMENTER_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                 "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite")
SEGMENTER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "models", "selfie_multiclass_256x256.tflite")
FACE_SKIN = 3


def load_skin_segmenter():
    """Downloads the model the first time, then loads it. Returns None if it fails."""
    try:
        if not os.path.exists(SEGMENTER_PATH):
            print("Downloading the skin segmentation model (one time only)...")
            tmp = SEGMENTER_PATH + ".part"
            urllib.request.urlretrieve(SEGMENTER_URL, tmp)
            os.replace(tmp, SEGMENTER_PATH)
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        options = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=SEGMENTER_PATH),
            output_category_mask=True,
            output_confidence_masks=False,
        )
        print("Skin segmentation model loaded.")
        return vision.ImageSegmenter.create_from_options(options)
    except Exception as e:
        print("Skin segmentation not available, using the simple method instead:", e)
        return None

# ---------------- Landmarks ----------------
FACE_OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,
             152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
LEFT_EYE   = [33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7]
RIGHT_EYE  = [362,398,384,385,386,387,388,466,263,249,390,373,374,380,381,382]
LEFT_BROW  = [70,63,105,66,107,55,65,52,53,46]
RIGHT_BROW = [300,293,334,296,336,285,295,282,283,276]
OUTER_LIPS = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]
HOLES = (LEFT_EYE, RIGHT_EYE, OUTER_LIPS)     # never painted
BROWS = (LEFT_BROW, RIGHT_BROW)                # painted only where it's skin, not hair

CHIN, MESH_TOP = 152, 10
LEFT_EYE_CORNER, RIGHT_EYE_CORNER = 33, 263
FACE_LEFT, FACE_RIGHT = 234, 454
# Where we read the skin tone: both cheeks, mid-forehead, between the brows
SKIN_SAMPLE_POINTS = [50, 280, 151, 9, 205, 425]

# ---------------- Inclusive shade range (RGB, fair -> deep) ----------------
SHADES = [
    ("Porcelain",   (247, 221, 196)),
    ("Fair",        (240, 206, 176)),
    ("Light",       (231, 190, 156)),
    ("Light-Medium",(222, 176, 138)),
    ("Medium",      (205, 155, 118)),
    ("Tan",         (190, 138, 100)),
    ("Caramel",     (170, 118,  82)),
    ("Honey",       (150, 100,  66)),
    ("Deep",        (124,  80,  54)),
    ("Espresso",    ( 98,  62,  42)),
    ("Ebony",       ( 76,  48,  34)),
    ("Deepest",     ( 58,  37,  27)),
]


def bgr_to_lab(img):
    """uint8 BGR -> float LAB (L: 0..100, a/b: about -128..127)."""
    return cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def lab_to_bgr(lab):
    bgr = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR)
    return np.clip(bgr * 255.0, 0, 255).astype(np.uint8)


SHADES_LAB = np.array([
    bgr_to_lab(np.uint8([[[b, g, r]]]))[0, 0] for _, (r, g, b) in SHADES
])


def odd(n):
    """GaussianBlur needs an odd kernel size >= 1."""
    return max(1, int(n) // 2 * 2 + 1)


def extended_oval(pts, extra=0.28):
    """Face outline pushed up towards the hairline.

    Points above the eyes are moved along the face's 'up' direction (chin -> top
    of mesh). The top of the head moves the most, the temples a little, and
    the jaw not at all. This also follows head tilt.
    """
    up = pts[MESH_TOP] - pts[CHIN]
    face_h = np.linalg.norm(up)
    up = up / face_h

    eye_line = (pts[LEFT_EYE_CORNER] + pts[RIGHT_EYE_CORNER]) / 2
    oval = pts[FACE_OVAL].astype(np.float32)
    height = (oval - eye_line) @ up                 # how high each point is
    top = (pts[MESH_TOP] - eye_line) @ up
    weight = np.clip(height / top, 0, 1) ** 1.5     # 0 at eye level, 1 at the top
    return oval + up * (extra * face_h * weight)[:, None]


class Foundation:
    def __init__(self, strength=0.4, coverage=0.4, use_segmentation=True):
        self.segmenter = load_skin_segmenter() if use_segmentation else None
        self.show_mask = False      # press m: shows in green where the foundation goes
        self.strength = strength    # how visible the foundation is (0..1)
        self.coverage = coverage    # 1 = hides all texture, 0 = keeps it all
        self.shade = None           # index in SHADES (None = auto-match)
        self.matched = None         # shade that matches the person's own skin
        self.skin_mean = None       # tracked skin colour (LAB), smoothed over time
        self.skin_std = None

    # ----- controls -----
    def lighter(self):
        if self.shade is not None:
            self.shade = max(0, self.shade - 1)

    def darker(self):
        if self.shade is not None:
            self.shade = min(len(SHADES) - 1, self.shade + 1)

    def auto_match(self):
        self.shade = None
        self.matched = None

    def concealer_bgr(self, lift=10):
        """The person's own skin tone, a bit lighter: a concealer for any skin."""
        if self.skin_mean is None:
            return (190, 215, 245)
        lab = self.skin_mean + np.array([lift, 0, -2], np.float32)
        return tuple(int(c) for c in lab_to_bgr(lab[None, None, :])[0, 0])

    def shade_name(self):
        return SHADES[self.shade][0] if self.shade is not None else "auto"

    def method_name(self):
        return "AI skin" if self.segmenter is not None else "simple"

    def _face_skin_mask(self, frame):
        """Full-frame mask (uint8 0/255) of face skin from the segmentation model."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        cat = result.category_mask.numpy_view()
        if cat.ndim == 3:
            cat = cat[..., 0]
        if cat.shape[:2] != frame.shape[:2]:
            cat = cv2.resize(cat, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        return (cat == FACE_SKIN).astype(np.uint8) * 255

    def reset(self):
        """Call when the face is lost, so the next face is measured fresh."""
        self.skin_mean = self.skin_std = None

    # ----- main -----
    def _measure_skin(self, lab, pts_roi, face_w):
        r = max(2, int(face_w * 0.03))
        h, w = lab.shape[:2]
        samples = []
        for i in SKIN_SAMPLE_POINTS:
            x, y = pts_roi[i].astype(int)
            patch = lab[max(0, y - r):min(h, y + r), max(0, x - r):min(w, x + r)]
            if patch.size:
                samples.append(patch.reshape(-1, 3))
        samples = np.concatenate(samples)
        mean, std = samples.mean(axis=0), samples.std(axis=0)

        # Smooth over time so the result doesn't flicker
        if self.skin_mean is None:
            self.skin_mean, self.skin_std = mean, std
        else:
            self.skin_mean = 0.9 * self.skin_mean + 0.1 * mean
            self.skin_std = 0.9 * self.skin_std + 0.1 * std

    def mask(self, frame_shape, lab, pts_roi, face_w, ai_skin=None):
        """Soft mask (float 0..1) of where the foundation goes, in ROI coords.
        ai_skin: face-skin mask from the segmentation model (ROI coords) or None."""
        h, w = lab.shape[:2]

        core = np.zeros((h, w), np.uint8)
        cv2.fillPoly(core, [pts_roi[FACE_OVAL].astype(np.int32)], 255)

        ext = np.zeros((h, w), np.uint8)
        cv2.fillPoly(ext, [extended_oval(pts_roi).astype(np.int32)], 255)
        forehead_band = cv2.bitwise_and(ext, cv2.bitwise_not(core))

        # In the extra band, keep only pixels close to the person's skin colour
        # (hair differs in lightness and/or saturation, for every skin tone).
        m, s = self.skin_mean, self.skin_std
        # Lightness: hair is darker than skin, but a forehead in bright light can be
        # much lighter than the cheeks -> be strict for darker, tolerant for lighter.
        dl = lab[..., 0] - m[0]
        dl = np.where(dl < 0, dl / (2.5 * s[0] + 4), dl / (4 * s[0] + 15))
        d = np.sqrt(dl ** 2 +
                    ((lab[..., 1] - m[1]) / (2.5 * s[1] + 3)) ** 2 +
                    ((lab[..., 2] - m[2]) / (2.5 * s[2] + 3)) ** 2)
        skin_like = (d < 1.0).astype(np.uint8) * 255
        k = np.ones((5, 5), np.uint8)
        skin_like = cv2.morphologyEx(skin_like, cv2.MORPH_OPEN, k)
        skin_like = cv2.morphologyEx(skin_like, cv2.MORPH_CLOSE, k)

        if ai_skin is not None:
            # The model knows skin vs hair vs glasses: trust it inside the big outline
            big = np.zeros((h, w), np.uint8)
            cv2.fillPoly(big, [extended_oval(pts_roi, extra=0.5).astype(np.int32)], 255)
            full = cv2.bitwise_and(ai_skin, big)
            full = cv2.morphologyEx(full, cv2.MORPH_CLOSE, k)
        else:
            full = cv2.bitwise_or(core, cv2.bitwise_and(forehead_band, skin_like))

        # Eyebrows: the landmark polygon is bigger than the real brow, so cutting
        # it out leaves an unpainted outline. Instead, inside a zone around each
        # brow, only paint the pixels that look like skin.
        brow_zone = np.zeros((h, w), np.uint8)
        for brow in BROWS:
            cv2.fillPoly(brow_zone, [pts_roi[brow].astype(np.int32)], 255)
        brow_zone = cv2.dilate(brow_zone, np.ones((7, 7), np.uint8))
        full[(brow_zone > 0) & (d > 0.6)] = 0          # stricter test near the brows

        for hole in HOLES:
            cv2.fillPoly(full, [pts_roi[hole].astype(np.int32)], 0)

        full = cv2.GaussianBlur(full, (odd(face_w * 0.05),) * 2, 0)
        return full.astype(np.float32) / 255.0

    def apply(self, frame, pts):
        pts = np.asarray(pts, dtype=np.float32)
        H, W = frame.shape[:2]
        face_w = float(np.linalg.norm(pts[FACE_RIGHT] - pts[FACE_LEFT]))
        if face_w < 20:
            return frame

        # Work only on the box around the (extended) face: much faster
        ext = extended_oval(pts, extra=0.5 if self.segmenter is not None else 0.28)
        margin = int(face_w * 0.1)
        x0, y0 = np.maximum(ext.min(axis=0).astype(int) - margin, 0)
        x1, y1 = np.minimum(ext.max(axis=0).astype(int) + margin, [W, H])
        if x1 - x0 < 10 or y1 - y0 < 10:
            return frame
        roi = frame[y0:y1, x0:x1]
        pts_roi = pts - np.array([x0, y0], np.float32)

        lab = bgr_to_lab(roi)
        self._measure_skin(lab, pts_roi, face_w)
        if self.matched is None:                     # closest shade to this skin
            self.matched = int(np.argmin(np.linalg.norm(SHADES_LAB - self.skin_mean, axis=1)))
        if self.shade is None:
            self.shade = self.matched

        # Webcams change colours a lot (light, exposure, white balance), so we
        # don't paste the shade's absolute colour. The matched shade = the person's
        # own skin as the camera sees it; lighter/darker shades move relative to it.
        target = self.skin_mean + (SHADES_LAB[self.shade] - SHADES_LAB[self.matched])
        target[0] = np.clip(target[0], 0, 100)

        ai_skin = None
        if self.segmenter is not None:
            try:
                ai_skin = self._face_skin_mask(frame)[y0:y1, x0:x1]
            except Exception as e:
                print("Segmentation failed, switching to the simple method:", e)
                self.segmenter = None
        alpha = self.mask(frame.shape, lab, pts_roi, face_w, ai_skin)

        # Local skin base colour, averaged only over skin (no halos from eyes/hair)
        k = (odd(face_w * 0.15),) * 2
        weight = cv2.GaussianBlur(alpha, k, 0) + 1e-4
        base = cv2.GaussianBlur(lab * alpha[..., None], k, 0) / weight[..., None]
        texture = lab - base                         # pores, shadows, highlights

        # Foundation = target shade + (part of) the original texture
        keep = 1 - 0.7 * self.coverage              # always keep some texture: looks like skin
        made_up = target + keep * texture
        a = (alpha * self.strength)[..., None]
        out = lab * (1 - a) + made_up * a

        frame = frame.copy()
        result = lab_to_bgr(out)
        if self.show_mask:                           # debug view: green = foundation
            green = np.zeros_like(result); green[..., 1] = 255
            a2 = (alpha * 0.5)[..., None]
            result = (result * (1 - a2) + green * a2).astype(np.uint8)
        frame[y0:y1, x0:x1] = result
        return frame
