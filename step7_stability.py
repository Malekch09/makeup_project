import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

FACE_OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
LEFT_EYE  = [33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7]
RIGHT_EYE = [362,398,384,385,386,387,388,466,263,249,390,373,374,380,381,382]
LEFT_BROW  = [70,63,105,66,107,55,65,52,53,46]
RIGHT_BROW = [300,293,334,296,336,285,295,282,283,276]
OUTER_LIPS = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]
INNER_LIPS = [78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95]
LEFT_LOWER_LID  = [33,7,163,144,145,153,154,155,133]
RIGHT_LOWER_LID = [263,249,390,373,374,380,381,382,362]
CHEEKS = [50, 280]           # use [117, 346] if that looked better for you
FACE_LEFT, FACE_RIGHT = 234, 454

FOUNDATION_COLOR, FOUNDATION_STRENGTH = (150, 185, 225), 0.25
CONCEALER_COLOR,  CONCEALER_STRENGTH  = (190, 215, 245), 0.35
BLUSH_COLOR,      BLUSH_STRENGTH      = (120, 100, 230), 0.35
LIP_COLOR,        LIP_STRENGTH        = (40, 20, 200),   0.55

# ---------------- One Euro filter ----------------
class OneEuroFilter:
    """Smooths a (N,2) array of points over time.
    min_cutoff: lower = smoother when still (more smoothing, more lag)
    beta:       higher = reacts faster when moving (less lag)"""
    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x_prev = None

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        speed = np.linalg.norm(dx_hat, axis=1, keepdims=True)
        a = self._alpha(self.min_cutoff + self.beta * speed, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat

# ---------------- Helpers ----------------
def sort_around_center(pts):
    c = pts.mean(axis=0)
    return pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]

def under_eye_band(lid, drop):
    lower = lid + np.array([0, drop], dtype=np.int32)
    return np.vstack([lid, lower[::-1]])

def blend(frame, mask, color, strength):
    alpha = (mask.astype(np.float32) / 255.0 * strength)[:, :, None]
    layer = np.full_like(frame, color, dtype=np.uint8)
    return (frame * (1 - alpha) + layer * alpha).astype(np.uint8)

def apply_makeup(frame, pts):
    """pts = (478,2) array of point positions in pixels."""
    h, w = frame.shape[:2]
    P = lambda idx: pts[idx].astype(np.int32)   # pick some points by number
    face_width = np.linalg.norm(pts[FACE_RIGHT] - pts[FACE_LEFT])

    # Foundation
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [sort_around_center(P(FACE_OVAL))], 255)
    for hole in (LEFT_EYE, RIGHT_EYE, LEFT_BROW, RIGHT_BROW, OUTER_LIPS):
        cv2.fillPoly(m, [P(hole)], 0)
    k = int(face_width * 0.04) // 2 * 2 + 1
    frame = blend(frame, cv2.GaussianBlur(m, (k, k), 0), FOUNDATION_COLOR, FOUNDATION_STRENGTH)

    # Concealer
    drop = int(face_width * 0.05)
    m = np.zeros((h, w), dtype=np.uint8)
    for lid in (LEFT_LOWER_LID, RIGHT_LOWER_LID):
        cv2.fillPoly(m, [under_eye_band(P(lid), drop)], 255)
    k = int(face_width * 0.05) // 2 * 2 + 1
    frame = blend(frame, cv2.GaussianBlur(m, (k, k), 0), CONCEALER_COLOR, CONCEALER_STRENGTH)

    # Blush
    m = np.zeros((h, w), dtype=np.uint8)
    for i in CHEEKS:
        cv2.circle(m, tuple(P(i)), int(face_width * 0.10), 255, -1)
    k = int(face_width * 0.20) // 2 * 2 + 1
    frame = blend(frame, cv2.GaussianBlur(m, (k, k), 0), BLUSH_COLOR, BLUSH_STRENGTH)

    # Lipstick
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [P(OUTER_LIPS)], 255)
    cv2.fillPoly(m, [P(INNER_LIPS)], 0)
    frame = blend(frame, cv2.GaussianBlur(m, (7, 7), 0), LIP_COLOR, LIP_STRENGTH)
    return frame

# ---------------- Main ----------------
options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="models/face_landmarker.task"),
    num_faces=1,
)
detector = vision.FaceLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

smoother = OneEuroFilter(min_cutoff=1.0, beta=0.02)
smoothing_on = True
prev_pts = None
jitters = []   # recent frame-to-frame movement of the points

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    if result.face_landmarks:
        lm = result.face_landmarks[0]
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

        if smoothing_on:
            pts = smoother(pts, time.perf_counter())

        # Jitter = average distance each point moved since the last frame (pixels)
        if prev_pts is not None:
            jitters.append(float(np.linalg.norm(pts - prev_pts, axis=1).mean()))
            jitters = jitters[-60:]
        prev_pts = pts

        frame = apply_makeup(frame, pts)
    else:
        smoother.reset()
        prev_pts = None

    avg = np.mean(jitters) if jitters else 0.0
    cv2.putText(frame, f"Smoothing: {'ON' if smoothing_on else 'OFF'}  (press s)", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Jitter: {avg:.2f} px", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Makeup", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("s"):
        smoothing_on = not smoothing_on
        smoother.reset()
        jitters.clear()

cap.release()
cv2.destroyAllWindows()