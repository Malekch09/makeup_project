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
# Lower eyelid, from outer corner to inner corner
LEFT_LOWER_LID  = [33,7,163,144,145,153,154,155,133]
RIGHT_LOWER_LID = [263,249,390,373,374,380,381,382,362]
CHEEKS = [50, 280]           # use [117, 346] if that looked better for you
FACE_LEFT, FACE_RIGHT = 234, 454

FOUNDATION_COLOR = (150, 185, 225)  # BGR
FOUNDATION_STRENGTH = 0.25
CONCEALER_COLOR = (190, 215, 245)   # BGR, lighter than the foundation
CONCEALER_STRENGTH = 0.35
LIP_COLOR = (40, 20, 200)
LIP_STRENGTH = 0.55
BLUSH_COLOR = (120, 100, 230)
BLUSH_STRENGTH = 0.35

options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="models/face_landmarker.task"),
    num_faces=1,
)
detector = vision.FaceLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

def to_pixels(lm, indices, w, h):
    return np.array([[int(lm[i].x * w), int(lm[i].y * h)] for i in indices], dtype=np.int32)

def sort_around_center(pts):
    c = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(angles)]

def under_eye_band(lm, lid_indices, w, h, drop):
    """Polygon between the lower eyelid and the same line moved down by `drop` pixels."""
    lid = to_pixels(lm, lid_indices, w, h)
    lower = lid + np.array([0, drop], dtype=np.int32)
    return np.vstack([lid, lower[::-1]])

def blend(frame, mask, color, strength):
    alpha = (mask.astype(np.float32) / 255.0 * strength)[:, :, None]
    layer = np.full_like(frame, color, dtype=np.uint8)
    return (frame * (1 - alpha) + layer * alpha).astype(np.uint8)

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

        left = np.array([lm[FACE_LEFT].x * w, lm[FACE_LEFT].y * h])
        right = np.array([lm[FACE_RIGHT].x * w, lm[FACE_RIGHT].y * h])
        face_width = np.linalg.norm(right - left)

        # ---- Foundation ----
        skin_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(skin_mask, [sort_around_center(to_pixels(lm, FACE_OVAL, w, h))], 255)
        for hole in (LEFT_EYE, RIGHT_EYE, LEFT_BROW, RIGHT_BROW, OUTER_LIPS):
            cv2.fillPoly(skin_mask, [to_pixels(lm, hole, w, h)], 0)
        k = int(face_width * 0.04) // 2 * 2 + 1
        skin_mask = cv2.GaussianBlur(skin_mask, (k, k), 0)
        frame = blend(frame, skin_mask, FOUNDATION_COLOR, FOUNDATION_STRENGTH)

        # ---- Concealer (under the eyes) ----
        drop = int(face_width * 0.05)
        eye_mask = np.zeros((h, w), dtype=np.uint8)
        for lid in (LEFT_LOWER_LID, RIGHT_LOWER_LID):
            cv2.fillPoly(eye_mask, [under_eye_band(lm, lid, w, h, drop)], 255)
        k = int(face_width * 0.05) // 2 * 2 + 1
        eye_mask = cv2.GaussianBlur(eye_mask, (k, k), 0)
        frame = blend(frame, eye_mask, CONCEALER_COLOR, CONCEALER_STRENGTH)

        # ---- Blush ----
        radius = int(face_width * 0.10)
        blur = int(face_width * 0.20) // 2 * 2 + 1
        blush_mask = np.zeros((h, w), dtype=np.uint8)
        for i in CHEEKS:
            cv2.circle(blush_mask, (int(lm[i].x * w), int(lm[i].y * h)), radius, 255, -1)
        blush_mask = cv2.GaussianBlur(blush_mask, (blur, blur), 0)
        frame = blend(frame, blush_mask, BLUSH_COLOR, BLUSH_STRENGTH)

        # ---- Lipstick ----
        lip_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(lip_mask, [to_pixels(lm, OUTER_LIPS, w, h)], 255)
        cv2.fillPoly(lip_mask, [to_pixels(lm, INNER_LIPS, w, h)], 0)
        lip_mask = cv2.GaussianBlur(lip_mask, (7, 7), 0)
        frame = blend(frame, lip_mask, LIP_COLOR, LIP_STRENGTH)

    cv2.imshow("Makeup", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()