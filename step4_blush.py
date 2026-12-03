import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

OUTER_LIPS = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]
INNER_LIPS = [78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95]
CHEEKS = [50, 280]           # higher up, on the cheekbones          # one point on each cheek
FACE_LEFT, FACE_RIGHT = 234, 454   # face edges, used to measure face width

LIP_COLOR = (40, 20, 200)    # BGR
LIP_STRENGTH = 0.55
BLUSH_COLOR = (120, 100, 230)  # BGR, a pink
BLUSH_STRENGTH = 0.35

options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="models/face_landmarker.task"),
    num_faces=1,
)
detector = vision.FaceLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

def to_pixels(lm, indices, w, h):
    return np.array([[int(lm[i].x * w), int(lm[i].y * h)] for i in indices], dtype=np.int32)

def blend(frame, mask, color, strength):
    """Paint `color` on the frame where the mask is white."""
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

        # ---- Lipstick ----
        lip_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(lip_mask, [to_pixels(lm, OUTER_LIPS, w, h)], 255)
        cv2.fillPoly(lip_mask, [to_pixels(lm, INNER_LIPS, w, h)], 0)
        lip_mask = cv2.GaussianBlur(lip_mask, (7, 7), 0)
        frame = blend(frame, lip_mask, LIP_COLOR, LIP_STRENGTH)

        # ---- Blush ----
        left = np.array([lm[FACE_LEFT].x * w, lm[FACE_LEFT].y * h])
        right = np.array([lm[FACE_RIGHT].x * w, lm[FACE_RIGHT].y * h])
        face_width = np.linalg.norm(right - left)

        radius = int(face_width * 0.10)
        blur = int(face_width * 0.20) // 2 * 2 + 1   # must be an odd number

        blush_mask = np.zeros((h, w), dtype=np.uint8)
        for i in CHEEKS:
            center = (int(lm[i].x * w), int(lm[i].y * h))
            cv2.circle(blush_mask, center, radius, 255, -1)
        blush_mask = cv2.GaussianBlur(blush_mask, (blur, blur), 0)
        frame = blend(frame, blush_mask, BLUSH_COLOR, BLUSH_STRENGTH)

    cv2.imshow("Makeup", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()