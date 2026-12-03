import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Point numbers of the lips (from MediaPipe's face mesh)
OUTER_LIPS = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]
INNER_LIPS = [78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95]

LIP_COLOR = (40, 20, 200)   # BGR order: this is a red. Change it later!
STRENGTH = 0.55             # 0 = invisible, 1 = fully opaque

options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="models/face_landmarker.task"),
    num_faces=1,
)
detector = vision.FaceLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

def to_pixels(landmarks, indices, w, h):
    return np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in indices], dtype=np.int32)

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

        # 1) Draw the lips shape as a white mask on a black image
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [to_pixels(lm, OUTER_LIPS, w, h)], 255)
        cv2.fillPoly(mask, [to_pixels(lm, INNER_LIPS, w, h)], 0)

        # 2) Soften the edges so it looks natural
        mask = cv2.GaussianBlur(mask, (7, 7), 0)
        alpha = (mask.astype(np.float32) / 255.0 * STRENGTH)[:, :, None]

        # 3) Blend the color over the frame
        color_layer = np.full_like(frame, LIP_COLOR, dtype=np.uint8)
        frame = (frame * (1 - alpha) + color_layer * alpha).astype(np.uint8)

    cv2.imshow("Lipstick", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()