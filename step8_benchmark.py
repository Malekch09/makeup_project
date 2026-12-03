import time, csv
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

COUNTDOWN = 3      # seconds to get ready
RECORD = 8         # seconds recorded

class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = self.dx_prev = self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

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

def jitter(seq):
    """Average distance (pixels) a point moves between two frames."""
    return float(np.linalg.norm(np.diff(seq, axis=0), axis=2).mean())

# ---- Record raw points ----
options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="models/face_landmarker.task"),
    num_faces=1,
)
detector = vision.FaceLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

times, frames_pts = [], []
start = time.perf_counter()

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    elapsed = time.perf_counter() - start

    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                      data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    if elapsed < COUNTDOWN:
        msg = f"Sit still... starting in {COUNTDOWN - elapsed:.1f}s"
    else:
        msg = f"RECORDING {RECORD - (elapsed - COUNTDOWN):.1f}s - don't move!"
        if result.face_landmarks:
            lm = result.face_landmarks[0]
            frames_pts.append(np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32))
            times.append(elapsed)

    cv2.putText(frame, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("Benchmark", frame)
    if cv2.waitKey(1) & 0xFF == ord("q") or elapsed > COUNTDOWN + RECORD:
        break

cap.release()
cv2.destroyAllWindows()

if len(frames_pts) < 20:
    raise SystemExit("Not enough frames with a face detected. Try again.")

raw = np.array(frames_pts)
np.save("recording_raw_points.npy", raw)      # saved for later experiments
print(f"\nRecorded {len(raw)} frames")

# ---- Compare filter settings on the SAME recording ----
raw_j = jitter(raw)
rows = [("raw (no smoothing)", "-", "-", raw_j, 0.0)]
for min_cutoff in (0.3, 0.5, 1.0, 2.0):
    for beta in (0.0, 0.02):
        f = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        smooth = np.array([f(p, t) for p, t in zip(raw, times)])
        j = jitter(smooth)
        rows.append(("one euro", min_cutoff, beta, j, 100 * (1 - j / raw_j)))

print(f"\n{'method':20} {'min_cutoff':>10} {'beta':>6} {'jitter(px)':>11} {'reduction':>10}")
for m, c, b, j, r in rows:
    print(f"{m:20} {str(c):>10} {str(b):>6} {j:11.3f} {r:9.1f}%")

with open("results.csv", "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["method", "min_cutoff", "beta", "jitter_px", "reduction_percent"])
    wr.writerows(rows)
print("\nSaved results.csv")