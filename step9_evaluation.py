"""
step9_evaluation.py - Evaluation of the tracking stability (offline, reproducible).

Input : recording_raw_points.npy  (recorded by step8_benchmark.py: 8 s, face still)
Output: results/evaluation_results.csv, results/*.png, results/evaluation_summary.md

Two experiments:
  1. STILL FACE  - jitter: average distance (px) a landmark moves between two frames
                   while the person does not move. Lower = more stable makeup.
  2. MOVING FACE - we add a known head movement (sinusoid) to the real recording.
                   Because we know the true trajectory, we can measure:
                     * error (px): distance between filtered points and the truth
                     * lag (ms): delay of the filtered trajectory vs the truth
                   This shows the trade-off: strong smoothing = stable but late.

Usage:
    python step9_evaluation.py                 # evaluation only
    python step9_evaluation.py --speed photo.jpg   # + processing speed on a photo
"""
import argparse
import csv
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RECORD_SECONDS = 8.0          # duration recorded by step8_benchmark.py
NOSE = 1                      # landmark used to plot trajectories
OUT = "results"


# ---------------------------------------------------------------- filters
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


def run_one_euro(seq, times, min_cutoff, beta):
    f = OneEuroFilter(min_cutoff, beta)
    return np.array([f(p, t) for p, t in zip(seq, times)])


def run_ema(seq, alpha):
    """Exponential moving average: out = alpha * new + (1 - alpha) * previous."""
    out = [seq[0]]
    for p in seq[1:]:
        out.append(alpha * p + (1 - alpha) * out[-1])
    return np.array(out)


def run_moving_average(seq, window):
    """Average of the last `window` frames (causal, usable in real time)."""
    return np.array([seq[max(0, i - window + 1):i + 1].mean(axis=0) for i in range(len(seq))])


METHODS = [
    ("Brut (sans lissage)",            lambda s, t: s),
    ("Moyenne glissante (5 images)",   lambda s, t: run_moving_average(s, 5)),
    ("EMA alpha=0.5",                  lambda s, t: run_ema(s, 0.5)),
    ("EMA alpha=0.2",                  lambda s, t: run_ema(s, 0.2)),
    ("One Euro (0.3, 0.0)",            lambda s, t: run_one_euro(s, t, 0.3, 0.0)),
    ("One Euro (0.5, 0.0)",            lambda s, t: run_one_euro(s, t, 0.5, 0.0)),
    ("One Euro (1.0, 0.02) - appli",   lambda s, t: run_one_euro(s, t, 1.0, 0.02)),
    ("One Euro (1.0, 0.1)",            lambda s, t: run_one_euro(s, t, 1.0, 0.1)),
]


# ---------------------------------------------------------------- metrics
def jitter(seq):
    """Average distance (px) a point moves between two consecutive frames."""
    return float(np.linalg.norm(np.diff(seq, axis=0), axis=2).mean())


def error(seq, truth):
    return float(np.linalg.norm(seq - truth, axis=2).mean())


def lag_ms(seq, truth, dt, max_shift=30):
    """Delay (ms) that best aligns the filtered nose trajectory with the truth."""
    a = seq[:, NOSE, 0] - seq[:, NOSE, 0].mean()
    b = truth[:, NOSE, 0] - truth[:, NOSE, 0].mean()
    best, best_err = 0, np.inf
    for s in range(0, max_shift + 1):
        e = np.mean((a[s:] - b[:len(b) - s]) ** 2)
        if e < best_err:
            best, best_err = s, e
    return best * dt * 1000


def temporal_smooth(seq, sigma=4):
    """Non-causal Gaussian smoothing (only used to build the 'true' still pose)."""
    k = np.exp(-0.5 * (np.arange(-3 * sigma, 3 * sigma + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(seq, ((3 * sigma, 3 * sigma), (0, 0), (0, 0)), mode="edge")
    return np.stack([np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, pad[:, :, d])
                     for d in range(2)], axis=2)


# ---------------------------------------------------------------- speed (optional)
def measure_speed(image_path, runs=30):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    from foundation import Foundation

    img = cv2.imread(image_path)
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path="models/face_landmarker.task"), num_faces=1))
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    res = det.detect(mp_img)
    if not res.face_landmarks:
        print("No face found in", image_path)
        return None
    h, w = img.shape[:2]
    pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float32)
    found = Foundation()

    t0 = time.perf_counter()
    for _ in range(runs):
        det.detect(mp_img)
    t_det = (time.perf_counter() - t0) / runs * 1000
    t0 = time.perf_counter()
    for _ in range(runs):
        found.apply(img, pts)
    t_make = (time.perf_counter() - t0) / runs * 1000
    return {"image": f"{w}x{h}", "landmarks_ms": t_det, "foundation_ms": t_make,
            "fps": 1000 / (t_det + t_make), "method": found.method_name()}


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", metavar="IMAGE", help="also measure processing time on a face photo")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)

    raw = np.load("recording_raw_points.npy").astype(np.float64)    # (frames, 478, 2)
    n = len(raw)
    dt = RECORD_SECONDS / n
    times = np.arange(n) * dt
    face_w = float(np.linalg.norm(raw[:, 454] - raw[:, 234], axis=1).mean())
    print(f"Recording: {n} frames, ~{1 / dt:.0f} fps, face width ~{face_w:.0f} px")

    # Experiment 2: known motion added to the real noisy recording
    amp = 0.25 * face_w                                   # head moves +-25% of face width
    motion = np.zeros((n, 1, 2))
    motion[:, 0, 0] = amp * np.sin(2 * np.pi * 0.6 * times)              # left-right
    motion[:, 0, 1] = 0.3 * amp * np.sin(2 * np.pi * 0.3 * times)        # small nod
    still_truth = temporal_smooth(raw)
    moving_raw = raw + motion
    moving_truth = still_truth + motion

    rows = []
    trajectories = {}
    for name, fn in METHODS:
        still = fn(raw, times)
        moving = fn(moving_raw, times)
        trajectories[name] = moving
        rows.append({
            "methode": name,
            "jitter_immobile_px": jitter(still),
            "erreur_mouvement_px": error(moving, moving_truth),
            "retard_ms": lag_ms(moving, moving_truth, dt),
        })
    raw_j = rows[0]["jitter_immobile_px"]
    for r in rows:
        r["reduction_jitter_pct"] = 100 * (1 - r["jitter_immobile_px"] / raw_j)

    with open(os.path.join(OUT, "evaluation_results.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

    # ---- plots
    names = [r["methode"] for r in rows]
    colors = ["#9e9e9e"] + ["#5b8bd0"] * 3 + ["#a3304b"] * 4

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(names, [r["jitter_immobile_px"] for r in rows], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Jitter moyen (pixels / image) - plus bas = plus stable")
    ax.set_title("Expérience 1 : stabilité, visage immobile")
    for i, r in enumerate(rows):
        ax.text(r["jitter_immobile_px"], i, f"  {r['jitter_immobile_px']:.3f}", va="center", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "jitter_visage_immobile.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for r, c in zip(rows, colors):
        ax.scatter(r["jitter_immobile_px"], r["erreur_mouvement_px"], s=70, color=c)
        ax.annotate(r["methode"], (r["jitter_immobile_px"], r["erreur_mouvement_px"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Jitter visage immobile (px)  ->  moins stable")
    ax.set_ylabel("Erreur en mouvement (px)  ->  moins précis")
    ax.set_title("Compromis stabilité / réactivité")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "compromis_stabilite_reactivite.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sl = slice(0, min(n, int(3 / dt)))           # first 3 seconds
    t = times[sl]
    ax.plot(t, moving_truth[sl, NOSE, 0], "k-", lw=2.5, label="Vérité terrain")
    ax.plot(t, moving_raw[sl, NOSE, 0], color="#9e9e9e", lw=1, label="Brut (MediaPipe)")
    ax.plot(t, trajectories["EMA alpha=0.2"][sl, NOSE, 0], color="#5b8bd0", lw=1.5, label="EMA alpha=0.2")
    ax.plot(t, trajectories["One Euro (1.0, 0.02) - appli"][sl, NOSE, 0], color="#a3304b", lw=1.8,
            label="One Euro (1.0, 0.02) - appli")
    ax.set_xlabel("Temps (s)"); ax.set_ylabel("Position x du nez (px)")
    ax.set_title("Expérience 2 : suivi d'un mouvement connu")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "suivi_mouvement.png"), dpi=130); plt.close(fig)

    # ---- speed (optional)
    speed = measure_speed(args.speed) if args.speed else None

    # ---- summary
    lines = [
        "# Résultats de l'évaluation du tracking", "",
        f"- Enregistrement : {n} images, ~{1 / dt:.0f} images/s, largeur du visage ~{face_w:.0f} px",
        f"- Mouvement simulé : gauche-droite ±{amp:.0f} px à 0,6 Hz + hochement ±{0.3 * amp:.0f} px", "",
        "| Méthode | Jitter immobile (px) | Réduction | Erreur en mouvement (px) | Retard (ms) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['methode']} | {r['jitter_immobile_px']:.3f} | {r['reduction_jitter_pct']:.0f} % | "
                     f"{r['erreur_mouvement_px']:.2f} | {r['retard_ms']:.0f} |")
    if speed:
        lines += ["", "## Vitesse de traitement",
                  f"Image {speed['image']} : points du visage {speed['landmarks_ms']:.1f} ms, "
                  f"fond de teint ({speed['method']}) {speed['foundation_ms']:.1f} ms "
                  f"-> ~{speed['fps']:.0f} images/s (hors affichage)."]
    with open(os.path.join(OUT, "evaluation_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved in {OUT}/")


if __name__ == "__main__":
    main()
