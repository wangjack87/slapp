"""Extract Kaggle asl-signs compatible landmarks from sign videos (pilot, CPU only).

Output: one parquet per video with the exact Kaggle `asl-signs` schema
    frame:int16, row_id:str ("<frame>-<type>-<idx>"), type:str, landmark_index:int16, x,y,z:float64
543 rows per frame in Kaggle order: face (468), left_hand (21), pose (33), right_hand (21);
NaN where a part is not detected. ml/prepare_data.py's `convert()` can read these files unchanged.

Uses MediaPipe Tasks `HolisticLandmarker` (the legacy `mp.solutions.holistic` used to build the Kaggle
set no longer ships in current `mediapipe` wheels). Like the Kaggle data, frames are NOT mirrored, so
"left_hand"/"right_hand" are MediaPipe's labels on the raw image (verify against Kaggle samples before
mixing sources: check that a right-handed signer's dominant hand lands mostly in `right_hand`).

Usage (run from a venv with `pip install mediapipe opencv-python-headless pyarrow numpy`):
    python -I ml/extra/extract_landmarks.py --model holistic_landmarker.task --out data/raw/extra/landmarks \
        video1.mp4 video2.mp4 ...   [--delete-video]
Model: https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task
"""
import argparse
import os
import time

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

PARTS = [('face', 468), ('left_hand', 21), ('pose', 33), ('right_hand', 21)]
N = sum(n for _, n in PARTS)  # 543


def make_landmarker(model_path):
    opts = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        # Defaults of the legacy Holistic solution are 0.5; keep them.
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
    )
    return vision.HolisticLandmarker.create_from_options(opts)


def to_xyz(lms, n):
    out = np.full((n, 3), np.nan, dtype=np.float64)
    if lms:
        k = min(n, len(lms))  # face may return 478 (with iris); Kaggle keeps the first 468
        out[:k] = [(p.x, p.y, p.z) for p in lms[:k]]
    return out


def extract(video_path, landmarker, ts0=0):
    """Returns (frames[F,543,3], ts_end). ts must increase monotonically across calls on one landmarker."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = ts0 + int(i * 1000.0 / fps)
        r = landmarker.detect_for_video(img, ts)
        frames.append(np.concatenate([
            to_xyz(r.face_landmarks, 468),
            to_xyz(r.left_hand_landmarks, 21),
            to_xyz(r.pose_landmarks, 33),
            to_xyz(r.right_hand_landmarks, 21),
        ]))
        i += 1
    cap.release()
    arr = np.stack(frames) if frames else np.zeros((0, N, 3))
    return arr, ts0 + int(i * 1000.0 / fps) + 1000


def to_table(arr):
    f = arr.shape[0]
    types = np.concatenate([[t] * n for t, n in PARTS])
    idx = np.concatenate([np.arange(n) for _, n in PARTS]).astype(np.int16)
    frame = np.repeat(np.arange(f, dtype=np.int16), N)
    ttile = np.tile(types, f)
    itile = np.tile(idx, f)
    row_id = [f'{a}-{b}-{c}' for a, b, c in zip(frame, ttile, itile)]
    flat = arr.reshape(-1, 3)
    return pa.table({
        'frame': pa.array(frame, pa.int16()), 'row_id': pa.array(row_id), 'type': pa.array(ttile),
        'landmark_index': pa.array(itile, pa.int16()),
        'x': flat[:, 0], 'y': flat[:, 1], 'z': flat[:, 2],
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('videos', nargs='+')
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--delete-video', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lm = make_landmarker(a.model)
    ts = 0
    tot_t = tot_f = 0
    for v in a.videos:
        t0 = time.time()
        arr, ts = extract(v, lm, ts)
        dt = time.time() - t0
        name = os.path.splitext(os.path.basename(v))[0] + '.parquet'
        pq.write_table(to_table(arr), os.path.join(a.out, name))
        det = {t: float(np.mean(~np.isnan(arr[:, s:s + n, 0]).all(1))) if len(arr) else 0.0
               for (t, n), s in zip(PARTS, (0, 468, 489, 522))}
        print(f'{v}: {len(arr)} frames in {dt:.2f}s ({len(arr) / max(dt, 1e-9):.1f} fps) '
              f'detected: ' + ' '.join(f'{k}={x:.2f}' for k, x in det.items()), flush=True)
        tot_t += dt
        tot_f += len(arr)
        if a.delete_video:
            os.remove(v)
    print(f'TOTAL {len(a.videos)} videos, {tot_f} frames, {tot_t:.1f}s, {tot_f / max(tot_t, 1e-9):.1f} fps')


if __name__ == '__main__':
    main()
