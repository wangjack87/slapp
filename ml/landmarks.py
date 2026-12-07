"""Landmark subset definitions shared by data prep, training, export and demo generation.

Kaggle asl-signs frame layout (543 landmarks): face 0..467, left_hand 468..488,
pose 489..521, right_hand 522..542. Each landmark (x, y, z), NaN when not detected.
"""
import numpy as np

N_LANDMARKS = 543
FACE0, LHAND0, POSE0, RHAND0 = 0, 468, 489, 522

# 40 lip landmarks (outer + inner contour), standard in ISLR solutions.
LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
# A few extra face anchors: nose tip, eyes, brows, forehead, chin, cheeks.
FACE_EXTRA = [1, 33, 133, 159, 145, 263, 362, 386, 374, 70, 105, 300, 334, 10, 152, 234, 454]
LHAND = list(range(LHAND0, LHAND0 + 21))
RHAND = list(range(RHAND0, RHAND0 + 21))
# Upper-body pose: 0..24 (face points, shoulders, elbows, wrists, hand points, hips).
POSE = list(range(POSE0, POSE0 + 25))

# Order of the stored subset (indices into the 543 layout).
STORED = LIPS + FACE_EXTRA + LHAND + RHAND + POSE
STORED_IDX = np.array(STORED, dtype=np.int64)
N_STORED = len(STORED)  # 124

# Positions of groups inside the STORED array.
S_LIPS = list(range(0, 40))
S_FACE = list(range(40, 57))
S_LHAND = list(range(57, 78))
S_RHAND = list(range(78, 99))
S_POSE = list(range(99, 124))
