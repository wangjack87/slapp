"""Loading processed shards, participant split, augmentation and batching."""
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from landmarks import S_LHAND, S_RHAND, S_LIPS, S_FACE
from model import MAX_FRAMES, mirror_perm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PROC = os.path.join(ROOT, 'data', 'processed')
MIRROR = np.array(mirror_perm())


def load_label_map():
    return json.load(open(os.path.join(ROOT, 'data', 'sign_to_prediction_index_map.json')))


def load_all(xy_only=True):
    """Returns (seqs: list of float16 arrays [T,124,2or3], meta DataFrame aligned with seqs)."""
    df = pd.read_csv(os.path.join(ROOT, 'data', 'raw', 'train.csv')).set_index('sequence_id')
    lm = load_label_map()
    seqs, ids = [], []
    for f in sorted(glob.glob(os.path.join(PROC, 'shard_*.npz'))):
        z = np.load(f)
        d = z['data'][..., :2] if xy_only else z['data']
        o = z['offsets']
        for i, s in enumerate(z['seq_ids']):
            seqs.append(d[o[i]:o[i + 1]])
            ids.append(int(s))
    meta = df.loc[ids].reset_index()
    meta['label'] = meta['sign'].map(lm)
    meta['n_frames'] = [len(s) for s in seqs]
    return seqs, meta


def trim_no_hand(x):
    """Same as the app's frames.ts trimNoHand: drop leading/trailing frames without any hand."""
    has = ~np.isnan(x[:, S_LHAND[0], 0]) | ~np.isnan(x[:, S_RHAND[0], 0])
    w = np.nonzero(has)[0]
    if len(w) == 0:
        return x
    return x[w[0]:w[-1] + 1]


def resample_idx(T, n_max=MAX_FRAMES):
    n = min(T, n_max)
    i = np.arange(n, dtype=np.float32)
    return np.floor(i * np.float32(T - 1) / np.float32(max(n - 1, 1)) + np.float32(0.5)).astype(np.int64)


def augment(x, rng):
    """x: float32 [T,124,2] raw normalized image coords (NaN missing)."""
    T = len(x)
    # temporal: random crop + speed change
    if rng.random() < 0.4 and T > 8:
        keep = int(T * rng.uniform(0.8, 1.0))
        s = rng.integers(0, T - keep + 1)
        x = x[s:s + keep]
        T = len(x)
    if rng.random() < 0.8:
        newT = max(2, int(round(T * rng.uniform(0.7, 1.4))))
        idx = np.clip(np.round(np.linspace(0, T - 1, newT)).astype(int), 0, T - 1)
        x = x[idx]
        T = newT
    x = x.copy()
    # flip (mirror signer)
    if rng.random() < 0.5:
        x[..., 0] = 1.0 - x[..., 0]
        x = x[:, MIRROR]
    # spatial affine around (0.5, 0.5)
    if rng.random() < 0.8:
        sc = rng.uniform(0.8, 1.2)
        sx = sc * rng.uniform(0.9, 1.1)
        ang = np.deg2rad(rng.uniform(-15, 15))
        sh = rng.uniform(-0.15, 0.15)
        c, s_ = np.cos(ang), np.sin(ang)
        M = np.array([[c, -s_], [s_, c]]) @ np.array([[1, sh], [0, 1]]) @ np.diag([sx, sc])
        x = (x - 0.5) @ M.T.astype(np.float32) + 0.5 + rng.uniform(-0.1, 0.1, size=2).astype(np.float32)
    # small per-landmark jitter
    if rng.random() < 0.3:
        x = x + rng.normal(0, 0.003, size=x.shape).astype(np.float32)
    # drop face / lips (face model may fail in the browser)
    if rng.random() < 0.1:
        x[:, S_LIPS + S_FACE] = np.nan
    # random frame dropout of hands
    if rng.random() < 0.2:
        m = rng.random(T) < 0.15
        x[m, S_LHAND[0]:S_RHAND[-1] + 1] = np.nan
    return x


class SeqDataset(torch.utils.data.Dataset):
    def __init__(self, seqs, labels, train):
        self.seqs, self.labels, self.train = seqs, labels, train
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        x = trim_no_hand(self.seqs[i].astype(np.float32))
        if self.train:
            x = augment(x, self.rng)
        x = x[resample_idx(len(x))]
        return x, self.labels[i]


def worker_init(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % 2 ** 32)


def collate(batch):
    T = max(len(x) for x, _ in batch)
    X = np.full((len(batch), T, batch[0][0].shape[1], 2), np.nan, np.float32)
    M = np.zeros((len(batch), T), np.float32)
    for i, (x, _) in enumerate(batch):
        X[i, :len(x)] = x
        M[i, :len(x)] = 1
    y = np.array([b[1] for b in batch], np.int64)
    return torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(y)


class BucketSampler(torch.utils.data.Sampler):
    """Batches of similar length (less padding), shuffled each epoch."""

    def __init__(self, lengths, bs, shuffle=True, seed=0):
        self.lengths, self.bs, self.shuffle = np.asarray(lengths), bs, shuffle
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        n = len(self.lengths)
        if self.shuffle:
            noisy = np.minimum(self.lengths, MAX_FRAMES) * self.rng.uniform(0.8, 1.25, n)
        else:
            noisy = np.minimum(self.lengths, MAX_FRAMES).astype(float)
        order = np.argsort(noisy, kind='stable')
        batches = [order[i:i + self.bs].tolist() for i in range(0, n, self.bs)]
        if self.shuffle:
            self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return (len(self.lengths) + self.bs - 1) // self.bs
