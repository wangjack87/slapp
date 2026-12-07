"""Stream the Kaggle asl-signs landmark parquet files, keep a compact landmark subset, write shards.

Each parquet is fetched into memory with curl (no parquet ever touches disk), reduced to the
124-landmark subset in landmarks.py, stored as float16, and appended to shard files:

  data/processed/shard_XXX.npz  with
     data     float16 [sum_frames, 124, 3]
     offsets  int64   [n+1]          (sequence i = data[offsets[i]:offsets[i+1]])
     seq_ids  int64   [n]

Resumable: sequences already present in existing shards are skipped.

Usage: python ml/prepare_data.py [--limit N] [--workers 48] [--shard-size 4000]
Auth for www.kaggle.com is injected by the environment's network proxy.
"""
import argparse
import glob
import io
import os
import subprocess
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(__file__))
from landmarks import N_LANDMARKS, STORED_IDX  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RAW = os.path.join(ROOT, 'data', 'raw')
OUT = os.path.join(ROOT, 'data', 'processed')
URL = 'https://www.kaggle.com/api/v1/competitions/data/download/asl-signs/'


def fetch(path, tries=5):
    url = URL + urllib.parse.quote(path, safe='')
    for k in range(tries):
        r = subprocess.run(['curl', '-sL', '--max-time', '120', '-o', '-', url], capture_output=True)
        b = r.stdout
        if r.returncode == 0 and b[:4] == b'PAR1':
            return b
        time.sleep(1 + 2 * k)
    raise RuntimeError(f'download failed: {path} rc={r.returncode} head={b[:40]!r}')


def convert(b):
    t = pq.read_table(io.BytesIO(b), columns=['x', 'y', 'z'])
    xyz = np.stack([t.column(c).to_numpy(zero_copy_only=False) for c in ('x', 'y', 'z')], -1)
    xyz = xyz.reshape(-1, N_LANDMARKS, 3)
    return xyz[:, STORED_IDX].astype(np.float16)


def job(row):
    path, sid = row
    return sid, convert(fetch(path))


def done_ids():
    s = set()
    for f in glob.glob(os.path.join(OUT, 'shard_*.npz')):
        s.update(np.load(f)['seq_ids'].tolist())
    return s


def write_shard(idx, items):
    lens = [a.shape[0] for _, a in items]
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    data = np.concatenate([a for _, a in items])
    ids = np.array([s for s, _ in items], dtype=np.int64)
    fn = os.path.join(OUT, f'shard_{idx:03d}.npz')
    np.savez(fn + '.tmp.npz', data=data, offsets=off, seq_ids=ids)
    os.replace(fn + '.tmp.npz', fn)
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--shard-size', type=int, default=4000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(os.path.join(RAW, 'train.csv'))
    # random order so any prefix covers all participants and signs
    df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    if a.limit:
        df = df.iloc[:a.limit]
    have = done_ids()
    todo = [(p, s) for p, s in zip(df.path, df.sequence_id) if s not in have]
    shard_idx = len(glob.glob(os.path.join(OUT, 'shard_*.npz')))
    print(f'{len(have)} done, {len(todo)} to fetch', flush=True)
    t0 = time.time()
    buf, n, failed = [], 0, []
    with ThreadPoolExecutor(a.workers) as ex:
        # submit in chunks to bound memory
        for c in range(0, len(todo), a.shard_size):
            chunk = todo[c:c + a.shard_size]
            futs = [ex.submit(job, r) for r in chunk]
            for f, r in zip(futs, chunk):
                try:
                    buf.append(f.result())
                except Exception as e:  # noqa: BLE001
                    failed.append(r)
                    print('FAIL', r, e, flush=True)
                n += 1
                if n % 500 == 0:
                    el = time.time() - t0
                    print(f'{n}/{len(todo)} {n / el:.1f}/s eta {(len(todo) - n) / (n / el) / 60:.1f} min', flush=True)
            if buf:
                print('wrote', write_shard(shard_idx, buf), len(buf), flush=True)
                shard_idx += 1
                buf = []
    print(f'done in {(time.time() - t0) / 60:.1f} min, failed {len(failed)}', flush=True)


if __name__ == '__main__':
    main()
