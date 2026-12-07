"""Stream the Kaggle asl-signs landmark data, keep a compact landmark subset, write shards.

The Kaggle per-file API is heavily rate limited (HTTP 429), so instead we ask Kaggle once for the
signed URL of the competition bundle (archive.zip, ~40 GB) and read it with HTTP range requests:
the zip central directory is fetched first, then contiguous ~64 MB byte ranges holding many
parquet members are fetched in parallel, in memory. No parquet or zip ever touches disk.

Each parquet is reduced to the 124-landmark subset in landmarks.py, stored as float16, and
appended to shard files:

  data/processed/shard_XXX.npz  with
     data     float16 [sum_frames, 124, 3]
     offsets  int64   [n+1]          (sequence i = data[offsets[i]:offsets[i+1]])
     seq_ids  int64   [n]

Resumable: sequences already present in existing shards are skipped.

Usage: python ml/prepare_data.py [--limit N] [--workers 8] [--chunk-mb 64]
Auth for www.kaggle.com is injected by the environment's network proxy.
"""
import argparse
import glob
import io
import os
import struct
import subprocess
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(__file__))
from landmarks import N_LANDMARKS, STORED_IDX  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RAW = os.path.join(ROOT, 'data', 'raw')
OUT = os.path.join(ROOT, 'data', 'processed')
BUNDLE_API = 'https://www.kaggle.com/api/v1/competitions/data/download-all/asl-signs'
URL_FILE = os.path.join(RAW, 'bundle_url.txt')


def bundle_url(refresh=False):
    if not refresh and os.path.exists(URL_FILE) and time.time() - os.path.getmtime(URL_FILE) < 12 * 3600:
        return open(URL_FILE).read().strip()
    for k in range(40):
        r = subprocess.run(['curl', '-s', '-o', '/dev/null', '-w', '%{http_code} %{redirect_url}', BUNDLE_API],
                           capture_output=True, text=True)
        code, _, url = r.stdout.partition(' ')
        if code == '302' and url:
            open(URL_FILE, 'w').write(url)
            return url
        time.sleep(15)
    raise RuntimeError('could not get bundle url')


def get_range(start, end, tries=6):
    """Bytes [start, end] inclusive."""
    for k in range(tries):
        r = subprocess.run(['curl', '-s', '--fail', '--max-time', '600', '-r', f'{start}-{end}', bundle_url()],
                           capture_output=True)
        if r.returncode == 0 and len(r.stdout) == end - start + 1:
            return r.stdout
        if r.returncode == 22:  # HTTP error: maybe expired signature
            bundle_url(refresh=True)
        time.sleep(2 + 3 * k)
    raise RuntimeError(f'range {start}-{end} failed rc={r.returncode}')


class RangeFile:
    """Minimal seekable read-only file over HTTP ranges (used only for the central directory)."""

    def __init__(self, size):
        self.size, self.pos = size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        b = get_range(self.pos, self.pos + n - 1)
        self.pos += n
        return b


def total_size():
    r = subprocess.run(['curl', '-sI', bundle_url()], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.lower().startswith('content-length:'):
            return int(line.split(':')[1])
    raise RuntimeError('no content-length')


def member_bytes(buf, base, info):
    o = info.header_offset - base
    sig, = struct.unpack('<I', buf[o:o + 4])
    assert sig == 0x04034b50, 'bad local header'
    nlen, xlen = struct.unpack('<HH', buf[o + 26:o + 30])
    d0 = o + 30 + nlen + xlen
    raw = buf[d0:d0 + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        return raw
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(raw, -15)
    raise ValueError(f'compression {info.compress_type}')


def convert(b):
    t = pq.read_table(io.BytesIO(b), columns=['x', 'y', 'z'])
    xyz = np.stack([t.column(c).to_numpy(zero_copy_only=False) for c in ('x', 'y', 'z')], -1)
    xyz = xyz.reshape(-1, N_LANDMARKS, 3)
    return xyz[:, STORED_IDX].astype(np.float16)


def seq_id(name):
    return int(os.path.basename(name).split('.')[0])


def process_chunk(chunk):
    start = chunk[0].header_offset
    end = chunk[-1].header_offset + 30 + 1024 + chunk[-1].compress_size
    buf = get_range(start, end)
    out = []
    for info in chunk:
        out.append((seq_id(info.filename), convert(member_bytes(buf, start, info))))
    return out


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
    ap.add_argument('--limit', type=int, default=0, help='max members to process (for testing)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--chunk-mb', type=int, default=64)
    ap.add_argument('--shard-size', type=int, default=5000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    size = total_size()
    zf = zipfile.ZipFile(RangeFile(size))
    infos = [i for i in zf.infolist() if i.filename.startswith('train_landmark_files/') and i.filename.endswith('.parquet')]
    print(f'bundle {size / 1e9:.1f} GB, {len(infos)} parquet members', flush=True)
    have = done_ids()
    infos = sorted((i for i in infos if seq_id(i.filename) not in have), key=lambda i: i.header_offset)
    if a.limit:
        infos = infos[:a.limit]
    # group contiguous members into ~chunk-mb ranges
    chunks, cur, cur_bytes = [], [], 0
    for i in infos:
        if cur and (cur_bytes > a.chunk_mb * 2 ** 20 or i.header_offset - cur[-1].header_offset > 8 * 2 ** 20):
            chunks.append(cur)
            cur, cur_bytes = [], 0
        cur.append(i)
        cur_bytes += i.compress_size
    if cur:
        chunks.append(cur)
    print(f'{len(have)} done, {len(infos)} to process in {len(chunks)} chunks', flush=True)
    shard_idx = len(glob.glob(os.path.join(OUT, 'shard_*.npz')))
    t0, n, buf = time.time(), 0, []
    with ThreadPoolExecutor(a.workers) as ex:
        for res in ex.map(process_chunk, chunks):
            buf.extend(res)
            n += len(res)
            el = time.time() - t0
            print(f'{n}/{len(infos)} {n / el:.1f}/s eta {(len(infos) - n) / (n / el) / 60:.1f} min', flush=True)
            if len(buf) >= a.shard_size:
                print('wrote', write_shard(shard_idx, buf), len(buf), flush=True)
                shard_idx += 1
                buf = []
    if buf:
        print('wrote', write_shard(shard_idx, buf), len(buf), flush=True)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
