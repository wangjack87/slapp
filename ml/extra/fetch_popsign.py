"""Fetch PopSign ASL v2.1 videos for selected signs, extract landmarks, delete the videos.

NOT RUN YET: signdata.cc.gatech.edu is blocked by this container's network proxy (HTTP 403 on CONNECT).
The URL pattern below comes from the "Downloading a Popsign dataset" guide
(https://signdata.cc.gatech.edu/view/guides/downloading_popsign/index.html) as seen through a search
index; verify it (and the split/category folder names) with --dry-run once the host is reachable.

  https://signdata.cc.gatech.edu/data/<dataset>/<category>/<split>/<sign>.tar

PopSign v2.1 is CC BY 4.0 (attribution required, no click-through agreement).

Usage:
    python -I ml/extra/fetch_popsign.py --model holistic_landmarker.task --signs friend help coffee \
        [--dataset popsign_v2_1] [--category game] [--splits train val test] [--dry-run]
Output: data/raw/extra/popsign_v2_1/landmarks/<sign>/<video>.parquet (Kaggle asl-signs schema)
        data/raw/extra/popsign_v2_1/index.csv (path,sign,split,source_video)
"""
import argparse
import csv
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_landmarks import extract, make_landmarker, to_table  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

BASE = 'https://signdata.cc.gatech.edu/data'
ROOT = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'raw', 'extra')
VIDEO_EXT = ('.mp4', '.mov', '.webm', '.avi', '.mkv')


def download(url, dst):
    with urllib.request.urlopen(url, timeout=120) as r, open(dst, 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--signs', nargs='+', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--dataset', default='popsign_v2_1')
    ap.add_argument('--category', default='game')
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    ap.add_argument('--dry-run', action='store_true', help='only HEAD each tar URL and report its size')
    a = ap.parse_args()

    root = os.path.abspath(os.path.join(ROOT, a.dataset))
    os.makedirs(root, exist_ok=True)
    lm = None if a.dry_run else make_landmarker(a.model)
    ts = 0
    index_path = os.path.join(root, 'index.csv')
    new_index = not os.path.exists(index_path)
    with open(index_path, 'a', newline='') as idx_f:
        idx = csv.writer(idx_f)
        if new_index:
            idx.writerow(['path', 'sign', 'split', 'source_video'])
        for sign in a.signs:
            for split in a.splits:
                url = f'{BASE}/{a.dataset}/{a.category}/{split}/{sign}.tar'
                if a.dry_run:
                    try:
                        req = urllib.request.Request(url, method='HEAD')
                        with urllib.request.urlopen(req, timeout=60) as r:
                            print(f'OK   {url} {int(r.headers.get("Content-Length", 0)) / 1e6:.0f} MB')
                    except urllib.error.HTTPError as e:
                        print(f'{e.code}  {url}')
                    except urllib.error.URLError as e:
                        print(f'FAIL {url}: {e.reason}')
                    continue
                work = os.path.join(root, 'tmp', f'{sign}_{split}')
                os.makedirs(work, exist_ok=True)
                tar_path = os.path.join(work, f'{sign}.tar')
                try:
                    download(url, tar_path)
                except urllib.error.HTTPError as e:
                    print(f'skip {url}: HTTP {e.code}')
                    shutil.rmtree(work)
                    continue
                with tarfile.open(tar_path) as tf:
                    tf.extractall(work, filter='data')  # untrusted archive: refuse links/abs paths
                os.remove(tar_path)
                vids = sorted(os.path.join(d, f) for d, _, fs in os.walk(work) for f in fs
                              if f.lower().endswith(VIDEO_EXT))
                out_dir = os.path.join(root, 'landmarks', sign)
                os.makedirs(out_dir, exist_ok=True)
                t0 = time.time()
                frames = 0
                for v in vids:
                    arr, ts = extract(v, lm, ts)
                    frames += len(arr)
                    name = f'{split}_' + os.path.splitext(os.path.basename(v))[0] + '.parquet'
                    out = os.path.join(out_dir, name)
                    pq.write_table(to_table(arr), out)
                    idx.writerow([os.path.relpath(out, root), sign, split, os.path.relpath(v, work)])
                    os.remove(v)  # keep no media
                shutil.rmtree(work)
                dt = time.time() - t0
                print(f'{sign}/{split}: {len(vids)} videos, {frames} frames, {dt:.0f}s', flush=True)
    tmp = os.path.join(root, 'tmp')
    if os.path.isdir(tmp) and not os.listdir(tmp):
        os.rmdir(tmp)


if __name__ == '__main__':
    main()
