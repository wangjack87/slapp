"""Pick one clear, representative recording per sign and write app/public/demos/<sign>.json.

Selection per sign:
  1. candidates: length (after trimming hand-less frames) within 0.7x..1.4x of the class median,
     pose tracked in >= 95% of frames, the dominant hand tracked in >= 90% of frames, and for signs
     that are usually two-handed the other hand in >= 80% of frames. Right-hand-dominant recordings
     are preferred (most learners are right-handed; the app offers a mirror toggle).
  2. medoid: among candidates, the recording with the smallest mean distance to the others, using
     hands expressed relative to the shoulders and resampled to 16 frames.
  3. if --ckpt is given, among the 15 candidates closest to the medoid pick the one the trained
     model classifies correctly with the highest probability (a "clear" example).

Usage: python ml/make_demos.py [--ckpt ml/runs/main/best.pt]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from data import ROOT, load_all, load_label_map, resample_idx, trim_no_hand  # noqa: E402
from landmarks import S_LHAND, S_POSE, S_RHAND, STORED  # noqa: E402
from model import SignModel  # noqa: E402

OUT = os.path.join(ROOT, 'app', 'public', 'demos')
P = {lm: i for i, lm in enumerate(STORED)}
SH_L, SH_R = S_POSE[11], S_POSE[12]
ASPECT = 0.75  # estimated source width/height (see README: face proportions), x is scaled by this when drawing


def stats(x):
    lh = ~np.isnan(x[:, S_LHAND[0], 0])
    rh = ~np.isnan(x[:, S_RHAND[0], 0])
    po = ~np.isnan(x[:, SH_L, 0]) & ~np.isnan(x[:, SH_R, 0])
    return len(x), lh.mean(), rh.mean(), po.mean()


def embed(x, n=16):
    """Hands relative to shoulder centre / shoulder width, resampled to n frames -> flat vector."""
    idx = np.round(np.linspace(0, len(x) - 1, n)).astype(int)
    x = x[idx, :, :2]
    c = np.nanmean((x[:, SH_L] + x[:, SH_R]) / 2, axis=0)
    w = np.nanmean(np.abs(x[:, SH_L, 0] - x[:, SH_R, 0])) + 1e-3
    h = (x[:, S_LHAND + S_RHAND] - c) / w
    h = np.where(np.isnan(h), 0.0, h)
    return h.reshape(-1)


def demo_json(sign, x, pid):
    frames = []
    for f in x:
        pts = []
        for s in S_LHAND + S_RHAND:
            p = f[s]
            pts.append(None if np.isnan(p[0]) else [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)])
        for s in S_POSE:
            p = f[s]
            pts.append(None if np.isnan(p[0]) else [round(float(p[0]), 3), round(float(p[1]), 3)])
        frames.append(pts)
    return {'sign': sign, 'fps': 30, 'aspect': ASPECT, 'layout': 'lh21-rh21-pose25',
            'source': f'Google Isolated Sign Language Recognition (Kaggle asl-signs), participant {pid}, CC BY 4.0',
            'frames': frames}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None)
    a = ap.parse_args()
    seqs, meta = load_all(xy_only=False)
    lm = load_label_map()
    trimmed = [trim_no_hand(s.astype(np.float32)) for s in seqs]
    st = np.array([stats(x) for x in trimmed])
    meta['T'], meta['lh'], meta['rh'], meta['pose'] = st[:, 0], st[:, 1], st[:, 2], st[:, 3]
    # face width/height in normalized coords, for the aspect estimate (reported only)
    fr = [np.nanmedian(np.abs(x[:, P[454], 0] - x[:, P[234], 0]) / np.abs(x[:, P[152], 1] - x[:, P[10], 1]))
          for x in trimmed[::50]]
    print('face width/height (normalized) median', np.nanmedian(fr), 'IQR', np.nanpercentile(fr, [25, 75]))

    model = None
    if a.ckpt:
        args = json.load(open(os.path.join(os.path.dirname(a.ckpt), 'args.json')))
        model = SignModel(dim=args['dim'], depth=args['depth'])
        model.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
        model.eval()

    os.makedirs(OUT, exist_ok=True)
    summary = {}
    for sign, label in sorted(lm.items(), key=lambda kv: kv[1]):
        m = meta[meta.label == label]
        med = m['T'].median()
        dom = np.maximum(m.lh, m.rh)
        non = np.minimum(m.lh, m.rh)
        two_handed = np.median(non) > 0.5
        ok = (m['T'] >= 0.7 * med) & (m['T'] <= 1.4 * med) & (m['T'] >= 8) & (m.pose >= 0.95) & (dom >= 0.9)
        if two_handed:
            ok &= non >= 0.8
        right = ok & (m.rh >= m.lh)
        cand = m[right] if right.sum() >= 10 else m[ok]
        relax = 0
        while len(cand) < 5 and relax < 3:  # relax criteria for hard classes
            relax += 1
            ok = (m['T'] >= 4) & (dom >= 0.9 - 0.2 * relax) & (m.pose >= 0.8)
            cand = m[ok]
        if len(cand) == 0:
            cand = m
        idx = cand.index.values
        if len(idx) > 300:
            idx = np.random.default_rng(label).choice(idx, 300, replace=False)
        E = np.stack([embed(trimmed[i]) for i in idx])
        D = np.sqrt(((E[:, None] - E[None]) ** 2).sum(-1)).mean(1)
        order = idx[np.argsort(D)]
        pick = order[0]
        prob = None
        if model is not None:
            best = -1
            for i in order[:15]:
                xr = trimmed[i]
                xx = torch.from_numpy(xr[resample_idx(len(xr))][None, :, :, :2])
                with torch.no_grad():
                    p = model.core(xx, torch.ones(1, xx.shape[1])).softmax(-1)[0, label].item()
                if p > best:
                    best, pick = p, i
            prob = round(best, 3)
        x = trimmed[pick]
        d = demo_json(sign, x, int(meta.participant_id[pick]))
        fn = os.path.join(OUT, f'{sign}.json')
        with open(fn, 'w') as f:
            json.dump(d, f, separators=(',', ':'))
        summary[sign] = {'sequence_id': int(meta.sequence_id[pick]), 'participant_id': int(meta.participant_id[pick]),
                         'frames': len(x), 'class_median_frames': float(med), 'two_handed': bool(two_handed),
                         'candidates': int(len(cand)), 'model_prob': prob, 'bytes': os.path.getsize(fn)}
        print(sign, summary[sign], flush=True)
    json.dump(summary, open(os.path.join(os.path.dirname(__file__), 'demos_summary.json'), 'w'), indent=1)
    sizes = [v['bytes'] for v in summary.values()]
    print('demos', len(summary), 'total KB', sum(sizes) // 1024, 'max KB', max(sizes) // 1024)


if __name__ == '__main__':
    main()
