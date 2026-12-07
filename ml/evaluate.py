"""Per-sign held-out accuracy + top confusions -> ml/per_sign_accuracy.json

Usage: python ml/evaluate.py --ckpt ml/runs/main/best.pt
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from data import BucketSampler, SeqDataset, collate, load_all, load_label_map  # noqa: E402
from model import SignModel  # noqa: E402
from train import VAL_PARTICIPANTS, evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    a = ap.parse_args()
    args = json.load(open(os.path.join(os.path.dirname(a.ckpt), 'args.json')))
    model = SignModel(dim=args['dim'], depth=args['depth'])
    model.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
    seqs, meta = load_all()
    va = np.nonzero(meta.participant_id.isin(VAL_PARTICIPANTS).values)[0]
    ds = SeqDataset([seqs[i] for i in va], meta.label.values[va], False)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=BucketSampler(meta.n_frames.values[va], 256, shuffle=False),
                                     collate_fn=collate)
    m, lg, y = evaluate(model, dl)
    print(m)
    signs = {v: k for k, v in load_label_map().items()}
    pred = lg.argmax(-1).numpy()
    top3 = lg.topk(3, -1).indices.numpy()
    y = y.numpy()
    per = {}
    for c in range(250):
        idx = y == c
        conf = np.bincount(pred[idx & (pred != c)], minlength=250)
        per[signs[c]] = {'n': int(idx.sum()), 'top1': round(float((pred[idx] == c).mean()), 3),
                         'top3': round(float((top3[idx] == c).any(-1).mean()), 3),
                         'confused_with': [signs[j] for j in np.argsort(-conf)[:3] if conf[j] > 0]}
    per = dict(sorted(per.items(), key=lambda kv: kv[1]['top1']))
    out = {'overall': {k: round(v, 4) for k, v in m.items()}, 'participants': VAL_PARTICIPANTS, 'per_sign': per}
    json.dump(out, open(os.path.join(os.path.dirname(__file__), 'per_sign_accuracy.json'), 'w'), indent=1)
    print('worst:', [(k, v['top1'], v['confused_with'][:1]) for k, v in list(per.items())[:15]])


if __name__ == '__main__':
    main()
