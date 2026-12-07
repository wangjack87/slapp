"""Train the sign classifier on CPU with a participant-grouped validation split.

Usage: python ml/train.py --epochs 40 --out ml/runs/main
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from data import BucketSampler, SeqDataset, collate, load_all, worker_init  # noqa: E402
from model import SignModel  # noqa: E402

VAL_PARTICIPANTS = [16069, 37055, 62590]  # held out (~14k sequences, 3 of 21 signers)


def evaluate(model, loader):
    model.eval()
    logits, ys = [], []
    with torch.no_grad():
        for X, M, y in loader:
            logits.append(model.core(X, M))
            ys.append(y)
    lg, y = torch.cat(logits), torch.cat(ys)
    top3 = lg.topk(3, -1).indices
    return {
        'top1': (top3[:, 0] == y).float().mean().item(),
        'top3': (top3 == y[:, None]).any(-1).float().mean().item(),
        'loss': F.cross_entropy(lg, y).item(),
    }, lg, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--dim', type=int, default=192)
    ap.add_argument('--depth', type=int, default=3)
    ap.add_argument('--drop', type=float, default=0.1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--all', action='store_true', help='train on all participants (no held-out)')
    ap.add_argument('--init', default='', help='warm-start weights from a saved state_dict (e.g. after an interruption)')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'runs', 'main'))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, 'args.json'), 'w'), indent=1)

    seqs, meta = load_all()
    if a.limit:
        seqs, meta = seqs[:a.limit], meta.iloc[:a.limit].reset_index(drop=True)
    is_val = meta.participant_id.isin(VAL_PARTICIPANTS).values
    if a.all:
        is_val[:] = False
    tr = np.nonzero(~is_val)[0]
    va = np.nonzero(is_val)[0]
    print(f'{len(seqs)} sequences, train {len(tr)}, val {len(va)}', flush=True)
    labels = meta.label.values
    tr_ds = SeqDataset([seqs[i] for i in tr], labels[tr], True)
    va_ds = SeqDataset([seqs[i] for i in va], labels[va], False)
    tr_dl = torch.utils.data.DataLoader(tr_ds, batch_sampler=BucketSampler(meta.n_frames.values[tr], a.bs),
                                        collate_fn=collate, num_workers=1, worker_init_fn=worker_init,
                                        persistent_workers=True, prefetch_factor=8)
    va_dl = torch.utils.data.DataLoader(va_ds, batch_sampler=BucketSampler(meta.n_frames.values[va], 256, shuffle=False),
                                        collate_fn=collate, num_workers=1) if len(va) else None

    model = SignModel(dim=a.dim, depth=a.depth, drop=a.drop)
    if a.init:
        sd = torch.load(a.init, map_location='cpu')
        sd = {k.removeprefix('module.'): v for k, v in sd.items() if k != 'n_averaged'}
        model.load_state_dict(sd)
        print('warm start from', a.init, flush=True)
    print('params', sum(p.numel() for p in model.parameters()), flush=True)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999),
                                              use_buffers=True)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and 'pos' not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and 'pos' not in n)]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': a.wd}, {'params': no_decay, 'weight_decay': 0}], lr=a.lr)
    steps = a.epochs * len(tr_dl)
    warm = min(1000, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))) * 0.98 + 0.02)
    best = -1
    hist = []
    step = 0
    for ep in range(a.epochs):
        model.train()
        t0, tl, tn, tc = time.time(), 0.0, 0, 0
        for X, M, y in tr_dl:
            lg = model.core(X, M)
            loss = F.cross_entropy(lg, y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ema.update_parameters(model)
            step += 1
            tl += loss.item() * len(y)
            tn += len(y)
            tc += (lg.argmax(-1) == y).sum().item()
            if step % 100 == 0:
                print(f'  ep {ep} step {step}/{steps} loss {tl / tn:.3f} acc {tc / tn:.3f} '
                      f'lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / tn * 1000:.2f} ms/sample', flush=True)
        rec = {'epoch': ep, 'train_loss': tl / tn, 'train_acc': tc / tn, 'time': time.time() - t0}
        if va_dl is not None:
            m, _, _ = evaluate(ema.module, va_dl)
            rec.update({f'val_{k}': v for k, v in m.items()})
            m, _, _ = evaluate(model, va_dl)
            rec.update({f'val_raw_{k}': v for k, v in m.items()})
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
        torch.save(ema.module.state_dict(), os.path.join(a.out, 'last.pt'))
        if va_dl is not None and rec['val_top1'] > best:
            best = rec['val_top1']
            torch.save(ema.module.state_dict(), os.path.join(a.out, 'best.pt'))
    print('done', flush=True)


if __name__ == '__main__':
    main()
