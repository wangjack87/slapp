"""Export a trained checkpoint to ONNX (raw [T,543,3] input, preprocessing in-graph), verify with
onnxruntime against PyTorch on held-out samples, optionally int8-quantize, and write app/public/model/.

Usage: python ml/export.py --ckpt ml/runs/main/best.pt [--quantize]
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.dirname(__file__))
from data import ROOT, load_all, trim_no_hand  # noqa: E402
from landmarks import N_LANDMARKS, STORED_IDX  # noqa: E402
from model import MAX_FRAMES, SignModel  # noqa: E402
from train import VAL_PARTICIPANTS  # noqa: E402

OUT = os.path.join(ROOT, 'app', 'public', 'model')


def to_raw(x124, rng):
    """Place a stored [T,124,3|2] subset into a full [T,543,3] frame; unused landmarks get random
    values (the model must ignore them), z is random if not stored."""
    T = len(x124)
    raw = rng.random((T, N_LANDMARKS, 3)).astype(np.float32)
    raw[:, STORED_IDX, :x124.shape[-1]] = x124
    # missing parts stay NaN in all 3 coords, like the dataset
    miss = np.isnan(raw[:, STORED_IDX, 0])
    sub = raw[:, STORED_IDX]
    sub[miss] = np.nan
    raw[:, STORED_IDX] = sub
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--quantize', action='store_true')
    ap.add_argument('--n-check', type=int, default=3000)
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--no-write', action='store_true')
    a = ap.parse_args()
    run_dir = os.path.dirname(a.ckpt)
    args = json.load(open(os.path.join(run_dir, 'args.json')))
    model = SignModel(dim=args['dim'], depth=args['depth'], drop=args['drop'])
    model.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
    model.eval()

    os.makedirs(OUT, exist_ok=True)
    fp32 = os.path.join(run_dir, 'model_fp32.onnx')
    dummy = torch.from_numpy(np.random.rand(40, N_LANDMARKS, 3).astype(np.float32))
    torch.onnx.export(model, (dummy,), fp32, input_names=['inputs'], output_names=['outputs'],
                      dynamic_axes={'inputs': {0: 'frames'}}, opset_version=a.opset, dynamo=False)
    final = fp32
    if a.quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q = os.path.join(run_dir, 'model_int8.onnx')
        quantize_dynamic(fp32, q, weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gemm'])
        final = q

    # --- verification on held-out participants ---
    seqs, meta = load_all(xy_only=False)
    va = np.nonzero(meta.participant_id.isin(VAL_PARTICIPANTS).values)[0]
    rng = np.random.default_rng(0)
    pick = rng.choice(va, size=min(a.n_check, len(va)), replace=False)
    sess = {k: ort.InferenceSession(p, providers=['CPUExecutionProvider']) for k, p in
            [('fp32', fp32), ('final', final)]}
    res = {'torch': [], 'fp32': [], 'final': []}
    maxdiff = 0.0
    ys = []
    t_inf = []
    for i in pick:
        x = trim_no_hand(seqs[i].astype(np.float32))
        raw = to_raw(x, rng)
        with torch.no_grad():
            lt = model(torch.from_numpy(raw)).numpy()
        l32 = sess['fp32'].run(None, {'inputs': raw})[0]
        t0 = time.time()
        lf = sess['final'].run(None, {'inputs': raw})[0]
        t_inf.append(time.time() - t0)
        maxdiff = max(maxdiff, float(np.abs(lt - l32).max()))
        res['torch'].append(lt)
        res['fp32'].append(l32)
        res['final'].append(lf)
        ys.append(meta.label.values[i])
    ys = np.array(ys)
    acc = {}
    for k, v in res.items():
        v = np.stack(v)
        top3 = np.argsort(-v, -1)[:, :3]
        acc[k] = {'top1': float((top3[:, 0] == ys).mean()), 'top3': float((top3 == ys[:, None]).any(-1).mean())}
    agree = float((np.stack(res['torch']).argmax(-1) == np.stack(res['final']).argmax(-1)).mean())
    print(json.dumps({'n': len(pick), 'max_abs_logit_diff_torch_vs_onnx_fp32': maxdiff, 'acc': acc,
                      'top1_agreement_torch_vs_final': agree,
                      'ort_ms_per_seq': 1000 * float(np.mean(t_inf))}, indent=1))
    assert maxdiff < 1e-2, 'ONNX fp32 does not match PyTorch'

    # edge cases: 1 frame, long clip, no hands, all NaN
    s = sess['final']
    for T in (1, 2, 150):
        out = s.run(None, {'inputs': to_raw(trim_no_hand(seqs[pick[0]].astype(np.float32))[np.linspace(0, len(trim_no_hand(seqs[pick[0]])) - 1, T).astype(int)], rng)})[0]
        assert out.shape == (250,) and np.isfinite(out).all(), T
    out = s.run(None, {'inputs': np.full((10, N_LANDMARKS, 3), np.nan, np.float32)})[0]
    assert np.isfinite(out).all()

    # test vectors for the onnxruntime-web check (ml/ort_web_check.mjs)
    pv = os.path.join(run_dir, 'parity')
    os.makedirs(pv, exist_ok=True)
    cases = []
    for j, i in enumerate(pick[:8]):
        x = trim_no_hand(seqs[i].astype(np.float32))
        raw = to_raw(x, rng)
        raw.tofile(os.path.join(pv, f'in{j}.bin'))
        with torch.no_grad():
            lt = model(torch.from_numpy(raw)).numpy()
        cases.append({'file': f'in{j}.bin', 'frames': len(raw), 'torch_logits': lt.tolist(),
                      'label': int(meta.label.values[i])})
    json.dump({'model': os.path.abspath(final), 'cases': cases}, open(os.path.join(pv, 'cases.json'), 'w'))
    if a.no_write:
        return
    shutil.copy(final, os.path.join(OUT, 'model.onnx'))
    shutil.copy(os.path.join(ROOT, 'data', 'sign_to_prediction_index_map.json'), OUT)
    json.dump({'format': 'onnx', 'modelFile': 'model.onnx', 'labelsFile': 'sign_to_prediction_index_map.json',
               'inputName': 'inputs', 'outputName': 'outputs', 'batchDim': False, 'maxFrames': None,
               'fixedFrames': None, 'nanValue': None, 'outputIsProbabilities': False, 'trimNoHandFrames': True},
              open(os.path.join(OUT, 'config.json'), 'w'), indent=1)
    hist = json.load(open(os.path.join(run_dir, 'history.json')))
    best = max(hist, key=lambda r: r.get('val_top1', 0))
    md = {
        'name': 'slapp ASL isolated-sign classifier',
        'dataset': 'Google - Isolated Sign Language Recognition (Kaggle asl-signs), CC BY 4.0',
        'input': {'name': 'inputs', 'dtype': 'float32', 'shape': ['frames', 543, 3],
                  'layout': 'Kaggle asl-signs: face 0-467, left_hand 468-488, pose 489-521, right_hand 522-542; '
                            '(x,y,z) normalized image coords of the un-mirrored frame; NaN = not detected',
                  'frames': 'any T >= 1; resampled in-graph to at most %d frames' % MAX_FRAMES,
                  'used_landmarks': 'x,y of 40 lips + 17 face + both hands + pose 0-24 (z ignored)',
                  'recommended': 'trim leading/trailing frames without hands (app default)'},
        'output': {'name': 'outputs', 'shape': [250], 'type': 'logits',
                   'labels': 'sign_to_prediction_index_map.json'},
        'architecture': f"features (positions, motion, per-hand shape) -> {args['depth']}x[2 depthwise-conv blocks + "
                        f"transformer block], dim {args['dim']}, masked mean pool, linear",
        'params': sum(p.numel() for p in model.parameters()),
        'weights': 'int8 (dynamic quantization of MatMul/Gemm)' if a.quantize else 'float32',
        'size_bytes': os.path.getsize(final),
        'opset': a.opset,
        'validation': {
            'split': f'participant-grouped: held-out participants {VAL_PARTICIPANTS} '
                     f'({int(meta.participant_id.isin(VAL_PARTICIPANTS).sum())} sequences), never trained on',
            'pytorch_full_heldout': {'top1': round(best['val_top1'], 4), 'top3': round(best['val_top3'], 4),
                                     'epoch': best['epoch']},
            'exported_model_on_%d_heldout_samples' % len(pick): {k: round(v, 4) for k, v in acc['final'].items()},
        },
    }
    json.dump(md, open(os.path.join(OUT, 'metadata.json'), 'w'), indent=1)
    print('wrote', OUT, os.listdir(OUT), os.path.getsize(final))


if __name__ == '__main__':
    main()
