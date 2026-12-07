# slapp ML: sign classifier + demo recordings

Everything here runs on CPU (developed on 4 vCPUs / 15 GB RAM, no GPU).
Outputs go to `app/public/model/` (ONNX classifier) and `app/public/demos/` (one skeleton recording per sign).
Data: Google *Isolated Sign Language Recognition* (Kaggle `asl-signs`, CC BY 4.0): see `docs/DATA_ATTRIBUTION.md`.

## Reproduce

```bash
pip install -r ml/requirements.txt

# 0. train.csv (the label map is already in data/)
mkdir -p data/raw && curl -sL -o data/raw/train.zip \
  "https://www.kaggle.com/api/v1/competitions/data/download/asl-signs/train.csv"
python3 -c "import zipfile; zipfile.ZipFile('data/raw/train.zip').extractall('data/raw')"

# 1. landmarks -> data/processed/shard_*.npz  (~6 min, 2.5 GB; resumable)
python ml/prepare_data.py

# 2. train with 3 held-out participants (~3.8 h on 4 CPUs)
nohup python ml/train.py --epochs 35 --out ml/runs/main > ml/runs/main.log 2>&1 &

# 3. export ONNX (+ int8), verify vs PyTorch in onnxruntime, write app/public/model/
python ml/export.py --ckpt ml/runs/main/best.pt --quantize
node ml/ort_web_check.mjs ml/runs/main/parity     # same model in onnxruntime-web (WASM), as in the browser

# 4. demos -> app/public/demos/<sign>.json
python ml/make_demos.py --ckpt ml/runs/main/best.pt

# per-sign accuracy report -> ml/per_sign_accuracy.json
python ml/evaluate.py --ckpt ml/runs/main/best.pt
```

Kaggle auth: in this environment, a network proxy adds credentials for `www.kaggle.com`. Elsewhere,
add your Kaggle API token as a header, or download with the `kaggle` CLI. You must accept the competition rules first.

### Why the data step reads ranges of the bundle zip
The per-file endpoint (`.../data/download/asl-signs/<url-encoded path>`) works but returns HTTP 429
after a few dozen requests. `prepare_data.py` asks Kaggle once for the signed Google Cloud Storage URL of the whole
competition bundle (`download-all`, 40 GB zip). It reads the zip's central directory with HTTP range
requests, then fetches contiguous ~64 MB byte ranges (each holds ~150 parquet members) with 8 parallel
workers, entirely in memory. Each parquet is reduced right away to the stored landmark subset in float16.
Nothing raw is written to disk. All 94,477 sequences take about 6 minutes.

## Files
| file | purpose |
|---|---|
| `landmarks.py` | the 124-landmark subset kept: 40 lips, 17 face anchors, both hands, pose 0–24 |
| `prepare_data.py` | streaming download, conversion and sharding (`data/processed/`, gitignored) |
| `model.py` | in-graph preprocessing + the network (`SignModel.forward` takes raw `[T,543,3]`) |
| `data.py` | loading, participant split, augmentation, length-bucketed batching |
| `train.py` | training loop (AdamW, cosine, label smoothing, EMA weights) |
| `export.py` | ONNX export (opset 17, dynamic frame axis), int8 dynamic quantization, verification, writes `app/public/model/` |
| `ort_web_check.mjs` | runs the exported model in **onnxruntime-web** under Node and compares with PyTorch |
| `evaluate.py` | per-sign held-out accuracy and most common confusions |
| `make_demos.py` | picks one representative recording per sign and writes the demo JSON files |

## Model contract (what the app gets)
* Input `inputs`: float32 `[T, 543, 3]`, Kaggle landmark order (face 468, left hand 21, pose 33, right hand 21),
  normalized coordinates of the **un-mirrored** frame, NaN where a part is not detected. Any `T >= 1`.
* Output `outputs`: `[250]` logits, indices from `sign_to_prediction_index_map.json`.
* All preprocessing is inside the graph, so the browser only stacks frames:
  1. keep x,y of the 124 used landmarks (z is ignored; it is noisy across devices);
  2. if `T > 64`, resample to 64 frames with `idx_i = floor(i*(T-1)/63 + 0.5)` (this is the app's `resample()`);
  3. subtract the mean of all detected points in the clip, divide by their standard deviation;
  4. features per frame: normalized positions, frame-to-frame motion, and per-hand shape (each hand centred
     on its own mean and scaled by its own spread); missing points become 0.
* The app trims leading/trailing frames without hands before calling the model (`trimNoHandFrames`,
  default true). Training applies the same trim (`data.trim_no_hand`).
* Training mirrors 50% of the clips (x → 1−x, left/right hand slots swapped, symmetric lips/face/pose
  points swapped), so the model handles left- and right-hand-dominant signers, and does not fail completely
  if the app's left/right assignment is mirrored.

## Network
Per-frame features (580) → MLP embedding (dim 192) + learned positional embedding → 3 × [2 depthwise-
separable conv blocks (kernel 17, expand 2, BatchNorm, SiLU) + 1 pre-LN transformer block (4 heads, FFN 2×)]
→ LayerNorm → masked mean over time → dropout 0.3 → linear 250. About 2.0 M parameters.
Augmentations: temporal crop, speed change (0.7–1.4×), mirroring, affine (scale, rotation ±15°, shear,
shift), jitter, face/lips dropout, random hand-frame dropout.

## Validation
The split is grouped by participant: participants 16069, 37055 and 62590 (14,059 sequences) are never
trained on. Results are in `app/public/model/metadata.json`; per-sign accuracy is in
`ml/per_sign_accuracy.json`.

## Demo selection (`make_demos.py`)
Per sign, the candidates are clips with length 0.7–1.4× the class median, pose tracked in ≥95% of frames,
the dominant hand in ≥90% of frames (and the other hand in ≥80% for signs usually made with two hands).
Right-hand-dominant clips are preferred. Among the candidates we take the medoid: the smallest mean
distance to the others, using hand trajectories relative to the shoulders. Among the 15 clips closest to
the medoid, we keep the one the trained model classifies correctly with the highest probability.
Files hold the hands (x,y,z) and pose 0–24 (x,y), rounded to 3 decimals: 10–30 KB each.
`aspect` = 0.75 is an *estimate* of the source videos' width/height (the dataset doesn't record it).
It comes from face proportions: cheek-to-cheek ÷ forehead-to-chin is about 1.09 in normalized coordinates,
and real faces are about 0.8.
