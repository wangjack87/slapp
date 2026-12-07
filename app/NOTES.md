# slapp app — technical notes (contracts with the ML / content agents)

## 1. Landmark frames (camera → recognizer)

`src/camera/landmarks.ts` runs MediaPipe Tasks **HandLandmarker** (2 hands), **PoseLandmarker**
(lite) and **FaceLandmarker** in `VIDEO` mode on every new webcam frame and produces one
`Float32Array(543 * 3)` per frame, laid out exactly like a row-group of the Kaggle `asl-signs` parquet:

| landmarks | rows      | source                                   |
|-----------|-----------|------------------------------------------|
| face      | 0..467    | FaceLandmarker (first 468 of its 478 points; iris points dropped) |
| left_hand | 468..488  | HandLandmarker, hand assigned to the signer's LEFT  |
| pose      | 489..521  | PoseLandmarker (33 BlazePose points)     |
| right_hand| 522..542  | HandLandmarker, hand assigned to the signer's RIGHT |

Each landmark is `(x, y, z)` in MediaPipe normalized image coordinates; a part that was not
detected is all `NaN` (exactly like the dataset).
Flat index of landmark `i`, coord `c`: `data[i*3 + c]`.

To save CPU, FaceLandmarker only runs while a sign is being recorded
(`CONFIG.mediapipe.faceOnlyWhileRecording`); outside recording the face rows are NaN (only the overlay uses those frames).

### Handedness & mirroring (important)
* The dataset was produced with MediaPipe **Holistic** on **un-mirrored** videos. Holistic's
  `left_hand_landmarks` is the signer's own (anatomical) left hand — it is derived from the pose's left
  wrist. In an un-mirrored image the signer's left hand appears on the image's *right* side (larger x).
* We do the same: the **raw, un-mirrored** `<video>` frame is fed to MediaPipe, so every x coordinate
  is in un-mirrored image space (no `1 - x` flip anywhere).
* Assigning detected hands to the left/right slots: **primary rule** — match each hand's wrist
  (hand landmark 0) to the pose's left wrist (pose 15) and right wrist (pose 16), choosing the
  assignment with the smaller total distance. Pose left/right is subject-relative, which reproduces
  Holistic's convention without trusting HandLandmarker's handedness classifier.
  **Fallback** (no usable pose): HandLandmarker's `handedness` label. tasks-vision documents it as
  subject-relative on un-mirrored input; if a future version flips it, set
  `CONFIG.mediapipe.swapHandednessLabels = true` in `src/config.ts`.
* The on-screen preview (video + skeleton overlay canvas) is mirrored only with CSS
  `transform: scaleX(-1)` so the player sees a natural "mirror". Overlay drawing happens in raw
  coordinates under that same transform.
* Colours: signer's **left = teal**, **right = coral** in both the live overlay and demos.

All CDN URLs (MediaPipe wasm + `.task` models) live in `src/config.ts`.

## 2. Recognizer / model contract (`src/recognizer/`)

```ts
recognize(frames: Float32Array[], opts?: { target?: string; topK?: number }): Promise<{ sign: string; score: number }[]>
```
Sorted by score, descending. `target` is only used by the rule-based fallback.

`loadRecognizer()` tries `ModelRecognizer.load()` and falls back to `RuleRecognizer`
(UI shows the "Practice mode — checking is approximate" badge).

### What the ML agent puts in `app/public/model/`
* `sign_to_prediction_index_map.json` — `{"sign": index}` (the Kaggle file, 250 entries). **Required.**
* the model, either
  * `model.onnx` (onnxruntime-web, WASM backend), or
  * `model.json` + weight shards (TF.js **graph** model, WebGL backend)
* optional `config.json` (all fields optional; see `ModelConfig` in `src/recognizer/types.ts`):

```json
{
  "format": "onnx",              // or "tfjs"; if omitted we probe model.onnx then model.json
  "modelFile": "model.onnx",
  "labelsFile": "sign_to_prediction_index_map.json",
  "inputName": "inputs",         // default: first graph input
  "outputName": "outputs",       // default: first graph output
  "batchDim": false,             // true => feed [1, T, 543, 3]
  "maxFrames": null,             // uniformly subsample longer clips to this many frames
  "fixedFrames": null,           // resample to exactly N frames (fixed-shape models)
  "nanValue": null,              // replace NaN with this before inference (null = pass NaN through)
  "outputIsProbabilities": false,// false => we apply softmax to logits
  "trimNoHandFrames": true       // drop leading/trailing frames with no hand
}
```

Default input: **float32 `[T, 543, 3]`**, T = number of captured frames (≈ 30 fps × recording
length; 1–3 s, capped at 150), raw landmarks with NaN for missing parts — i.e. exactly the Kaggle
competition's TFLite input. Preprocessing/normalisation must live **inside** the exported graph.
Output: 250 logits (or probabilities) indexed by the label map. Shape `[250]` or `[1, 250]` both work (we read the flat data).

Verdicts (`judge()` in `src/recognizer/index.ts`): correct = target is top-1 and prob ≥ threshold
(threshold = 0.1 + 0.5 × strictness setting, default 0.35); close = target in top-3 or
prob ≥ threshold/2; otherwise retry; no frames with hands ⇒ "I couldn't see your hands".

Tested: the ONNX path with a dummy 250-class model (dev + production build). The TF.js path is
implemented but not yet exercised with a real file.

## 3. Demo file format — `app/public/demos/<sign>.json`

One file per dataset sign name (same spelling as the label map, e.g. `thankyou.json`, `TV.json`).

```jsonc
{
  "sign": "hello",              // optional, informational
  "fps": 30,                    // required, playback rate of `frames`
  "aspect": 1.0,                // optional source width/height; x is multiplied by this when drawing (default 1)
  "layout": "lh21-rh21-pose25", // optional, the only layout defined so far
  "source": "Google ISLR (asl-signs), participant 12345, CC BY 4.0", // optional attribution
  "frames": [                   // required, T >= 1
    [ [x, y, z], ... ]          // exactly 67 points per frame
  ]
}
```

Point order inside each frame:

| index  | content                                                   |
|--------|-----------------------------------------------------------|
| 0..20  | left_hand landmarks 0..20 (signer's left, as in the dataset) |
| 21..41 | right_hand landmarks 0..20                                |
| 42..66 | pose landmarks 0..24 (BlazePose: face points, shoulders 11/12, elbows 13/14, wrists 15/16, hand points 17..22, hips 23/24) |

* Coordinates are copied straight from the dataset (normalized, **un-mirrored** image coords).
  Points may be `[x, y]` (z optional). A missing point is `null`; a missing hand is 21 `null`s.
* Round to 3–4 decimals to keep files small (~10–40 KB per sign).
* The player auto-fits the view to the hands + upper body, hides hand dropouts of ≤ 4 frames,
  shows it un-mirrored by default (like watching a person facing you) with a "Mirror" toggle,
  plus play/pause, slow-motion (1×/0.5×/0.25×) and loop.
* `public/demos/hello.json` is a **procedurally generated placeholder** (not real data) — replace it.

## 4. Content
Schema: `src/content/SCHEMA.md`. The build picks `src/content/scenes.json` if present, else
`src/content/scenes.placeholder.json`.

## 5. Progress (localStorage key `slapp.progress.v1`)
XP (10 per sign, +5 first try, +25 first scene completion; level every 100 XP), completed scenes
(scene N+1 unlocks when N is done), current step per scene, per-sign attempt stats, daily streak
(days in a row with ≥ 1 successful sign), daily goal counter, settings (camera, strictness, daily goal,
countdown, record length, demo mirroring).
