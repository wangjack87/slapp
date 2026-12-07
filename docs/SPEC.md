# slapp (ASL Quest) — project spec (shared by all agents)

## Goal
A browser web app (laptop + webcam) that teaches everyday conversational American Sign Language (ASL)
as a **story adventure**: the learner travels through everyday scenes (meeting someone, café, family,
asking directions...). To move the story forward they must perform the right sign in front of the webcam;
the app checks it and gives feedback. Daily streaks, unlocks, gentle fun tone.

## Decisions already made by the user
- Language: ASL. Platform: web app for laptop webcam. Hosting: GitHub Pages (static site, no server).
- Sign checking: a model trained on Google's "Isolated Sign Language Recognition" Kaggle dataset
  (competition `asl-signs`, 250 signs, MediaPipe Holistic landmarks, CC BY 4.0). Model runs in-browser.
- Demos: animated skeleton/3D hands replaying real signers' landmark recordings from the dataset
  (no copied videos from other sites).

## Architecture
- Vite + TypeScript, no backend. All progress in localStorage. Must build to a static `dist/` for GitHub Pages
  (relative base path).
- Camera pipeline: `@mediapipe/tasks-vision` (HandLandmarker, PoseLandmarker, FaceLandmarker) in the browser.
  Output per frame MUST match the Kaggle dataset layout: 543 landmarks in this order:
  face (468), left_hand (21), pose (33), right_hand (21); each (x, y, z), normalized image coords,
  NaN when a part is not detected. Note: the dataset's "left/right hand" follow MediaPipe Holistic labels
  on a non-mirrored image — handle mirroring carefully and document it.
- Recognizer interface (src/recognizer/): `recognize(frames: Float32Array[]) => {sign: string, score: number}[]`.
  Two implementations: (1) `tfjs`/`onnxruntime-web` model loaded from `public/model/` (produced later by the ML
  agent), (2) a rule-based fallback used until the model exists.
- Sign demo data: `public/demos/<sign>.json` — compact landmark sequences (hands + pose upper body) for each sign,
  produced by the ML/data agent from the dataset. The app renders them as an animated skeleton (canvas or three.js).
- Content: `src/content/` JSON — scenes, dialogue lines, which sign each step requires. Vocabulary must come
  ONLY from the dataset's 250-sign list (`sign_to_prediction_index_map.json`), which will be placed in
  `data/sign_to_prediction_index_map.json` once downloaded.

## Directory layout
- `app/` web app (Vite project)
- `ml/` Python training + export scripts
- `docs/` specs and notes
