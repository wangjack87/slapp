/**
 * Central place for every runtime URL / tunable the app uses.
 * MediaPipe wasm + models are fetched from public CDNs at runtime by the player's browser.
 */

export const CONFIG = {
  mediapipe: {
    /** Folder containing vision_wasm_internal.{js,wasm} (FilesetResolver.forVisionTasks). */
    wasmBase: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm',
    handModel:
      'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
    poseModel:
      'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
    faceModel:
      'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
    /** 'GPU' is much faster on laptops; we automatically fall back to CPU if GPU init fails. */
    delegate: 'GPU' as 'GPU' | 'CPU',
    /**
     * Only used if pose is not detected (we normally assign hands to the left/right slot by
     * matching them to the pose wrists). If true, the HandLandmarker's handedness label is
     * swapped before use. tasks-vision >= 0.10 documents that labels already refer to the
     * subject's hands on an un-mirrored image, so the default is false.
     */
    swapHandednessLabels: false,
    /** Run FaceLandmarker only while recording (it is the most expensive model). */
    faceOnlyWhileRecording: true,
  },
  model: {
    /** Folder (relative to the site root) holding the trained sign classifier. */
    baseUrl: `${import.meta.env.BASE_URL}model/`,
    /**
     * Where onnxruntime-web fetches its .wasm. null = the copy Vite bundles into dist/assets
     * (same-origin, works offline). Set e.g. 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'
     * to use a CDN instead.
     */
    ortWasmBase: null as string | null,
  },
  demos: {
    baseUrl: `${import.meta.env.BASE_URL}demos/`,
  },
  capture: {
    defaultCountdownSec: 3,
    defaultRecordSec: 2,
    /** Hard cap on frames handed to the recognizer. */
    maxFrames: 150,
  },
  game: {
    xpPerSign: 10,
    xpFirstTryBonus: 5,
    xpSceneComplete: 25,
    defaultDailyGoal: 5,
  },
} as const;

/** Number of landmarks per frame in the Kaggle asl-signs layout. */
export const N_LANDMARKS = 543;
export const FACE_OFFSET = 0; // 468
export const LEFT_HAND_OFFSET = 468; // 21
export const POSE_OFFSET = 489; // 33
export const RIGHT_HAND_OFFSET = 522; // 21
