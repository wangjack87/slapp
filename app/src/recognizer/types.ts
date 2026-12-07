/** One guess from a recognizer. `score` is in [0, 1] (softmax probability for the model). */
export interface Guess {
  sign: string;
  score: number;
}

export interface RecognizeOptions {
  /**
   * The sign the player is supposed to perform. The real model ignores it; the rule-based
   * fallback needs it (it cannot tell signs apart, only "did you sign something?").
   */
  target?: string;
  /** How many guesses to return (default 5). */
  topK?: number;
}

/**
 * Contract (see docs/SPEC.md): frames are Float32Array(543*3) each, Kaggle asl-signs order
 * face(468) left_hand(21) pose(33) right_hand(21), (x,y,z) normalized, NaN = not detected.
 * Returns guesses sorted by descending score.
 */
export interface Recognizer {
  readonly kind: 'model' | 'rules';
  /** Human-readable description for the UI. */
  readonly label: string;
  /** True when checking is approximate (rule-based practice mode). */
  readonly approximate: boolean;
  /** All sign names the recognizer knows (empty for the rule-based one). */
  readonly signs: string[];
  recognize(frames: Float32Array[], opts?: RecognizeOptions): Promise<Guess[]>;
}

/**
 * Shape of `public/model/config.json` (optional; written by the ML agent).
 * Every field is optional — sensible defaults are applied, and if config.json is absent the app
 * probes for `model.onnx` and then `model.json` (TF.js graph model).
 */
export interface ModelConfig {
  /** 'onnx' (onnxruntime-web) or 'tfjs' (TF.js graph model). */
  format?: 'onnx' | 'tfjs';
  /** File name relative to public/model/ — default model.onnx / model.json. */
  modelFile?: string;
  /** Default sign_to_prediction_index_map.json ({"sign": index}). */
  labelsFile?: string;
  /** ONNX/TF.js input + output names; default = first input / first output. */
  inputName?: string;
  outputName?: string;
  /** If true, input is fed as [1, T, 543, 3] instead of [T, 543, 3]. Default false. */
  batchDim?: boolean;
  /** If set, the sequence is uniformly resampled down to at most this many frames. */
  maxFrames?: number;
  /** If set, the sequence is resampled/padded to exactly this many frames (fixed-shape models). */
  fixedFrames?: number;
  /** Replace NaN with this value before inference (default: keep NaN, model handles it). */
  nanValue?: number | null;
  /** True if the output is already probabilities (skip softmax). Default false (= logits). */
  outputIsProbabilities?: boolean;
  /** Drop leading/trailing frames with no hand detected before inference. Default true. */
  trimNoHandFrames?: boolean;
}
