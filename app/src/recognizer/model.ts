/**
 * Model-backed recognizer. Loads the classifier from public/model/ (see NOTES.md "Model contract").
 * Format is swappable via public/model/config.json: ONNX (onnxruntime-web) or TF.js graph model.
 * Both runtimes are dynamically imported so they only load when a model actually exists.
 */
import { CONFIG, N_LANDMARKS } from '../config';
import { resample, softmax, stack, trimNoHand } from './frames';
import type { Guess, ModelConfig, RecognizeOptions, Recognizer } from './types';

/** A backend runs one [T,543,3] sequence and returns the raw output vector (length = #classes). */
interface Backend {
  run(input: Float32Array, frames: number): Promise<Float32Array>;
}

async function fetchJson<T>(url: string): Promise<T | null> {
  try {
    const r = await fetch(url, { cache: 'no-cache' });
    if (!r.ok) return null;
    const text = await r.text();
    // dev servers answer unknown paths with index.html — reject anything that isn't JSON
    if (text.trimStart().startsWith('<')) return null;
    return JSON.parse(text) as T;
  } catch {
    return null;
  }
}

async function exists(url: string): Promise<boolean> {
  try {
    const r = await fetch(url, { method: 'HEAD', cache: 'no-cache' });
    if (!r.ok) return false;
    return !(r.headers.get('content-type') ?? '').includes('text/html');
  } catch {
    return false;
  }
}

async function onnxBackend(url: string, cfg: ModelConfig): Promise<Backend> {
  // 'onnxruntime-web/wasm' = CPU/WASM-only build (smallest .wasm, ~15 MB, ~4 MB gzipped).
  const ort = await import('onnxruntime-web/wasm');
  if (CONFIG.model.ortWasmBase) ort.env.wasm.wasmPaths = CONFIG.model.ortWasmBase;
  // GitHub Pages is not cross-origin isolated, so SharedArrayBuffer threads are unavailable.
  if (!self.crossOriginIsolated) ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(url, { executionProviders: ['wasm'] });
  const inputName = cfg.inputName ?? session.inputNames[0];
  const outputName = cfg.outputName ?? session.outputNames[0];
  return {
    async run(input, frames) {
      const dims = cfg.batchDim ? [1, frames, N_LANDMARKS, 3] : [frames, N_LANDMARKS, 3];
      const out = await session.run({ [inputName]: new ort.Tensor('float32', input, dims) });
      return Float32Array.from(out[outputName].data as Float32Array);
    },
  };
}

async function tfjsBackend(url: string, cfg: ModelConfig): Promise<Backend> {
  const tf = await import('@tensorflow/tfjs-core');
  await import('@tensorflow/tfjs-backend-webgl');
  const { loadGraphModel } = await import('@tensorflow/tfjs-converter');
  try {
    await tf.setBackend('webgl');
  } catch {
    /* fall back to whatever backend is available */
  }
  await tf.ready();
  const model = await loadGraphModel(url);
  return {
    async run(input, frames) {
      const shape = cfg.batchDim ? [1, frames, N_LANDMARKS, 3] : [frames, N_LANDMARKS, 3];
      const x = tf.tensor(input, shape, 'float32');
      try {
        const feed = cfg.inputName ? { [cfg.inputName]: x } : x;
        const res = await model.executeAsync(feed, cfg.outputName);
        const t = Array.isArray(res) ? res[0] : res;
        const data = (await t.data()) as Float32Array;
        tf.dispose(res);
        return Float32Array.from(data);
      } finally {
        x.dispose();
      }
    },
  };
}

export class ModelRecognizer implements Recognizer {
  readonly kind = 'model' as const;
  readonly approximate = false;
  readonly label: string;
  readonly signs: string[];
  private backend: Backend;
  private cfg: ModelConfig;

  private constructor(backend: Backend, signs: string[], cfg: ModelConfig, label: string) {
    this.backend = backend;
    this.signs = signs;
    this.cfg = cfg;
    this.label = label;
  }

  /** Returns null (never throws) if no usable model is present. */
  static async load(base = CONFIG.model.baseUrl): Promise<ModelRecognizer | null> {
    try {
      const cfg: ModelConfig = (await fetchJson<ModelConfig>(base + 'config.json')) ?? {};
      let format = cfg.format;
      let file = cfg.modelFile;
      if (!format) {
        if (file?.endsWith('.onnx') || (!file && (await exists(base + 'model.onnx')))) format = 'onnx';
        else if (file?.endsWith('.json') || (!file && (await exists(base + 'model.json')))) format = 'tfjs';
        else return null;
      }
      file ??= format === 'onnx' ? 'model.onnx' : 'model.json';
      const map = await fetchJson<Record<string, number>>(base + (cfg.labelsFile ?? 'sign_to_prediction_index_map.json'));
      if (!map) {
        console.warn('Model found but label map missing — using practice mode.');
        return null;
      }
      const signs: string[] = [];
      for (const [sign, idx] of Object.entries(map)) signs[idx] = sign;
      const backend = format === 'onnx' ? await onnxBackend(base + file, cfg) : await tfjsBackend(base + file, cfg);
      return new ModelRecognizer(backend, signs, cfg, `Sign model (${format}, ${signs.length} signs)`);
    } catch (err) {
      console.warn('Could not load sign model — using practice mode.', err);
      return null;
    }
  }

  async recognize(frames: Float32Array[], opts: RecognizeOptions = {}): Promise<Guess[]> {
    const cfg = this.cfg;
    let seq = cfg.trimNoHandFrames === false ? frames : trimNoHand(frames);
    if (seq.length === 0) return [];
    if (cfg.fixedFrames) seq = resample(seq, cfg.fixedFrames);
    else if (cfg.maxFrames && seq.length > cfg.maxFrames) seq = resample(seq, cfg.maxFrames);
    const input = stack(seq, cfg.nanValue);
    const raw = await this.backend.run(input, seq.length);
    const probs = cfg.outputIsProbabilities ? raw : softmax(raw);
    const idx = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]);
    return idx.slice(0, opts.topK ?? 5).map((i) => ({ sign: this.signs[i] ?? `#${i}`, score: probs[i] }));
  }
}
