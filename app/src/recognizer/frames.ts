import { LEFT_HAND_OFFSET, N_LANDMARKS, RIGHT_HAND_OFFSET } from '../config';

const FRAME_LEN = N_LANDMARKS * 3;

export function handPresent(f: Float32Array, offset: number): boolean {
  return !Number.isNaN(f[offset * 3]);
}

export function anyHand(f: Float32Array): boolean {
  return handPresent(f, LEFT_HAND_OFFSET) || handPresent(f, RIGHT_HAND_OFFSET);
}

/** Remove leading/trailing frames where no hand is visible. */
export function trimNoHand(frames: Float32Array[]): Float32Array[] {
  let s = 0;
  let e = frames.length - 1;
  while (s <= e && !anyHand(frames[s])) s++;
  while (e >= s && !anyHand(frames[e])) e--;
  return frames.slice(s, e + 1);
}

/** Uniformly pick `n` frames (nearest-neighbour) from the sequence. */
export function resample(frames: Float32Array[], n: number): Float32Array[] {
  if (frames.length === 0 || n <= 0) return [];
  if (frames.length === n) return frames;
  const out: Float32Array[] = [];
  for (let i = 0; i < n; i++) {
    const src = Math.min(frames.length - 1, Math.round((i * (frames.length - 1)) / Math.max(1, n - 1)));
    out.push(frames[src]);
  }
  return out;
}

/** Concatenate frames into one [T, 543, 3] buffer. */
export function stack(frames: Float32Array[], nanValue: number | null | undefined): Float32Array {
  const out = new Float32Array(frames.length * FRAME_LEN);
  frames.forEach((f, i) => out.set(f, i * FRAME_LEN));
  if (nanValue !== null && nanValue !== undefined) {
    for (let i = 0; i < out.length; i++) if (Number.isNaN(out[i])) out[i] = nanValue;
  }
  return out;
}

export function softmax(logits: ArrayLike<number>): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    out[i] = Math.exp(logits[i] - max);
    sum += out[i];
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum || 1;
  return out;
}
