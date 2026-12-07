import { LEFT_HAND_OFFSET, POSE_OFFSET, RIGHT_HAND_OFFSET } from '../config';
import { handPresent } from './frames';
import type { Guess, RecognizeOptions, Recognizer } from './types';

/**
 * Lenient "practice mode" checker used until a trained model is available.
 * It cannot tell signs apart: it only checks that hands were visible, raised and moving.
 */
export class RuleRecognizer implements Recognizer {
  readonly kind = 'rules' as const;
  readonly label = 'Practice mode — checking is approximate';
  readonly approximate = true;
  readonly signs: string[] = [];

  async recognize(frames: Float32Array[], opts: RecognizeOptions = {}): Promise<Guess[]> {
    const target = opts.target ?? 'something';
    if (frames.length === 0) return [];
    const s = scoreActivity(frames);
    if (s < 0) return []; // no hands seen
    return [{ sign: target, score: s }];
  }
}

/** 0..1 score: how much did it look like someone signing? -1 = hands (almost) never visible. */
export function scoreActivity(frames: Float32Array[]): number {
  let present = 0;
  let raised = 0;
  let motion = 0;
  let prev: [number, number] | null = null;
  for (const f of frames) {
    const off = handPresent(f, RIGHT_HAND_OFFSET)
      ? RIGHT_HAND_OFFSET
      : handPresent(f, LEFT_HAND_OFFSET)
        ? LEFT_HAND_OFFSET
        : -1;
    if (off < 0) {
      prev = null;
      continue;
    }
    present++;
    // centroid of the hand (wrist + MCPs) — less jittery than a single point
    let x = 0;
    let y = 0;
    for (const i of [0, 5, 9, 13, 17]) {
      x += f[(off + i) * 3];
      y += f[(off + i) * 3 + 1];
    }
    x /= 5;
    y /= 5;
    // "raised": above the hips (pose 23/24) if pose is known, else upper 85% of the image
    const hipY = Math.min(f[(POSE_OFFSET + 23) * 3 + 1], f[(POSE_OFFSET + 24) * 3 + 1]);
    if (y < (Number.isFinite(hipY) ? hipY : 0.85)) raised++;
    if (prev) motion += Math.hypot(x - prev[0], y - prev[1]);
    prev = [x, y];
  }
  const n = frames.length;
  const presence = present / n;
  if (presence < 0.15) return -1;
  const raisedFrac = raised / Math.max(1, present);
  // a hand moving ~10% of the frame width in total is plenty for a lenient check;
  // a hand held still in a handshape also counts a bit (many signs are static).
  const movement = Math.min(1, motion / 0.1);
  const score = 0.45 * Math.min(1, presence / 0.6) + 0.25 * raisedFrac + 0.3 * Math.max(0.4, movement);
  return Math.max(0, Math.min(1, score));
}
