/**
 * Demo file format — `public/demos/<sign>.json` (documented in app/NOTES.md).
 *
 * {
 *   "sign": "hello",            // dataset sign name (optional, informational)
 *   "fps": 30,                  // playback frame rate of `frames`
 *   "aspect": 1.0,              // optional source width/height (x and y are normalized separately)
 *   "layout": "lh21-rh21-pose25", // optional, the only layout currently defined
 *   "source": "...",            // optional attribution string (dataset is CC BY 4.0)
 *   "frames": [                 // T frames
 *     [ [x,y,z] | null, ... ]   // exactly 67 points per frame:
 *   ]                           //   0..20  left hand (signer's left, Holistic convention)
 * }                             //   21..41 right hand
 *                               //   42..66 pose landmarks 0..24 (BlazePose upper body)
 *
 * Coordinates are the dataset's normalized image coords of the UN-mirrored video.
 * A point may be null (or [x,y] without z). A missing hand is 21 nulls.
 */
export const DEMO_LAYOUT = 'lh21-rh21-pose25';
export const DEMO_POINTS = 67;
export const DEMO_LH = 0;
export const DEMO_RH = 21;
export const DEMO_POSE = 42;
export const DEMO_POSE_COUNT = 25;

export type DemoPoint = [number, number] | [number, number, number] | null;

export interface DemoFile {
  sign?: string;
  fps: number;
  aspect?: number;
  layout?: string;
  source?: string;
  frames: DemoPoint[][];
}

export function isDemoFile(x: unknown): x is DemoFile {
  const d = x as DemoFile;
  return !!d && typeof d.fps === 'number' && Array.isArray(d.frames) && d.frames.length > 0;
}
