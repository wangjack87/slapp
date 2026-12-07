import type { LandmarkFrame } from './landmarks';
import {
  HAND_CONNECTIONS,
  LEFT_STYLE,
  POSE_STYLE,
  POSE_UPPER_CONNECTIONS,
  RIGHT_STYLE,
  drawConnections,
} from '../skeleton';

/**
 * Draw the live skeleton. The canvas sits on top of the <video>; both are mirrored with CSS
 * (`transform: scaleX(-1)`) so we can draw in raw, un-mirrored image coordinates here.
 */
export function drawOverlay(canvas: HTMLCanvasElement, video: HTMLVideoElement, frame: LandmarkFrame | null): void {
  const w = video.videoWidth || 640;
  const h = video.videoHeight || 480;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, w, h);
  if (!frame) return;
  const map = (p: { x: number; y: number }): [number, number] => [p.x * w, p.y * h];
  if (frame.pose) drawConnections(ctx, frame.pose, POSE_UPPER_CONNECTIONS, map, { ...POSE_STYLE, lineWidth: 3, radius: 2 }, false);
  if (frame.leftHand) drawConnections(ctx, frame.leftHand, HAND_CONNECTIONS, map, LEFT_STYLE);
  if (frame.rightHand) drawConnections(ctx, frame.rightHand, HAND_CONNECTIONS, map, RIGHT_STYLE);
}
