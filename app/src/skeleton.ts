/** Shared skeleton topology + canvas drawing used by the live overlay and the demo player. */
export type Pt = { x: number; y: number; z?: number } | null;

export const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

/** Upper-body subset of BlazePose connections (indices 0..24). */
export const POSE_UPPER_CONNECTIONS: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [15, 17], [15, 19], [15, 21], [17, 19],
  [16, 18], [16, 20], [16, 22], [18, 20],
  [9, 10], // mouth
];
export const FINGERTIPS = [4, 8, 12, 16, 20];

export interface DrawStyle {
  color: string;
  joint: string;
  lineWidth: number;
  radius: number;
}

export function drawConnections(
  ctx: CanvasRenderingContext2D,
  pts: Pt[],
  conns: [number, number][],
  map: (p: { x: number; y: number }) => [number, number],
  style: DrawStyle,
  joints = true,
): void {
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = style.color;
  ctx.lineWidth = style.lineWidth;
  ctx.beginPath();
  for (const [a, b] of conns) {
    const pa = pts[a];
    const pb = pts[b];
    if (!pa || !pb || !isFinite(pa.x) || !isFinite(pb.x)) continue;
    const [ax, ay] = map(pa);
    const [bx, by] = map(pb);
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
  }
  ctx.stroke();
  if (!joints) return;
  ctx.fillStyle = style.joint;
  const used = new Set(conns.flat());
  for (const i of used) {
    const p = pts[i];
    if (!p || !isFinite(p.x)) continue;
    const [x, y] = map(p);
    ctx.beginPath();
    ctx.arc(x, y, FINGERTIPS.includes(i) && conns === HAND_CONNECTIONS ? style.radius * 1.4 : style.radius, 0, Math.PI * 2);
    ctx.fill();
  }
}

/** Colours: signer's LEFT hand = teal, RIGHT hand = coral (same in overlay and demos). */
export const LEFT_STYLE: DrawStyle = { color: '#14b8a6', joint: '#0f766e', lineWidth: 4, radius: 4 };
export const RIGHT_STYLE: DrawStyle = { color: '#fb7185', joint: '#be123c', lineWidth: 4, radius: 4 };
export const POSE_STYLE: DrawStyle = { color: 'rgba(99,102,241,0.75)', joint: '#4f46e5', lineWidth: 6, radius: 4 };
