import { CONFIG } from '../config';
import {
  HAND_CONNECTIONS,
  LEFT_STYLE,
  POSE_STYLE,
  POSE_UPPER_CONNECTIONS,
  RIGHT_STYLE,
  drawConnections,
  type Pt,
} from '../skeleton';
import { DEMO_LH, DEMO_POSE, DEMO_POSE_COUNT, DEMO_RH, isDemoFile, type DemoFile, type DemoPoint } from './format';

const cache = new Map<string, Promise<DemoFile | null>>();

export function loadDemo(sign: string): Promise<DemoFile | null> {
  let p = cache.get(sign);
  if (!p) {
    p = fetch(`${CONFIG.demos.baseUrl}${encodeURIComponent(sign)}.json`)
      .then(async (r) => {
        if (!r.ok) return null;
        const text = await r.text();
        if (text.trimStart().startsWith('<')) return null;
        const d = JSON.parse(text);
        return isDemoFile(d) ? d : null;
      })
      .catch(() => null);
    cache.set(sign, p);
  }
  return p;
}

type Frame = { lh: Pt[] | null; rh: Pt[] | null; pose: Pt[] | null };

function toPts(arr: DemoPoint[], start: number, n: number): Pt[] | null {
  const out: Pt[] = [];
  let any = false;
  for (let i = 0; i < n; i++) {
    const p = arr[start + i];
    if (p && Number.isFinite(p[0]) && Number.isFinite(p[1])) {
      out.push({ x: p[0], y: p[1], z: p[2] ?? 0 });
      any = true;
    } else out.push(null);
  }
  return any ? out : null;
}

/** Animated skeleton renderer for demo files. */
export class DemoPlayer {
  private canvas: HTMLCanvasElement;
  private frames: Frame[] = [];
  private fps = 30;
  private aspect = 1;
  private bbox = { x0: 0, y0: 0, x1: 1, y1: 1 };
  private raf = 0;
  private pos = 0; // fractional frame index
  private last = 0;
  playing = false;
  speed = 1;
  loop = true;
  mirror = false;
  onState?: () => void;
  private message = '';

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  get loaded(): boolean {
    return this.frames.length > 0;
  }

  async load(sign: string): Promise<boolean> {
    this.stop();
    this.frames = [];
    this.message = 'Loading demo…';
    this.draw();
    const demo = await loadDemo(sign);
    if (!demo) {
      this.message = 'No demo recording for this sign yet';
      this.draw();
      this.onState?.();
      return false;
    }
    this.setDemo(demo);
    return true;
  }

  setDemo(demo: DemoFile): void {
    this.fps = demo.fps > 0 ? demo.fps : 30;
    this.aspect = demo.aspect && demo.aspect > 0 ? demo.aspect : 1;
    // Hold the last known hand for a few frames to hide tracking dropouts.
    let lastL: Pt[] | null = null;
    let lastR: Pt[] | null = null;
    let missL = 0;
    let missR = 0;
    this.frames = demo.frames.map((f) => {
      let lh = toPts(f, DEMO_LH, 21);
      let rh = toPts(f, DEMO_RH, 21);
      if (lh) (lastL = lh), (missL = 0);
      else if (lastL && ++missL <= 4) lh = lastL;
      if (rh) (lastR = rh), (missR = 0);
      else if (lastR && ++missR <= 4) rh = lastR;
      return { lh, rh, pose: toPts(f, DEMO_POSE, DEMO_POSE_COUNT) };
    });
    // Fit view to the hands + shoulders/head over the whole clip.
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    const add = (p: Pt) => {
      if (!p) return;
      x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x);
      y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y);
    };
    for (const fr of this.frames) {
      fr.lh?.forEach(add);
      fr.rh?.forEach(add);
      fr.pose?.slice(0, 17).forEach(add);
    }
    if (!Number.isFinite(x0)) ({ x0, y0, x1, y1 } = { x0: 0, y0: 0, x1: 1, y1: 1 });
    this.bbox = { x0, y0, x1, y1 };
    this.message = '';
    this.pos = 0;
    this.draw();
    this.onState?.();
  }

  play(): void {
    if (!this.loaded) return;
    if (this.pos >= this.frames.length - 1) this.pos = 0;
    this.playing = true;
    this.last = performance.now();
    cancelAnimationFrame(this.raf);
    this.raf = requestAnimationFrame(this.tick);
    this.onState?.();
  }

  pause(): void {
    this.playing = false;
    cancelAnimationFrame(this.raf);
    this.onState?.();
  }

  stop(): void {
    this.pause();
    this.pos = 0;
  }

  toggle(): void {
    if (this.playing) this.pause();
    else this.play();
  }

  private tick = (now: number) => {
    const dt = Math.max(0, Math.min(0.25, (now - this.last) / 1000));
    this.last = now;
    this.pos += dt * this.fps * this.speed;
    if (this.pos >= this.frames.length) {
      if (this.loop) this.pos = this.pos % this.frames.length;
      else {
        this.pos = this.frames.length - 1;
        this.draw();
        this.pause();
        return;
      }
    }
    this.draw();
    if (this.playing) this.raf = requestAnimationFrame(this.tick);
  };

  draw(): void {
    const c = this.canvas;
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.max(1, Math.round(c.clientWidth * dpr));
    const ch = Math.max(1, Math.round(c.clientHeight * dpr));
    if (c.width !== cw || c.height !== ch) {
      c.width = cw;
      c.height = ch;
    }
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, cw, ch);
    if (!this.loaded) {
      ctx.fillStyle = '#64748b';
      ctx.font = `${14 * dpr}px system-ui, sans-serif`;
      ctx.textAlign = 'center';
      ctx.fillText(this.message, cw / 2, ch / 2);
      return;
    }
    const fr = this.frames[Math.max(0, Math.min(this.frames.length - 1, Math.floor(this.pos)))];
    const { x0, y0, x1, y1 } = this.bbox;
    // work in "aspect-corrected" units so hands are not squashed
    const bw = (x1 - x0) * this.aspect;
    const bh = y1 - y0;
    const pad = 0.12;
    const scale = Math.min(cw / (bw * (1 + 2 * pad) || 1), ch / (bh * (1 + 2 * pad) || 1));
    const ox = (cw - bw * scale) / 2;
    const oy = (ch - bh * scale) / 2;
    const map = (p: { x: number; y: number }): [number, number] => {
      let u = (p.x - x0) * this.aspect * scale;
      if (this.mirror) u = bw * scale - u;
      return [ox + u, oy + (p.y - y0) * scale];
    };
    const lw = Math.max(2, 3 * dpr);
    if (fr.pose) {
      drawConnections(ctx, fr.pose, POSE_UPPER_CONNECTIONS, map, { ...POSE_STYLE, lineWidth: lw * 2.2, radius: lw }, false);
      // head: circle around nose/ears
      const nose = fr.pose[0];
      const le = fr.pose[7];
      const re = fr.pose[8];
      if (nose && le && re) {
        const [nx, ny] = map(nose);
        const [ax] = map(le);
        const [bx] = map(re);
        ctx.strokeStyle = POSE_STYLE.color;
        ctx.lineWidth = lw * 1.5;
        ctx.beginPath();
        ctx.arc(nx, ny, Math.max(10, Math.abs(ax - bx) * 0.75), 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    if (fr.lh) drawConnections(ctx, fr.lh, HAND_CONNECTIONS, map, { ...LEFT_STYLE, lineWidth: lw, radius: lw * 0.75 });
    if (fr.rh) drawConnections(ctx, fr.rh, HAND_CONNECTIONS, map, { ...RIGHT_STYLE, lineWidth: lw, radius: lw * 0.75 });
  }
}
