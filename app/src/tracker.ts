/**
 * Owns the webcam + MediaPipe pipeline, runs the per-frame loop (overlay drawing) and records
 * landmark sequences for the recognizer.
 */
import { Camera } from './camera/camera';
import { LandmarkPipeline, type LandmarkFrame } from './camera/landmarks';
import { drawOverlay } from './camera/overlay';
import { CONFIG } from './config';

export type TrackerStatus = 'off' | 'starting' | 'loading-models' | 'ready' | 'error';

export class Tracker {
  readonly camera: Camera;
  readonly pipeline = new LandmarkPipeline();
  readonly video: HTMLVideoElement;
  readonly overlay: HTMLCanvasElement;
  status: TrackerStatus = 'off';
  statusMessage = '';
  /** Latest frame, for "are your hands visible?" UI hints. */
  last: LandmarkFrame | null = null;
  onStatus?: () => void;
  onFrame?: (f: LandmarkFrame | null) => void;

  private recording: Float32Array[] | null = null;
  private loopActive = false;
  private modelsPromise: Promise<void> | null = null;

  constructor() {
    this.video = document.createElement('video');
    this.video.className = 'cam-video';
    this.video.setAttribute('aria-label', 'Your webcam (mirrored)');
    this.overlay = document.createElement('canvas');
    this.overlay.className = 'cam-overlay';
    this.overlay.setAttribute('aria-hidden', 'true');
    this.camera = new Camera(this.video);
  }

  private set(status: TrackerStatus, msg = '') {
    this.status = status;
    this.statusMessage = msg;
    this.onStatus?.();
  }

  get isRecording(): boolean {
    return this.recording !== null;
  }

  async start(deviceId?: string | null): Promise<void> {
    if (this.status === 'starting' || this.status === 'loading-models') return;
    this.set('starting', 'Asking for camera access…');
    try {
      await this.camera.start(deviceId ?? undefined);
    } catch (err) {
      this.set('error', cameraErrorMessage(err));
      return;
    }
    if (!this.pipeline.ready) {
      this.set('loading-models', 'Loading hand tracking…');
      this.modelsPromise ??= this.pipeline.init((m) => this.set('loading-models', m));
      try {
        await this.modelsPromise;
      } catch (err) {
        this.modelsPromise = null;
        console.error(err);
        this.set('error', 'Could not load the hand-tracking models (are you offline?). You can still continue with "I signed it".');
        return;
      }
    }
    this.set('ready');
    this.startLoop();
  }

  stop(): void {
    this.camera.stop();
    this.loopActive = false;
    this.set('off');
  }

  private startLoop() {
    if (this.loopActive) return;
    this.loopActive = true;
    const v = this.video as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: () => void) => number;
    };
    const step = () => {
      if (!this.loopActive) return;
      if (this.camera.running && this.pipeline.ready) {
        const withFace = !CONFIG.mediapipe.faceOnlyWhileRecording || this.isRecording;
        let f: LandmarkFrame | null = null;
        try {
          f = this.pipeline.detect(this.video, withFace);
        } catch (err) {
          console.warn('detect failed', err);
        }
        this.last = f;
        if (f && this.recording && this.recording.length < CONFIG.capture.maxFrames) this.recording.push(f.data);
        drawOverlay(this.overlay, this.video, f);
        this.onFrame?.(f);
      }
      if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(step);
      else requestAnimationFrame(step);
    };
    step();
  }

  /** Start collecting frames; returns a function that stops and returns them. */
  beginRecording(): () => Float32Array[] {
    this.recording = [];
    return () => {
      const out = this.recording ?? [];
      this.recording = null;
      return out;
    };
  }
}

function cameraErrorMessage(err: unknown): string {
  const name = (err as { name?: string })?.name ?? '';
  if (name === 'NotAllowedError') return 'Camera permission was denied. Allow camera access in your browser, then try again.';
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'No camera found. Plug one in or pick another in Settings.';
  if (name === 'NotReadableError') return 'The camera is busy in another app. Close it there and try again.';
  return `Could not start the camera${err instanceof Error ? `: ${err.message}` : ''}.`;
}

export const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
