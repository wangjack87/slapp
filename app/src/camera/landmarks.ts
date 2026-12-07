/**
 * MediaPipe Tasks (Hand + Pose + Face landmarkers) -> one Float32Array(543*3) per frame,
 * in the Kaggle "asl-signs" order: face(468), left_hand(21), pose(33), right_hand(21).
 *
 * IMPORTANT (see NOTES.md): we feed the *un-mirrored* camera image to MediaPipe, exactly like the
 * dataset was produced. "left_hand" means the signer's own left hand (MediaPipe Holistic convention).
 * The on-screen preview is mirrored purely with CSS / canvas transforms.
 */
import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import {
  CONFIG,
  FACE_OFFSET,
  LEFT_HAND_OFFSET,
  N_LANDMARKS,
  POSE_OFFSET,
  RIGHT_HAND_OFFSET,
} from '../config';

export interface LandmarkFrame {
  /** 543*3 floats, NaN when a part was not detected. */
  data: Float32Array;
  /** performance.now() timestamp (ms). */
  t: number;
  /** Convenience views for drawing (null if not detected). */
  leftHand: NormalizedLandmark[] | null;
  rightHand: NormalizedLandmark[] | null;
  pose: NormalizedLandmark[] | null;
  hasFace: boolean;
}

const POSE_LEFT_WRIST = 15;
const POSE_RIGHT_WRIST = 16;

export class LandmarkPipeline {
  private hand: HandLandmarker | null = null;
  private pose: PoseLandmarker | null = null;
  private face: FaceLandmarker | null = null;
  private lastTs = -1;
  ready = false;
  delegateUsed: 'GPU' | 'CPU' = CONFIG.mediapipe.delegate;

  async init(onProgress?: (msg: string) => void): Promise<void> {
    onProgress?.('Loading MediaPipe runtime…');
    const fileset = await FilesetResolver.forVisionTasks(CONFIG.mediapipe.wasmBase);
    const make = async (delegate: 'GPU' | 'CPU') => {
      onProgress?.('Loading hand tracker…');
      this.hand = await HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: CONFIG.mediapipe.handModel, delegate },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      onProgress?.('Loading body tracker…');
      this.pose = await PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: CONFIG.mediapipe.poseModel, delegate },
        runningMode: 'VIDEO',
        numPoses: 1,
      });
      onProgress?.('Loading face tracker…');
      this.face = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: CONFIG.mediapipe.faceModel, delegate },
        runningMode: 'VIDEO',
        numFaces: 1,
      });
    };
    try {
      await make(CONFIG.mediapipe.delegate);
    } catch (err) {
      if (CONFIG.mediapipe.delegate === 'CPU') throw err;
      console.warn('MediaPipe GPU delegate failed, retrying on CPU', err);
      this.close();
      this.delegateUsed = 'CPU';
      await make('CPU');
    }
    this.ready = true;
  }

  close(): void {
    this.hand?.close();
    this.pose?.close();
    this.face?.close();
    this.hand = this.pose = this.face = null;
    this.ready = false;
  }

  /** Run all detectors on the current video frame. */
  detect(video: HTMLVideoElement, withFace: boolean): LandmarkFrame | null {
    if (!this.hand || !this.pose || !this.face || video.readyState < 2) return null;
    let ts = performance.now();
    if (ts <= this.lastTs) ts = this.lastTs + 1; // MediaPipe requires strictly increasing timestamps
    this.lastTs = ts;

    const data = new Float32Array(N_LANDMARKS * 3).fill(NaN);

    const poseRes = this.pose.detectForVideo(video, ts);
    const pose = poseRes.landmarks[0] ?? null;
    if (pose) writeLandmarks(data, POSE_OFFSET, pose, 33);

    let hasFace = false;
    if (withFace) {
      const faceRes = this.face.detectForVideo(video, ts);
      const face = faceRes.faceLandmarks[0];
      // FaceLandmarker returns 478 points (468 mesh + 10 iris); the dataset uses the first 468.
      if (face) {
        writeLandmarks(data, FACE_OFFSET, face, 468);
        hasFace = true;
      }
    }

    const handRes = this.hand.detectForVideo(video, ts);
    const { left, right } = assignHands(
      handRes.landmarks,
      handRes.handedness.map((h) => h[0]?.categoryName ?? ''),
      pose,
    );
    if (left) writeLandmarks(data, LEFT_HAND_OFFSET, left, 21);
    if (right) writeLandmarks(data, RIGHT_HAND_OFFSET, right, 21);

    return { data, t: ts, leftHand: left, rightHand: right, pose, hasFace };
  }
}

function writeLandmarks(dst: Float32Array, offset: number, lms: NormalizedLandmark[], n: number) {
  for (let i = 0; i < n && i < lms.length; i++) {
    const o = (offset + i) * 3;
    dst[o] = lms[i].x;
    dst[o + 1] = lms[i].y;
    dst[o + 2] = lms[i].z;
  }
}

function dist2(a: NormalizedLandmark, b: NormalizedLandmark) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return dx * dx + dy * dy;
}

/**
 * Decide which detected hand is the signer's LEFT and which is the RIGHT.
 * Primary: match each hand's wrist (landmark 0) to the pose's left/right wrist (pose is
 * subject-relative and unambiguous). Fallback: HandLandmarker handedness label.
 */
export function assignHands(
  hands: NormalizedLandmark[][],
  labels: string[],
  pose: NormalizedLandmark[] | null,
): { left: NormalizedLandmark[] | null; right: NormalizedLandmark[] | null } {
  let left: NormalizedLandmark[] | null = null;
  let right: NormalizedLandmark[] | null = null;
  if (hands.length === 0) return { left, right };

  const poseUsable =
    pose &&
    pose[POSE_LEFT_WRIST] &&
    pose[POSE_RIGHT_WRIST] &&
    (pose[POSE_LEFT_WRIST].visibility ?? 1) > 0.2 &&
    (pose[POSE_RIGHT_WRIST].visibility ?? 1) > 0.2;

  if (poseUsable && pose) {
    const lw = pose[POSE_LEFT_WRIST];
    const rw = pose[POSE_RIGHT_WRIST];
    if (hands.length >= 2) {
      const [a, b] = hands;
      const straight = dist2(a[0], lw) + dist2(b[0], rw);
      const crossed = dist2(a[0], rw) + dist2(b[0], lw);
      if (straight <= crossed) {
        left = a;
        right = b;
      } else {
        left = b;
        right = a;
      }
    } else {
      const h = hands[0];
      if (dist2(h[0], lw) <= dist2(h[0], rw)) left = h;
      else right = h;
    }
    return { left, right };
  }

  const swap = CONFIG.mediapipe.swapHandednessLabels;
  hands.forEach((h, i) => {
    let isLeft = labels[i] === 'Left';
    if (swap) isLeft = !isLeft;
    if (isLeft && !left) left = h;
    else if (!isLeft && !right) right = h;
    else if (!left) left = h;
    else if (!right) right = h;
  });
  return { left, right };
}
