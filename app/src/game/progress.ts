/** Player progress + settings, persisted in localStorage. */
import { CONFIG } from '../config';

export interface Settings {
  cameraId: string | null;
  /** 0 = very lenient … 1 = strict. */
  sensitivity: number;
  dailyGoal: number;
  countdownSec: number;
  recordSec: number;
  mirrorDemo: boolean;
}

export interface Progress {
  xp: number;
  completedScenes: string[];
  /** index of the step the player is on, per scene */
  sceneStep: Record<string, number>;
  signStats: Record<string, { attempts: number; successes: number }>;
  streak: { count: number; lastDay: string | null };
  daily: { day: string; done: number };
  settings: Settings;
}

const KEY = 'slapp.progress.v1';

export function today(d = new Date()): string {
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
}

function yesterday(): string {
  const d = new Date();
  d.setDate(d.getDate() - 1);
  return today(d);
}

function defaults(): Progress {
  return {
    xp: 0,
    completedScenes: [],
    sceneStep: {},
    signStats: {},
    streak: { count: 0, lastDay: null },
    daily: { day: today(), done: 0 },
    settings: {
      cameraId: null,
      sensitivity: 0.5,
      dailyGoal: CONFIG.game.defaultDailyGoal,
      countdownSec: CONFIG.capture.defaultCountdownSec,
      recordSec: CONFIG.capture.defaultRecordSec,
      mirrorDemo: false,
    },
  };
}

export class Store {
  p: Progress;
  private listeners = new Set<() => void>();

  constructor() {
    const d = defaults();
    try {
      const raw = localStorage.getItem(KEY);
      const saved = raw ? (JSON.parse(raw) as Partial<Progress>) : {};
      this.p = { ...d, ...saved, settings: { ...d.settings, ...(saved.settings ?? {}) } };
    } catch {
      this.p = d;
    }
    if (this.p.daily.day !== today()) this.p.daily = { day: today(), done: 0 };
  }

  subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  save(): void {
    try {
      localStorage.setItem(KEY, JSON.stringify(this.p));
    } catch {
      /* storage full / private mode — progress just won't persist */
    }
    this.listeners.forEach((f) => f());
  }

  get level(): number {
    return Math.floor(this.p.xp / 100) + 1;
  }

  get levelProgress(): number {
    return (this.p.xp % 100) / 100;
  }

  /** Streak to display: broken streaks show 0. */
  get streak(): number {
    const { count, lastDay } = this.p.streak;
    return lastDay === today() || lastDay === yesterday() ? count : 0;
  }

  get dailyDone(): number {
    return this.p.daily.day === today() ? this.p.daily.done : 0;
  }

  isUnlocked(sceneIndex: number, sceneIds: string[]): boolean {
    return sceneIndex === 0 || this.p.completedScenes.includes(sceneIds[sceneIndex - 1]);
  }

  recordAttempt(sign: string, success: boolean): void {
    const s = (this.p.signStats[sign] ??= { attempts: 0, successes: 0 });
    s.attempts++;
    if (success) s.successes++;
    this.save();
  }

  /** Award XP for a successful sign; updates daily goal + streak. Returns XP gained. */
  signSuccess(firstTry: boolean): number {
    const gained = CONFIG.game.xpPerSign + (firstTry ? CONFIG.game.xpFirstTryBonus : 0);
    this.p.xp += gained;
    const t = today();
    if (this.p.daily.day !== t) this.p.daily = { day: t, done: 0 };
    this.p.daily.done++;
    const st = this.p.streak;
    if (st.lastDay !== t) {
      st.count = st.lastDay === yesterday() ? st.count + 1 : 1;
      st.lastDay = t;
    }
    this.save();
    return gained;
  }

  completeScene(id: string): number {
    const first = !this.p.completedScenes.includes(id);
    if (first) this.p.completedScenes.push(id);
    this.p.sceneStep[id] = 0;
    const gained = first ? CONFIG.game.xpSceneComplete : 0;
    this.p.xp += gained;
    this.save();
    return gained;
  }

  setStep(sceneId: string, step: number): void {
    this.p.sceneStep[sceneId] = step;
    this.save();
  }

  reset(): void {
    const settings = this.p.settings;
    this.p = { ...defaults(), settings };
    this.save();
  }
}
