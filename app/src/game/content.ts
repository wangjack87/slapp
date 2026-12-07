/** Story content types + loader (schema: src/content/SCHEMA.md). */
export interface SignInfo {
  label: string;
  hint: string;
  emoji?: string;
}

export interface Step {
  speaker?: string;
  text: string;
  gloss?: string;
  sign?: string;
  prompt?: string;
  after?: string;
}

export interface Scene {
  id: string;
  title: string;
  emoji?: string;
  summary: string;
  /** id of the scene that must be completed first; null = always unlocked; undefined = previous scene */
  unlockAfter?: string | null;
  steps: Step[];
}

export interface Content {
  version: number;
  title?: string;
  signs: Record<string, SignInfo>;
  scenes: Scene[];
}

/* Raw (as authored) shapes — accept the documented field names plus a few aliases. */
type RawSign = Partial<SignInfo> & { english?: string };
type RawStep = Partial<Step> & { line?: string };
type RawScene = Partial<Omit<Scene, 'steps'>> & { setting?: string; intro?: string; steps?: RawStep[] };
type RawContent = { version?: number; title?: string; signs?: Record<string, RawSign>; scenes?: RawScene[] };

const files = import.meta.glob<RawContent>('../content/*.json', { eager: true, import: 'default' });

function pickFile(): RawContent | undefined {
  const pref = ['../content/scenes.json', '../content/story.json'];
  for (const p of pref) if (files[p]) return files[p];
  const other = Object.keys(files).find((k) => !k.endsWith('scenes.placeholder.json'));
  return other ? files[other] : files['../content/scenes.placeholder.json'];
}

export function normalizeContent(raw: RawContent): Content {
  const signs: Record<string, SignInfo> = {};
  for (const [k, s] of Object.entries(raw.signs ?? {})) {
    signs[k] = { label: s.label ?? s.english ?? k, hint: s.hint ?? 'Watch the demo and copy the movement.', emoji: s.emoji };
  }
  const scenes: Scene[] = (raw.scenes ?? []).map((sc, i) => {
    const steps: Step[] = (sc.steps ?? []).map((st) => ({
      speaker: st.speaker,
      text: st.text ?? st.line ?? '',
      gloss: st.gloss,
      sign: st.sign,
      prompt: st.prompt,
      after: st.after,
    }));
    if (sc.intro) steps.unshift({ speaker: 'Narrator', text: sc.intro });
    return {
      id: sc.id ?? `scene-${i + 1}`,
      title: sc.title ?? `Scene ${i + 1}`,
      emoji: sc.emoji,
      summary: sc.summary ?? sc.setting ?? '',
      unlockAfter: sc.unlockAfter,
      steps,
    };
  });
  return { version: raw.version ?? 1, title: raw.title, signs, scenes: scenes.filter((s) => s.steps.length) };
}

export function loadContent(): Content {
  const raw = pickFile();
  if (!raw) throw new Error('No story content found in src/content/');
  return normalizeContent(raw);
}

export function signInfo(content: Content, sign: string): SignInfo {
  return content.signs[sign] ?? { label: sign, hint: 'Watch the demo and copy the movement.' };
}

export function sceneSigns(scene: Scene): string[] {
  return scene.steps.filter((s) => s.sign).map((s) => s.sign!);
}

/** Is scene `index` playable given the completed scene ids? */
export function isSceneUnlocked(scenes: Scene[], index: number, completed: string[]): boolean {
  const sc = scenes[index];
  if (!sc) return false;
  if (sc.unlockAfter === null) return true;
  if (sc.unlockAfter !== undefined) return completed.includes(sc.unlockAfter);
  return index === 0 || completed.includes(scenes[index - 1].id);
}
