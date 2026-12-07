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
  steps: Step[];
}

export interface Content {
  version: number;
  signs: Record<string, SignInfo>;
  scenes: Scene[];
}

const files = import.meta.glob<Content>('../content/scenes*.json', { eager: true, import: 'default' });

export function loadContent(): Content {
  const c = files['../content/scenes.json'] ?? files['../content/scenes.placeholder.json'];
  if (!c) throw new Error('No scenes content found in src/content/');
  return { version: c.version ?? 1, signs: c.signs ?? {}, scenes: (c.scenes ?? []).filter((s) => s.steps?.length) };
}

export function signInfo(content: Content, sign: string): SignInfo {
  return content.signs[sign] ?? { label: sign, hint: 'Watch the demo and copy the movement.' };
}

export function sceneSigns(scene: Scene): string[] {
  return scene.steps.filter((s) => s.sign).map((s) => s.sign!);
}
