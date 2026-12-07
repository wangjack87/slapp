#!/usr/bin/env node
// Validates story content in app/src/content/*.json against the recognition dataset vocabulary.
// Fails (exit 1) if any scene step uses a sign that is not a key in
// data/sign_to_prediction_index_map.json, or if the content is structurally broken.
//
// Usage: node app/scripts/validate-content.mjs [--map path/to/map.json] [--content dir]
// Plain Node, no dependencies.

import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const argVal = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : undefined;
};

const mapCandidates = [
  argVal('--map'),
  resolve(here, '../../data/sign_to_prediction_index_map.json'),
  resolve(here, '../public/model/sign_to_prediction_index_map.json'),
].filter(Boolean);
const contentDir = resolve(argVal('--content') ?? join(here, '../src/content'));

const errors = [];
const warnings = [];

const mapPath = mapCandidates.find((p) => existsSync(p));
if (!mapPath) {
  console.error(`validate-content: dataset sign map not found. Looked in:\n  ${mapCandidates.join('\n  ')}`);
  process.exit(1);
}
const vocab = new Set(Object.keys(JSON.parse(readFileSync(mapPath, 'utf8'))));

const files = readdirSync(contentDir).filter((f) => f.endsWith('.json') && !f.endsWith('.placeholder.json'));
const scenes = [];
const signs = {};
for (const f of files) {
  let data;
  try {
    data = JSON.parse(readFileSync(join(contentDir, f), 'utf8'));
  } catch (e) {
    errors.push(`${f}: invalid JSON (${e.message})`);
    continue;
  }
  if (Array.isArray(data.scenes)) scenes.push(...data.scenes.map((s) => ({ ...s, _file: f })));
  if (data.signs && typeof data.signs === 'object') Object.assign(signs, data.signs);
}

if (scenes.length === 0) errors.push(`no scenes found in ${contentDir}`);

// Signs dictionary: every entry must be a dataset sign and have the required fields.
for (const [key, info] of Object.entries(signs)) {
  if (!vocab.has(key)) errors.push(`signs.${key}: not in dataset vocabulary`);
  for (const field of ['english', 'hint', 'category']) {
    if (!info || typeof info[field] !== 'string' || !info[field].trim()) {
      errors.push(`signs.${key}: missing "${field}"`);
    }
  }
  if (info?.hint?.includes('TODO')) warnings.push(`signs.${key}: hint contains TODO (form unverified)`);
}

// Scenes.
const ids = new Set();
for (const s of scenes) {
  const where = `${s._file}: scene "${s.id}"`;
  if (!s.id) errors.push(`${s._file}: scene without id`);
  if (ids.has(s.id)) errors.push(`${where}: duplicate id`);
  ids.add(s.id);
  for (const field of ['title', 'setting', 'intro']) {
    if (typeof s[field] !== 'string' || !s[field].trim()) errors.push(`${where}: missing "${field}"`);
  }
  if (!Array.isArray(s.steps) || s.steps.length === 0) {
    errors.push(`${where}: no steps`);
    continue;
  }
  if (s.steps.length < 4 || s.steps.length > 8) warnings.push(`${where}: ${s.steps.length} steps (target 4-8)`);
  s.steps.forEach((step, i) => {
    const w = `${where} step ${i + 1}`;
    if (!step.sign) errors.push(`${w}: missing "sign"`);
    else {
      if (!vocab.has(step.sign)) errors.push(`${w}: sign "${step.sign}" is NOT in the dataset vocabulary`);
      if (!signs[step.sign]) errors.push(`${w}: sign "${step.sign}" has no entry in "signs"`);
    }
    for (const field of ['speaker', 'line', 'gloss']) {
      if (typeof step[field] !== 'string' || !step[field].trim()) errors.push(`${w}: missing "${field}"`);
    }
  });
}

// Unlock chain: references must exist and must not form cycles.
const byId = new Map(scenes.map((s) => [s.id, s]));
for (const s of scenes) {
  if (s.unlockAfter != null && !byId.has(s.unlockAfter)) {
    errors.push(`scene "${s.id}": unlockAfter "${s.unlockAfter}" does not exist`);
  }
  const seen = new Set();
  let cur = s;
  while (cur && cur.unlockAfter != null) {
    if (seen.has(cur.id)) {
      errors.push(`scene "${s.id}": unlockAfter cycle`);
      break;
    }
    seen.add(cur.id);
    cur = byId.get(cur.unlockAfter);
  }
}

// Unused sign entries are fine but worth knowing.
const used = new Set(scenes.flatMap((s) => (s.steps ?? []).map((st) => st.sign)));
for (const key of Object.keys(signs)) if (!used.has(key)) warnings.push(`signs.${key}: defined but unused`);

for (const w of warnings) console.warn(`warn: ${w}`);
if (errors.length) {
  for (const e of errors) console.error(`error: ${e}`);
  console.error(`\nvalidate-content: FAILED with ${errors.length} error(s).`);
  process.exit(1);
}
console.log(
  `validate-content: OK. ${scenes.length} scenes, ${used.size} distinct signs, all in dataset vocabulary (${vocab.size} signs, ${mapPath}).`,
);
