// Runs the exported ONNX model in onnxruntime-web (WASM backend, as in the browser) under Node and
// compares logits with PyTorch on the test vectors written by ml/export.py.
// Usage: node ml/ort_web_check.mjs ml/runs/main/parity
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(here, '..', 'app', 'package.json'));
const ort = require('onnxruntime-web');
ort.env.wasm.numThreads = 1;

const dir = process.argv[2];
const spec = JSON.parse(readFileSync(path.join(dir, 'cases.json'), 'utf8'));
const session = await ort.InferenceSession.create(readFileSync(spec.model), { executionProviders: ['wasm'] });
let worst = 0, agree = 0;
for (const c of spec.cases) {
  const buf = readFileSync(path.join(dir, c.file));
  const data = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const t0 = performance.now();
  const out = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', data, [c.frames, 543, 3]) });
  const ms = performance.now() - t0;
  const lg = out[session.outputNames[0]].data;
  let d = 0, am = 0, at = 0;
  for (let i = 0; i < lg.length; i++) {
    d = Math.max(d, Math.abs(lg[i] - c.torch_logits[i]));
    if (lg[i] > lg[am]) am = i;
    if (c.torch_logits[i] > c.torch_logits[at]) at = i;
  }
  worst = Math.max(worst, d);
  agree += am === at ? 1 : 0;
  console.log(`${c.file} T=${c.frames} maxAbsDiff=${d.toFixed(4)} argmax web=${am} torch=${at} label=${c.label} ${ms.toFixed(1)}ms`);
}
console.log(`worst ${worst.toFixed(4)}, top-1 agreement ${agree}/${spec.cases.length}`);
