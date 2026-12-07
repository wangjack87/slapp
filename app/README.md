# slapp web app (ASL Quest)

Vite + TypeScript, no backend. Static build for GitHub Pages (relative base, works under `/slapp/`).

```bash
npm install
npm run dev        # http://localhost:5173 (camera works on localhost without HTTPS)
npm run typecheck
npm run build      # -> dist/ (deploy as-is)
npm run preview    # serve dist/ locally
```

* Config (MediaPipe CDN URLs, model folder, XP values): `src/config.ts`
* Drop a trained model into `public/model/` (see `NOTES.md` §2); without one the app runs in
  "practice mode" with an approximate rule-based check.
* Sign demos: `public/demos/<sign>.json` (format in `NOTES.md` §3).
* Story content: `src/content/scenes.json` (schema in `src/content/SCHEMA.md`).

Keyboard: Space/Enter = next / start recording, D = play/pause demo, S = slow motion,
M = mirror demo, Esc = back to map.

Layout:
```
src/
  main.ts, styles.css, config.ts, skeleton.ts, tracker.ts
  camera/      camera.ts (getUserMedia), landmarks.ts (MediaPipe -> 543x3 frames), overlay.ts
  recognizer/  types.ts, index.ts (loadRecognizer, judge), model.ts (ONNX / TF.js), rules.ts, frames.ts
  demo/        format.ts, player.ts (canvas skeleton player)
  game/        content.ts (scene loader), progress.ts (XP, streak, daily goal, settings)
  ui/          app.ts (map, scene, your-turn, settings), dom.ts
  content/     SCHEMA.md, scenes.placeholder.json (+ scenes.json from the content agent)
public/
  model/       (trained model goes here)
  demos/       hello.json (placeholder)
```
