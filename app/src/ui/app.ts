/**
 * Game UI: header (XP / streak / daily goal), scene map, scene player with "your turn" panel,
 * settings dialog. Plain DOM, no framework.
 */
import { listCameras } from '../camera/camera';
import { DemoPlayer } from '../demo/player';
import { isSceneUnlocked, loadContent, sceneSigns, signInfo, type Content } from '../game/content';
import { Store } from '../game/progress';
import { judge, loadRecognizer, type Guess, type Recognizer, type Verdict } from '../recognizer';
import { sleep, Tracker } from '../tracker';
import { announce, append, avatarColor, clear, h } from './dom';

type Phase = 'idle' | 'countdown' | 'recording' | 'checking' | 'result';

export class App {
  private root: HTMLElement;
  private content: Content;
  private store = new Store();
  private tracker = new Tracker();
  private recognizer: Recognizer | null = null;
  private header!: HTMLElement;
  private screen!: HTMLElement;
  private settingsDlg!: HTMLDialogElement;
  /** Key handler for the current screen (Space/Enter primary action etc). */
  private keyHandler: ((e: KeyboardEvent) => void) | null = null;
  private cleanupScreen: (() => void) | null = null;

  constructor(root: HTMLElement) {
    this.root = root;
    this.content = loadContent();
  }

  async start(): Promise<void> {
    this.header = h('header', { class: 'topbar' });
    this.screen = h('main', { id: 'screen', class: 'screen', tabindex: '-1' });
    this.settingsDlg = h('dialog', { class: 'settings', 'aria-labelledby': 'settings-title' });
    this.root.append(
      h('a', { class: 'skip-link', href: '#screen' }, 'Skip to content'),
      this.header,
      this.screen,
      this.settingsDlg,
      h('div', { id: 'live', class: 'sr-only', 'aria-live': 'polite' }),
    );
    this.store.subscribe(() => this.renderHeader());
    this.renderHeader();
    document.addEventListener('keydown', (e) => this.onKey(e));
    this.showMap();
    this.recognizer = await loadRecognizer();
    this.renderHeader();
  }

  // ---------------------------------------------------------------- header
  private renderHeader(): void {
    const s = this.store;
    const goal = s.p.settings.dailyGoal;
    const done = Math.min(s.dailyDone, goal);
    const rec = this.recognizer;
    clear(this.header);
    this.header.append(
      h('button', { class: 'brand', onclick: () => this.showMap(), 'aria-label': 'slapp — back to the map' },
        h('span', { class: 'brand-logo', 'aria-hidden': 'true' }, '🤟'),
        h('span', { class: 'brand-name' }, 'slapp'),
        h('span', { class: 'brand-sub' }, 'ASL Quest'),
      ),
      h('div', { class: 'stats' },
        rec?.approximate
          ? h('span', { class: 'badge badge-practice', title: 'No trained sign model is loaded yet, so the app only checks that you signed something.' },
              'Practice mode — checking is approximate')
          : rec
            ? h('span', { class: 'badge badge-model', title: rec.label }, '✓ Sign checker on')
            : h('span', { class: 'badge' }, 'Loading checker…'),
        h('div', { class: 'stat', title: `${s.p.xp} XP total` },
          h('span', { class: 'stat-label' }, `Lv ${s.level}`),
          h('span', { class: 'xpbar', role: 'progressbar', 'aria-label': 'Level progress', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': String(Math.round(s.levelProgress * 100)) },
            h('span', { style: { width: `${s.levelProgress * 100}%` } })),
          h('span', { class: 'stat-value' }, `${s.p.xp} XP`),
        ),
        h('div', { class: 'stat', title: 'Daily streak: days in a row with at least one sign' },
          h('span', { 'aria-hidden': 'true' }, s.streak > 0 ? '🔥' : '🌱'),
          h('span', { class: 'stat-value' }, `${s.streak} day${s.streak === 1 ? '' : 's'}`),
          h('span', { class: 'sr-only' }, 'streak'),
        ),
        h('div', { class: 'stat', title: 'Daily goal: signs completed today' },
          ring(done / goal),
          h('span', { class: 'stat-value' }, `${s.dailyDone}/${goal} today`),
        ),
        h('button', { class: 'icon-btn', onclick: () => this.openSettings(), 'aria-label': 'Settings', title: 'Settings' }, '⚙️'),
      ),
    );
  }

  // ---------------------------------------------------------------- keyboard
  private onKey(e: KeyboardEvent): void {
    if (this.settingsDlg.open) return;
    if (e.key === 'Escape' && this.cleanupScreen) {
      e.preventDefault();
      this.showMap();
      return;
    }
    const t = e.target as HTMLElement;
    const inField = ['INPUT', 'SELECT', 'TEXTAREA'].includes(t.tagName);
    if (inField) return;
    this.keyHandler?.(e);
  }

  private setScreen(cleanup: (() => void) | null, keys: ((e: KeyboardEvent) => void) | null): void {
    this.cleanupScreen?.();
    this.cleanupScreen = cleanup;
    this.keyHandler = keys;
    clear(this.screen);
  }

  // ---------------------------------------------------------------- map
  showMap(): void {
    this.setScreen(null, null);
    this.tracker.stop();
    const scenes = this.content.scenes;
    const done = this.store.p.completedScenes;
    const nextIdx = scenes.findIndex((s, i) => isSceneUnlocked(scenes, i, done) && !done.includes(s.id));
    const goal = this.store.p.settings.dailyGoal;
    const left = Math.max(0, goal - this.store.dailyDone);

    const hero = h('section', { class: 'hero' },
      h('div', null,
        h('h1', null, this.content.title ?? 'Your ASL adventure'),
        h('p', null,
          left > 0
            ? `Sign ${left} more word${left === 1 ? '' : 's'} today to hit your daily goal.`
            : 'Daily goal reached — amazing! Keep going for bonus XP.'),
      ),
      nextIdx >= 0
        ? h('button', { class: 'btn btn-primary btn-big', onclick: () => this.showScene(nextIdx) },
            this.store.p.sceneStep[scenes[nextIdx].id] ? 'Continue story' : 'Start next scene', ' →')
        : h('p', { class: 'muted' }, 'You finished every scene! Replay any to practise.'),
    );

    const list = h('ol', { class: 'map', 'aria-label': 'Story scenes' });
    scenes.forEach((sc, i) => {
      const unlocked = isSceneUnlocked(scenes, i, done);
      const isDone = done.includes(sc.id);
      const current = i === nextIdx;
      const signs = [...new Set(sceneSigns(sc))];
      list.append(
        h('li', { class: `map-node ${i % 2 ? 'right' : 'left'}` },
          h('button', {
            class: `scene-card${isDone ? ' done' : ''}${current ? ' current' : ''}${unlocked ? '' : ' locked'}`,
            disabled: !unlocked,
            'aria-label': `Scene ${i + 1}: ${sc.title}. ${isDone ? 'Completed.' : unlocked ? 'Unlocked.' : 'Locked — finish the previous scene first.'}`,
            onclick: () => this.showScene(i),
          },
            h('span', { class: 'scene-emoji', 'aria-hidden': 'true' }, unlocked ? sc.emoji ?? '📍' : '🔒'),
            h('span', { class: 'scene-body' },
              h('span', { class: 'scene-num' }, `Scene ${i + 1}`, isDone ? ' · ★ done' : current ? ' · you are here' : ''),
              h('span', { class: 'scene-title' }, sc.title),
              h('span', { class: 'scene-summary' }, sc.summary),
              h('span', { class: 'chips' }, signs.map((s) => h('span', { class: 'chip' }, signInfo(this.content, s).label))),
            ),
          ),
        ),
      );
    });
    this.screen.append(hero, list);
  }

  // ---------------------------------------------------------------- scene
  showScene(index: number): void {
    const scene = this.content.scenes[index];
    if (!scene) return this.showMap();
    const store = this.store;
    const tracker = this.tracker;
    let stepIdx = Math.min(store.p.sceneStep[scene.id] ?? 0, scene.steps.length - 1);
    let phase: Phase = 'idle';
    let attempts = 0;
    let stepDone = false;
    let alive = true;

    // Register this screen first: it runs the previous screen's cleanup.
    this.setScreen(
      () => {
        alive = false;
        demo.stop();
        window.removeEventListener('resize', onResize);
        tracker.onStatus = undefined;
        tracker.onFrame = undefined;
      },
      (e) => {
        const key = e.key.toLowerCase();
        const onButton = (e.target as HTMLElement).tagName === 'BUTTON';
        if ((key === ' ' || key === 'enter') && !onButton) {
          e.preventDefault();
          if (stepDone) advance();
          else void attempt();
        } else if (key === 'd') demo.toggle();
        else if (key === 's') cycleSpeed();
        else if (key === 'm') toggleMirror();
      },
    );

    // --- left: story
    const dots = h('div', { class: 'step-dots', 'aria-hidden': 'true' });
    const log = h('div', { class: 'dialogue', role: 'log', 'aria-label': 'Story' });
    const nextBtn = h('button', { class: 'btn btn-primary', onclick: () => advance() }, 'Next →');
    const story = h('section', { class: 'panel story' },
      h('div', { class: 'story-head' },
        h('button', { class: 'btn btn-ghost', onclick: () => this.showMap(), 'aria-label': 'Back to map (Escape)' }, '← Map'),
        h('h1', { class: 'scene-heading' }, h('span', { 'aria-hidden': 'true' }, scene.emoji ?? ''), ' ', scene.title),
        dots,
      ),
      log,
      h('div', { class: 'story-actions' }, h('span', { class: 'kbd-hint' }, 'Space / Enter'), nextBtn),
    );

    // --- right: your turn
    const turn = h('section', { class: 'panel turn', 'aria-label': 'Your turn' });

    // demo player
    const demoCanvas = h('canvas', { class: 'demo-canvas', role: 'img', 'aria-label': 'Animated demonstration of the sign' });
    const demo = new DemoPlayer(demoCanvas);
    demo.mirror = store.p.settings.mirrorDemo;
    const playBtn = h('button', { class: 'btn btn-small', onclick: () => demo.toggle(), title: 'Play / pause (D)' });
    const slowBtn = h('button', { class: 'btn btn-small', onclick: () => cycleSpeed(), title: 'Slow motion (S)' });
    const loopBtn = h('button', { class: 'btn btn-small', onclick: () => { demo.loop = !demo.loop; syncDemo(); }, title: 'Loop' });
    const mirrorBtn = h('button', {
      class: 'btn btn-small', title: 'Mirror the demo (M)',
      onclick: () => toggleMirror(),
    });
    const syncDemo = () => {
      playBtn.textContent = demo.playing ? '⏸ Pause' : '▶ Play';
      slowBtn.textContent = `🐢 ${demo.speed}×`;
      loopBtn.textContent = demo.loop ? '🔁 Loop on' : '🔁 Loop off';
      loopBtn.setAttribute('aria-pressed', String(demo.loop));
      mirrorBtn.textContent = demo.mirror ? '⇋ Mirrored' : '⇋ Mirror';
      mirrorBtn.setAttribute('aria-pressed', String(demo.mirror));
      [playBtn, slowBtn, loopBtn, mirrorBtn].forEach((b) => (b.disabled = !demo.loaded));
    };
    demo.onState = syncDemo;
    const cycleSpeed = () => {
      demo.speed = demo.speed === 1 ? 0.5 : demo.speed === 0.5 ? 0.25 : 1;
      syncDemo();
    };
    const toggleMirror = () => {
      demo.mirror = !demo.mirror;
      store.p.settings.mirrorDemo = demo.mirror;
      store.save();
      demo.draw();
      syncDemo();
    };

    // camera
    const camStatus = h('div', { class: 'cam-status' });
    const countdownEl = h('div', { class: 'countdown', 'aria-hidden': 'true' });
    const recBar = h('div', { class: 'rec-bar' }, h('span'));
    const handsChip = h('span', { class: 'hands-chip' });
    const camBox = h('div', { class: 'cam-box' }, tracker.video, tracker.overlay, countdownEl, recBar, camStatus, handsChip);
    const signBtn = h('button', { class: 'btn btn-primary btn-big', onclick: () => attempt() }, '🎬 Sign it!');
    const honorBtn = h('button', { class: 'btn btn-ghost', onclick: () => honor() }, 'I signed it');
    const skipBtn = h('button', { class: 'btn btn-ghost', onclick: () => skip() }, 'Skip for now');
    const retryCamBtn = h('button', { class: 'btn btn-small', onclick: () => void tracker.start(store.p.settings.cameraId) }, 'Retry camera');
    const feedback = h('div', { class: 'feedback', 'aria-live': 'polite' });

    const syncCam = () => {
      const st = tracker.status;
      camBox.classList.toggle('recording', phase === 'recording');
      camStatus.textContent = st === 'ready' ? '' : st === 'off' ? 'Camera off' : tracker.statusMessage;
      camStatus.hidden = st === 'ready';
      retryCamBtn.hidden = st !== 'error' && st !== 'off';
      honorBtn.hidden = st === 'ready';
      const busy = phase === 'countdown' || phase === 'recording' || phase === 'checking';
      signBtn.disabled = st !== 'ready' || busy || stepDone;
      signBtn.textContent =
        stepDone ? '✓ Done' : phase === 'countdown' ? 'Get ready…' : phase === 'recording' ? '● Recording…' : phase === 'checking' ? 'Checking…' : attempts ? '🎬 Try again' : '🎬 Sign it!';
    };
    tracker.onStatus = () => alive && syncCam();
    let handsTimer = 0;
    tracker.onFrame = (f) => {
      const now = performance.now();
      if (now - handsTimer < 200) return; // throttle DOM updates
      handsTimer = now;
      const n = (f?.leftHand ? 1 : 0) + (f?.rightHand ? 1 : 0);
      handsChip.textContent = n ? `✋ ${n === 2 ? 'both hands' : 'hand'} visible` : 'Show your hands';
      handsChip.classList.toggle('ok', n > 0);
    };

    const turnWelcome = h('div', { class: 'turn-idle' },
      h('div', { class: 'turn-idle-emoji', 'aria-hidden': 'true' }, '👀'),
      h('p', null, 'Follow the story. When it’s your turn, a sign will appear here with a demo to copy.'),
    );
    const signCard = h('div', { class: 'sign-card' });
    const turnActive = h('div', { class: 'turn-active' },
      signCard,
      h('div', { class: 'turn-grid' },
        h('figure', { class: 'demo' },
          demoCanvas,
          h('figcaption', { class: 'demo-controls' }, playBtn, slowBtn, loopBtn, mirrorBtn),
        ),
        h('div', { class: 'cam' }, camBox),
      ),
      h('div', { class: 'turn-actions' }, signBtn, h('span', { class: 'kbd-hint' }, 'Space'), retryCamBtn, honorBtn, skipBtn),
      feedback,
    );
    turn.append(turnWelcome, turnActive);

    // ------------------------------------------------ step rendering
    const renderLog = () => {
      clear(log);
      const first = Math.max(0, stepIdx - 3);
      for (let i = first; i <= stepIdx; i++) {
        const st = scene.steps[i];
        const narr = !st.speaker || st.speaker === 'Narrator';
        log.append(
          h('div', { class: `line${narr ? ' narration' : ''}${i === stepIdx ? ' current' : ' past'}` },
            narr ? null : h('span', { class: 'avatar', style: { background: avatarColor(st.speaker!) }, 'aria-hidden': 'true' }, st.speaker![0].toUpperCase()),
            h('div', { class: 'bubble' },
              narr ? null : h('span', { class: 'speaker' }, st.speaker),
              h('span', { class: 'text' }, st.text),
              st.gloss ? h('span', { class: 'gloss', title: 'ASL gloss' }, st.gloss) : null,
              i < stepIdx && st.after ? h('span', { class: 'after' }, st.after) : null,
            ),
          ),
        );
      }
      clear(dots);
      scene.steps.forEach((s, i) =>
        dots.append(h('span', { class: `dot${i < stepIdx ? ' done' : i === stepIdx ? ' cur' : ''}${s.sign ? ' sign' : ''}` })),
      );
      log.scrollTop = log.scrollHeight;
    };

    const renderStep = () => {
      const st = scene.steps[stepIdx];
      phase = 'idle';
      attempts = 0;
      stepDone = !st.sign;
      clear(feedback);
      renderLog();
      announce(`${st.speaker && st.speaker !== 'Narrator' ? st.speaker + ': ' : ''}${st.text}`);
      if (st.sign) {
        const info = signInfo(this.content, st.sign);
        turnWelcome.hidden = true;
        turnActive.hidden = false;
        clear(signCard);
        append(signCard, [
          h('div', { class: 'your-turn' }, 'Your turn'),
          h('h2', { class: 'sign-word' }, h('span', { 'aria-hidden': 'true' }, info.emoji ?? '🤟'), ' ', info.label),
          st.prompt ? h('p', { class: 'prompt' }, st.prompt) : null,
          h('p', { class: 'hint' }, h('strong', null, 'How: '), info.hint),
        ]);
        nextBtn.hidden = true;
        demo.speed = 1;
        void demo.load(st.sign).then((ok) => {
          if (ok && alive) demo.play();
          syncDemo();
        });
        if (tracker.status === 'off' || tracker.status === 'error') void tracker.start(store.p.settings.cameraId);
        syncCam();
        signBtn.focus();
      } else {
        turnWelcome.hidden = false;
        turnActive.hidden = true;
        demo.stop();
        nextBtn.hidden = false;
        nextBtn.textContent = stepIdx === scene.steps.length - 1 ? 'Finish scene ✓' : 'Next →';
        nextBtn.focus();
      }
    };

    const advance = () => {
      if (!stepDone) return;
      if (stepIdx >= scene.steps.length - 1) return finishScene();
      stepIdx++;
      store.setStep(scene.id, stepIdx);
      renderStep();
    };

    const finishScene = () => {
      const bonus = store.completeScene(scene.id);
      demo.stop();
      const next = this.content.scenes[index + 1];
      const modal = h('div', { class: 'complete', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'complete-title' },
        h('div', { class: 'complete-card' },
          h('div', { class: 'complete-emoji', 'aria-hidden': 'true' }, '🎉'),
          h('h2', { id: 'complete-title' }, 'Scene complete!'),
          h('p', null, bonus ? `+${bonus} XP scene bonus` : 'Great practice!'),
          next ? h('p', { class: 'unlocked' }, '🔓 Unlocked: ', h('strong', null, next.title)) : h('p', null, 'That was the last scene — you finished the adventure!'),
          h('div', { class: 'complete-actions' },
            next ? h('button', { class: 'btn btn-primary', onclick: () => this.showScene(index + 1) }, 'Next scene →') : null,
            h('button', { class: 'btn', onclick: () => this.showMap() }, 'Back to map'),
          ),
        ),
      );
      this.screen.append(modal);
      confetti(this.screen);
      announce(`Scene complete! ${next ? `Unlocked ${next.title}.` : ''}`);
      (modal.querySelector('.btn-primary, .btn') as HTMLButtonElement | null)?.focus();
    };

    const markSuccess = (viaHonor: boolean) => {
      const st = scene.steps[stepIdx];
      const gained = store.signSuccess(attempts <= 1 && !viaHonor);
      stepDone = true;
      phase = 'result';
      nextBtn.hidden = false;
      nextBtn.textContent = stepIdx === scene.steps.length - 1 ? 'Finish scene ✓' : 'Continue →';
      syncCam();
      return { gained, after: st.after };
    };

    const attempt = async () => {
      const st = scene.steps[stepIdx];
      if (!st.sign || tracker.status !== 'ready' || stepDone) return;
      if (phase === 'countdown' || phase === 'recording' || phase === 'checking') return;
      clear(feedback);
      phase = 'countdown';
      syncCam();
      demo.pause();
      for (let n = store.p.settings.countdownSec; n > 0; n--) {
        countdownEl.textContent = String(n);
        countdownEl.classList.remove('pop');
        void countdownEl.offsetWidth;
        countdownEl.classList.add('pop');
        await sleep(1000);
        if (!alive) return;
      }
      countdownEl.textContent = '';
      phase = 'recording';
      syncCam();
      announce('Recording — sign now');
      const stopRec = tracker.beginRecording();
      const dur = store.p.settings.recordSec * 1000;
      const t0 = performance.now();
      const bar = recBar.firstElementChild as HTMLElement;
      while (performance.now() - t0 < dur) {
        bar.style.width = `${((performance.now() - t0) / dur) * 100}%`;
        await sleep(50);
        if (!alive) {
          stopRec();
          return;
        }
      }
      bar.style.width = '0%';
      const frames = stopRec();
      phase = 'checking';
      syncCam();
      attempts++;
      let guesses: Guess[] = [];
      const rec = this.recognizer ?? (await loadRecognizer());
      try {
        guesses = await rec.recognize(frames, { target: st.sign, topK: 5 });
      } catch (err) {
        console.error('recognize failed', err);
      }
      if (!alive) return;
      const verdict = judge(guesses, st.sign, threshold(rec, store.p.settings.sensitivity), rec.approximate);
      store.recordAttempt(st.sign, verdict === 'correct');
      phase = 'result';
      showFeedback(verdict, guesses, rec, frames.length);
      syncCam();
    };

    const showFeedback = (verdict: Verdict, guesses: Guess[], rec: Recognizer, nFrames: number) => {
      const st = scene.steps[stepIdx];
      clear(feedback);
      const label = (s: string) => signInfo(this.content, s).label;
      if (verdict === 'correct') {
        const { gained, after } = markSuccess(false);
        feedback.append(
          h('div', { class: 'verdict correct' },
            h('span', { class: 'verdict-emoji', 'aria-hidden': 'true' }, '🌟'),
            h('div', null, h('strong', null, pick(['Nailed it!', 'Beautiful signing!', 'Yes! Perfect.', 'You got it!'])), ` +${gained} XP`,
              after ? h('p', { class: 'after' }, after) : null)),
        );
        confetti(camBox);
        nextBtn.focus();
      } else {
        const msg =
          verdict === 'nohands'
            ? ['I couldn’t see your hands', 'Make sure both hands are inside the camera view and the room is well lit.']
            : verdict === 'close'
              ? ['So close!', 'Watch the demo in slow motion, then try again.']
              : ['Not quite — try again', `Check the handshape and movement. Tip: ${signInfo(this.content, st.sign!).hint}`];
        feedback.append(
          h('div', { class: `verdict ${verdict === 'close' ? 'close' : 'retry'}` },
            h('span', { class: 'verdict-emoji', 'aria-hidden': 'true' }, verdict === 'close' ? '🤏' : verdict === 'nohands' ? '🙈' : '💪'),
            h('div', null, h('strong', null, msg[0]), h('p', null, msg[1]))),
        );
        if (attempts >= 3) skipBtn.classList.add('btn-nudge');
        signBtn.focus();
      }
      if (!rec.approximate && guesses.length) {
        feedback.append(
          h('div', { class: 'guesses' },
            h('span', { class: 'guesses-title' }, 'What I saw:'),
            h('ol', null, guesses.slice(0, 3).map((g) =>
              h('li', { class: g.sign === st.sign ? 'target' : '' },
                h('span', { class: 'g-name' }, label(g.sign)),
                h('span', { class: 'g-bar' }, h('span', { style: { width: `${Math.round(g.score * 100)}%` } })),
                h('span', { class: 'g-score' }, `${Math.round(g.score * 100)}%`),
              ))),
          ),
        );
      } else if (rec.approximate && guesses.length) {
        feedback.append(
          h('p', { class: 'muted small' },
            `Practice mode: activity score ${Math.round(guesses[0].score * 100)}% from ${nFrames} frames. Real sign checking turns on when the trained model is added.`),
        );
      }
    };

    const honor = () => {
      const st = scene.steps[stepIdx];
      if (!st.sign || stepDone) return;
      attempts++;
      store.recordAttempt(st.sign, true);
      const { gained, after } = markSuccess(true);
      clear(feedback);
      feedback.append(h('div', { class: 'verdict correct' },
        h('span', { class: 'verdict-emoji', 'aria-hidden': 'true' }, '🙌'),
        h('div', null, h('strong', null, 'Thanks for practising!'), ` +${gained} XP`, after ? h('p', { class: 'after' }, after) : null)));
      nextBtn.focus();
    };

    const skip = () => {
      if (stepDone && phase === 'result') return advance();
      stepDone = true;
      skipBtn.classList.remove('btn-nudge');
      advance();
    };

    this.screen.append(h('div', { class: 'scene-layout' }, story, turn));
    const onResize = () => demo.draw();
    window.addEventListener('resize', onResize);
    syncDemo();
    renderStep();
  }

  // ---------------------------------------------------------------- settings
  private async openSettings(): Promise<void> {
    const dlg = this.settingsDlg;
    const s = this.store.p.settings;
    clear(dlg);
    const camSel = h('select', { id: 'set-cam' }, h('option', { value: '' }, 'Default camera'));
    const cams = await listCameras().catch(() => []);
    for (const c of cams) camSel.append(h('option', { value: c.deviceId, selected: c.deviceId === s.cameraId }, c.label));
    const sens = h('input', { id: 'set-sens', type: 'range', min: '0', max: '1', step: '0.05', value: String(s.sensitivity) });
    const sensOut = h('output', { for: 'set-sens' }, sensLabel(s.sensitivity));
    sens.addEventListener('input', () => (sensOut.textContent = sensLabel(Number(sens.value))));
    const goal = h('select', { id: 'set-goal' }, [3, 5, 10, 15, 20].map((n) => h('option', { value: String(n), selected: n === s.dailyGoal }, `${n} signs`)));
    const cd = h('select', { id: 'set-cd' }, [1, 2, 3, 5].map((n) => h('option', { value: String(n), selected: n === s.countdownSec }, `${n} s`)));
    const rl = h('select', { id: 'set-rl' }, [1, 1.5, 2, 2.5, 3].map((n) => h('option', { value: String(n), selected: n === s.recordSec }, `${n} s`)));
    const mirror = h('input', { id: 'set-mirror', type: 'checkbox', checked: s.mirrorDemo });
    const close = () => dlg.close();
    const save = () => {
      const camChanged = (camSel.value || null) !== s.cameraId;
      s.cameraId = camSel.value || null;
      s.sensitivity = Number(sens.value);
      s.dailyGoal = Number(goal.value);
      s.countdownSec = Number(cd.value);
      s.recordSec = Number(rl.value);
      s.mirrorDemo = mirror.checked;
      this.store.save();
      if (camChanged && this.tracker.status !== 'off') void this.tracker.start(s.cameraId);
      close();
    };
    dlg.append(
      h('form', { method: 'dialog', onsubmit: (e: Event) => { e.preventDefault(); save(); } },
        h('h2', { id: 'settings-title' }, 'Settings'),
        field('set-cam', 'Camera', camSel, cams.length ? null : 'Camera names appear after you allow camera access.'),
        field('set-sens', 'Checking strictness', h('div', { class: 'range-row' }, h('span', null, 'Lenient'), sens, h('span', null, 'Strict'), sensOut)),
        field('set-goal', 'Daily goal', goal),
        field('set-cd', 'Countdown before recording', cd),
        field('set-rl', 'Recording length', rl),
        h('div', { class: 'field check' }, mirror, h('label', { for: 'set-mirror' }, 'Mirror demos (show them like a mirror instead of a person facing you)')),
        h('p', { class: 'muted small' }, `Sign checker: ${this.recognizer?.label ?? 'loading…'}`),
        h('div', { class: 'dlg-actions' },
          h('button', { type: 'button', class: 'btn btn-danger', onclick: () => {
            if (confirm('Reset all XP, streak and scene progress?')) {
              this.store.reset();
              close();
              this.showMap();
            }
          } }, 'Reset progress'),
          h('span', { class: 'spacer' }),
          h('button', { type: 'button', class: 'btn', onclick: close }, 'Cancel'),
          h('button', { type: 'submit', class: 'btn btn-primary' }, 'Save'),
        ),
      ),
    );
    dlg.showModal();
  }
}

// ------------------------------------------------------------------ helpers

/** Minimum score for "correct", from strictness 0..1. */
function threshold(rec: Recognizer, sensitivity: number): number {
  return rec.approximate ? 0.3 + 0.5 * sensitivity : 0.1 + 0.5 * sensitivity;
}

function sensLabel(v: number): string {
  return v < 0.3 ? 'lenient' : v < 0.7 ? 'balanced' : 'strict';
}

function field(id: string, label: string, control: HTMLElement, help: string | null = null): HTMLElement {
  return h('div', { class: 'field' }, h('label', { for: id }, label), control, help ? h('small', { class: 'muted' }, help) : null);
}

function ring(frac: number): SVGSVGElement {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 36 36');
  svg.setAttribute('class', 'ring');
  svg.setAttribute('aria-hidden', 'true');
  const r = 15;
  const c = 2 * Math.PI * r;
  const bg = document.createElementNS(ns, 'circle');
  bg.setAttribute('cx', '18'); bg.setAttribute('cy', '18'); bg.setAttribute('r', String(r));
  bg.setAttribute('class', 'ring-bg');
  const fg = document.createElementNS(ns, 'circle');
  fg.setAttribute('cx', '18'); fg.setAttribute('cy', '18'); fg.setAttribute('r', String(r));
  fg.setAttribute('class', `ring-fg${frac >= 1 ? ' full' : ''}`);
  fg.setAttribute('stroke-dasharray', `${c * Math.min(1, frac)} ${c}`);
  svg.append(bg, fg);
  return svg;
}

function pick<T>(xs: T[]): T {
  return xs[Math.floor(Math.random() * xs.length)];
}

function confetti(container: HTMLElement): void {
  if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return;
  const box = h('div', { class: 'confetti', 'aria-hidden': 'true' });
  const colors = ['#f59e0b', '#14b8a6', '#fb7185', '#6366f1', '#22c55e'];
  for (let i = 0; i < 28; i++) {
    box.append(h('i', { style: {
      left: `${Math.random() * 100}%`,
      background: colors[i % colors.length],
      animationDelay: `${Math.random() * 0.3}s`,
      transform: `rotate(${Math.random() * 360}deg)`,
    } }));
  }
  container.append(box);
  setTimeout(() => box.remove(), 1800);
}

