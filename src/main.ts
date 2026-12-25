import type { TimePace } from './config';
import { installDebug, type IntroControl } from './debug';
import { applyAwakeningPose, AwakeningController, shouldSkipIntro } from './engine/AwakeningIntro';
import { Engine, hasWebGL2 } from './engine/Engine';
import { PlayerController } from './engine/PlayerController';
import { EntryScreen } from './ui/EntryScreen';
import { Loader } from './ui/Loader';
import { REDUCED_MOTION_PACE } from './world/ArcticAtmosphere';
import { loadAssetKit } from './world/AssetKit';
import { ErodedTerrainData } from './world/ErodedTerrainData';
import { IcelandWorldImpl } from './world/IcelandWorld';
import { loadMountainMassifs } from './world/MountainMassifs';
import { loadPbrTextures } from './world/PbrTextures';

const STOPPED = 'Graphics stopped. Reload the page.';

/** Where the start of the page is, for a capture that waits in vain for the entry button. `phase` is the work in hand, and each time is for one phase alone. */
interface BootTiming {
  phase: 'start' | 'world' | 'compile' | 'warm-up' | 'ready';
  readonly startedAt: number;
  fetchMs: number | null;
  worldMs: number | null;
  compileMs: number | null;
  warmUpMs: number | null;
  /** How often the page got a turn while the world was made. */
  worldYields: number | null;
  /** Shaders that the driver has done, and all of them. They stand still after the wait. */
  programsBuilt: number;
  programsTotal: number;
  /** How long the start has waited for shaders, after all other work. */
  programsMs: number | null;
  /** Names of the shaders that the driver still builds. */
  pendingPrograms: readonly string[];
  ready: boolean;
  problem: string | null;
  contextLost: boolean;
}
declare global {
  interface Window {
    __BOOT_TIMING__?: BootTiming;
  }
}
const timing: BootTiming = {
  phase: 'start',
  startedAt: performance.now(),
  fetchMs: null,
  worldMs: null,
  compileMs: null,
  warmUpMs: null,
  worldYields: null,
  programsBuilt: 0,
  programsTotal: 0,
  programsMs: null,
  pendingPrograms: [],
  ready: false,
  problem: null,
  contextLost: false,
};
window.__BOOT_TIMING__ = timing;
let phaseStart = timing.startedAt;
/** Tells the console what is done, in milliseconds since the page opened. A capture still has these lines when the page freezes and cannot be asked. */
const logBoot = (done: string): void => console.info('[boot]', done, Math.round(performance.now()));
logBoot('start');
function endPhase(time: 'fetchMs' | 'worldMs' | 'compileMs' | 'warmUpMs', next: BootTiming['phase']): void {
  const now = performance.now();
  timing[time] = Math.round(now - phaseStart);
  timing.phase = next;
  phaseStart = now;
  logBoot(time.slice(0, -2));
}
const loader = new Loader();
function showProblem(screen: EntryScreen, message: string | null): void {
  timing.problem = message;
  if (message !== null) {
    logBoot('problem');
    loader.remove(); // the message is on the screen below it
  }
  screen.showProblem(message);
}

/** Where the bar of the loader stands at the end of each part of the start. */
const LOADED = { fetch: 0.25, world: 0.88, programs: 0.94 };
const PAINT_LIMIT_MS = 100;
/** Lets the browser show a frame before work that holds the page. A hidden tab gets no frames, so the wait has a limit. */
const framePainted = (): Promise<void> =>
  new Promise((done) => {
    const late = setTimeout(done, PAINT_LIMIT_MS);
    globalThis.requestAnimationFrame?.(() => {
      clearTimeout(late);
      setTimeout(done); // a frame callback still runs before its paint
    });
  });

/** Longest wait for the shaders. After it the first draw waits for them, as it always can. */
const PROGRAMS_LIMIT_MS = 120_000;
/** After this wait, and each time that it has doubled, the console gets the names of the shaders that are not done. */
const PROGRAMS_SLOW_MS = 4000;
/**
 * Waits until the graphics driver has built every shader that is on its way. It builds them beside the page, and a draw
 * before that would hold the whole page still until the last one is done. `onProgress` gets the share that is built.
 */
async function programsBuilt(engine: Engine, onProgress: (share: number) => void): Promise<void> {
  const began = performance.now();
  let tellAt = PROGRAMS_SLOW_MS;
  while (!timing.contextLost) {
    // Three.js has `isReady`, but its types leave it out. The list holds only programs in use, so it is read again each time.
    const all = (engine.renderer.info?.programs ?? []) as unknown as { name: string; type: string; isReady(): boolean }[];
    const pending = all.filter((program) => !program.isReady()).map(({ name, type }) => name || type);
    const waited = performance.now() - began;
    timing.programsTotal = all.length;
    timing.programsBuilt = all.length - pending.length;
    timing.programsMs = Math.round(waited);
    timing.pendingPrograms = pending;
    if (all.length) onProgress(timing.programsBuilt / all.length);
    if (!pending.length || waited >= PROGRAMS_LIMIT_MS) return;
    if (waited >= tellAt) {
      tellAt *= 2;
      logBoot(`waits for ${pending.length} of ${all.length} shaders: ${pending.slice(0, 3).join(' ')}`);
    }
    await new Promise((done) => setTimeout(done, 20));
  }
}

async function boot(screen: EntryScreen): Promise<void> {
  const engine = new Engine(screen.canvas);
  // While the scene loads, a lost context cannot be repaired: the button stays shut and the message stays.
  engine.onContextChange = (lost) => {
    timing.contextLost = lost;
    if (lost) {
      logBoot('contextLost');
      showProblem(screen, STOPPED);
    }
  };
  // First of all, because it changes the shader code that every later material is built from.
  const light = engine.enableLight();
  const effects = engine.enableScreenFX();

  loader.setProgress(0, 'Reading volcanic terrain…');
  let loaded = 0;
  const counted = async <T>(load: Promise<T>): Promise<T> => {
    const asset = await load;
    loader.setProgress((++loaded / 4) * LOADED.fetch);
    return asset;
  };
  const [eroded, pbr, assets, massifs] = await Promise.all([
    counted(ErodedTerrainData.load('./terrain/')),
    counted(loadPbrTextures(engine.renderer, './tex/')),
    counted(loadAssetKit('./models/')),
    counted(loadMountainMassifs('./mountains/')),
  ]);
  endPhase('fetchMs', 'world');
  const world = await IcelandWorldImpl.create(
    engine.renderer,
    engine.quality,
    { eroded, pbr, assets, massifs, light, mist: !effects, view: { scene: engine.scene, camera: engine.camera } },
    (share, label) => loader.setProgress(LOADED.fetch + share * (LOADED.world - LOADED.fetch), label),
  );
  timing.worldYields = world.buildTurns;
  endPhase('worldMs', 'compile');
  loader.setProgress(LOADED.world, 'Igniting northern lights…');
  await framePainted();
  // Checked before every draw, so the mirror follows the window, the quality mode and the governor.
  const sizeMirror = () => world.setReflectionSize(...engine.reflectionSize);
  sizeMirror();
  engine.setReflectionBufferGetter(() => world.getReflectionBufferSize());
  engine.scene.add(world.root);
  world.compile(engine.renderer, engine.scene, engine.camera);
  endPhase('compileMs', 'warm-up');
  engine.onBeforeRender = (renderer, scene, camera) => {
    sizeMirror();
    world.onBeforeRender(renderer, scene, camera);
  };

  const player = new PlayerController({
    canvas: screen.canvas,
    pad: screen.pad,
    camera: engine.camera,
    terrain: world.getTerrainSampler(),
    start: world.getVantagePoints()[0],
  });

  const intro = new AwakeningController();
  if (!engine.canAwaken || shouldSkipIntro(location.search)) intro.skip();
  /** Puts the opening over a camera that stands at the eye of the player. */
  const showIntro = () => {
    if (intro.isActive()) {
      const { eye, feet, yaw, pitch } = player.getPlayerState();
      const stand = { eyeHeight: eye.y - feet.y, yaw, pitch };
      applyAwakeningPose(engine.camera, intro.getPose(stand), stand);
    }
    const eyes = intro.getOverlayState();
    engine.setAwakeningState(eyes);
    world.setAwakeningClarity(eyes.audioClarity);
  };
  const introControl: IntroControl = {
    controller: intro,
    sync() {
      const { yaw, pitch } = player.getPlayerState();
      player.lookAt(yaw, pitch); // back to the standing eye first, as the opening moves the camera from there
      showIntro();
    },
  };

  screen.onEnter = (source) => player.enter(source);
  screen.onPause = () => player.pause();
  // The click that enters lands on the overlay, so every press on the canvas is one of the walk.
  screen.canvas.addEventListener('pointerdown', () => player.state === 'exploring' && intro.takeOver());
  player.onPointerType = (type) => screen.setPointerType(type);
  player.onFootstep = (step) => world.onFootstep(step);
  player.onStateChange = (state) => {
    // Only the first entry wakes the player. After a pause the opening goes on where it was.
    if (state === 'exploring' && !intro.isActive() && !intro.isFinished()) {
      intro.start();
      introControl.sync();
    }
    screen.show(state);
    // The world moves behind the entry screen and rests while paused.
    engine.setFrozen(state === 'paused');
    world.setActive(state === 'exploring');
  };

  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  const applyMotion = () => {
    player.headBob = calm.matches ? 0 : 1;
    intro.reducedMotion = calm.matches;
    world.setReducedMotion(calm.matches);
  };
  calm.addEventListener('change', applyMotion);
  applyMotion();

  // `dt` is real time, for the player, the opening and the sound. `elapsed` follows the pace of the night.
  engine.onFrame = (dt, elapsed) => {
    player.update(dt);
    const state = player.getPlayerState();
    intro.noticePlayer(state);
    intro.update(dt);
    showIntro();
    world.update(dt, elapsed, state);
    if (effects) effects.time = elapsed * (calm.matches ? REDUCED_MOTION_PACE : 1);
  };

  const setTimePace = (pace: TimePace): TimePace => {
    const next = engine.setTimePace(pace);
    screen.setTimePace(next);
    return next;
  };
  screen.onTimePaceChange = setTimePace;
  screen.onRunToggle = () => player.toggleRunning();
  player.onRunningChange = (running) => screen.setRunning(running);

  installDebug(engine, player, world, introControl, { get: () => engine.getTimePace(), set: setTimePace });

  // All first-time work happens here, behind the closed entry button, and not in the first steps.
  player.keysEnter = false;
  world.prepareAudio();
  logBoot('audio');
  await programsBuilt(engine, (share) => loader.setProgress(LOADED.world + share * (LOADED.programs - LOADED.world)));
  logBoot('programs');
  loader.setProgress(LOADED.programs, 'Warming first view…');
  await framePainted();
  engine.prewarmAwakening();
  logBoot('awaken');
  const drawable = await engine.warmUp();
  endPhase('warmUpMs', 'warm-up');
  engine.start();
  // The first live frame is on the canvas before the loader leaves it.
  await framePainted();
  if (!drawable || timing.contextLost) return;

  let losses = 0;
  engine.onContextChange = (lost) => {
    timing.contextLost = lost;
    if (lost) {
      logBoot('contextLost');
      losses++;
      player.pause();
      showProblem(screen, STOPPED);
      return;
    }
    // The scanned maps and those of the mountains have no copy in main memory. The message stays until they are back.
    const loss = losses;
    Promise.all([pbr.reload(), massifs.reload()]).then(
      () => {
        if (loss !== losses) return;
        engine.requestFrame();
        showProblem(screen, null);
      },
      (error: unknown) => console.error(error),
    );
  };
  player.keysEnter = true;
  screen.ready();
  loader.finish();
  timing.phase = 'ready';
  timing.ready = true;
  logBoot('ready');
}

const screen = new EntryScreen();
if (hasWebGL2()) {
  boot(screen).catch((error: unknown) => {
    console.error(error);
    showProblem(screen, 'Iceland did not load. Reload the page.');
  });
} else {
  showProblem(screen, 'This browser has no WebGL 2. Try another browser.');
}
