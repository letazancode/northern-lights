import { AgXToneMapping, Color, InstancedMesh, type Object3D, PerspectiveCamera, Scene, SRGBColorSpace, WebGLRenderer } from 'three';
import { isTimePace, TIME_PACING, type TimePace } from '../config';
import { AdaptiveResolution } from './AdaptiveResolution';
import type { AwakeningOverlayState } from './AwakeningIntro';
import { LightTransport, NEAR_SHADOW_LAYER } from './LightTransport';
import { PostPipeline } from './PostPipeline';
import {
  defaultQualityMode,
  detectQuality,
  fullPixelRatio,
  gpuName,
  isQualityMode,
  nativePixels,
  type Quality,
  type QualityMode,
  qualityModes,
  reflectionScale,
  reflectionSize,
  sceneSamples,
} from './quality';
import { ScreenSpaceFX } from './ScreenSpaceFX';

export const MAX_DT = 0.05;
const BASE_FOV = 62;
const MAX_FOV = 82;
const MIN_HORIZONTAL_FOV = 46;

/** A whole draw this fast, in ms, has no first-time work left in it. */
const WARM_PASS_MS = 50;
/** Time for repeats after the first warm-up draw. It keeps slow devices from waiting for a speed they never reach. */
const WARM_REPEAT_MS = 1500;
/** A driver that never reports back must not keep the player out. */
const FENCE_LIMIT_MS = 10_000;

/** Draws in each part of `profileGpuPasses`: first the ones that are not timed, then the ones that are. */
const PROFILE_WARM_UP = 5;
const PROFILE_TIMED = 10;
/** Tries for one part when the graphics card says that its clock was disturbed. */
const PROFILE_TRIES = 3;

/** The objects of the world that `profileGpuPasses` can hide, by the name of their pass. */
export type GpuPassObjects = Readonly<Partial<Record<'sky' | 'ground' | 'massifs' | 'water' | 'propsIce', readonly Object3D[]>>>;

/** `EXT_disjoint_timer_query_webgl2`. The types of the browser leave it out. */
interface TimerQueries {
  readonly TIME_ELAPSED_EXT: number;
  readonly GPU_DISJOINT_EXT: number;
}

const middle = (values: readonly number[]): number => {
  const sorted = [...values].sort((a, b) => a - b);
  const half = sorted.length >> 1;
  return sorted.length % 2 ? sorted[half]! : (sorted[half - 1]! + sorted[half]!) / 2;
};

export interface EngineMetrics {
  /** Share of the full pixel ratio in use, 0.5 to 1. */
  renderScale: number;
  pixelRatio: number;
  drawingBuffer: [width: number, height: number];
  fps: number;
  /** Mean time between displayed frames. Includes the wait for the screen. */
  frameTimeMs: number;
  /** Mean time spent in update and draw calls on the CPU. */
  cpuTimeMs: number;
  drawCalls: number;
  triangles: number;
  geometries: number;
  textures: number;
  resolutionGaveUp: boolean;
  qualityMode: QualityMode;
  /** Canvas pixels that the browser really allocated. */
  outputBuffer: [width: number, height: number];
  /** Pixels of the target that the scene is drawn to, before glow and tone mapping. */
  internalSceneBuffer: [width: number, height: number];
  /** Multisample count of that target. */
  postSamples: number;
  /** Null until the world registers its mirror. */
  reflectionBuffer: [width: number, height: number] | null;
  maxTextureSize: number;
  webglRenderer: string;
  /**
   * Estimate from the size and format of the canvas, scene, glow, light and mirror buffers. It leaves out
   * the world's own textures and meshes, and the browser's copies: WebGL cannot report those.
   */
  estimatedTextureBytes: number;
}

/** `dt` is always real time. `elapsed` is the time of the night, which a live game can run faster. */
export type FrameCallback = (dt: number, elapsed: number) => void;

export function hasWebGL2(): boolean {
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
    return gl !== null;
  } catch {
    return false;
  }
}

/** Widens the vertical view on narrow screens so that portrait phones still see a landscape. */
export function verticalFov(aspect: number): number {
  const needed = 2 * Math.atan(Math.tan((MIN_HORIZONTAL_FOV * Math.PI) / 360) / aspect);
  return Math.min(MAX_FOV, Math.max(BASE_FOV, (needed * 180) / Math.PI));
}

/**
 * Owns the renderer, the clock and the frame loop.
 *
 * Live: the screen drives time. Frozen (paused): a frame is drawn only when something changes.
 * Manual (tests): time moves only through `step` and `seek`.
 */
export class Engine {
  readonly renderer: WebGLRenderer;
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera(BASE_FOV, 1, 0.08, 6000);
  onFrame: FrameCallback = () => {};
  onContextChange: (lost: boolean) => void = () => {};
  /** Runs inside every draw, live or manual, just before the main view. For reflection passes. */
  onBeforeRender?: (renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera) => void;
  readonly quality: Quality;

  /** Sampled in adaptive mode only. Maximum mode holds a new one, which stays at full scale. */
  private resolution = new AdaptiveResolution();
  private mode: QualityMode;
  private pinnedScale: number | null = null;
  private readonly forgetMode: () => void;
  private readonly observers: ResizeObserver[] = [];
  /** Exact screen pixels under the canvas, where the browser reports them. */
  private measured: [number, number] | null = null;
  private sizeKey = '';
  private readonly maxTextureSize: number;
  /** Longest edge that both textures and render buffers allow. */
  private readonly maxBufferEdge: number;
  private readonly canvasSamples: number;
  private readonly gpu: string;
  private reflectionBuffer: () => [number, number] | null = () => null;
  /** HDR glow and output. Null where float targets are missing: the canvas is drawn directly. */
  private readonly post: PostPipeline | null;
  private light: LightTransport | null = null;
  private effects: ScreenSpaceFX | null = null;
  private elapsed = 0;
  /** How much faster than real time the night passes in the live loop. Never saved, so every page starts at the default. */
  private timePace: TimePace = TIME_PACING.defaultPace;
  private frozen = false;
  private manual = false;
  private dirty = true;
  private lost = false;
  /** Holds the live loop while `profileGpuPasses` measures. */
  private profiling = false;
  private lastTime = 0;
  private frameMs = 0;
  private cpuMs = 0;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly modes = qualityModes,
  ) {
    this.renderer = new WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    // AgX keeps the 557.7 nm green a true emerald. ACES turns it lime.
    this.renderer.toneMapping = AgXToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.outputColorSpace = SRGBColorSpace;
    // Reset by hand, so that reflection and post passes count toward one frame.
    this.renderer.info.autoReset = false;
    this.scene.background = new Color('#03060a');
    this.camera.rotation.order = 'YXZ';
    this.camera.layers.enable(NEAR_SHADOW_LAYER);
    this.quality = detectQuality(this.renderer);
    this.gpu = gpuName(this.renderer);
    const gl = this.renderer.getContext();
    this.maxTextureSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE));
    this.maxBufferEdge = Math.min(this.maxTextureSize, Number(gl.getParameter(gl.MAX_RENDERBUFFER_SIZE)));
    this.canvasSamples = Number(gl.getParameter(gl.SAMPLES));
    modes.setDefault(defaultQualityMode(this.quality));
    this.mode = modes.mode;
    this.forgetMode = modes.subscribe((mode) => this.applyMode(mode));
    this.post = PostPipeline.create(this.renderer, this.scene, this.camera, this.wantedSamples());

    canvas.addEventListener('webglcontextlost', this.handleLost);
    canvas.addEventListener('webglcontextrestored', this.handleRestored);
    this.resize();
    this.observeSize('content-box');
    // Also notices a move to a screen with another scale, where the CSS size can stay the same.
    this.observeSize('device-pixel-content-box');
  }

  /**
   * Adds the moon, its shadows and the image based light. Call it before any world material exists, because it
   * changes the shader code that those materials are built from. The world then leaves its own lamps and fog out.
   */
  enableLight(): LightTransport {
    return (this.light ??= new LightTransport(this.renderer, this.scene, this.quality));
  }

  /**
   * Adds corner shade, contact shadows and mist. Null without float targets, and on software renderers, which
   * are too slow for it. The world then draws its own mist.
   */
  enableScreenFX(): ScreenSpaceFX | null {
    if (!this.post || this.quality.name === 'low') return null;
    if (!this.effects) {
      const { uniforms, shadows } = this.enableLight();
      this.effects = new ScreenSpaceFX({ level: this.quality.name === 'high' ? 'full' : 'light', light: uniforms, shadows });
      this.post.setScreenFX(this.effects);
    }
    return this.effects;
  }

  /** False where float targets are missing. Then there are no eyelids, and the opening must be skipped. */
  get canAwaken(): boolean {
    return this.post !== null;
  }

  prewarmAwakening(): void {
    this.post?.prewarmAwakening(this.renderer);
  }

  setAwakeningState(state: Pick<AwakeningOverlayState, 'eyelidOpen' | 'blurStrength'>): void {
    this.post?.setAwakeningState(state);
  }

  start(): void {
    this.renderer.setAnimationLoop(this.loop);
  }

  /**
   * Draws everything once, also what the camera cannot see, and waits until the graphics card is done.
   * Shaders, meshes and textures otherwise reach the driver at first sight, as stalls in the first walk.
   * Repeats until a draw is quick. Time and culling stay as they were. False when the context is lost.
   */
  async warmUp(): Promise<boolean> {
    this.onFrame(0, this.elapsed);
    let repeatsEnd = Infinity;
    while (!this.lost) {
      const begin = performance.now();
      this.drawUnculled();
      await this.graphicsDone();
      const now = performance.now();
      if (now - begin < WARM_PASS_MS || now >= repeatsEnd) break;
      if (repeatsEnd === Infinity) repeatsEnd = now + WARM_REPEAT_MS;
    }
    return !this.lost;
  }

  get time(): number {
    return this.elapsed;
  }

  getTimePace(): TimePace {
    return this.timePace;
  }

  /** Speeds up the night and never the player. `step` and `seek` ignore it. Returns the pace in use. */
  setTimePace(pace: TimePace): TimePace {
    if (!isTimePace(pace)) throw new RangeError(`Unknown pace "${String(pace)}". Use ${TIME_PACING.presets.join(', ')}`);
    return (this.timePace = pace);
  }

  setFrozen(frozen: boolean): void {
    this.frozen = frozen;
    this.lastTime = 0;
    this.resolution.forgetRecent();
    this.requestFrame();
  }

  /** Draws once more while frozen. After a teleport, `moved` also asks for all shadow maps again. */
  requestFrame(moved = false): void {
    this.dirty = true;
    if (moved) this.light?.shadows.invalidate();
  }

  setManual(manual: boolean): void {
    this.manual = manual;
    this.lastTime = 0;
    this.resolution.forgetRecent();
  }

  get isManual(): boolean {
    return this.manual;
  }

  /** Runs whole fixed steps and draws once. The same calls always give the same state. */
  step(seconds: number, fixedDt = 1 / 60): void {
    const dt = Math.min(MAX_DT, Math.max(1 / 1000, fixedDt));
    const count = Math.max(1, Math.round(seconds / dt));
    for (let i = 0; i < count; i++) this.advance(dt);
    this.draw();
  }

  /** Jumps to a simulation time without moving the player. Draws all shadow maps again, so no earlier frame is left in it. */
  seek(elapsed: number): void {
    this.elapsed = Math.max(0, elapsed);
    this.light?.shadows.invalidate();
    this.onFrame(0, this.elapsed);
    this.draw();
  }

  /** Holds one render scale in either quality mode. `null` gives it back to the mode. */
  pinRenderScale(scale: number | null): void {
    this.pinnedScale = scale;
    this.resolution.pin(scale);
    this.resize();
  }

  get qualityMode(): QualityMode {
    return this.mode;
  }

  /** Takes effect at once and is saved as the player's choice. */
  setQualityMode(mode: QualityMode): QualityMode {
    if (!isQualityMode(mode)) throw new Error(`Unknown quality mode "${String(mode)}". Use maximum or adaptive`);
    this.modes.choose(mode);
    return this.mode;
  }

  /** Recommended mirror edge as a share of the view, before the pixel limit in `reflectionSize`. */
  get reflectionScale(): number {
    return reflectionScale(this.mode);
  }

  /** Recommended half-float mirror size for the current view and mode. */
  get reflectionSize(): [width: number, height: number] {
    return reflectionSize(this.mode, this.canvas.width, this.canvas.height);
  }

  /** The world reports the real size of its mirror here, for `metrics`. */
  setReflectionBufferGetter(getter: (() => [width: number, height: number] | null) | null): void {
    this.reflectionBuffer = getter ?? (() => null);
  }

  /** PNG data URL of a fresh frame at the drawing-buffer size. */
  capture(): string {
    this.draw();
    return this.canvas.toDataURL('image/png');
  }

  metrics(): EngineMetrics {
    const { render, memory } = this.renderer.info;
    const gl = this.renderer.getContext();
    const outputBuffer: [number, number] = [gl.drawingBufferWidth, gl.drawingBufferHeight];
    const reflection = this.reflectionBuffer();
    return {
      renderScale: this.resolution.scale,
      pixelRatio: this.renderer.getPixelRatio(),
      drawingBuffer: [this.canvas.width, this.canvas.height],
      fps: this.frameMs > 0 ? 1000 / this.frameMs : 0,
      frameTimeMs: this.frameMs,
      cpuTimeMs: this.cpuMs,
      drawCalls: render.calls,
      triangles: render.triangles,
      geometries: memory.geometries,
      textures: memory.textures,
      resolutionGaveUp: this.resolution.gaveUp,
      qualityMode: this.mode,
      outputBuffer,
      internalSceneBuffer: this.post?.sceneSize ?? outputBuffer,
      postSamples: this.post?.samples ?? this.canvasSamples,
      reflectionBuffer: reflection,
      maxTextureSize: this.maxTextureSize,
      webglRenderer: this.gpu,
      estimatedTextureBytes: this.estimateBytes(outputBuffer, reflection),
    };
  }

  /**
   * Time on the graphics card for the picture as it is now, in ms, and what each part of it adds. It costs nothing until
   * a test calls it, and it moves neither time nor player.
   *
   * `fullFrameMs` is the whole frame. For each part, `no<Part>Ms` is the frame without it, and `<part>Ms` is the
   * difference from the whole frames just before and after. A hidden object is also gone from the mirror and from the first
   * shadow map, and it no longer hides what is behind it. So the parts do not add up to the frame, and noise can put a
   * small one below 0. `shadowsMs` is the drawing of the first map, as in every frame. `cascade1Ms` and `cascade2Ms` are
   * what a frame pays more when it draws that far map again. A part that this scene does not have is left out.
   *
   * Time stands still in all of these, so they lack what the world draws again only when the clock moves, such as the soft light of
   * the sky. `liveFullFrameMs` is the whole frame of a live game: each draw is 1/60 s after the last. Then the old moment comes back.
   *
   * `timerQueries` is 1 for times from the clock of the graphics card. It is 0 where there is none: the times then
   * run until the picture can be read back, so they hold work of the processor too. (`gl.finish` does not wait in Chrome.)
   */
  async profileGpuPasses(objects: GpuPassObjects = {}): Promise<Record<string, number>> {
    if (this.profiling) throw new Error('A measurement already runs');
    if (this.lost) throw new Error('The graphics context is lost');
    const { shadowMap } = this.renderer;
    const { effects, light } = this;
    // Each entry changes one thing and gives back the function that puts it back.
    const parts: [name: string, change: () => () => void][] = [];
    for (const name of ['sky', 'ground', 'massifs', 'water', 'propsIce'] as const) {
      const hidden = objects[name] ?? [];
      if (!hidden.length) continue;
      parts.push([name, () => {
        const before = hidden.map(({ visible }) => visible);
        for (const object of hidden) object.visible = false;
        return () => hidden.forEach((object, i) => (object.visible = before[i]!));
      }]);
    }
    if (effects) {
      parts.push(['screenFx', () => {
        const { enabled } = effects;
        effects.setEnabled(false);
        return () => effects.setEnabled(enabled);
      }]);
    }
    if (light) {
      parts.push(['shadows', () => {
        // Three.js then draws no map. The materials keep their programs and read the maps that are there.
        const { enabled } = shadowMap;
        shadowMap.enabled = false;
        return () => void (shadowMap.enabled = enabled);
      }]);
    }

    this.profiling = true;
    try {
      const gl = this.renderer.getContext() as WebGL2RenderingContext;
      const timer = gl.getExtension('EXT_disjoint_timer_query_webgl2') as TimerQueries | null;
      const size = [gl.drawingBufferWidth, gl.drawingBufferHeight] as const;
      const result: Record<string, number> = { fullFrameMs: 0 };
      const whole = [await this.timeDraws(gl, timer)];
      const compare = async (measure: () => Promise<number>): Promise<[own: number, change: number]> => {
        const own = await measure();
        whole.push(await this.timeDraws(gl, timer));
        return [own, own - (whole.at(-2)! + whole.at(-1)!) / 2];
      };
      for (const [name, change] of parts) {
        const [own, less] = await compare(() => this.timeDraws(gl, timer, change));
        result[`no${name[0]!.toUpperCase()}${name.slice(1)}Ms`] = own;
        result[`${name}Ms`] = -less;
      }
      for (const i of light ? [1, 2] : []) {
        const { shadow } = light!.shadows.lights[i]!;
        const [, more] = await compare(() => this.timeDraws(gl, timer, undefined, () => void (shadow.needsUpdate = true)));
        result[`cascade${i}Ms`] = more;
      }
      const { elapsed } = this;
      const at = (moment: number) => this.onFrame(0, (this.elapsed = moment));
      let ticks = 0;
      const clock = () => ((ticks = 0), () => at(elapsed));
      result.liveFullFrameMs = await this.timeDraws(gl, timer, clock, () => at(elapsed + ++ticks / 60), true);
      if (gl.drawingBufferWidth !== size[0] || gl.drawingBufferHeight !== size[1]) throw new Error('The view changed its size during the measurement');
      result.fullFrameMs = middle(whole);
      for (const name in result) result[name] = Math.round(result[name]! * 1000) / 1000;
      return { ...result, width: size[0], height: size[1], timerQueries: timer ? 1 : 0 };
    } finally {
      this.profiling = false;
      this.lastTime = 0;
      this.resolution.forgetRecent();
      // The last timed picture can lack a part, also when a draw failed.
      this.requestFrame();
      this.draw();
    }
  }

  /**
   * Middle time of some draws. `change` holds only while the draws are sent, without a pause, and is taken back before
   * anything else can run. So no other frame, picture or test ever sees it.
   */
  private async timeDraws(gl: WebGL2RenderingContext, timer: TimerQueries | null, change?: () => () => void, beforeEach?: () => void, live = false): Promise<number> {
    for (let attempt = 0; attempt < PROFILE_TRIES; attempt++) {
      if (this.lost) break;
      const times: number[] = [];
      const queries: WebGLQuery[] = [];
      const pixel = new Uint8Array(4);
      /** Returns only when every draw so far is done. */
      const settle = () => gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
      if (timer) gl.getParameter(timer.GPU_DISJOINT_EXT); // reading it forgets old faults
      try {
        const restore = change?.();
        try {
          for (let i = 0; i < PROFILE_WARM_UP + PROFILE_TIMED; i++) {
            beforeEach?.();
            const query = timer && i >= PROFILE_WARM_UP ? gl.createQuery() : null;
            if (query) {
              queries.push(query);
              gl.beginQuery(timer!.TIME_ELAPSED_EXT, query);
              try {
                this.draw(live);
              } finally {
                gl.endQuery(timer!.TIME_ELAPSED_EXT);
              }
            } else if (timer) {
              this.draw(live);
            } else {
              settle();
              const begin = performance.now();
              this.draw(live);
              settle();
              if (i >= PROFILE_WARM_UP) times.push(performance.now() - begin);
            }
          }
        } finally {
          restore?.();
        }
        if (!timer) return middle(times);
        gl.flush();
        const limit = performance.now() + FENCE_LIMIT_MS;
        while (!this.lost && !queries.every((query) => gl.getQueryParameter(query, gl.QUERY_RESULT_AVAILABLE))) {
          if (performance.now() > limit) throw new Error('The graphics card gave no times');
          await new Promise((done) => setTimeout(done, 1));
        }
        if (this.lost) break;
        if (gl.getParameter(timer.GPU_DISJOINT_EXT)) continue;
        return middle(queries.map((query) => Number(gl.getQueryParameter(query, gl.QUERY_RESULT)) / 1e6));
      } finally {
        for (const query of queries) gl.deleteQuery(query);
      }
    }
    throw new Error(this.lost ? 'The graphics context is lost' : 'The clock of the graphics card was disturbed. Measure again');
  }

  dispose(): void {
    this.renderer.setAnimationLoop(null);
    this.forgetMode();
    for (const observer of this.observers) observer.disconnect();
    this.post?.setScreenFX(null);
    this.effects?.dispose();
    this.light?.dispose();
    this.post?.dispose();
    this.canvas.removeEventListener('webglcontextlost', this.handleLost);
    this.canvas.removeEventListener('webglcontextrestored', this.handleRestored);
    this.renderer.dispose();
  }

  private readonly loop = (now: number): void => {
    if (this.manual || this.lost || this.profiling) return;
    if (this.frozen) {
      if (this.dirty) this.draw();
      return;
    }
    const interval = this.lastTime > 0 ? now - this.lastTime : 0;
    this.lastTime = now;
    if (interval > 0) {
      this.frameMs += (interval - this.frameMs) * (this.frameMs === 0 ? 1 : 0.08);
      if (this.mode === 'adaptive' && this.resolution.sample(interval)) this.resize();
    }
    const begin = performance.now();
    this.advance(Math.min(MAX_DT, interval / 1000), this.timePace);
    this.draw(true);
    this.cpuMs += (performance.now() - begin - this.cpuMs) * 0.08;
  };

  private advance(dt: number, pace = 1): void {
    this.elapsed += dt * pace;
    this.onFrame(dt, this.elapsed);
  }

  /** `live` only for frames of the running clock. All others get every shadow map at once, so a still is always the same. */
  private draw(live = false): void {
    if (this.lost) return;
    this.dirty = false;
    if (this.light) this.light.shadows.live = live;
    this.renderer.info.reset();
    this.camera.updateMatrixWorld();
    this.onBeforeRender?.(this.renderer, this.scene, this.camera);
    if (this.post) this.post.render();
    else this.renderer.render(this.scene, this.camera);
  }

  /** The same picture as `draw`: what culling skips is outside the view, and an empty set of copies draws nothing. */
  private drawUnculled(): void {
    const culled: Object3D[] = [];
    // Meshes for other distances. Showing them with no copies sends their shape to the graphics card now.
    const spare: InstancedMesh[] = [];
    this.scene.traverse((object) => {
      if (object.frustumCulled) culled.push(object);
      if (object instanceof InstancedMesh && !object.visible && object.count === 0) spare.push(object);
    });
    for (const object of culled) object.frustumCulled = false;
    for (const object of spare) object.visible = true;
    try {
      this.draw();
    } finally {
      for (const object of culled) object.frustumCulled = true;
      for (const object of spare) object.visible = false;
    }
  }

  /** Waits without blocking the page. Uses timers, because a hidden tab gets no animation frames. */
  private async graphicsDone(): Promise<void> {
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (!fence) return;
    gl.flush();
    const limit = performance.now() + FENCE_LIMIT_MS;
    do {
      await new Promise((done) => setTimeout(done, 1));
    } while (!this.lost && gl.clientWaitSync(fence, 0, 0) === gl.TIMEOUT_EXPIRED && performance.now() < limit);
    gl.deleteSync(fence);
  }

  private applyMode(mode: QualityMode): void {
    this.mode = mode;
    // A new governor: old frame times say nothing about the new mode.
    this.resolution = new AdaptiveResolution();
    this.resolution.pin(this.pinnedScale);
    this.post?.setSamples(this.wantedSamples());
    this.resize();
  }

  private wantedSamples(): number {
    return sceneSamples(this.mode, this.quality, this.renderer.capabilities.maxSamples);
  }

  private estimateBytes([width, height]: [number, number], reflection: [number, number] | null): number {
    // The canvas has 8-bit colour and depth, 4 bytes each. With multisampling it resolves to plain colour.
    const canvas = width * height * (this.canvasSamples > 0 ? this.canvasSamples * 8 + 4 : 8);
    // The mirror has half-float colour and depth.
    const mirror = reflection ? reflection[0] * reflection[1] * 12 : 0;
    return canvas + mirror + (this.post?.estimatedBytes ?? 0) + (this.light?.estimatedBytes ?? 0);
  }

  private observeSize(box: ResizeObserverBoxOptions): void {
    const observer = new ResizeObserver((entries) => {
      const size = entries.at(-1)?.devicePixelContentBoxSize?.[0];
      this.measured = size ? [size.inlineSize, size.blockSize] : null;
      if (this.viewSize().key !== this.sizeKey) this.resize();
    });
    try {
      observer.observe(this.canvas, { box });
      this.observers.push(observer);
    } catch {
      // Safari has no device-pixel box. The content box still reports every layout change.
    }
  }

  private viewSize(): { width: number; height: number; screenRatio: number; native: [number, number]; key: string } {
    const width = Math.max(1, this.canvas.clientWidth);
    const height = Math.max(1, this.canvas.clientHeight);
    const screenRatio = window.devicePixelRatio || 1;
    const native = nativePixels(width, height, screenRatio, this.measured);
    return { width, height, screenRatio, native, key: [width, height, screenRatio, ...native].join() };
  }

  private resize(): void {
    const { width, height, screenRatio, native, key } = this.viewSize();
    this.sizeKey = key;
    // Three.js multiplies and rounds down. The small term keeps an exact size from losing a pixel.
    const cssWidth = (native[0] + 0.01) / screenRatio;
    const cssHeight = (native[1] + 0.01) / screenRatio;
    const full = fullPixelRatio(this.mode, cssWidth, cssHeight, screenRatio, this.maxBufferEdge);
    this.renderer.setDrawingBufferSize(cssWidth, cssHeight, full * this.resolution.scale);
    this.post?.setSize(this.canvas.width, this.canvas.height);
    this.camera.aspect = width / height;
    this.camera.fov = verticalFov(this.camera.aspect);
    this.camera.updateProjectionMatrix();
    // Resizing clears the canvas. Draw now, or a paused view would flash black.
    this.draw();
  }

  private readonly handleLost = (event: Event): void => {
    event.preventDefault();
    this.lost = true;
    this.onContextChange(true);
  };

  private readonly handleRestored = (): void => {
    this.lost = false;
    this.lastTime = 0;
    this.requestFrame();
    this.onContextChange(false);
  };
}
