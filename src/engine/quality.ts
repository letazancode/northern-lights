import type { WebGLRenderer } from 'three';

/** Fixed budgets for one device class. The resolution governor then works inside them. */
export interface Quality {
  readonly name: 'high' | 'medium' | 'low';
  /** Multisample count of the HDR view target. */
  readonly samples: number;
  /** Edge of the baked surface maps. */
  readonly textureSize: number;
  /** Edge of the baked mountain erosion map. */
  readonly erosionSize: number;
  /** Multiplies the ground vertex spacing. */
  readonly gridSpacing: number;
  /** Pixels in the lagoon mirror. It takes the shape of the view. */
  readonly mirrorPixels: number;
  readonly auroraSteps: number;
  readonly cobbles: number;
}

const HIGH: Quality = {
  name: 'high',
  samples: 4,
  textureSize: 1024,
  erosionSize: 2048,
  gridSpacing: 1,
  mirrorPixels: 768 * 512,
  auroraSteps: 18,
  cobbles: 1,
};

const MEDIUM: Quality = {
  name: 'medium',
  samples: 2,
  textureSize: 512,
  erosionSize: 1024,
  gridSpacing: 1.5,
  mirrorPixels: 512 * 384,
  auroraSteps: 12,
  cobbles: 0.55,
};

const LOW: Quality = {
  name: 'low',
  samples: 0,
  textureSize: 256,
  erosionSize: 512,
  gridSpacing: 2.2,
  mirrorPixels: 256 * 192,
  auroraSteps: 7,
  cobbles: 0.25,
};

/** The unmasked graphics card name where the browser gives it. */
export function gpuName(renderer: WebGLRenderer): string {
  const gl = renderer.getContext();
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  return String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
}

export function detectQuality(renderer: WebGLRenderer): Quality {
  if (/swiftshader|llvmpipe|software|basic render/i.test(gpuName(renderer))) return LOW;
  return matchMedia('(pointer: coarse)').matches ? MEDIUM : HIGH;
}

/**
 * `maximum` holds every native pixel, whatever the frame rate.
 * `adaptive` lets the resolution governor trade pixels for a steady frame rate.
 */
export type QualityMode = 'maximum' | 'adaptive';

export const QUALITY_MODES: readonly QualityMode[] = ['maximum', 'adaptive'];

export const isQualityMode = (value: unknown): value is QualityMode =>
  QUALITY_MODES.some((mode) => mode === value);

/** Phones, tablets and software renderers start adaptive. Everything else starts at maximum. */
export const defaultQualityMode = (quality: Quality): QualityMode =>
  quality.name === 'high' ? 'maximum' : 'adaptive';

const NATIVE_SAMPLES = 4;
const ADAPTIVE_MAX_PIXEL_RATIO = 2;

/** Multisample count of the HDR view target. */
export function sceneSamples(mode: QualityMode, quality: Quality, maxSamples: number): number {
  return Math.min(mode === 'maximum' ? NATIVE_SAMPLES : quality.samples, maxSamples);
}

/**
 * Pixel ratio at full render scale for a view in CSS pixels. Maximum follows the screen exactly.
 * Only `maxEdge`, the longest buffer edge the device can make, holds it back.
 */
export function fullPixelRatio(
  mode: QualityMode,
  width: number,
  height: number,
  screenRatio: number,
  maxEdge: number,
): number {
  const wanted = mode === 'maximum' ? screenRatio : Math.min(screenRatio, ADAPTIVE_MAX_PIXEL_RATIO);
  return Math.min(wanted, maxEdge / width, maxEdge / height);
}

/**
 * Screen pixels under a view. CSS sizes are rounded, so on fractional display scales they can miss
 * by a pixel, which blurs the whole picture. `measured` is the browser's exact count. It is used
 * only when it agrees with the CSS size, because emulated screens report it wrongly.
 */
export function nativePixels(
  width: number,
  height: number,
  screenRatio: number,
  measured: readonly [number, number] | null,
): [width: number, height: number] {
  const w = width * screenRatio;
  const h = height * screenRatio;
  const slack = screenRatio + 1;
  if (measured && Math.abs(measured[0] - w) <= slack && Math.abs(measured[1] - h) <= slack) {
    return [measured[0], measured[1]];
  }
  // The small term absorbs float error, such as 2159.9999 for 2160.
  return [Math.max(1, Math.floor(w + 0.01)), Math.max(1, Math.floor(h + 0.01))];
}

/** Lagoon mirror edge as a share of the view, and the most pixels it is worth. */
const REFLECTION: Record<QualityMode, { scale: number; maxPixels: number }> = {
  maximum: { scale: 0.75, maxPixels: 1536 * 864 },
  adaptive: { scale: 0.5, maxPixels: 1280 * 720 },
};

export const reflectionScale = (mode: QualityMode): number => REFLECTION[mode].scale;

/** Recommended half-float mirror size for a view buffer. It keeps the shape of the view. */
export function reflectionSize(mode: QualityMode, width: number, height: number): [width: number, height: number] {
  const { scale, maxPixels } = REFLECTION[mode];
  const share = Math.min(scale, Math.sqrt(maxPixels / (width * height)));
  return [Math.max(1, Math.round(width * share)), Math.max(1, Math.round(height * share))];
}

const STORAGE_KEY = 'elsewhere.iceland.quality';

/**
 * The one quality setting that the entry screen and the engine share. A choice made by the player
 * is saved. The device default is not, so it can still follow the hardware next time.
 */
export class QualityModeStore {
  /** `undefined` until storage has been read. */
  private chosen: QualityMode | null | undefined;
  private fallback: QualityMode = 'maximum';
  private readonly listeners = new Set<(mode: QualityMode) => void>();

  constructor(private readonly storage: () => Pick<Storage, 'getItem' | 'setItem'> = () => localStorage) {}

  get mode(): QualityMode {
    if (this.chosen === undefined) this.chosen = this.read();
    return this.chosen ?? this.fallback;
  }

  /** Used until the player chooses. */
  setDefault(mode: QualityMode): void {
    this.change(() => (this.fallback = mode));
  }

  choose(mode: QualityMode): void {
    this.change(() => (this.chosen = mode));
    try {
      this.storage().setItem(STORAGE_KEY, mode);
    } catch {
      // Private or sandboxed page. The choice lasts for this visit.
    }
  }

  /** Returns the function that stops listening. */
  subscribe(listener: (mode: QualityMode) => void): () => void {
    this.listeners.add(listener);
    return () => void this.listeners.delete(listener);
  }

  private change(apply: () => void): void {
    const before = this.mode;
    apply();
    const { mode } = this;
    if (mode !== before) for (const listener of this.listeners) listener(mode);
  }

  private read(): QualityMode | null {
    try {
      const saved = this.storage().getItem(STORAGE_KEY);
      return isQualityMode(saved) ? saved : null;
    } catch {
      return null;
    }
  }
}

export const qualityModes = new QualityModeStore();
