export const RENDER_SCALES = [1, 0.85, 0.72, 0.6, 0.5] as const;

const WINDOW = 45; // frames per decision
const SLOW_MS = 20; // below 50 fps
const SMOOTH_MS = 17.6; // holds 60 fps, or better on fast screens
const SLOW_WINDOWS = 2; // one bad window is a hitch, two are a trend
const FIRST_RAISE_MS = 8_000;
const FAILED_RAISE_MS = 15_000; // a raise that drops again this soon has failed
const MAX_FAILED_RAISES = 3;
const STALL_MS = 250; // tab switch or debugger, not render cost

/**
 * Chooses a render scale from real frame intervals.
 *
 * It drops quickly and climbs slowly. Each climb that fails doubles the wait before the next
 * one, and three failures end climbing to that tier, so the picture cannot pulse forever.
 * If even the lowest tier does not help, pixels are not the bottleneck and full quality returns.
 */
export class AdaptiveResolution {
  private tier = 0;
  private samples: number[] = [];
  private slowWindows = 0;
  private smoothFor = 0;
  private sinceChange = 0;
  private lastChangeWasRaise = false;
  private raiseWait = FIRST_RAISE_MS;
  private failedRaises = new Map<number, number>();
  private slowAtFullScale = 0;
  private pinned: number | null = null;
  private stopped = false;

  get scale(): number {
    return this.pinned ?? RENDER_SCALES[this.tier]!;
  }

  /** True when lower resolution did not help, so the governor stopped trying. */
  get gaveUp(): boolean {
    return this.stopped;
  }

  /** Holds one scale for native captures. `null` returns to automatic. */
  pin(scale: number | null): void {
    this.pinned = scale === null ? null : Math.min(1, Math.max(0.25, scale));
    this.forgetRecent();
  }

  /** Call after a pause, so that old samples do not affect the next decision. */
  forgetRecent(): void {
    this.samples.length = 0;
    this.slowWindows = 0;
    this.smoothFor = 0;
  }

  /** Feeds one frame interval. Returns true when `scale` changed. */
  sample(intervalMs: number): boolean {
    if (this.pinned !== null || this.stopped || intervalMs > STALL_MS) return false;
    this.sinceChange += intervalMs;
    this.samples.push(intervalMs);
    if (this.samples.length < WINDOW) return false;

    const sorted = this.samples.sort((a, b) => a - b);
    const median = sorted[WINDOW >> 1]!;
    const total = sorted.reduce((sum, ms) => sum + ms, 0);
    this.samples = [];

    if (median > SLOW_MS) {
      this.smoothFor = 0;
      return ++this.slowWindows >= SLOW_WINDOWS && this.drop(median);
    }
    this.slowWindows = 0;
    this.smoothFor = median <= SMOOTH_MS ? this.smoothFor + total : 0;
    return this.smoothFor >= this.raiseWait && this.raise();
  }

  private drop(median: number): boolean {
    if (this.tier === 0) this.slowAtFullScale = median;
    if (this.lastChangeWasRaise && this.sinceChange < FAILED_RAISE_MS) {
      this.failedRaises.set(this.tier, (this.failedRaises.get(this.tier) ?? 0) + 1);
      this.raiseWait *= 2;
    }
    if (this.tier === RENDER_SCALES.length - 1) {
      if (median < this.slowAtFullScale * 0.9) return false; // It helps. Stay here.
      this.stopped = true;
      return this.moveTo(0, false);
    }
    return this.moveTo(this.tier + 1, false);
  }

  private raise(): boolean {
    const next = this.tier - 1;
    if (next < 0 || (this.failedRaises.get(next) ?? 0) >= MAX_FAILED_RAISES) return false;
    return this.moveTo(next, true);
  }

  private moveTo(tier: number, isRaise: boolean): boolean {
    this.tier = tier;
    this.lastChangeWasRaise = isRaise;
    this.sinceChange = 0;
    this.forgetRecent();
    return true;
  }
}
