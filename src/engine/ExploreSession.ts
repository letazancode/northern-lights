import type { LookMode } from '../world/types';

export type ExploreState = 'idle' | 'exploring' | 'paused';
export type EntrySource = 'mouse' | 'keyboard' | 'touch' | 'script';

/** The parts of the Pointer Lock API that the session needs. */
export interface PointerLock {
  request(): Promise<void>;
  release(): void;
}

// Chrome refuses a new lock for about 1.25 s after Escape.
export const LOCK_RETRY_MS = 1400;

/**
 * Entry, pause and look mode.
 *
 * Entry never waits for pointer lock. Exploring starts at once with drag look, and lock takes
 * over if the browser grants it. A refused lock therefore cannot keep the player out.
 */
export class ExploreSession {
  state: ExploreState = 'idle';
  lookMode: LookMode = 'free';
  onChange: (state: ExploreState) => void = () => {};
  private retry: ReturnType<typeof setTimeout> | undefined;

  constructor(private readonly lock: PointerLock) {}

  enter(source: EntrySource): void {
    if (this.state === 'exploring') return;
    this.state = 'exploring';
    this.lookMode = source === 'touch' ? 'touch' : 'drag';
    this.onChange(this.state);
    if (source === 'mouse' || source === 'keyboard') this.requestLock(true);
  }

  pause(): void {
    if (this.state !== 'exploring') return;
    clearTimeout(this.retry);
    const wasLocked = this.lookMode === 'locked';
    this.state = 'paused';
    this.lookMode = 'free';
    if (wasLocked) this.lock.release();
    this.onChange(this.state);
  }

  /** Asks again on a plain click or Enter while in drag look. */
  recapture(): void {
    if (this.state === 'exploring' && this.lookMode !== 'locked') this.requestLock(false);
  }

  /** Call for every pointer lock change. The browser ends a lock itself on Escape. */
  lockChanged(locked: boolean): void {
    if (locked) {
      clearTimeout(this.retry);
      if (this.state === 'exploring') this.lookMode = 'locked';
      else this.lock.release(); // Granted late, after a pause.
    } else if (this.lookMode === 'locked') {
      this.pause();
    }
  }

  private requestLock(retryOnce: boolean): void {
    clearTimeout(this.retry);
    this.lock.request().catch(() => {
      if (!retryOnce || this.state !== 'exploring' || this.lookMode === 'locked') return;
      clearTimeout(this.retry);
      this.retry = setTimeout(() => this.requestLock(false), LOCK_RETRY_MS);
    });
  }
}
