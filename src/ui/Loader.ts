/** Longer than the fade in `styles.css`. A hidden tab, or a fade that never starts, must not keep the loader alive. */
export const LOADER_FADE_LIMIT_MS = 1200;

/**
 * The night sky over the page while the scene loads. All of its motion is CSS on `transform` and `opacity`, the
 * progress bar included. The browser plays that beside the page, so it stays smooth while the scene is built and the
 * page itself stands still. A loop of animation frames would stop there, so there is none.
 */
export class Loader {
  private root: HTMLElement | null;
  private readonly bar: HTMLElement | null;
  private readonly track: HTMLElement | null;
  private readonly stage: HTMLElement | null;
  private shown = 0;
  private fallback: ReturnType<typeof setTimeout> | undefined;

  // The scene must also start on a page without a loader.
  constructor(root: HTMLElement | null = document.getElementById?.('loader') ?? null) {
    this.root = root;
    this.track = root?.querySelector<HTMLElement>('.loader-track') ?? null;
    this.bar = root?.querySelector<HTMLElement>('.loader-bar') ?? null;
    this.stage = root?.querySelector<HTMLElement>('.loader-stage') ?? null;
  }

  /** Share of the work that is done, 0 to 1. The bar glides there and never runs back. */
  get progress(): number {
    return this.shown;
  }

  /** False once it has left the page. */
  get isMounted(): boolean {
    return this.root !== null;
  }

  /** `label` says what happens now. Without it the last one stays. */
  setProgress(fraction: number, label?: string): void {
    if (!this.root) return;
    if (label !== undefined && this.stage && this.stage.textContent !== label) this.stage.textContent = label;
    const next = Math.min(1, fraction);
    if (!(next > this.shown)) return; // also when it is not a number
    this.shown = next;
    this.bar?.style.setProperty('transform', `scaleX(${next.toFixed(4)})`);
    this.track?.setAttribute('aria-valuenow', String(Math.round(next * 100)));
  }

  /** Fades out over the finished scene, then leaves the page. Clicks reach the entry screen at once. */
  finish(): void {
    if (!this.root || this.fallback !== undefined) return;
    this.setProgress(1);
    this.root.addEventListener('transitionend', this.faded);
    this.fallback = setTimeout(() => this.remove(), LOADER_FADE_LIMIT_MS);
    this.root.classList.add('done');
  }

  /** Leaves the page now. Nothing of it runs after this. */
  remove(): void {
    clearTimeout(this.fallback);
    this.root?.removeEventListener('transitionend', this.faded);
    this.root?.remove();
    this.root = null;
  }

  /** The end of the bar's own glide bubbles up to here too, and must not cut the fade short. */
  private readonly faded = (event: TransitionEvent): void => {
    if (event.target === this.root && event.propertyName === 'opacity') this.remove();
  };
}
