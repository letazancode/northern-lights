import { MOVEMENT, TIME_PACING, type TimePace } from '../config';
import type { EntrySource, ExploreState } from '../engine/ExploreSession';
import { QUALITY_MODES, type QualityMode, qualityModes } from '../engine/quality';

const QUALITY_LABELS: Record<QualityMode, string> = { maximum: 'Maximum (Native)', adaptive: 'Adaptive' };

/** How long the word for walk or run stays on a desktop screen. */
export const RUN_INDICATOR_MS = 1200;

function element<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`Missing #${id}`);
  return found as T;
}

/** The entry and pause screen, the touch-only buttons for pause and run, and the word that Shift shows. */
export class EntryScreen {
  readonly canvas = element<HTMLCanvasElement>('view');
  readonly pad = element('pad');
  onEnter: (source: EntrySource) => void = () => {};
  onPause: () => void = () => {};
  /** Optional. The engine already follows the shared setting without it. */
  onQualityModeChange?: (mode: QualityMode) => void;
  /** Asks for another pace. `setTimePace` then marks the one in use. */
  onTimePaceChange: (pace: TimePace) => void = () => {};
  /** Asks for the other gait. `setRunning` then shows it. */
  onRunToggle: () => void = () => {};

  private readonly overlay = element('overlay');
  private readonly button = element<HTMLButtonElement>('enter');
  private readonly problem = element('problem');
  private readonly run = element<HTMLButtonElement>('run');
  private readonly runIndicator = element('run-indicator');
  private runIndicatorTimer: ReturnType<typeof setTimeout> | undefined;
  /** Quality and pace. */
  private readonly choices = document.createElement('div');
  private readonly qualityButtons: Map<QualityMode, HTMLButtonElement>;
  private readonly paceButtons: Map<TimePace, HTMLButtonElement>;

  constructor(private readonly modes = qualityModes) {
    // Shut until the scene is ready, so that Tab finds nothing behind the loader.
    this.overlay.inert = true;
    this.choices.className = 'choices';
    this.button.after(this.choices);
    this.qualityButtons = this.addChoice('quality', 'Quality', QUALITY_MODES, QUALITY_LABELS, (mode) => {
      this.modes.choose(mode);
      this.onQualityModeChange?.(mode);
    });
    this.setQualityMode(this.modes.mode);
    this.modes.subscribe((mode) => this.setQualityMode(mode));
    this.paceButtons = this.addChoice('pace', 'Pace', TIME_PACING.presets, TIME_PACING.labels, (pace) => this.onTimePaceChange(pace));
    this.setTimePace(TIME_PACING.defaultPace);
    this.run.setAttribute('aria-pressed', String(MOVEMENT.defaultRunning));
    this.setPointerType(matchMedia('(hover: none) and (pointer: coarse)').matches ? 'touch' : 'mouse');

    let pointerType = '';
    this.overlay.addEventListener('pointerdown', (event) => {
      pointerType = event.pointerType;
      this.setPointerType(pointerType === 'mouse' ? 'mouse' : 'touch');
    });
    // The whole screen enters, not only the button.
    this.overlay.addEventListener('click', (event) => {
      if (this.button.disabled) return;
      // `detail` is 0 when a key or a screen reader makes the click.
      const touched = event.detail > 0 && pointerType !== '' && pointerType !== 'mouse';
      this.onEnter(event.detail === 0 ? 'keyboard' : touched ? 'touch' : 'mouse');
    });
    element('pause').addEventListener('click', () => this.onPause());
    // At the press, because a second finger beside the walking thumb often makes no click.
    let pressed = false;
    this.run.addEventListener('pointerdown', () => {
      pressed = true;
      this.onRunToggle();
    });
    this.run.addEventListener('click', (event) => {
      // Keys and screen readers make a click alone.
      if (!pressed || event.detail === 0) this.onRunToggle();
      pressed = false;
    });
  }

  ready(): void {
    this.button.disabled = false;
    this.overlay.inert = false;
  }

  show(state: ExploreState): void {
    document.body.dataset.state = state;
    const exploring = state === 'exploring';
    this.overlay.inert = exploring;
    if (exploring) {
      this.canvas.focus({ preventScroll: true });
    } else {
      this.hideRunIndicator();
      this.button.textContent = 'Resume';
      this.button.focus({ preventScroll: true });
    }
  }

  setPointerType(type: 'mouse' | 'touch'): void {
    document.body.dataset.input = type;
  }

  /** Marks the mode in use. It does not change the setting. */
  setQualityMode(mode: QualityMode): void {
    press(this.qualityButtons, mode);
  }

  /** Marks the pace in use. It does not change it. */
  setTimePace(pace: TimePace): void {
    press(this.paceButtons, pace);
  }

  /** Marks the gait in use. During a desktop walk it also shows the word for a moment. */
  setRunning(running: boolean): void {
    this.run.setAttribute('aria-pressed', String(running));
    const { state, input } = document.body.dataset;
    if (state !== 'exploring' || input !== 'mouse') return;
    clearTimeout(this.runIndicatorTimer);
    this.runIndicator.textContent = running ? 'Run' : 'Walk';
    this.runIndicator.classList.add('shown');
    this.runIndicatorTimer = setTimeout(() => this.hideRunIndicator(), RUN_INDICATOR_MS);
  }

  /** Shows a problem and blocks entry. `null` clears it. */
  showProblem(message: string | null): void {
    if (message !== null) this.overlay.inert = false; // first, or a screen reader misses the message
    this.problem.textContent = message;
    this.problem.hidden = message === null;
    this.button.hidden = message !== null;
    this.button.disabled = message !== null;
    this.choices.hidden = message !== null;
    this.run.hidden = message !== null;
  }

  private hideRunIndicator(): void {
    clearTimeout(this.runIndicatorTimer);
    this.runIndicator.classList.remove('shown');
  }

  /** A row of buttons, one of them pressed. It lives inside the overlay, so it leaves the screen, the tab order and the mouse with it. */
  private addChoice<T extends string | number>(
    id: string,
    name: string,
    values: readonly T[],
    labels: Readonly<Record<T, string>>,
    choose: (value: T) => void,
  ): Map<T, HTMLButtonElement> {
    const group = document.createElement('div');
    group.id = id;
    group.className = 'choice';
    group.setAttribute('role', 'group');
    group.setAttribute('aria-label', name);
    const buttons = new Map<T, HTMLButtonElement>();
    for (const value of values) {
      // Real buttons: Enter and Space on any other element start the walk.
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = labels[value];
      button.addEventListener('click', () => choose(value));
      buttons.set(value, button);
      group.append(button);
    }
    // A click anywhere else on the overlay starts the walk.
    group.addEventListener('click', (event) => event.stopPropagation());
    this.choices.append(group);
    return buttons;
  }
}

function press<T>(buttons: ReadonlyMap<T, HTMLButtonElement>, chosen: T): void {
  for (const [value, button] of buttons) button.setAttribute('aria-pressed', String(value === chosen));
}
