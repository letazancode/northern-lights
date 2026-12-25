import { MOVEMENT } from '../config';

export interface MoveIntent {
  /** -1 to 1. */
  forward: number;
  /** -1 to 1, right is positive. */
  strafe: number;
  /** True runs. */
  brisk: boolean;
  /** Pace in m/s that replaces the walk and the run. Only scripts set it. */
  speed?: number;
}

const MOVE_KEYS: Record<string, readonly [forward: number, strafe: number]> = {
  KeyW: [1, 0],
  ArrowUp: [1, 0],
  KeyS: [-1, 0],
  ArrowDown: [-1, 0],
  KeyA: [0, -1],
  ArrowLeft: [0, -1],
  KeyD: [0, 1],
  ArrowRight: [0, 1],
};

const LOCKED_RAD_PER_PX = 0.0021;
const DRAG_RAD_PER_PX = 0.0038;
const TOUCH_RAD_PER_PX = 0.0052;
// Some browsers report one huge jump when a lock starts or the cursor warps.
const MAX_MOUSE_JUMP = 250;
const CLICK_SLOP = 5;
const PAD_RADIUS = 56;
const PAD_DEAD_ZONE = 0.12;
const PAD_BRISK = 1.6; // pull well past the ring to hurry
const PAD_LEASH = 2; // beyond this the ring follows the thumb

interface HeldPointer {
  id: number;
  startX: number;
  startY: number;
  x: number;
  y: number;
}

/** Turns keyboard, mouse and touch events into move and look intent. */
export class PlayerInput {
  /** A mouse click that was not a drag. */
  onClick: () => void = () => {};
  onPointerType: (type: 'mouse' | 'touch') => void = () => {};
  /** Called when running turns on or off, from the keyboard or from `setRunning`. */
  onRunningChange: (running: boolean) => void = () => {};

  private enabled = false;
  private running: boolean = MOVEMENT.defaultRunning;
  private readonly keys = new Set<string>();
  private pad: HeldPointer | null = null;
  private look: HeldPointer | null = null;
  private lookIsMouse = false;
  private yaw = 0;
  private pitch = 0;
  private readonly abort = new AbortController();

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly padElement: HTMLElement,
  ) {
    const options = { signal: this.abort.signal };
    window.addEventListener('keydown', this.keyDown, options);
    window.addEventListener('keyup', this.keyUp, options);
    document.addEventListener('mousemove', this.lockedMove, options);
    canvas.addEventListener('pointerdown', this.pointerDown, options);
    canvas.addEventListener('pointermove', this.pointerMove, options);
    canvas.addEventListener('pointerup', this.pointerUp, options);
    canvas.addEventListener('pointercancel', this.pointerUp, options);
    canvas.addEventListener('lostpointercapture', this.pointerUp, options);
    canvas.addEventListener('contextmenu', (event) => event.preventDefault(), options);
  }

  get isRunning(): boolean {
    return this.running;
  }

  /** Works while the input is disabled too, so that a button can set it before the walk. Returns the new state. */
  setRunning(on: boolean): boolean {
    if (on !== this.running) {
      this.running = on;
      this.onRunningChange(on);
    }
    return this.running;
  }

  toggleRunning(): boolean {
    return this.setRunning(!this.running);
  }

  /** Switching either way drops every held key and touch, so that nothing sticks. Running stays as the player set it. */
  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    this.keys.clear();
    this.pad = this.look = null;
    this.yaw = this.pitch = 0;
    this.drawPad();
  }

  getMove(): MoveIntent {
    let forward = 0;
    let strafe = 0;
    for (const code of this.keys) {
      const direction = MOVE_KEYS[code];
      if (!direction) continue;
      forward += direction[0];
      strafe += direction[1];
    }
    forward = Math.sign(forward);
    strafe = Math.sign(strafe);
    let brisk = this.running;

    if (this.pad) {
      const dx = (this.pad.x - this.pad.startX) / PAD_RADIUS;
      const dy = (this.pad.y - this.pad.startY) / PAD_RADIUS;
      const pull = Math.hypot(dx, dy);
      if (pull > PAD_DEAD_ZONE) {
        const amount = Math.min(1, (pull - PAD_DEAD_ZONE) / (1 - PAD_DEAD_ZONE));
        strafe += (dx / pull) * amount;
        forward -= (dy / pull) * amount;
        brisk ||= pull > PAD_BRISK;
      }
    }
    return { forward, strafe, brisk };
  }

  /** Look change in radians since the last call. */
  takeLook(): { yaw: number; pitch: number } {
    const look = { yaw: this.yaw, pitch: this.pitch };
    this.yaw = this.pitch = 0;
    return look;
  }

  dispose(): void {
    this.abort.abort();
  }

  private readonly keyDown = (event: KeyboardEvent): void => {
    if (!this.enabled) return;
    // Shortcuts belong to the browser, and macOS hides key-up events while Command is held.
    if (event.metaKey || event.ctrlKey || event.altKey) {
      this.keys.clear();
      return;
    }
    if (event.code === 'ShiftLeft' || event.code === 'ShiftRight') {
      if (!event.repeat) this.toggleRunning();
      return;
    }
    if (!(event.code in MOVE_KEYS)) return;
    event.preventDefault();
    this.keys.add(event.code);
  };

  private readonly keyUp = (event: KeyboardEvent): void => {
    this.keys.delete(event.code);
  };

  private readonly lockedMove = (event: MouseEvent): void => {
    if (!this.enabled || document.pointerLockElement !== this.canvas) return;
    if (Math.abs(event.movementX) > MAX_MOUSE_JUMP || Math.abs(event.movementY) > MAX_MOUSE_JUMP) return;
    this.turn(event.movementX, event.movementY, LOCKED_RAD_PER_PX);
  };

  private readonly pointerDown = (event: PointerEvent): void => {
    const isMouse = event.pointerType === 'mouse';
    this.onPointerType(isMouse ? 'mouse' : 'touch');
    if (!this.enabled || document.pointerLockElement) return;
    if (isMouse && event.button !== 0) return;
    const held = {
      id: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      x: event.clientX,
      y: event.clientY,
    };
    if (!isMouse && !this.pad && event.clientX < this.canvas.clientWidth / 2) {
      this.pad = held;
      this.drawPad();
    } else if (!this.look) {
      this.look = held;
      this.lookIsMouse = isMouse;
    } else {
      return;
    }
    this.canvas.setPointerCapture(event.pointerId);
  };

  private readonly pointerMove = (event: PointerEvent): void => {
    if (!this.enabled) return;
    if (event.pointerId === this.pad?.id) {
      const pad = this.pad;
      pad.x = event.clientX;
      pad.y = event.clientY;
      const pull = Math.hypot(pad.x - pad.startX, pad.y - pad.startY);
      const excess = pull - PAD_RADIUS * PAD_LEASH;
      if (excess > 0) {
        pad.startX += ((pad.x - pad.startX) / pull) * excess;
        pad.startY += ((pad.y - pad.startY) / pull) * excess;
      }
      this.drawPad();
    } else if (event.pointerId === this.look?.id && !document.pointerLockElement) {
      const scale = this.lookIsMouse ? DRAG_RAD_PER_PX : TOUCH_RAD_PER_PX;
      this.turn(event.clientX - this.look.x, event.clientY - this.look.y, scale);
      this.look.x = event.clientX;
      this.look.y = event.clientY;
    }
  };

  private readonly pointerUp = (event: PointerEvent): void => {
    if (event.pointerId === this.pad?.id) {
      this.pad = null;
      this.drawPad();
    } else if (event.pointerId === this.look?.id) {
      const { startX, startY } = this.look;
      const wasClick = Math.hypot(event.clientX - startX, event.clientY - startY) < CLICK_SLOP;
      this.look = null;
      if (this.lookIsMouse && wasClick && event.type === 'pointerup') this.onClick();
    }
  };

  /** Pointer right turns right and pointer up looks up, in every mode. */
  private turn(dx: number, dy: number, scale: number): void {
    this.yaw -= dx * scale;
    this.pitch -= dy * scale;
  }

  private drawPad(): void {
    this.padElement.classList.toggle('held', this.pad !== null);
    if (!this.pad) return;
    const { startX, startY, x, y } = this.pad;
    const shrink = Math.min(1, PAD_RADIUS / Math.max(1, Math.hypot(x - startX, y - startY)));
    this.padElement.style.setProperty('--x', `${startX}px`);
    this.padElement.style.setProperty('--y', `${startY}px`);
    const thumb = this.padElement.firstElementChild as HTMLElement;
    thumb.style.transform = `translate(${(x - startX) * shrink}px, ${(y - startY) * shrink}px)`;
  }
}
