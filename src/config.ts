/*
 * The settings of the scene that are safe to change by hand. Speeds are in m/s, lengths in metres, times in seconds.
 * `npm run dev` shows a change at once.
 */

/** How the player moves. */
export const MOVEMENT = {
  /** The normal pace. */
  walkSpeed: 3.4,
  /** The pace while running is on. Shift turns it on and off. */
  runSpeed: 7.5,
  /** True starts the game with running on. */
  defaultRunning: false,
  /** Head bob reaches full size near this speed and then stops growing, so that a run stays calm to look at. */
  bobReferenceSpeed: 1.9,
  /** The steepest ground that holds the player, in degrees. */
  maxSlopeDeg: 38,
  /** Height of the camera above the ground. */
  eyeHeight: 1.72,
};

/** How fast the night passes. Each preset needs a label. */
export const TIME_PACING = {
  presets: [1, 2, 4] as const,
  defaultPace: 1 as const,
  labels: { 1: '1× Calm', 2: '2× Brisk', 4: '4× Fast' } as const,
};

export type TimePace = (typeof TIME_PACING.presets)[number];

export const isTimePace = (v: unknown): v is TimePace => (TIME_PACING.presets as readonly unknown[]).includes(v);

/** Length of one full aurora cycle at pace 1. */
export const AURORA_CYCLE_S = 210;

/**
 * Speeds of the scripted walks in the video captures. They are separate from `MOVEMENT`, so that a change to the player
 * keeps the framing and the timing of each film. Send one as `speed` in `MoveIntent`.
 */
export const CAPTURE_WALK_SPEEDS = { walk: 1.9, brisk: 4.0 } as const;
