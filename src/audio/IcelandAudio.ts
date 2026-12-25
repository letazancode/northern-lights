import { awakeningAudio } from '../engine/AwakeningIntro';
import type { AuroraPhase, Footstep, PlayerState } from '../world/types';
import {
  addBurst, addThump, between, clamp, limitPeak, renderFootstep,
} from './FootstepSynth';
import { createRandom, type Random, renderAmphitheaterIR, type Samples } from './ReverbIR';

/* ---------- pure sound math: no browser needed ---------- */

const smoothstep = (a: number, b: number, v: number) => {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
/** Even steps in pitch or decibels, which is how people hear them. */
const glide = (a: number, b: number, t: number) => a * (b / a) ** t;

export const MUTE_RAMP = 0.06;
const FADE_IN = 0.4;

/** Real height in metres where the shore air ends and the full ridge wind starts. */
export const SHORE_HEIGHT = 2;
export const RIDGE_HEIGHT = 26;

export interface WindProfile {
  /** The body of the wind: a 70–220 Hz hum that rises to a 260–580 Hz breeze. */
  bodyHz: number;
  bodyQ: number;
  bodyGain: number;
  /** The hollow 750–1450 Hz whistle over exposed rock. Silent at the shore. */
  whistleHz: number;
  whistleGain: number;
  /** Part of the level that gusts add and remove. */
  gustDepth: number;
}

/** Wind for a ground height in metres. Nothing in it falls as the player climbs. */
export function windProfile(height: number): WindProfile {
  const t = smoothstep(SHORE_HEIGHT, RIDGE_HEIGHT, height);
  return {
    bodyHz: glide(124, 388, t),
    bodyQ: lerp(0.83, 1.21, t),
    bodyGain: glide(0.3, 1.4, t),
    whistleHz: glide(900, 1043, t),
    whistleGain: 1.1 * t ** 1.5,
    gustDepth: lerp(0.12, 0.32, t),
  };
}

/** Slow gust from -1 to 1. The periods share no common beat, so it does not repeat. */
export function gust(time: number, offset = 0): number {
  return (
    0.5 * Math.sin(time * 0.331 + offset) +
    0.3 * Math.sin(time * 0.787 + offset * 2.3 + 1.7) +
    0.2 * Math.sin(time * 1.459 + offset * 3.1 + 4.1)
  );
}

/** Waves per second: periods of 9.4, 7.1 and 5.6 s that never line up again. */
const LAP_WAVES = [[0.1063, 0.5], [0.1409, 0.3], [0.1787, 0.2]] as const;
const LAP_MAX_SLOPE = Math.PI * LAP_WAVES.reduce((sum, [hz, weight]) => sum + hz * weight, 0);

/** One lap of the lagoon. `level` is 0 to 1. `recede` is 0 to 1 while the water runs back. */
export function lapSwell(time: number, offset = 0): { level: number; recede: number } {
  let level = 0.5;
  let slope = 0;
  LAP_WAVES.forEach(([hz, weight], i) => {
    const angle = 2 * Math.PI * hz * time + offset * (1 + i * 1.37);
    level += 0.5 * weight * Math.sin(angle);
    slope += Math.PI * hz * weight * Math.cos(angle);
  });
  return { level, recede: clamp(-slope / LAP_MAX_SLOPE, 0, 1) };
}

export const lapFilterHz = (level: number) => glide(140, 520, clamp(level, 0, 1));

/** The lagoon fades behind the slope as the player climbs. */
export const shoreLevel = (height: number) => lerp(1, 0.05, smoothstep(1.5, 24, height));

/** The level curve of a `PannerNode` with the inverse distance model. */
export function distanceLevel(distance: number, reference: number, rolloff: number): number {
  return reference / (reference + rolloff * (Math.max(distance, reference) - reference));
}

export type Vec3 = [number, number, number];

/** Same turn order as the camera: yaw first, then pitch. */
export function listenerAxes(yaw: number, pitch: number): { forward: Vec3; up: Vec3 } {
  const sy = Math.sin(yaw);
  const cy = Math.cos(yaw);
  const sp = Math.sin(pitch);
  const cp = Math.cos(pitch);
  return { forward: [-sy * cp, sp, -cy * cp], up: [sy * sp, cp, cy * sp] };
}

/** 0 to 1. The air becomes a little warmer and stiller, only below a strong overhead corona. */
export const coronaStillness = (aurora: AuroraPhase) =>
  aurora.stage === 'corona' ? smoothstep(0.75, 1, aurora.intensity) : 0;

export const nextCreakDelay = (random: Random) => between(random, 18, 42);

const CEILING_KNEE = 0.6;
export const CEILING = 0.92;
/** The curve input covers -2 to 2, so that loud sums still have room before the end. */
export const CEILING_RANGE = 2;

/** Leaves normal levels unchanged and rounds off peaks. The output can never pass `CEILING`. */
export function ceilingCurve(size = 4097): Samples {
  const room = CEILING - CEILING_KNEE;
  return Float32Array.from({ length: size }, (_, i) => {
    const x = ((2 * i) / (size - 1) - 1) * CEILING_RANGE;
    const over = Math.abs(x) - CEILING_KNEE;
    return over <= 0 ? x : Math.sign(x) * (CEILING_KNEE + room * Math.tanh(over / room));
  });
}

export const NOISE_RMS = 0.2;

/** Pink noise that loops without a seam. All wind and water starts from it. */
export function renderPinkLoop(sampleRate: number, seconds: number, random: Random): Samples {
  const length = Math.round(sampleRate * seconds);
  const overlap = Math.round(sampleRate * 0.5);
  const raw = new Float32Array(length + overlap);
  let a = 0;
  let b = 0;
  let c = 0;
  for (let i = 0; i < raw.length; i++) {
    const white = random() * 2 - 1;
    a = 0.99765 * a + white * 0.099046;
    b = 0.963 * b + white * 0.2965164;
    c = 0.57 * c + white * 1.0526913;
    raw[i] = a + b + c + white * 0.1848;
  }
  const out = raw.slice(0, length);
  for (let i = 0; i < overlap; i++) {
    const turn = (i / overlap) * Math.PI * 0.5;
    out[i] = raw[i]! * Math.sin(turn) + raw[length + i]! * Math.cos(turn);
  }
  let power = 0;
  for (const v of out) power += v * v;
  const scale = NOISE_RMS / Math.sqrt(power / length);
  for (let i = 0; i < length; i++) out[i]! *= scale;
  return limitPeak(out, 0.95);
}

/** Small stones that click together as the water pulls back. */
export function renderPebbles(sampleRate: number, random: Random): Samples {
  const seconds = between(random, 0.3, 0.6);
  const out = new Float32Array(Math.round(sampleRate * seconds));
  const count = Math.floor(between(random, 5, 12));
  for (let i = 0; i < count; i++) {
    const hz = between(random, 2100, 4700);
    const hit = {
      at: random() ** 1.4 * (seconds - 0.03),
      length: between(random, 0.007, 0.02),
      level: between(random, 0.1, 0.5),
      attack: 0.04,
    };
    addBurst(out, sampleRate, random, hit, hz * 0.88, hz * 1.14);
  }
  return limitPeak(out, 0.8);
}

/** Old air that leaves melting glacier ice: one very short, bright pop. */
export function renderIcePop(sampleRate: number, random: Random): Samples {
  const seconds = between(random, 0.004, 0.012);
  const out = new Float32Array(Math.round(sampleRate * (seconds + 0.001)));
  const hz = between(random, 3700, 7000);
  const hit = { at: 0, length: seconds, level: 0.8, attack: 0.06 };
  addBurst(out, sampleRate, random, hit, hz * 0.9, hz * 1.1);
  return out;
}

/** All of its sound is below 1 kHz, so a low rate gives the same result for a quarter of the work. */
export const CREAK_RATE = 12000;

/** An iceberg that moves under its own weight: three low tones that fall and grind. */
export function renderCreak(random: Random): Samples {
  const seconds = between(random, 2.2, 3.6);
  const out = new Float32Array(Math.round(CREAK_RATE * seconds));
  const pitch = between(random, 0.9, 1.1);
  const drop = between(random, 0.22, 0.34);
  const tones = [[65, 0.5], [135, 0.34], [240, 0.2]].map(([hz, level]) => ({
    step: (2 * Math.PI * hz! * pitch * between(random, 0.985, 1.015)) / CREAK_RATE,
    level: level!,
    phase: 0,
  }));
  let slip = 0; // the ice sticks, then slips, more and more slowly
  let slipRate = 20;
  let grind = 1;
  for (let i = 0; i < out.length; i++) {
    const part = i / (out.length - 1);
    slip += slipRate / CREAK_RATE;
    if (slip >= 1) {
      slip -= 1;
      slipRate = lerp(22, 7, part) * between(random, 0.7, 1.3);
    }
    grind += 0.02 * (0.35 + 0.65 * Math.exp(-3 * slip) - grind);
    const fall = 1 - drop * smoothstep(0.05, 1, part);
    let sum = 0;
    for (const tone of tones) {
      tone.phase += tone.step * fall;
      sum += tone.level * Math.sin(tone.phase);
    }
    const level = Math.min(1, part / 0.08) * (1 - part) ** 1.6;
    out[i] = sum * grind * level;
  }
  return limitPeak(out, 0.8);
}

/** A crisp fracture: a few fast snaps and a small, deep knock. */
export function renderCrack(sampleRate: number, random: Random): Samples {
  const out = new Float32Array(Math.round(sampleRate * 0.4));
  let at = 0;
  let level = 0.7;
  for (let i = 0; i < 4; i++) {
    const low = between(random, 900, 1700);
    const length = between(random, 0.02, 0.05);
    addBurst(out, sampleRate, random, { at, length, level, attack: 0.03 }, low, low * 3.4);
    at += between(random, 0.018, 0.075);
    level *= between(random, 0.45, 0.75);
  }
  addThump(out, sampleRate, { at: 0, length: 0.22, level: 0.4, attack: 0.05 }, 92);
  return limitPeak(out, 0.8);
}

/* ---------- the live soundscape ---------- */

const SMOOTH = 0.2;
/** Fast enough to follow a head turn, slow enough to hide the steps between frames. */
const LISTENER_SMOOTH = 0.02;
const CLARITY_SMOOTH = 0.03;
const MAX_VOICES = 3;
const VOICE_FADE = 1.2;
const SHORE_RANGE = { refDistance: 6, rolloffFactor: 1.1, maxDistance: 400 };
const ICE_RANGE = { refDistance: 8, rolloffFactor: 0.9, maxDistance: 500 };
const CREAK_RANGE = { refDistance: 30, rolloffFactor: 0.7, maxDistance: 900 };
const POP_VARIATIONS = 24;
/** The usual device rates. Any other rate is made inside the click, as a convolver takes only its own rate. */
const COMMON_RATES = [48000, 44100];

// Stand-ins on the near lagoon edge. The world must give its real shoreline and icebergs.
const DEFAULT_SHORE: Vec3[] = [[-34, 0.1, -24], [0, 0.1, -19], [34, 0.1, -24]];
const DEFAULT_ICEBERGS: Vec3[] = [[-28, 1, -58], [22, 1.4, -74], [6, 0.8, -46]];

export interface IcelandAudioOptions {
  /** Points on the water line, in world metres. An empty list makes no lapping. */
  shorelineAnchors?: Vec3[];
  /** Iceberg positions, in world metres. An empty list makes no ice sounds. */
  icebergAnchors?: Vec3[];
  audioContextFactory?: () => AudioContext;
  /** Fixes all random choices, for tests. */
  seed?: number;
}

/** A place in the world that sounds. It fades out before it moves to another anchor. */
interface Voice {
  readonly input: GainNode;
  readonly panner: PannerNode;
  readonly offset: number;
  anchor: number;
  next: number;
  fade: number;
}

interface ShoreVoice extends Voice {
  readonly band: BiquadFilterNode;
  readonly swell: GainNode;
  readonly wash: GainNode;
}

interface WindVoice {
  readonly side: -1 | 1;
  readonly body: BiquadFilterNode;
  readonly bodyGain: GainNode;
  readonly whistle: BiquadFilterNode;
  readonly whistleGain: GainNode;
}

/** Samples that take long to make. They need no AudioContext. */
interface Sounds {
  readonly echo: [Samples, Samples];
  readonly pink: Samples;
  readonly pops: Samples[];
}

interface Graph {
  readonly context: AudioContext;
  readonly bus: GainNode;
  readonly master: GainNode;
  /** The dull hearing of a waking player. Fully open, they pass every sound unchanged. */
  readonly clarity: { readonly lowpass: BiquadFilterNode; readonly level: GainNode };
  readonly reverb: ConvolverNode;
  readonly shoreBus: GainNode;
  readonly shore: ShoreVoice[];
  readonly ice: Voice[];
  readonly creak: PannerNode;
  readonly wind: WindVoice[];
  readonly stillness: GainNode;
  readonly pops: AudioBuffer[];
}

function defaultContext(): AudioContext {
  const legacy = globalThis as { webkitAudioContext?: typeof AudioContext };
  const Context = globalThis.AudioContext ?? legacy.webkitAudioContext;
  return new Context({ latencyHint: 'interactive' });
}

const toArray = (point: { x: number; y: number; z: number }): Vec3 => [point.x, point.y, point.z];
const distance = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/**
 * The coastal night. Every sound is made in code, so it needs no files and works offline.
 * No AudioContext exists before the first `setActive(true)`, which must run inside a click,
 * tap or key press. A muted or paused scene suspends the context, so it is fully silent.
 */
export class IcelandAudio {
  private readonly shoreline: Vec3[];
  private readonly icebergs: Vec3[];
  private readonly createContext: () => AudioContext;
  private readonly random: Random;
  /** Its own random numbers, so that preparing early or late gives the same sound. */
  private readonly soundSeed: number;
  private readonly prepared = new Map<number, Sounds>();
  private readonly nodes = new Set<AudioNode>();
  private readonly sources = new Set<AudioBufferSourceNode>();
  private graph: Graph | null = null;
  private active = false;
  private muted = false;
  private disposed = false;
  /** Hearing in the opening: 0 is muffled, 1 is the full sound. */
  private clarity = 1;
  private suspendTimer: ReturnType<typeof setTimeout> | undefined;
  private ramp = { from: 0, to: 0, start: 0, end: 0 };
  private creakIn: number;
  /** Real seconds for wind and water. It leaves the time of the night behind when that runs faster. */
  private clock = 0;
  private lastElapsed = 0;

  constructor(options: IcelandAudioOptions = {}) {
    this.shoreline = options.shorelineAnchors ?? DEFAULT_SHORE;
    this.icebergs = options.icebergAnchors ?? DEFAULT_ICEBERGS;
    this.createContext = options.audioContextFactory ?? defaultContext;
    this.random = createRandom(options.seed ?? Math.random() * 2 ** 32);
    this.soundSeed = this.random() * 2 ** 32;
    this.creakIn = nextCreakDelay(this.random);
  }

  /** Optional. Makes the long samples now, so that the first `setActive(true)` only copies them. */
  prepare(rates: readonly number[] = COMMON_RATES): void {
    if (this.disposed || this.graph) return;
    for (const rate of rates) this.prepared.set(rate, this.renderSounds(rate));
  }

  /** The first `true` must run inside a user gesture. It makes and starts the audio. */
  setActive(active: boolean): void {
    if (this.disposed) return;
    this.active = active;
    if (active && !this.graph) this.graph = this.tryBuild();
    // Also when muted: iOS unlocks audio only by a resume inside the gesture.
    if (active) this.resume();
    this.applyLevel();
  }

  /** Works before and after the audio starts. */
  setMuted(muted: boolean): void {
    if (this.disposed || this.muted === muted) return;
    this.muted = muted;
    if (this.audible) this.resume();
    this.applyLevel();
  }

  /** 0 is muffled, 1 is the full sound of the scene. Works before and after the audio starts. */
  setAwakeningClarity(clarity: number): void {
    const next = clamp(clarity, 0, 1);
    if (this.disposed || this.clarity === next) return;
    this.clarity = next;
    if (!this.graph) return;
    // Sent also while silent: the value changes only in the opening, so a stopped clock collects few of these.
    const { context, clarity: ear } = this.graph;
    const { lowpassHz, gain } = awakeningAudio(next);
    ear.lowpass.frequency.setTargetAtTime(lowpassHz, context.currentTime, CLARITY_SMOOTH);
    ear.level.gain.setTargetAtTime(gain, context.currentTime, CLARITY_SMOOTH);
  }

  /** `dt` is real time. `elapsed` can run faster, so it only sets the clock after a time seek, which has no `dt`. */
  update(dt: number, elapsed: number, player: PlayerState, aurora: AuroraPhase): void {
    if (dt > 0) this.clock += dt;
    else if (elapsed !== this.lastElapsed) this.clock = elapsed;
    this.lastElapsed = elapsed;
    const graph = this.live();
    if (!graph) return;
    const step = clamp(dt, 0, 0.1); // a stall or a time seek must not release a burst of sounds
    const height = player.feet.y;
    this.placeListener(graph.context, player);
    this.updateShore(graph, step, this.clock, height, toArray(player.eye));
    this.updateIce(graph, step, this.clock, toArray(player.eye));
    this.updateWind(graph, this.clock, height, player.yaw, coronaStillness(aurora));
  }

  onFootstep(step: Footstep): void {
    const graph = this.live();
    if (!graph) return;
    const { samples, pan } = renderFootstep(step, graph.context.sampleRate, this.random);
    const panner = this.keep(graph.context.createStereoPanner());
    panner.pan.value = pan;
    panner.connect(graph.bus);
    this.play(graph.context, this.buffer(graph.context, samples), 1, panner, { owned: panner });
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.active = false;
    clearTimeout(this.suspendTimer);
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
      source.disconnect();
      source.buffer = null;
    }
    for (const node of this.nodes) node.disconnect();
    this.sources.clear();
    this.nodes.clear();
    const graph = this.graph;
    this.graph = null;
    this.prepared.clear();
    if (!graph) return;
    graph.reverb.buffer = null;
    graph.pops.length = 0;
    graph.context.close().catch(() => {});
  }

  /* ---------- on, off and mute ---------- */

  private get audible(): boolean {
    return this.active && !this.muted;
  }

  /**
   * The graph, only while it can be heard. A suspended clock stands still, and each change
   * sent to it would wait in memory, so silent frames send none.
   */
  private live(): Graph | null {
    return this.audible && this.graph?.context.state === 'running' ? this.graph : null;
  }

  private resume(): void {
    // A strict browser can refuse. The scene then stays silent until the next gesture.
    this.graph?.context.resume().catch(() => {});
  }

  private applyLevel(): void {
    if (!this.graph) return;
    clearTimeout(this.suspendTimer);
    const { context, master } = this.graph;
    const target = this.audible ? 1 : 0;
    if (target !== this.ramp.to) {
      const now = context.currentTime;
      const { from, to, start, end } = this.ramp;
      // Calculated, because Firefox does not report a gain while it moves.
      const current = end > start ? lerp(from, to, clamp((now - start) / (end - start), 0, 1)) : to;
      this.ramp = { from: current, to: target, start: now, end: now + (target ? FADE_IN : MUTE_RAMP) };
      master.gain.cancelScheduledValues(now);
      master.gain.setValueAtTime(current, now);
      master.gain.linearRampToValueAtTime(target, this.ramp.end);
    }
    if (!target) {
      this.suspendTimer = setTimeout(() => {
        context.suspend().catch(() => {});
      }, MUTE_RAMP * 1000 + 90);
    }
  }

  /* ---------- graph ---------- */

  private tryBuild(): Graph | null {
    let context: AudioContext | undefined;
    try {
      context = this.createContext();
      return this.build(context);
    } catch (error) {
      // Sound is not needed to walk. Release what was made and continue in silence.
      console.warn('Iceland has no sound.', error);
      this.nodes.clear();
      this.sources.clear();
      context?.close().catch(() => {});
      return null;
    }
  }

  private renderSounds(rate: number): Sounds {
    const random = createRandom(this.soundSeed);
    return {
      echo: renderAmphitheaterIR(rate),
      pink: renderPinkLoop(rate, 13.3, random),
      pops: Array.from({ length: POP_VARIATIONS }, () => renderIcePop(rate, random)),
    };
  }

  private build(context: AudioContext): Graph {
    const sounds = this.prepared.get(context.sampleRate) ?? this.renderSounds(context.sampleRate);
    this.prepared.clear(); // the audio buffers hold copies
    const master = this.gain(context, 0, context.destination);
    const ceiling = this.keep(context.createWaveShaper());
    ceiling.curve = ceilingCurve();
    const hearing = awakeningAudio(this.clarity);
    const level = this.gain(context, hearing.gain, master);
    const lowpass = this.filter(context, hearing.lowpassHz, Math.SQRT1_2, level);
    lowpass.type = 'lowpass';
    ceiling.connect(lowpass);
    const bus = this.gain(context, 1 / CEILING_RANGE, ceiling);

    const reverb = this.keep(context.createConvolver());
    const echo = context.createBuffer(2, sounds.echo[0].length, context.sampleRate);
    sounds.echo.forEach((ear, channel) => echo.copyToChannel(ear, channel));
    reverb.buffer = echo;
    reverb.connect(bus);

    const pink = this.buffer(context, sounds.pink);
    const shoreBus = this.gain(context, 0, bus);

    const shore = this.shoreline.slice(0, MAX_VOICES).map((_, i): ShoreVoice => {
      const voice = this.voice(context, SHORE_RANGE, shoreBus, i * 2.1);
      const swell = this.gain(context, 0, voice.input);
      const band = this.filter(context, 140, 1.1, swell);
      const wash = this.gain(context, 0, voice.input);
      this.loop(context, pink, 0.93 + i * 0.07, band);
      this.loop(context, pink, 1.06 - i * 0.05, this.filter(context, 1150 + i * 130, 0.7, wash));
      return { ...voice, band, swell, wash };
    });

    const ice = this.icebergs
      .slice(0, MAX_VOICES)
      .map((_, i) => this.voice(context, ICE_RANGE, bus, i * 1.7));
    const creak = this.panner(context, CREAK_RANGE, bus);
    creak.connect(this.gain(context, 0.6, reverb));

    // Wind surrounds the listener: each ear has its own part of the noise.
    const ears = this.keep(context.createChannelMerger(2));
    ears.connect(bus);
    const wind = ([-1, 1] as const).map((side, ear): WindVoice => {
      const bodyGain = this.gain(context, 0);
      const whistleGain = this.gain(context, 0);
      bodyGain.connect(ears, 0, ear);
      whistleGain.connect(ears, 0, ear);
      const body = this.filter(context, 124, 0.83, bodyGain);
      const whistle = this.filter(context, 900, 1.49, whistleGain);
      this.loop(context, pink, 0.91 + ear * 0.06, body);
      this.loop(context, pink, 1.03 + ear * 0.08, whistle);
      return { side, body, bodyGain, whistle, whistleGain };
    });

    const stillness = this.gain(context, 0, bus);
    this.loop(context, pink, 0.87, this.filter(context, 98, 5, stillness));

    const pops = sounds.pops.map((pop) => this.buffer(context, pop));
    return { context, bus, master, clarity: { lowpass, level }, reverb, shoreBus, shore, ice, creak, wind, stillness, pops };
  }

  private keep<T extends AudioNode>(node: T): T {
    this.nodes.add(node);
    return node;
  }

  private gain(context: AudioContext, value: number, target?: AudioNode): GainNode {
    const node = this.keep(context.createGain());
    node.gain.value = value;
    if (target) node.connect(target);
    return node;
  }

  private filter(context: AudioContext, hz: number, q: number, target: AudioNode): BiquadFilterNode {
    const node = this.keep(context.createBiquadFilter());
    node.type = 'bandpass';
    node.frequency.value = hz;
    node.Q.value = q;
    node.connect(target);
    return node;
  }

  private panner(context: AudioContext, range: typeof SHORE_RANGE, target: AudioNode): PannerNode {
    const node = this.keep(context.createPanner());
    node.panningModel = 'HRTF';
    node.distanceModel = 'inverse';
    Object.assign(node, range);
    node.connect(target);
    return node;
  }

  private voice(
    context: AudioContext,
    range: typeof SHORE_RANGE,
    target: AudioNode,
    offset: number,
  ): Voice {
    const panner = this.panner(context, range, target);
    return { input: this.gain(context, 0, panner), panner, offset, anchor: -1, next: -1, fade: 0 };
  }

  private buffer(context: AudioContext, samples: Samples, rate = context.sampleRate): AudioBuffer {
    const buffer = context.createBuffer(1, samples.length, rate);
    buffer.copyToChannel(samples, 0);
    return buffer;
  }

  private loop(context: AudioContext, buffer: AudioBuffer, rate: number, target: AudioNode): void {
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.loop = true;
    source.playbackRate.value = rate;
    source.connect(target);
    source.start(0, this.random() * buffer.duration);
    this.sources.add(source);
  }

  /** Plays a sound once and then releases its nodes, and `owned` with them. */
  private play(
    context: AudioContext,
    buffer: AudioBuffer,
    level: number,
    target: AudioNode,
    { delay = 0, rate = 1, owned }: { delay?: number; rate?: number; owned?: AudioNode } = {},
  ): void {
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.playbackRate.value = rate;
    const gain = this.gain(context, level, target);
    source.connect(gain);
    this.sources.add(source);
    source.onended = () => {
      source.disconnect();
      this.sources.delete(source);
      for (const node of owned ? [gain, owned] : [gain]) {
        node.disconnect();
        this.nodes.delete(node);
      }
    };
    source.start(context.currentTime + delay);
  }

  /* ---------- frame update ---------- */

  private placeListener(context: AudioContext, player: PlayerState): void {
    const { listener } = context;
    const { x, y, z } = player.eye;
    const { forward, up } = listenerAxes(player.yaw, player.pitch);
    if (listener.positionX) {
      const set = (param: AudioParam, value: number) =>
        param.setTargetAtTime(value, context.currentTime, LISTENER_SMOOTH);
      set(listener.positionX, x);
      set(listener.positionY, y);
      set(listener.positionZ, z);
      set(listener.forwardX, forward[0]);
      set(listener.forwardY, forward[1]);
      set(listener.forwardZ, forward[2]);
      set(listener.upX, up[0]);
      set(listener.upY, up[1]);
      set(listener.upZ, up[2]);
    } else {
      // Older Firefox has only these two methods.
      listener.setPosition(x, y, z);
      listener.setOrientation(...forward, ...up);
    }
  }

  private place(panner: PannerNode, [x, y, z]: Vec3): void {
    if (panner.positionX) {
      panner.positionX.value = x;
      panner.positionY.value = y;
      panner.positionZ.value = z;
    } else panner.setPosition(x, y, z);
  }

  /** Keeps the voices on the anchors nearest to the player. A voice moves only while silent. */
  private moveVoices(now: number, dt: number, voices: Voice[], anchors: Vec3[], eye: Vec3): void {
    const held = new Set(voices.map((voice) => (voice.next >= 0 ? voice.next : voice.anchor)));
    // A held anchor counts as nearer, so that voices do not jump between two equal ones.
    const cost = (index: number) => distance(anchors[index]!, eye) * (held.has(index) ? 0.8 : 1);
    const wanted = anchors
      .map((_, index) => index)
      .sort((a, b) => cost(a) - cost(b))
      .slice(0, voices.length);
    const free = wanted.filter((index) => !held.has(index));

    for (const voice of voices) {
      if (voice.next < 0 && !wanted.includes(voice.anchor)) {
        voice.next = free.shift() ?? -1;
        voice.fade = voice.anchor < 0 ? 0 : VOICE_FADE;
      }
      if (voice.next >= 0) {
        voice.fade -= dt;
        if (voice.fade <= 0) {
          this.place(voice.panner, anchors[voice.next]!);
          voice.anchor = voice.next;
          voice.next = -1;
        }
      }
      voice.input.gain.setTargetAtTime(voice.next < 0 ? 1 : 0, now, SMOOTH);
    }
  }

  private updateShore(graph: Graph, dt: number, elapsed: number, height: number, eye: Vec3): void {
    const { context, shore, shoreBus } = graph;
    const now = context.currentTime;
    const level = shoreLevel(height);
    shoreBus.gain.setTargetAtTime(level, now, SMOOTH);
    this.moveVoices(now, dt, shore, this.shoreline, eye);
    for (const voice of shore) {
      const lap = lapSwell(elapsed, voice.offset);
      voice.band.frequency.setTargetAtTime(lapFilterHz(lap.level), now, SMOOTH);
      voice.swell.gain.setTargetAtTime(0.12 + 0.75 * lap.level ** 2, now, SMOOTH);
      voice.wash.gain.setTargetAtTime(0.02 + 0.2 * lap.level ** 3, now, SMOOTH);
      // The bursts get more likely as the water runs back faster. High on the slope none are heard.
      if (level > 0.1 && this.random() < 1.8 * lap.recede * dt) {
        const pebbles = this.buffer(context, renderPebbles(context.sampleRate, this.random));
        this.play(context, pebbles, 0.16 * between(this.random, 0.5, 1), voice.input);
      }
    }
  }

  private updateIce(graph: Graph, dt: number, elapsed: number, eye: Vec3): void {
    const { context, ice, creak, pops } = graph;
    if (!ice.length) return;
    this.moveVoices(context.currentTime, dt, ice, this.icebergs, eye);
    for (const voice of ice) {
      const fizz = 6 * (1 + 0.7 * gust(elapsed * 1.6, voice.offset)); // pops per second
      if (this.random() < fizz * dt) {
        const pop = pops[Math.floor(this.random() * pops.length)]!;
        // Many quiet pops and few loud ones, at most -22 dBFS beside the ice.
        this.play(context, pop, lerp(0.02, 0.1, this.random() ** 3), voice.input, {
          delay: this.random() * dt,
          rate: between(this.random, 0.85, 1.2),
        });
      }
    }

    this.creakIn -= dt;
    if (this.creakIn > 0) return;
    this.creakIn = nextCreakDelay(this.random);
    this.place(creak, this.icebergs[Math.floor(this.random() * this.icebergs.length)]!);
    const groan = this.buffer(context, renderCreak(this.random), CREAK_RATE);
    this.play(context, groan, between(this.random, 0.4, 0.65), creak);
    if (this.random() < 0.4) {
      const crack = this.buffer(context, renderCrack(context.sampleRate, this.random));
      const delay = between(this.random, 0.1, 1.6);
      this.play(context, crack, between(this.random, 0.25, 0.45), creak, { delay });
    }
  }

  private updateWind(
    { context, wind, stillness }: Graph,
    elapsed: number,
    height: number,
    yaw: number,
    still: number,
  ): void {
    const now = context.currentTime;
    const profile = windProfile(height);
    // The wind comes down from one side of the basin, so it changes ears as the player turns.
    const from = 0.6 + 0.5 * Math.sin(elapsed * 0.043);
    const lean = 0.18 * Math.sin(yaw - from);
    for (const { side, body, bodyGain, whistle, whistleGain } of wind) {
      const blow = gust(elapsed, side * 0.45);
      const level = (1 + profile.gustDepth * blow) * (1 + side * lean) * (1 - 0.12 * still);
      body.frequency.setTargetAtTime(profile.bodyHz * (1 + 0.1 * blow), now, SMOOTH);
      body.Q.setTargetAtTime(profile.bodyQ, now, SMOOTH);
      bodyGain.gain.setTargetAtTime(profile.bodyGain * level, now, SMOOTH);
      whistle.frequency.setTargetAtTime(profile.whistleHz * (1 + 0.14 * blow), now, SMOOTH);
      whistleGain.gain.setTargetAtTime(profile.whistleGain * level * (1 + 0.3 * blow), now, SMOOTH);
    }
    stillness.gain.setTargetAtTime(0.12 * still, now, 2);
  }
}
