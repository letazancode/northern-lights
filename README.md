# Elsewhere — Iceland under the Northern Lights

Walk across an Icelandic volcanic black-sand shoreline at night, beside a glacial lagoon, a fractured basalt sea arch, and a 360° mountain basin beneath real-time Northern Lights.

**[Experience Live in Your Browser](https://letazancode.com/play/northern-lights/)** · **[More Free Open-Source Assets](https://letazancode.com/free-assets#northern-lights)**

![Volcanic black sand shoreline, translucent glacier ice, ArcticDEM peaks, and Northern Lights mirrored in the lagoon](docs/media/hero-shoreline.png)

## Highlights

- **Real-time physical aurora:** Multi-veil volumetric plasma curtains (`210 s` seamless loop from quiet arc through curtains and fine vertical rays to an overhead corona) rendered with `AgXToneMapping` and selective HDR bloom, plus stars and the Winter Milky Way.
- **Real 2 m Icelandic mountains:** Six horizon massifs derived from ArcticDEM v4.1 satellite relief (Vestrahorn, Öræfajökull, Kirkjufell, Bláfjall, and Hverfjall) with baked sky occlusion, moonlight shadows, and aurora snow bounce.
- **Planar-reflected glacial lagoon & wet sand:** Seamless waterline reflection blending across calm rippled lagoon water, tabular icebergs, and translucent Diamond Beach glacier ice.
- **Full 360° walkable coastal basin:** Explore the black-sand shoreline, braided meltwater channels, driftwood, a walkable basalt sea arch and reflecting tarn to the southwest, and an occluded basalt cleft ascending to a panoramic ridge overlook.
- **First-person awakening:** Blink open from ground level into the aurora sky, focus, and stand up seamlessly into full movement.
- **Spatial Web Audio:** Synthesized coastal surf, wind, glacier creaks, footsteps, and convolution reverb with zero external audio downloads.
- **Desktop and mobile touch:** Keyboard and mouse on desktop, or two-thumb touch controls on phones and tablets.

![Fractured columnar basalt sea arch, meltwater mirror channels, and Kirkjufell beneath the aurora](docs/media/basalt-arch.png)

![Panoramic ridge overlook looking back across the glacial lagoon, icebergs, and surrounding massifs](docs/media/ridge-overlook.png)

<img src="docs/media/mobile-portrait.png" alt="Portrait mobile view of the shoreline, translucent glacier ice, mountains, and aurora reflection" width="390">

## Performance & Footprint

Measured on an NVIDIA GeForce RTX 4070 in **Maximum (Native)** mode (`renderScale = 1.0`, `4×` MSAA, zero silent downscaling):

| Resolution | Frame Rate (RTX 4070) |
| --- | --- |
| 3840×2160, native 4K | 71.5 FPS (`p95 16.0 ms`, `worst 23.0 ms`) |
| 2560×1440, native 1440p | 110.9 FPS (`p95 15.5 ms`, `worst 16.6 ms`) |
| 1920×1080, real-time walks | 127.0 – 129.2 FPS (`worst 15.5 – 18.2 ms`, `0` frames > 33.3 ms) |

- **Subpath hosting:** `base: './'` keeps all asset paths relative so `dist/` runs from any URL subfolder.
- **Quality modes:** Defaults to **Maximum (Native)** on desktop; switch to **Adaptive** in the entry or pause menu on lighter hardware.

## Controls

| Action | Desktop | Touch |
| --- | --- | --- |
| Walk | `W` `A` `S` `D` or arrow keys | Drag on the left half |
| Toggle run | `Shift` | Tap `Run`, or drag farther |
| Look | Mouse (pointer lock) or drag | Drag on the right half |
| Skip awakening | `Space` or `Enter` | Tap |
| Pause / Quality / Pace | `Esc` | Pause button |

Open the pause menu (`Esc`) to switch between **Maximum (Native)** and **Adaptive** quality, or change night pace (`1× Calm`, `2× Brisk`, `4× Fast`). Add `?skipIntro=1` to the URL to start standing on the shoreline.

## Load Time

The first visit builds the eroded volcanic terrain, compiles the WebGL 2 shaders, warms up the render pipeline, and prepares the Web Audio buffers before the `Enter` button unlocks. Subsequent visits reuse the browser shader cache and open much faster.

## Quick Start

Requires Node.js and a browser with WebGL 2.

```bash
git clone https://github.com/letazancode/northern-lights.git
cd northern-lights
npm install
npm run dev
```

The dev server runs at `http://127.0.0.1:5211`.

```bash
npm run typecheck  # TypeScript check
npm run build      # type-check, then build to dist/
npm run preview    # serve dist/ on port 5211
```

## Customization (`src/config.ts`)

Edit [`src/config.ts`](src/config.ts) to adjust movement and pacing:

- **Walk speed:** `MOVEMENT.walkSpeed` (`3.4` m/s)
- **Run speed:** `MOVEMENT.runSpeed` (`7.5` m/s)
- **Eye height:** `MOVEMENT.eyeHeight` (`1.72` m)
- **Aurora cycle length:** `AURORA_CYCLE_S` (`210` s)
- **Time pace presets:** `TIME_PACING.presets` (`1×`, `2×`, `4×`)

## Architecture

Built with [Three.js](https://threejs.org/), TypeScript, and Vite.

```text
src/
├── main.ts            Startup, entry menu, awakening flow, and frame loop
├── config.ts          Movement speeds, eye height, and aurora cycle settings
├── debug.ts           Browser-console inspection hooks
├── styles.css         Entry overlay, loader, and responsive touch layout
├── audio/             Synthesized coastal surf, wind, footsteps, and reverb IR
├── engine/            Renderer, CSM lighting, AgX post-processing, awakening, and movement
├── ui/                Entry/pause overlay and startup loader
└── world/             Aurora sky, ArcticDEM massifs, eroded terrain, lagoon water, basalt arch, and props
public/
├── models/            Multi-LOD basalt arch, cliffs, boulders, and driftwood (.glb)
├── mountains/         Six ArcticDEM v4.1 Icelandic massifs and baked maps
├── terrain/           Nested hydraulic erosion heightfield data
└── tex/               2K WebGL2 texture-array PBR sets
```

## Asset Attribution

- **Source code:** [MIT License](LICENSE) © 2026 Azan (letazancode)
- **PBR textures & scans:** Derived from [Poly Haven](https://polyhaven.com) (CC0 1.0).
- **Icelandic mountains (`public/mountains/`):** Derived from ArcticDEM v4.1 (CC-BY 4.0):

> DEM(s) created by the Polar Geospatial Center from DigitalGlobe, Inc. imagery. Porter, Claire, et al., 2023, "ArcticDEM, Version 4.1", https://doi.org/10.7910/DVN/3VDC4W, Harvard Dataverse, V1. Licensed under CC-BY 4.0. Changed for this scene: cropped, turned, scaled, micro relief added.

See [ATTRIBUTION.md](ATTRIBUTION.md) for full details.
