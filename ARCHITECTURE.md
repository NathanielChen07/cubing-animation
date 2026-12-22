# Architecture

reconkit turns a puzzle-solve reconstruction (a scramble, a solution split into steps, split times)
into a vertical video. It has two layers: a **core** that knows about time, text, overlays, sound and
video, and **puzzle plugins** that know about one puzzle. Megaminx is the first plugin. A 4x4 sliding
puzzle is the second. They share no code outside the core.

## 1. Analysis of the original Megaminx project

The original code is kept unchanged in `legacy/megaminx_v1/`. It was 9 files, about 1,850 lines.
`render.py` alone was 950 lines: at import time it built the whole timeline from module globals, and
it hard-coded the solver's name, the competition, "29.93" and "SUB-30".

| Area | Original code | Verdict | What changed |
|---|---|---|---|
| Video encoding | `encoder.swift`, `mux.swift`, probe, Pool(9) loop at the bottom of `render.py` | **Reusable as-is** | `reconkit/video/`: Swift tools compiled on demand and cached; spawn-safe worker pool |
| Easing, fades, pop-in | `ease`, `fade`, `pop_scale` | **Reusable as-is** | `reconkit/core/easing.py` |
| Card, pill, shadow drawing | `glass_card`, `pill_token`, `_with_shadow`, `paste_scaled` | **Reusable as-is** (relied on globals) | `reconkit/render/draw.py`, with the theme passed in |
| Background | `make_background` | Reusable; the floor shadow assumed the puzzle position | `gradient_background(shadow_center=…)` |
| Stackmat Gen 4 timer | `make_timer`, `draw_timer`, `seg_polys` | **Reusable** (hard-coded to 3 decimals and a fixed position) | `reconkit/render/timers/`: `Timer` interface, `stackmat_gen4`, new `digital` (supports M:SS) |
| Timeline | `build_timeline` | **Partly reusable.** The split-weighted time allocation is general. But it inspected `tok[1]=="rot"`, read double turns from `abs(q)==2`, hard-coded the Pochmann scramble mapping, assumed the first token is the inspection rotation, and stored Megaminx move dicts on events | `reconkit/core/timeline.py`: puzzle-agnostic. Weights and animation lengths come from each `Action`; inspection length comes from `Puzzle.inspection_count`; states are opaque |
| Puzzle-at-time | `puzzle_at` | Partly reusable. The event lookup is general; the intro sway and outro spin were Megaminx presentation mixed in | Lookup is now `Timeline.frame_at`. Sway and spin are reusable helpers in `render/camera3d.py`, used by the Megaminx plugin's `render` |
| Scramble and solve cards | `scramble_card`, `solve_card`, `recon_layout` | **Partly reusable.** The layout is general. But they had `"STAR" if nm=="Star-1"`, chips from colour letters, a hard-coded STAGE table, footers, and 8 scramble tokens per row | `reconkit/render/cards.py`. Step labels, chips and stages come from `Puzzle.step_info` plus project overrides; all text comes from the project file |
| Title, stamp, callout | `title_card`, `make_stamp`, `make_callout` | Partly reusable: all text was hard-coded | `reconkit/render/titles.py`, configured by `[overlays.*]` |
| Turn audio | `sound_samples.py`, `sound.py`, extraction script | **Partly reusable.** The sample bank, mixing and limiter are general, but they read `mv["side"]` and `mv["angle"]` | `reconkit/audio/`. Puzzles return a `SoundCue` (turn / regrip / none, heavy, mid-turn hits); strategies `samples` and `synth` realise it |
| Reconstruction data | `solve_data.py` (Python constants + regex parser) | Data is project-specific; the parser is Megaminx notation | Data lives in `project.toml`. The "moves // step" line format is core; parsing the moves is the plugin's job |
| Verification and typo search | `verify.py`, beam-search scripts | Algorithm reusable; it was welded to Megaminx colour lookups | `reconkit/core/verify.py` (check + single-edit fix finder) over `Puzzle.step_goal` / `edit_alphabet` |
| Geometry, stickers, cuts | `minx.py` | **Megaminx-specific** | `puzzles/megaminx/geometry.py` (unchanged maths) |
| Colour scheme, rotation group, moves, reorient | `verify.py` | **Megaminx-specific** | `puzzles/megaminx/model.py` (+ pieces, for step goals) |
| Painter's renderer, cut caps | `draw_puzzle`, `cap_polygon`, `_inset` | **Megaminx-specific**; the camera, projection and shading are general | `puzzles/megaminx/render3d.py` + `reconkit/render/camera3d.py` |
| Notation | Pochmann scramble, `[XY]`, `dR` / `bR` | **Megaminx-specific** | `puzzles/megaminx/notation.py` (now accepts all 12 faces) |

**What had to be redesigned for other kinds of puzzle**

- **State:** the original assumed a per-sticker colour array transformed by permutations. That
  doesn't fit sliding puzzles, clocks, Square-1 shape changes, or a recon with no "stickers" at all.
  The core now never looks inside state.
- **Rendering:** 3D sticker polygons and plane cuts are Megaminx-specific. The core asks the plugin
  for an RGBA image of a given state, partway through a given action.
- **Moves:** "rotate one side of a cutting plane by a multiple of 72°" is now the plugin's private
  `Action.data`. The core sees only the action's text, kind, weight, animation length and move-count size.
- **Inspection:** "leading rotations" is only a default (`Puzzle.inspection_count`).
- **Scramble:** may be a move list or a position (the sliding puzzle accepts `1 2 3 / …`).

## 2. Layers

```
reconkit/                       CORE: never imports a puzzle
  core/
    actions.py      Action(text, kind, data, weight, anim, counts, size)
    puzzle.py       Puzzle base class (the plugin contract), StepInfo, SoundCue, ViewContext
    reconstruction.py  "moves // step" parsing, Reconstruction (moves, TPS)
    timeline.py     TimelineConfig, Timeline: events, marks, frame_at(t), current_event
    verify.py       check(), find_fixes()
    easing.py
  render/
    theme.py        Theme (colours + font roles), overridable from [theme]
    draw.py         cards, pills, shadows, background
    cards.py        ScrambleCard, SolveCard
    titles.py       TitleCards, badge, callout
    staging.py      optional: puzzle resting on a mat / picked up / spun / dropped, camera push-in, landing cues;
                    supplies the [timeline] defaults its choreography needs
    timers/         Timer interface; stackmat_gen4, digital; mat3d lays any of them on the mat in 3D
    camera3d.py     optional helpers for 3D plugins (camera, shading, slerp, sway/spin)
    compositor.py   Layout + Compositor: the only code that knows the screen layout
  audio/            bank extraction, samples/synth track builders
  video/            native AVFoundation tools, parallel render pipeline
  project.py        project.toml -> Puzzle + Reconstruction + Timeline + overlays
  cli.py            python3 -m reconkit info|check|fix|stills|audio|render|new

puzzles/                        PLUGINS: each exports PUZZLE
  megaminx/         geometry, model, notation, render3d, puzzle, tools/find_convention.py, template.toml
  cube3/            model, notation, render3d (slab painter: 1-2 adjacent layers turn), puzzle, template.toml
  sliding/          puzzle (state/notation/renderer in one file), tools/phase_solver.py, template.toml
  _template/        skeleton for a new plugin

projects/                       one folder per video: project.toml, assets/, out/
legacy/megaminx_v1/             the original scripts, untouched (regression reference)
```

Dependency rule: `puzzles/*` → `reconkit.core` (and optionally `reconkit.render.camera3d`,
`reconkit.render.theme`). `reconkit` never imports `puzzles`, except by name through
`project.load_puzzle_class`.

## 3. The plugin contract (`reconkit/core/puzzle.py`)

Required: `parse_scramble`, `parse_step`, `initial_state`, `apply`, `is_solved`, `render`.

Optional, with defaults: `inspection_count`, `step_info`, `chip_color`, `sound_cue`, `step_goal`,
`edit_alphabet`, `state_key`.

Design choices:

- **State is opaque and immutable by convention.** The timeline stores the state before and after
  every event, so rendering any frame is random access (needed for parallel rendering).
- **Animation is the plugin's job.** `render(state, action, progress, view)` gets the *before*
  state, the action and an eased progress. A 3D puzzle rotates a layer, a sliding puzzle translates
  tiles, a 2D diagram could cross-fade. The view context carries time, phase and marks so a plugin can
  add presentation motion (the Megaminx sway and spin) without the core knowing about cameras.
- **Presentation can live in state.** Megaminx state is `(colours, hold matrix)`, so the angled
  scramble view and the inspection turn into the solving frame are ordinary state, not special
  cases in the core.
- **Timing hints are per action** (`weight`, `anim`). The core distributes each split segment's
  time by weight and adds a recognition pause at each new step.
- **Sound is described, not produced.** `SoundCue` says "a heavy turn with a mid-turn hit" or "a
  regrip"; the audio strategy decides what that sounds like.
- **Project overrides beat plugin defaults** for presentation (step labels, chips, stages, text),
  so method- and solver-specific conventions stay out of plugins.

## 4. Preserving the Megaminx video

The Megaminx output was checked against the original scripts in `legacy/megaminx_v1/`:

- 21 frames across every phase (intro, stamp pop, scramble, inspection, solve, callout, outro) are
  **byte-identical** to the original renderer's output (SHA-256 of the RGBA pixels).
- The turn-audio WAV is **byte-identical** to the one in the delivered v7 video.
- Frame count, move count, "solves", the step goals, and the fix finder recovering the
  missing `L` in Star-1.

To keep that exact, the ported code preserves floating-point evaluation order: time accumulation,
the weight cumsum, matrix products, and the RNG call order in the audio. When a generalization
would change the Megaminx output (for example, spacing of the step-progress dots), the general rule
was chosen so that it reduces to the original values for this project.

## 5. Adding a puzzle type

1. Copy `puzzles/_template` to `puzzles/<name>` and implement the six required methods.
2. Optionally add `template.toml` so `python3 -m reconkit new <dir> --puzzle <name>` works.
3. Make a project and iterate with `check`, `stills`, then `render`.

Some puzzles will need more than the template shows:

- **Other twisty puzzles** (3x3, Pyraminx, Skewb, …) can reuse `render/camera3d.py`. The plane-cut
  painter in `puzzles/megaminx/render3d.py` can be lifted into a shared module once a second
  plane-cut puzzle exists. That was deliberately not done ahead of time.
- **Clock:** state = 14 dial values + 4 pins; render dials in 2D; actions like `UR3+`.
- **Square-1:** state = the two layers' piece sequences; `apply` must reject illegal slices;
  render in 2D or 3D.
- **Non-puzzle recons** (a speedrun route, a chess game): any state, notation and drawing, as long
  as `apply` and `render` are defined.

## 6. Known limits

- macOS only for video and audio (AVFoundation, `afconvert`, system fonts). Rendering frames is
  cross-platform. Porting means replacing `video/native.py` and the font paths in `render/theme.py`.
- The Gen 4 timer shows `SS.xxx`, so times of 100 s or more overflow it. The `digital` timer does M:SS.
- The screen layout is the vertical-Short layout from the Megaminx video. `[layout]` moves things,
  but a different arrangement (horizontal video, two puzzles side by side) means another compositor.
- `afconvert`'s AAC decoding varied slightly with the output file name. reconkit decodes to a fixed
  temporary name, and caches the decoded recording and sample bank in `out/cache/`, so builds stay
  reproducible.
