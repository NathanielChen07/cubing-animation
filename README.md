# puzzle-recon (reconkit)

A framework for vertical (Shorts-style) puzzle-solve reconstruction videos: animated puzzle,
scramble and solve cards that follow the solve, a Stackmat-style timer, title and outro cards, and
real turning sounds cut from a recording.

The puzzle is a plugin. Three ship with it:

| Plugin | What it shows |
|---|---|
| `megaminx` | 3D dodecahedron, WCA Pochmann scrambles, colour-hold (`[XY]`) reconstruction notation |
| `cube3` | 3x3 cube in 3D, WCA scrambles, standard notation (wide moves, slices, rotations) |
| `sliding` | any W×H sliding-tile puzzle, position or move scrambles, 2D renderer |

See [ARCHITECTURE.md](ARCHITECTURE.md) for how the core and plugins fit together, and for the
analysis of the original Megaminx project.

## Requirements

macOS with Xcode command-line tools (`swiftc`) and Python 3.11+:

```bash
pip3 install -r requirements.txt
```

## Make a video

```bash
python3 -m reconkit render projects/cube3_wr_276
```

Output: `projects/cube3_wr_276/out/3x3_wr_2.76.mp4` (1080×1920, H.264 + AAC). A rendered copy is
included in the repo as an example.

Other commands:

```bash
python3 -m reconkit info   projects/cube3_wr_276              # moves, TPS, timeline marks
python3 -m reconkit check  projects/cube3_wr_276              # does it solve? step-by-step goals
python3 -m reconkit fix    projects/cube3_wr_276              # search for a missing/wrong move
python3 -m reconkit stills projects/cube3_wr_276 0.5 1 2      # PNG frames at these seconds
python3 -m reconkit audio  projects/cube3_wr_276              # just the turn-sound track
```

## Start a new reconstruction

```bash
python3 -m reconkit new projects/my_solve --puzzle megaminx
```

Then edit `projects/my_solve/project.toml`:

- `[meta]`: solver, competition, round… (default text for cards)
- `[reconstruction]`: `scramble`, `solution` (one `moves // step name` line per step), `result`,
  and optional `[reconstruction.splits]`, or `turn_times`: when every turn lands, read off the solve
  video
- `[steps]`: stage labels and per-step display overrides
- `[overlays.*]`: title text, optional badge and callout, card titles, timer style
- `[audio]`: `samples` with a recording of you turning the puzzle (`assets/…m4a`), or `synth`
- optional `[timeline]`, `[layout]`, `[theme]` to change pacing, positions, colours or fonts
- `[staging]` with `enabled = true` (already on in the megaminx and cube3 templates): the standard
  look, with nothing else to set. 3D timer on the mat; after the scramble the puzzle spins to show every
  side and is put down in its solving grip (the inspection rotation); it is picked up straight into the first turn, and dropped as the last turn lands. Settings are in
  `reconkit/render/staging.py` (`seamless = false` and `scramble_spin_time = 0` turn the two parts off)
- 3x3 look: a stickerless speed cube with rounded centres; `[puzzle] style = "stickered"` gives the black cube with
  square stickers, `"moyu"` a MoYu stickerless with vivid colours, squarer centres and coloured gaps
  (`puzzles/cube3/moyu.py`), `"tornado"` a QiYi Tornado V3 with brighter colours, curved edge
  pieces and barrel-shaped centres (`puzzles/cube3/tornado.py`).
- Megaminx look: `[puzzle] style = "sculpted"` (set in the template) gives stickerless,
  rounded pieces with recessed panels (`puzzles/megaminx/sculpted.py`); `"stickered"` is the flat black look.
- 3x3 with staging: the cube faces straight forward for the solve, while the scramble keeps the angled view.
  `[puzzle] solve_eye_dir = false` keeps the angled view throughout

For very short solves (see `projects/cube3_wr_276/project.toml`): `[layout] fps = 60`,
`[timeline] solve_lead` / `solve_tail` (picking up and putting down while the timer runs),
`[overlays] timer_final` (the timer's own reading when finer than the official result), and
`[overlays.solve_card] row_height` with a larger `recon` font.

For blindfolded solves: `[puzzle] timed_rotations`
(the memo rotation is on the clock; with `1`,
rotations before the last one show how the cube was put down), `z+y2` in the solution (one smooth regrip), a `[start, land]` pair in `turn_times` (a turn after a pause, here the memo), `[staging] motion` (the cube follows hand movements
measured from a video), `[staging] cover` (a scramble cover that is lifted off as the timer starts) and
`[overlays.banner]` (a big heading at the top for the whole video), `[overlays.blindfold]` (a see-through
blindfold that slides down for the execution and up after it), `[overlays.tiles]` (your own outro tiles, e.g. memo and execution time).

A second version of a video: a file next to `project.toml` with `[project] extends = "project.toml"`, its own `name`
and only the settings that differ; render it by its file name.

Every key is listed in the templates in `puzzles/*/template.toml`; `projects/cube3_wr_276/project.toml`
is a full real example.

## Add a new puzzle type

Copy `puzzles/_template/` to `puzzles/<name>/` and implement `parse_scramble`, `parse_step`,
`initial_state`, `apply`, `is_solved` and `render`. State can be anything; the core never looks
inside it. Then set `puzzle = "<name>"` in a project. See ARCHITECTURE.md §3 and §5.

## Layout

```
reconkit/    core framework (puzzle-agnostic)
puzzles/     plugins: megaminx/, cube3/, sliding/, _template/
projects/    one folder per video (project.toml, assets/, out/)
legacy/      the original Megaminx scripts, unchanged
```
