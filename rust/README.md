# Rust port

How Rocket Lander moved from Python to Rust, milestone by milestone. The Rust app has shipped since 1.0. The old
Python app now lives in `legacy/` as the reference this code is tested against. Plan:
https://claude.ai/artifact/73U39eMuSJ2XVES6MeRUMn

## Milestone 1: headless simulator (`rl-core`)

`rl-core` holds the rocket physics, rewards, sensors, route maps and the 14 level generators, ported line for line
from `legacy/rocketlander/sim.py` and `levels.py`. Map size, flight limit, surprises, engine failures and random starts travel in a `Cfg`
instead of Python's per-process globals.

Run the tests (from the repo root):

```
python legacy/tools/record_parity.py        # needs numpy; writes rust/fixtures/ (about 55 MB, not committed)
cd rust/rl-core
cargo test --release -- --nocapture
cargo run --release --bin rl-bench   # speed
```

What the parity tests check against the Python simulator:

- every step of about 230 recorded flights, started from Python's own state: position, speed, angle, fuel, reward
  and shaping within 1e-9, sensors within 1e-5, endings exactly
- the same flights flown from the start with no corrections, and about 3,000 more closed-loop flights: every
  ending must match (99.5% required)
- 150 route maps: distances and arrows cell by cell
- the level generators by average and spread of 24 properties per level and setup (Rust can't draw numpy's
  random numbers, so the levels themselves differ)

Python behaviours that a plain translation gets wrong, each with a test: `round()` sending halves to even (pad slot,
block counts), `x.round(6)` in route arrow ties, float `%` taking the divisor's sign, numpy keeping NaN through
min/max, `argsort` order on ties, and float32 storage with float64 maths in route maps.

## Milestone 2: PPO training

`rl-core` now trains brains with PPO the way `trainer.py` does (worker threads instead of processes), and reads and
writes the same brain folder: `policy.npz`, `state.npz`, `progress.json`, `shape.json` and checkpoints. Brains from
older versions get the same upgrades as in Python (new sensor inputs, side thrusters), and Python can carry on
training a brain that Rust saved.

```
cargo run --release --bin rl-train -- --brain mybrain --workers 3 --steps 2000000   # like train.py
python legacy/tools/learning_curve.py --impl rust --seed 1 --out curves/rust-1.json      # learning speed vs Python
python legacy/tools/learning_curve.py --summary curves/*.json
```

The tests check the network maths, gradients (with and without the smoothness terms), Adam and GAE against
Python within float32 rounding, and that an old Python brain upgrades to exactly the same files. Training runs
can't match step for step (different random numbers), so learning speed is compared over 5 seeds.

## Milestone 3: ES and SAC

The other two learning methods from Settings, ported from `es.py` and `sac.py`: `rl-train --method es` or
`--method sac`. All three train the same actor, so a brain can switch between them. SAC keeps its critics in
`sac.npz` next to the brain, readable by both versions. The tests check one ES update and one full SAC learning
step (critics, slow critics, actor with the take-over hold, noise level and temperature) against Python.

## Milestone 4: the app

`rust/` is now a workspace: `rl-core` (simulator and training) and `app` (the desktop app, eframe + wgpu). The
app has the Train, Watch, Training Replay, Sandbox and Settings tabs, Paper Lab and Mission Control (Dark mode),
the bundled Inter and JetBrains Mono fonts, and it reads and writes the same `settings.json` and brain folder as
the Python app, so it carries on from where Python left off. Training runs on a background thread.

```
cargo run --release -p rocket-lander                       # the app
cargo run --release -p rocket-lander -- --selftest shot_   # saves a screenshot of each tab and quits
```

Not ported yet: the updater and error log (milestone 7).

## Milestone 5: Creatures and the Brain tab

`rl-core/src/creatures.rs` is `creatures.py`: bodies, tasks, the spring physics and the genetic algorithm. The test
loads Python's state at every tick of six body, task and world mixes, steps it once, and checks every position,
speed, muscle and score against Python (they agree to about 1e-14). Evolution files and the gallery are the same
as Python's, so creatures carry on in either version. A generation of 200 creatures takes about 0.08 s instead of
2.2 s, split over all CPU cores.

The app gains the Creatures tab (Build, Evolve on a background thread, Gallery, and each creature's brain) and the
Brain tab (live network view with zoom, live signal, chain tracing, the confidence meter, the input/output graph
with its polynomial, and the brain builder that grows or shrinks the rocket's brain).

## Milestone 6: the web version

The same app runs as a web page (WebGPU, with WebGL where WebGPU is missing). `./web/build.sh` builds it into
`web/dist` (needs the `wasm32-unknown-unknown` target and `wasm-bindgen-cli` at the version in `Cargo.lock`); serve
that folder with any static server. CI builds it on every run and publishes it to GitHub Pages from main.

- Files: everything goes through `rl-core/src/files.rs`. In the browser files live in memory and are copied to
  IndexedDB after each frame, so brains, creatures and settings stay in that browser.
- Training and evolving run in a Web Worker (`web/worker.js` runs a second copy of the wasm), so the page stays
  smooth. Pages have one thread each, so training uses one CPU core: about 8,000 steps/s in headless Chromium in
  the cloud, against 25,000 for one native thread.
- Screens smaller than 1000 x 820 (phones) show the whole app scaled down; landscape works best.
- `play/index.html#selftest=N` opens selftest tab N, for browser tests.

## Milestone 7: switch-over release

- `app/src/updater.rs` is `updater.py`: it reads the same release files (manifest, packs, full zips) and swaps
  files the same way, so Python installs update to the Rust app and the Rust app updates itself. Moving over from
  Python, the old `_internal` folder is set aside and removed on the next start.
- Settings gains the update rows (check on open, install automatically, check now, install) and the error log
  buttons; crashes go to `error.log` next to the settings. `--swap-check <file>` tests the file swap.
- `tools/package_rust.sh` packages the build with the old file names: `RocketLander-windows.zip`,
  `RocketLander-GPU-windows.zip` (the same exe under the GPU edition's name, so its shortcuts keep working),
  `RocketLander.exe`, `manifest-{win,gpu}.json` and packs, `RocketLander-mac.zip` and `RocketLander.dmg`.
  `.github/workflows/build.yml` builds and publishes them when a new version in `app/Cargo.toml` reaches main.
- The site (`web/`): a download page that offers the right file for Windows or Mac, and the web app under `play/`.
