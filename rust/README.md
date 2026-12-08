# Rust port

The Rocket Lander port to Rust, milestone by milestone. The Python app in `rocketlander/` is still the one that ships;
it is also the reference this code is tested against. Plan: https://claude.ai/artifact/73U39eMuSJ2XVES6MeRUMn

## Milestone 1: headless simulator (`rl-core`)

`rl-core` holds the rocket physics, rewards, sensors, route maps and the 14 level generators, ported line for line
from `sim.py` and `levels.py`. Map size, flight limit, surprises, engine failures and random starts travel in a `Cfg`
instead of Python's per-process globals.

Run the tests (from the repo root):

```
python tools/record_parity.py        # needs numpy; writes rust/fixtures/ (about 55 MB, not committed)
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
