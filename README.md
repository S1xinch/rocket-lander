# Rocket Lander

A 2D rocket that teaches itself to land on a pad using reinforcement learning,
trained on your own PC. It starts out knowing nothing and crashing every time.
Press **Start training** and watch it get better. Once it has learned, move the
pad, add holes and obstacles, turn on wind, and it works out a new way down.

Inspired by pre_alpha_'s "AI Rocket Tries 5,000 Landings" videos.

## Download

Grab `RocketLander.exe` from the [Releases page](https://github.com/S1xinch/rocket-lander/releases/latest)
and run it. No install needed.

Windows may show a "Windows protected your PC" box the first time, because the
exe isn't code-signed. Click **More info**, then **Run anyway**.

### Updates

The app checks this repo's latest release when it opens (and from
**Settings > Check for updates now**). If there's a newer version it offers
**Install and restart**: it downloads the new exe, swaps it in place of the old
one and reopens. Your shortcut keeps working and nothing needs reinstalling.
Turn on **Install updates automatically** in Settings to skip the prompt.

Settings are saved in `%APPDATA%\RocketLander\settings.json` and training progress
in `%APPDATA%\RocketLander\brain\`. Updating the app never touches your trained brain.

## Screens

- **Train**: start and stop training. The rockets on screen fly with the latest brain while it learns,
  with the attempt counter, landings, the unlocked level and the landing rate on each level.
  Training uses several CPU processes in the background (set how many in Settings). Progress saves as
  it goes, so you can stop, close the app and carry on later. **Reset brain** wipes it back to nothing.
- **Watch**: several rockets fly the same random layout at once. Pick any of the 8 levels.
- **Training Replay**: plays back your own run from the snapshots saved every 100,000 steps, so you
  can watch it go from crashing every time to landing, like the video.
- **Sandbox**: drag the pad, draw blocks, drag blocks around, right-click to delete, change wind,
  pad width and pad speed. Edits apply while the rocket is flying.
- **Settings**: update options, number of rockets, simulation speed, trails, sensor rays.

## How the AI sees the world

Every step the rocket gets 48 numbers:

- its speed, tilt, spin and position in the world, plus the wind
- where the pad is relative to it, how wide it is and how fast it's moving
- a "route arrow": the direction of the shortest path to the pad around obstacles, and how far
  that path is (worked out from a distance map of the level)
- 16 distance sensors pointing out in a circle
- the position and size of the 4 nearest obstacles

It controls two things: engine throttle and engine angle.

Rewards: getting closer along the route, slowing down and staying upright near the pad,
a big bonus for a soft upright touchdown with both legs on the pad, a penalty for crashing,
and a small cost for fuel. Measuring "closer" along the route instead of in a straight line is
what stops it from getting stuck pushing against the ceiling above the pad.

Training uses PPO (Proximal Policy Optimization) with a curriculum: it only unlocks the next level
once it lands 70% of the time on the current one (60% from level 5 up, since those are harder). PPO is written in plain numpy in
`rocketlander/ppo.py`, with the backprop done by hand, so the exe doesn't need PyTorch and stays small.

| Level | What changes |
|---|---|
| 1 Easy Pad | wide pad close below |
| 2 Pad Anywhere | pad and start position anywhere |
| 3 Narrow Pad | pad about 2 m wide |
| 4 Wind | steady sideways wind |
| 5 Obstacles | 1 to 3 random blocks |
| 6 Through the Gap | full-width barrier with one hole |
| 7 Moving Pad | pad slides back and forth |
| 8 Everything | all of the above mixed |

## Run from source

```
pip install -r requirements.txt
python main.py
```

## Train from the command line

Same training as the app, without the window. It uses the same brain folder, so the app
picks up whatever you train here.

```
python train.py                 # Ctrl+C to stop, progress is saved
python train.py --workers 6     # CPU processes flying rockets
python train.py --reset         # start again from nothing
```

## Releasing a new version

1. Change `__version__` in `rocketlander/__init__.py`, for example to `0.2.0`, commit and push.
2. On GitHub go to **Releases > Draft a new release**, type the tag `v0.2.0` (choose
   "Create new tag on publish"), add a title and notes, and click **Publish release**.
   Or from a terminal: `gh release create v0.2.0 --generate-notes`
3. GitHub Actions builds `RocketLander.exe` on Windows (about 3 minutes) and attaches it to that
   release. Everyone's app picks it up next time it opens.

The build refuses to publish if the tag doesn't match `__version__`, so the app never offers
an "update" to the version it's already on.

## Project layout

```
main.py                  app entry point
train.py                 command-line training
rocketlander/sim.py      physics, sensors, route map, rewards
rocketlander/levels.py   random level generators
rocketlander/app.py      pygame app
rocketlander/updater.py  GitHub release check and in-place exe swap
rocketlander/ppo.py      PPO in numpy (networks, backprop, Adam)
rocketlander/trainer.py  worker processes, curriculum, saving, the app's background trainer
rocketlander/policy.py   runs a saved brain
```
