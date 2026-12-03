# Rocket Lander

A little 2D rocket that learns to land on a pad by itself. You train it on your own PC: it starts out knowing nothing and crashes constantly, then slowly figures it out. Once it's learned, you can move the pad, add holes and blocks, turn on wind, and it finds a new way down.

I got the idea from pre_alpha_'s "AI Rocket Tries 5,000 Landings" videos and wanted my own version I could mess with.

## Download

Everything is on the [Releases page](https://github.com/S1xinch/rocket-lander/releases/latest).

**Windows:** get `RocketLander.exe` and run it. There's nothing to install. The exe isn't code-signed, so Windows will probably say "Windows protected your PC" the first time. Click **More info**, then **Run anyway**.

**Windows with an NVIDIA graphics card:** get `RocketLander-GPU-windows.zip` instead, unzip it anywhere and run `RocketLander-GPU.exe` inside the folder. It's a much bigger download (it carries NVIDIA's libraries) and trains on the graphics card. Settings shows whether it found your card; if it can't use it, it trains on the CPU.

**Mac (M1 or newer):** get `RocketLander.dmg`, open it and drag Rocket Lander into Applications. It isn't signed with an Apple developer account, so the first time macOS will say it can't check the app. Close that, go to **System Settings > Privacy & Security**, scroll down and click **Open Anyway**. You only do this once.

### Updates

When the app opens it checks the latest release here. You can also check from **Settings > Check for updates now**. If there's a newer version you get an **Install and restart** button. It downloads the new version, swaps it in place of the old one and reopens, so shortcuts keep working and you never reinstall. Turn on **Install updates automatically** in Settings if you don't want to be asked.

Settings live in `%APPDATA%\RocketLander\settings.json` on Windows and `~/.config/RocketLander/settings.json` on Mac. Training progress sits next to it in a `brain` folder. Updates never touch the brain folder.

## What's in the app

- **Train**: start and stop training. The rockets on screen fly with whatever the brain knows right now, so you watch it improve live. The side panel shows attempts, landings, which level it's unlocked and the landing rate on each level. Training runs in background processes (you pick how many in Settings) and saves as it goes, so you can close the app and pick up later. **Reset brain** wipes it back to nothing.
- **Watch**: a bunch of rockets fly the same random layout at once. Pick any of the 8 levels.
- **Training Replay**: a snapshot is saved every 100,000 steps, and this plays them back in order. You see your own run go from crashing every time to landing.
- **Sandbox**: drag the pad, draw blocks, drag them around, right-click to delete, and change the wind, pad width and pad speed. Changes apply while the rocket is mid-flight.
- **Brain**: a live map of the rocket's neural network. The 48 sensor inputs are on the left, two layers of 128 neurons in the middle, and throttle and engine angle on the right. Dots light up as a rocket flies. Hover any dot to see which layer it's in, what it's doing right now, what's pushing it and what it feeds into.
- **Settings**: update options, how many rockets are on screen, simulation speed, flight trails, sensor rays and the number of training processes.

## How the rocket sees things

Every step it gets 48 numbers:

- its speed, tilt, spin, position, and the wind
- where the pad is compared to it, how wide it is and how fast it's moving
- a route arrow pointing along the shortest path to the pad around obstacles, plus how long that path is
- 16 distance sensors in a circle
- the position and size of the 4 closest blocks

It controls two things: how hard the engine pushes and which way the engine points.

It gets rewarded for getting closer to the pad along the route, for slowing down and staying upright near the pad, and a big bonus for touching down with both legs on the pad. The bonus grows the softer, more level and less drifting the touchdown is. Crashing costs a lot, hovering around until time runs out costs the same, and fuel costs a little.

Measuring "closer" along the route instead of in a straight line matters a lot. Without it, the rocket on the gap level just sits under the ceiling above the pad and never finds the hole.

Once it can land (level 2), training also teaches smooth flying with a technique called CAPS: small penalties when the controls jump from one moment to the next, or when two nearly identical situations get very different controls. It eases in so it doesn't get in the way of learning to land in the first place.

Training uses PPO with a curriculum. It has to land 70% of the time on a level before the next one unlocks (60% from level 5 on, since those are harder). I wrote the PPO in plain numpy with the backprop done by hand in `rocketlander/ppo.py`. Training flies dozens of rockets per process at once as numpy arrays (`rocketlander/batch.py`), which is a lot quicker than stepping them one by one. A test checks it gives exactly the same results as the one-rocket version the app uses. Level layouts come from a pool that keeps refreshing, so the slow part (working out each layout's route map) gets reused across many attempts with different start positions. Training uses one process per CPU core (minus one), and the processes fly the next batch while the brain learns from the last one. That way the exe doesn't need PyTorch and stays around 37 MB.

| Level | What changes |
|---|---|
| 1 Easy Pad | wide pad close underneath |
| 2 Pad Anywhere | pad and start spot anywhere |
| 3 Narrow Pad | pad about 2 m wide |
| 4 Wind | steady sideways wind |
| 5 Obstacles | 1 to 3 random blocks |
| 6 Through the Gap | a barrier across the whole level with one hole |
| 7 Moving Pad | the pad slides back and forth |
| 8 Everything | all of it mixed together |

## Training on an NVIDIA GPU (experimental)

The easiest way is the GPU edition download above. From source, with an NVIDIA card and recent drivers:

```
pip install -r requirements.txt "cupy-cuda12x[ctk]"
python main.py
```

Then set **Settings > Train on** to **GPU** (or run `python train.py --device gpu`). It flies 512 rockets at once in 32-step bursts, with a learning rate that adjusts itself every round depending on how much the brain just changed. More rockets or shorter bursts sounded faster but made the brain learn far less from each step, so the rockets just hovered. If CuPy or the card isn't usable it says why and trains on the CPU instead. The downloadable exe doesn't include GPU support yet.

## Running from source

```
pip install -r requirements.txt
python main.py
```

## Training without the window

`train.py` does the same training as the app's Train screen. It uses the same brain folder, so the app sees whatever you train here.

```
python train.py                 # Ctrl+C to stop, progress is saved
python train.py --workers 6     # how many processes fly rockets
python train.py --reset         # start over from nothing
```

## Putting out a new version

1. Bump `__version__` in `rocketlander/__init__.py` (say to `0.2.0`), commit and push.
2. On GitHub go to **Releases > Draft a new release**, type `v0.2.0` as the tag, pick "Create new tag on publish", and hit **Publish release**. From a terminal, `gh release create v0.2.0 --generate-notes` does the same.
3. GitHub Actions builds `RocketLander.exe` and `RocketLander-GPU-windows.zip` on Windows and `RocketLander.dmg` plus `RocketLander-mac.zip` (what the Mac app updates from) on macOS, which takes a few minutes, and attaches them to the release. Everyone's app picks it up next time it opens.

The build stops if the tag doesn't match `__version__`, so the app can't end up offering an "update" to the version you're already on.

## Where things are

```
main.py                  starts the app
train.py                 training from the command line
rocketlander/sim.py      physics, sensors, route map, rewards (one rocket, used by the app)
rocketlander/batch.py    the same rules for many rockets at once, used for training
rocketlander/levels.py   random level generators
rocketlander/app.py      the pygame app
rocketlander/brainview.py the Brain tab
rocketlander/updater.py  release check and swapping in the new version
rocketlander/ppo.py      PPO in numpy (networks, backprop, Adam)
rocketlander/trainer.py  worker processes, curriculum, saving
rocketlander/policy.py   runs a saved brain
rocketlander/backend.py  CPU (numpy) or NVIDIA GPU (CuPy)
```
