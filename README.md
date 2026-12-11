# Rocket Lander

A little 2D rocket that learns to land on a pad by itself. You train it on your own PC: it starts out knowing nothing and crashes constantly, then slowly figures it out. Once it's learned, you can move the pad, add holes and blocks, turn on wind, and it finds a new way down.

I got the idea from pre_alpha_'s "AI Rocket Tries 5,000 Landings" videos and wanted my own version I could mess with.

There's also a **Creatures** tab: build a creature out of joints, bones and muscles, and it evolves a brain that makes it run, jump, climb, get over obstacles, fly or swim, on Earth, the Moon, Mars or a heavy world.

## Download

Get it from the [download page](https://s1xinch.github.io/rocket-lander/), which offers the right file for your computer, or from the [Releases page](https://github.com/S1xinch/rocket-lander/releases/latest). Since 1.0 the app is written in Rust: one small download, much faster training, and it runs in a browser too.

**Windows:** get `RocketLander-windows.zip`, unzip it anywhere and run `RocketLander.exe` inside the folder. There's nothing to install. The exe isn't code-signed, so Windows will probably say "Windows protected your PC" the first time. Click **More info**, then **Run anyway**.

**Windows GPU edition:** if you already have it, it updates itself to the same app and keeps its `RocketLander-GPU.exe` name, so your shortcuts still work. For now it trains on the CPU; GPU training is being ported next. New installs should use the normal download.

**Mac (M1 or newer):** get `RocketLander.dmg`, open it and drag Rocket Lander into Applications. It isn't signed with an Apple developer account, so the first time macOS will say it can't check the app. Close that, go to **System Settings > Privacy & Security**, scroll down and click **Open Anyway**. You only do this once.

**Browser (including iPhone and iPad):** [play it here](https://s1xinch.github.io/rocket-lander/play/). Everything stays in that browser. Training uses one CPU core, so it's slower than the desktop app.

### Updates

When the app opens it checks the latest release here. You can also check from **Settings > Check for updates**. If there's a newer version you get an **Install and restart** button. It swaps the new version in place of the old one and reopens, so shortcuts keep working and you never reinstall. Older versions (the Python app up to 0.11) update to 1.0 the same way, and keep your brain, creatures and settings.

On Windows the update only downloads the files that changed. Each release lists every file in the app with a SHA-256 fingerprint, and the app compares that list with its own files. Every downloaded file is checked against its fingerprint, and nothing is swapped in until all of them have arrived. If anything's off, or the patch would be nearly as big as the whole app, it downloads the full zip instead. The Mac app downloads the whole app each time.

If you have the older single-file `RocketLander.exe`, its next update moves it to the folder version: a `RocketLander` folder appears next to it, and the old exe is replaced by a `Rocket Lander` shortcut to the new one.

If something goes wrong, **Settings > Open error log** or **Copy error log** gets you the log without hunting for it. Turn on **Install updates automatically** in Settings if you don't want to be asked.

Settings live in `%APPDATA%\RocketLander\settings.json` on Windows and `~/.config/RocketLander/settings.json` on Mac. Training progress sits next to it in a `brain` folder, and creatures in a `creatures` folder. Updates never touch either.

## What's in the app

- **Train**: start and stop training. The rockets on screen fly with whatever the brain knows right now, so you watch it improve live. The side panel shows attempts, landings, which level it's unlocked and the landing rate on each level. Training runs in background processes (you pick how many in Settings) and saves as it goes, so you can close the app and pick up later. **Reset brain** wipes it back to nothing.
- **Watch**: a bunch of rockets fly the same random layout at once. Pick any of the 11 levels. The bottom corner shows the gravity, the wind and the fuel left when a level has them.
- **Race**: your brain as it is now races up to three of its own Training Replay snapshots, spread from the start of training to now. They all fly the same layout from the same start, each with its own colour and number, and the fastest landing wins. The panel keeps score until you change the level or the number of racers. Good for showing someone how far the training got.
- **Training Replay**: a snapshot is saved every 100,000 steps, and this plays them back in order. You see your own run go from crashing every time to landing. **Train the brain on this level** drills the level you picked: 80% of training flights go to it (the rest keep the other levels fresh) and the rockets on screen fly the latest brain there, with its landing rate. It trains the same brain as the Train tab. Click it again, or close the app, to go back to normal training.
- **Sandbox**: drag the pad, draw blocks, drag them around, right-click to delete, and change the wind, pad width and pad speed. You can also make the wind swing from side to side, switch gravity between Moon, Mars, Earth and a heavy world, set a fuel limit and turn the pad into a bobbing sea barge. Changes apply while the rocket is mid-flight. Click **Train the brain on this** to train the shared brain mostly on your scenario (8 in 10 flights, the rest keep the normal levels fresh); after more edits the button changes to **Train on my changes**.
- **Brain**: a live map of the rocket's neural network. The 52 sensor inputs are on the left, the hidden layers in the middle, and throttle, engine angle and side thrusters on the right. Dots light up as a rocket flies. Hover any dot to see which layer it's in, what it's doing right now, what's pushing it and what it feeds into.

  Under the map is a graph of one output against one input, with every other input held where it is right now. The grey line is the real brain; the orange line is a degree 5 polynomial fitted to it, and its formula is written above. Click an input dot or an output dot to graph a different pair. A polynomial of the whole brain at once would need hundreds of terms, so the graph sticks to one input at a time, where it matches almost exactly.

  The **Brain builder** at the bottom picks the number of hidden layers (1 to 4) and neurons per layer (32 to 512); the standard brain is 2 x 128. Growing keeps what it has learned: wider layers get new neurons that start out switched off, and a new layer goes in just before the output and starts out passing signals straight through, so the rocket flies almost exactly as before and learns from there. Fewer layers or fewer neurons need a fresh brain, and it asks you to click twice first. Old Training Replay snapshots keep working whatever size they were.
- **Dark mode**: the button at the top right switches between the light look and a dark one, and the app remembers your choice. In dark mode the rocket turns white and the sky gets a few stars.
- **Creatures**: build a creature and evolve it (see below).
- **Settings**: update options, how many rockets are on screen, simulation speed, flight trails, sensor rays, the number of training processes, the learning method (PPO, Evolution or SAC, see below) and the flight time limit (10 seconds to about a minute; 17 by default). A longer limit gives the rocket time to try careful, slow landings; a shorter one makes it hurry. **Random start spots** makes training rockets start anywhere on the map that's well clear of blocks and not right above the pad, for more varied practice. **Map size** makes the world 1.5, 2 or 3 times wider and taller (up to 60 x 90 m): the view zooms out to fit, rockets start spread across it, Obstacles levels get more blocks (same number per square metre) and the flight time limit stretches by the same amount, so the brain practises long flights. The same brain works at every size. **Engine failures** makes most training flights lose an engine for a moment: either the main engine cuts out for half a second to a second, or the side thrusters stop for one to two and a half seconds. The brain gets an input that says which one is out, so it can learn to ride it out and recover. Brains from before 0.8.8 (or 0.9 for the engine power input) get those new inputs with zero weights, so they fly exactly as before and learn to use them. Evolution is marked slow and experimental: it learns, but needs about ten times the flying PPO does. Training changes take effect when you leave Settings.

## Creatures

**Build** is the editor. Pick a tool: **Joint** adds a point, **Bone** joins two joints with a part that keeps its length, **Muscle** joins them with a part the brain can stretch or shorten by up to 35%, and **Wing** is a bone the air pushes on when it moves sideways, so a creature that flaps the right way gets lift. With Bone or Muscle you can click empty space to add a joint on the end, so you can draw a leg in a few clicks. Right-click deletes. Walker, Crawler, Worm, Hopper and Bird are there to start from. A triangle of bones is rigid; two bones meeting at a joint swing freely unless a muscle holds them.

**Evolve** runs the learning. It's a genetic algorithm rather than the rocket's PPO:

1. A population (200 by default) of the same creature gets random brains. Each brain is a small network: it senses every joint's position and speed, which joints touch the ground, how stretched each muscle is and a clock, and outputs one number per muscle. In Evolve or Gallery, **Show brain** swaps the creature for a live map of the leader's brain, with the same input-versus-output graph as the rocket's Brain tab.
2. They all try the task. The scores are distance for Run, Obstacles and Swim, how high the lowest joint gets for Jump, height reached for Climb, and for Fly the average height of the lowest joint over the whole run (plus a little for moving right while in the air).
3. The best 5% go through unchanged. The rest of the next generation are children of good parents (picked by small tournaments from the top half), mixing their genes and with a few random mutations.

You watch the top 10 of the latest generation replay their attempt, with the best one drawn in full. The chart shows the best and average score per generation. The best score never goes down, because the best creatures are always kept.

Each task keeps its own progress, separately for every world and body setting. The **World** row picks gravity: Moon 1.62, Mars 3.71, Earth 9.81 or Heavy 15 m/s². **Body shape** set to Evolves lets every joint move up to 40 cm as part of each creature's genes, so bone lengths and joint positions evolve along with the brain. **Bones and muscles** set to Evolve lets the skeleton itself change: every so often a third of the population tries one change (a new limb with a muscle to swing it, a new muscle across a joint, a muscle or limb taken away, or a bone made longer or shorter), and if its best creature beats the rest after 8 generations, everyone moves over to the new body. New muscles only go across a joint between two bones, and a small placer model (trained on which muscles evolved creatures rely on most) picks likelier spots. Bodies stay within 24 joints, 24 muscles and 2.5 m per link. The **Brain** row picks the creature's brain size, from no hidden layer up to 2 x 32 (1 x 12 by default). Changing the body or the brain size starts that task's evolution over, since it needs a new brain. On the GPU edition, evolution runs on the graphics card too, so you can turn the population up to a few thousand.

**Save best to gallery** keeps the best creature so far. **Gallery** lists everything you've saved; click one to replay it in the world and task it evolved for.

The physics is simple on purpose: joints are 1 kg points, bones and muscles are springs, and the ground stops joints and grips them with friction. Air and water push back on a link moving sideways through them, with a force that grows with the square of its speed: in air only wings feel it, in water every link does (wings twice as much), and buoyancy cancels 95% of gravity under water. Everything runs 8 physics steps per brain decision, 60 decisions a second.

## How the rocket sees things

Every step it gets 56 numbers:

- its speed, tilt, spin, position, the wind right now and which way the wind is changing
- the gravity, how much fuel is left, and how strong its engine is today
- whether the main engine or side thrusters are out right now, and (in the Moon Mission) whether the ring is still to come
- where the pad is compared to it, how wide it is and how fast it's moving (sideways and, on a sea barge, up and down)
- a route arrow pointing along the shortest path to the pad around obstacles, plus how long that path is
- 16 distance sensors in a circle
- the position and size of the 4 closest blocks

It controls three things: how hard the engine pushes, which way the engine points, and the side thrusters up by the nose (RCS). The side thrusters push the rocket sideways a little and turn its nose, even with the main engine off, so it can straighten up or nudge across while falling. They burn fuel too, a quarter as fast as the main engine at full throttle.

Brains trained before the side thrusters existed keep working: they get a third output that starts switched off, so they fly exactly as before and learn to use the thrusters from there.

It gets rewarded for getting closer to the pad along the route, for slowing down and staying upright near the pad, and a big bonus for touching down with both legs on the pad. The bonus grows the softer, more level and less drifting the touchdown is. Flying that doesn't bring it closer along the route (swinging out in an arc, drifting sideways) costs a little per metre, so it learns the most direct path. Jerky flying costs too: every step it pays for how much it swung the throttle, engine angle and side thrusters since the last step, and for how fast it is spinning, so it learns to fly and hover smoothly instead of twitching and wobbling. Crashing costs a lot, hovering around until time runs out costs the same, and fuel costs a little. On levels with a fuel limit the engine stops when the tank is empty, and fuel left over at touchdown earns a bonus.

Measuring "closer" along the route instead of in a straight line matters a lot. Without it, the rocket on the gap level just sits under the ceiling above the pad and never finds the hole.

Once it can land (level 2), training also teaches smooth flying with a technique called CAPS: small penalties when the controls jump from one moment to the next, or when two nearly identical situations get very different controls. It eases in so it doesn't get in the way of learning to land in the first place.

Training uses PPO with a curriculum. It has to land 70% of the time on a level before the next one unlocks (60% from level 5 on, since those are harder). I wrote the PPO in plain numpy with the backprop done by hand in `rocketlander/ppo.py`. Training flies dozens of rockets per process at once as numpy arrays (`rocketlander/batch.py`), which is a lot quicker than stepping them one by one. A test checks it gives exactly the same results as the one-rocket version the app uses. Level layouts come from a pool that keeps refreshing, so the slow part (working out each layout's route map) gets reused across many attempts with different start positions. Training uses one process per CPU core (minus one), and the processes fly the next batch while the brain learns from the last one. That way the exe doesn't need PyTorch and stays around 37 MB.

### Learning methods

**Settings > Learning method** (or `train.py --method`) picks how the brain learns. All three train the same brain, so you can switch on one brain and it carries on from what it knows. The change applies the next time training starts.

- **PPO** (the default): flies a batch, learns from it once, throws it away. Steady and well tested here.
- **Evolution** (evolution strategies): every rocket flies a whole attempt with its own slightly nudged copy of the brain. Rockets go in pairs on the same layout, nudged in opposite directions, and the brain moves towards whichever nudges scored better. There's no critic and no backprop, just flying, so it gets better the more rockets it can fly at once: 4,096 per round on an NVIDIA GPU, 256 on the CPU. It needs a lot more flying than PPO (in a short CPU test with 256 rockets it started landing on level 1 after about a million steps, against PPO's 490,000), but each round is cheap, and on a GPU it flies 16 times as many rockets per round. One rocket in eight flies the brain itself without a nudge, and only those count towards the landing rates, attempts and level unlocks, since nudged copies fly worse than the brain does.
- **SAC** (Soft Actor-Critic): keeps the last few hundred thousand steps in a replay memory and keeps learning from them instead of throwing them away, so it needs far fewer flights. Two critics rate actions and the lower rating is trusted, and the amount of random exploring tunes itself. On an NVIDIA GPU it flies 128 rockets at once with a million-step memory and does one learning step for every 4 steps flown (with 2,048 rockets and far fewer learning steps it barely learned anything). When its critics start fresh, they learn on their own for 5,000 steps before they're allowed to change the brain, so their first random guesses don't push an already-trained brain around. In a short test on the CPU it started landing on level 1 after about 270,000 steps, where PPO took about 490,000, though each step costs more because it learns so much from it. Its critics are saved in `sac.npz` in the brain folder.

Evolution and SAC run in one process (on the GPU when there is one), and the Mac's GPU learning only applies to PPO.

| Level | What changes |
|---|---|
| 1 Easy Pad | wide pad close underneath |
| 2 Pad Anywhere | pad and start spot anywhere |
| 3 Narrow Pad | pad about 2 m wide |
| 4 Wind | sideways wind, often swinging from side to side with gusts |
| 5 Obstacles | 1 to 3 random blocks |
| 6 Through the Gap | a barrier across the whole level with one hole |
| 7 Moving Pad | the pad slides back and forth |
| 8 Other Worlds | Moon (1.6), Mars (3.7), Earth (9.8) or a heavy world (15 m/s²) |
| 9 Low Fuel | a fuel limit on any of those worlds |
| 10 Sea Landing | a barge low on the water that bobs and drifts |
| 11 Everything | all of it mixed together |
| 12 Moon Mission | lift off from a pad on Earth, fly over the top of the Moon through the blue ring, then come back down and land on the same pad. Touching down before the ring counts as a crash, the flight time limit is doubled, and most flights get an engine failure |
| 13 Curveballs | one or two surprises about the rocket itself: a weak engine (65 to 85% power, always enough to climb), a tumbling start (tilted up to 57 degrees and spinning), or a leaking tank that drains fuel even with the engine off |
| 14 Switch Up | the finale: every flight takes the layout of a random earlier level, half get a curveball too, and partway through the flight something switches. The pad jumps to a new spot, gravity changes to another world, or the wind turns and blows hard the other way |

In the Moon Mission the brain's "target" inputs point at the ring until it has flown through it, then at the pad, and a "checkpoint to go" input tells it which half of the trip it's on.

Once everything is unlocked, training jumps between all 14 levels at random, giving more flights to the levels it lands least (a level it has mastered still gets a little practice), and the Train tab shows a random level each round too, so the finished brain keeps facing every situation instead of repeating one. The Watch tab shows what's extra hard about the current flight under the landing count. **Surprises on every level** in Settings gives half the flights on levels 1 to 12 a curveball or a switch as well.

## Training on an NVIDIA GPU (experimental)

The easiest way is the GPU edition download above. From source, with an NVIDIA card and recent drivers:

```
pip install -r requirements.txt "cupy-cuda12x[ctk]"
python main.py
```

Then set **Settings > Train on** to **GPU** (or run `python train.py --device gpu`). It flies 512 rockets at once in 32-step bursts, with a learning rate that adjusts itself every round depending on how much the brain just changed. More rockets or shorter bursts sounded faster but made the brain learn far less from each step, so the rockets just hovered. If CuPy or the card isn't usable it says why and trains on the CPU instead. The downloadable exe doesn't include GPU support yet.

## Training on a Mac's GPU

On an Apple Silicon Mac the rockets still fly on the CPU processes, but the learning maths (the part that updates the networks after every round) can run on the Mac's GPU with Apple's MLX, which comes with the Mac app. The networks, losses and settings are exactly the same as on the CPU. The first rounds try both and it keeps whichever is faster on your Mac, so it never makes training slower. The Train panel says "learning on the Mac's GPU" while it's in use. `python main.py --learn-bench` times one learning round each way.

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
python train.py --method es     # learning method: ppo, es (evolution strategies) or sac
```

## Putting out a new version

1. Bump `version` in `rust/app/Cargo.toml` (say to `1.1.0`) in a pull request.
2. Merge it. That's the go: GitHub Actions sees a version on `main` that has no release yet and builds the release with `tools/package_rust.sh`: `RocketLander-windows.zip`, `RocketLander-GPU-windows.zip`, their patch files (`manifest-win.json`, `manifest-gpu.json` and the `*-pack-*.zip` parts, made by `tools/make_update_packs.py`) and the single-file `RocketLander.exe` on Windows, and `RocketLander.dmg` plus `RocketLander-mac.zip` (what the Mac app updates from) on macOS. Once every build has passed it publishes release `v1.1.0` on that commit, marked as the latest release, with notes listing the merged pull requests. Everyone's app picks it up next time it opens. Merges that don't change the version don't release anything. The same push publishes the website (download page and browser version) to GitHub Pages.

Publishing a release by hand (**Releases > Draft a new release**, tag `v1.1.0`, target `main`) still works too; the build then checks the tag matches the version and attaches the files. A version that already has a release is never released twice.

## Where things are

The app is the Rust code in `rust/` (see `rust/README.md`): `rust/rl-core` is the simulator and the trainers, `rust/app` the desktop app, `rust/web` the website. The Python app below was the app up to 0.11; it stays as the reference the Rust code is tested against (`tools/record_parity.py`).

```
main.py                  starts the app
train.py                 training from the command line
rocketlander/sim.py      physics, sensors, route map, rewards (one rocket, used by the app)
rocketlander/batch.py    the same rules for many rockets at once, used for training
rocketlander/levels.py   random level generators
rocketlander/app.py      the pygame app
rocketlander/brainview.py the Brain tab
rocketlander/creatures.py creature bodies, physics, tasks and the genetic algorithm
rocketlander/evolver.py  runs evolution in the background and saves it
rocketlander/creatureview.py the Creatures tab (editor and evolution view)
rocketlander/updater.py  release check, patch updates and swapping in the new version
rocketlander/ppo.py      PPO in numpy (networks, backprop, Adam)
rocketlander/es.py       evolution strategies (mirrored nudges, rank-based scores)
rocketlander/sac.py      SAC (replay memory, twin critics, self-tuning exploring)
rocketlander/trainer.py  worker processes, curriculum, saving
rocketlander/policy.py   runs a saved brain
rocketlander/backend.py  CPU (numpy) or NVIDIA GPU (CuPy)
```
