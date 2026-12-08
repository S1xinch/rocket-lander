"""Rocket Lander desktop app (pygame).

Screens:
  Watch            the trained AI flying random levels, many rockets at once
  Training Replay  the AI's saved checkpoints from bad to good, or drill the brain on one level
  Sandbox          drag the pad, draw obstacles, change wind, watch the AI adapt
  Creatures        build a creature from joints, bones and muscles and watch it evolve
  Settings         update checks, number of rockets, speed, display options
"""
from __future__ import annotations

import dataclasses
import glob
import math
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import threading
import urllib.error

import numpy as np
import pygame

from . import __version__, evolver, settings, trainer, updater
from .backend import gpu_status
from .creatureview import CreatureScreen
from .brainview import BrainView
from . import levels
from .levels import LEVEL_NAMES, make_level, respawn
from .policy import NumpyPolicy
from .ppo import DEFAULT_HIDDEN, can_grow
from . import sim
from .theme import T
from . import theme
from .sim import ACT_DIM, CP_RADIUS, DT, FLIGHT_STEPS, G, N_RAYS, WORLDS, Level, Rocket, RouteMap, ray_distances, engine_out, wind_at

WINDOW = (1000, 820)      # starting window size, and the smallest the layout fits in
SETTINGS_ROW = 34          # height of one row in Settings (14 rows have to fit the smallest window)
WIN_W, WIN_H = WINDOW     # the window's real size right now; App.layout() keeps it current
PANEL_W = 330
TOP_H = 46

METHOD_LABELS = {"ppo": "PPO", "es": "Evolution (slow, experimental)", "sac": "SAC"}


# ---------------------------------------------------------------- helpers
class Button:
    def __init__(self, rect, label, action, toggle=None, tab=False):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.action = action
        self.toggle = toggle          # callable returning bool for on/off look
        self.tab = tab

    def draw(self, surf, font, mouse):
        on = self.toggle() if self.toggle else False
        hover = self.rect.collidepoint(mouse)
        label = self.label() if callable(self.label) else self.label
        if self.tab:      # tabs are text with an accent underline, so they don't look like actions
            t = font.render(label, True, T.ink if on or hover else T.muted)
            surf.blit(t, t.get_rect(center=self.rect.center))
            if on:
                pygame.draw.rect(surf, T.accent, (self.rect.x + 6, TOP_H - 3, self.rect.w - 12, 3))
            return
        fill = T.btn_on if on else (T.btn_hover if hover else T.btn)
        pygame.draw.rect(surf, fill, self.rect, border_radius=3)
        pygame.draw.rect(surf, T.btn_on if on else T.btn_line, self.rect, 1, border_radius=3)
        t = font.render(label, True, T.btn_on_text if on else T.ink)
        surf.blit(t, t.get_rect(center=self.rect.center))

    def click(self, pos):
        if self.rect.collidepoint(pos):
            self.action()
            return True
        return False


class Flyer:
    """A rocket plus its policy and the things we draw for it."""

    def __init__(self, level, policy, route=None):
        self.rocket = Rocket(level, route)
        self.policy = policy
        self.trail = []
        self.fade = 1.0

    def step(self):
        r = self.rocket
        if r.done:
            self.fade = max(0.0, self.fade - 0.02)
            return
        r.step(self.policy.act(r.observe()))
        self.trail.append((r.x, r.y))
        if len(self.trail) > 400:
            self.trail.pop(0)


# ---------------------------------------------------------------- app
class App:
    def __init__(self, selftest=False):
        os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")   # real pixels, not Windows upscaling
        pygame.init()
        pygame.display.set_caption(f"Rocket Lander {__version__}")
        try:
            pygame.display.set_icon(pygame.image.load(settings.resource("assets", "icon.png")))
        except (pygame.error, FileNotFoundError):
            pass
        self.cfg = settings.load()
        theme.use(self.cfg["dark"])
        self.focus_level = 0         # Training Replay's "Train on this level"; lasts until the app closes
        self.sandbox_train = None    # the Sandbox scenario training drills (a dict of Level fields), same lifetime
        self.sandbox_dirty = False   # edited since training started on it
        trainer.apply_options(self.train_options())
        self.selftest = selftest
        self.open_window()
        self.clock = pygame.time.Clock()
        font = lambda name, size: pygame.font.Font(settings.resource("assets", "fonts", name), size)
        self.f_small = font("Inter-Regular.otf", 14)
        self.f_med = font("Inter-SemiBold.otf", 17)
        self.f_huge = font("InterDisplay-Bold.otf", 46)
        self.f_mono = font("JetBrainsMono-Bold.ttf", 42)      # dark mode's counter reads like telemetry
        self.rng = np.random.default_rng()

        self.brain = settings.brain_dir()
        brain_ok = trainer.check_brain(self.brain)
        self.policy = None
        self.reload_brain()
        self.train_proc = None
        self.train_setup = None      # (method, flight time, device) the running trainer uses
        self.train_cmd = None
        self.train_out = None
        self.train_status = "Not training" if brain_ok else "This version's rocket sees differently, so your old brain was moved aside. Training starts fresh."
        self.train_sps = 0.0
        self.train_log = []
        self.confirm_reset = False
        self.brain_view = BrainView()
        self.gpu_ok, self.gpu_msg = gpu_status()

        self.screen_name = "train"
        self.update_info = None
        self.update_status = ""
        self.update_dismissed = False
        self.update_progress = None
        self.updating = False          # one install at a time: a second click used to start a second download
        self.log_status = ""
        self.brain_plan = None
        self.confirm_resize = False
        self.resize_status = ""

        self.watch_level_n = 6
        self.replay_level_n = 6
        self.edit = None
        self.drag = None
        self._build_tabs()
        self.creatures = CreatureScreen(self)
        self.watch_attempts = self.watch_landed = 0
        self.start_train_view()
        updater.cleanup_old()
        if self.cfg["check_updates_on_start"] and not selftest:
            self.check_updates()

    # ------------------------------------------------------------ window
    def open_window(self, size=None):
        """Draw at the screen's own resolution: fullscreen fills the monitor, the window can be any size."""
        if self.cfg.get("fullscreen") and not self.selftest:
            self.screen = pygame.display.set_mode(pygame.display.get_desktop_sizes()[0], pygame.FULLSCREEN)
        else:
            w, h = size or WINDOW
            self.screen = pygame.display.set_mode((max(w, WINDOW[0]), max(h, WINDOW[1])), pygame.RESIZABLE)
        self.layout()

    def layout(self):
        """Fit the world view to the window: as big as the height allows, centred left of the panel."""
        global WIN_W, WIN_H
        WIN_W, WIN_H = self.screen.get_size()
        avail_w, avail_h = WIN_W - PANEL_W - 30, WIN_H - TOP_H - 30
        self.scale = min(avail_w / sim.W, avail_h / sim.H)
        self.ox = 15 + (avail_w - sim.W * self.scale) / 2
        self.oy = TOP_H + 15 + (avail_h - sim.H * self.scale) / 2
        self.stripes = self._make_stripes()

    # ------------------------------------------------------------ coords
    def w2s(self, x, y):
        return (self.ox + x * self.scale, self.oy + (sim.H - y) * self.scale)

    def s2w(self, px, py):
        return ((px - self.ox) / self.scale, sim.H - (py - self.oy) / self.scale)

    def world_rect(self, r):
        x0, y0 = self.w2s(r[0], r[3])
        x1, y1 = self.w2s(r[2], r[1])
        return pygame.Rect(round(x0), round(y0), max(1, round(x1 - x0)), max(1, round(y1 - y0)))

    # ------------------------------------------------------------ tabs
    def _build_tabs(self):
        names = [("train", "Train"), ("watch", "Watch"), ("replay", "Training Replay"),
                 ("sandbox", "Sandbox"), ("brain", "Brain"), ("creatures", "Creatures"), ("settings", "Settings")]
        x = 12
        self.tabs = []
        for key, label in names:
            w = self.f_med.size(label)[0] + 28
            self.tabs.append(Button((x, 8, w, 30), label, lambda k=key: self.goto(k),
                                    toggle=lambda k=key: self.screen_name == k, tab=True))
            x += w + 8

    def toggle_dark(self):
        self.cfg["dark"] = not self.cfg["dark"]
        settings.save(self.cfg)
        theme.use(self.cfg["dark"])
        self.stripes = self._make_stripes()

    def goto(self, key):
        if self.screen_name in ("train", "brain") and key not in ("train", "brain"):
            self.reload_brain()
        if self.screen_name == "settings" and key != "settings" and self.training() \
                and self.train_setup != self.wanted_setup():
            self.stop_training(wait=True)    # a training setting changed: switch now, not next time
            self.start_training()
        self.screen_name = key
        self.drag = None
        {"train": self.start_train_view, "watch": self.start_watch, "replay": self.start_replay,
         "sandbox": self.start_sandbox, "settings": self.start_train_view,
         "brain": self.start_train_view, "creatures": self.creatures.new_replay}[key]()

    def save_cfg(self):
        settings.save(self.cfg)

    # ------------------------------------------------------------ brain + training
    def reload_brain(self):
        path = os.path.join(self.brain, "policy.npz")
        try:
            pol = NumpyPolicy(path) if os.path.exists(path) else NumpyPolicy.untrained(hidden=trainer.brain_shape(self.brain))
        except Exception:
            pol = NumpyPolicy.untrained()
        if self.policy is None:
            self.policy = pol
        else:                       # update in place so rockets already flying switch brains too
            self.policy.weights, self.policy.meta, self.policy.critic = pol.weights, pol.meta, pol.critic
        self.ckpts = sorted(glob.glob(os.path.join(self.brain, "checkpoints", "*.npz")))

    def brain_meta(self):
        return self.policy.meta if self.policy and not self.policy.meta.get("untrained") else {}

    def train_options(self):
        return {"max_steps": self.cfg.get("max_steps", sim.MAX_STEPS), "random_spawn": self.cfg.get("random_spawn", False),
                "map_size": self.cfg.get("map_size", 1.0), "engine_failures": self.cfg.get("engine_failures", False),
                "surprises": self.cfg.get("surprises", False), "focus_level": self.focus_level,
                "sandbox": self.sandbox_train}

    def wanted_setup(self):
        return self.cfg.get("train_method", "ppo"), tuple(self.train_options().items()), self.device()

    def training(self):
        return self.train_proc is not None and self.train_proc.is_alive()

    def start_training(self):
        if self.training():
            return
        ctx = mp.get_context("spawn")
        self.train_cmd, self.train_out = ctx.Queue(), ctx.Queue()
        workers = self.cfg.get("train_workers", 0) or None
        self.train_proc = ctx.Process(target=trainer.background,
                                      args=(self.brain, self.train_cmd, self.train_out, workers,
                                            self.device(), self.cfg.get("train_method", "ppo"), self.train_options()))
        self.train_proc.start()
        self.train_setup = self.wanted_setup()
        self.train_status = "Starting..."

    def device(self):
        choice = self.cfg.get("train_device", "auto")
        return "gpu" if self.gpu_ok and choice in ("gpu", "auto") else "cpu"

    def stop_training(self, wait=False):
        if not self.training():
            return
        if not wait:
            self.train_cmd.put("stop")
            self.train_status = "Stopping (saving progress)..."
            return
        for msg in trainer.stop_background(self.train_proc, self.train_cmd, self.train_out):
            if msg["type"] == "stopped":
                self.train_status = "Stopped. Progress saved."
        self.reload_brain()

    def poll_training(self):
        if self.train_out is None:
            return
        latest = None
        try:
            while True:
                msg = self.train_out.get_nowait()
                if msg["type"] == "update":
                    latest = msg
                    if not msg.get("mlx"):
                        self.train_status = self.train_status.replace(", learning on the Mac's GPU", "")
                    self.train_log = (self.train_log + msg["log"])[-6:]
                elif msg["type"] == "started":
                    self.train_log = (self.train_log + msg.get("log", []))[-6:]
                    method = trainer.METHODS.get(msg.get("method"), "PPO")
                    self.train_status = (f"Training ({method}) on the NVIDIA GPU" if msg.get("device") == "gpu"
                                         else f"Training ({method}) on {msg['workers']} CPU processes"
                                         + (", learning on the Mac's GPU" if msg.get("mlx") else ""))
                    self.policy.meta = msg["meta"]
                elif msg["type"] == "error":
                    self.train_status = msg["msg"]
                elif msg["type"] == "stopped":
                    self.train_status = "Stopped. Progress saved."
                    self.reload_brain()
        except queue.Empty:
            pass
        except (EOFError, OSError):
            self.train_out = None
        if latest:
            w = latest["weights"]
            self.policy.weights = [(w[2 * i], w[2 * i + 1]) for i in range(len(w) // 2)]
            self.policy.critic = latest.get("critic")
            self.policy.meta = latest["meta"]
            self.train_sps = latest["sps"]
        if self.train_proc is not None and not self.train_proc.is_alive() and self.train_status.startswith(("Training", "Starting")):
            self.train_status = "Training stopped unexpectedly."

    def reset_brain(self):
        if not self.confirm_reset:
            self.confirm_reset = True
            return
        self.confirm_reset = False
        self.stop_training(wait=True)
        trainer.reset_brain(self.brain)
        self.reload_brain()
        self.train_log = []
        self.train_status = "Brain reset. The rocket knows nothing again."
        self.start_train_view()

    # ------------------------------------------------------------ brain builder
    WIDTHS = (32, 64, 128, 256, 512)

    def brain_hidden(self):
        return tuple(w.shape[1] for w, _ in self.policy.weights[:-1])

    def plan(self):
        if self.brain_plan is None:
            h = self.brain_hidden()
            self.brain_plan = [len(h), min(self.WIDTHS, key=lambda w: abs(w - max(h)))]
        return self.brain_plan

    def plan_layers(self, d):
        self.plan()[0] = min(max(self.plan()[0] + d, 1), 4)
        self.confirm_resize = False

    def plan_width(self, d):
        i = self.WIDTHS.index(self.plan()[1])
        self.plan()[1] = self.WIDTHS[min(max(i + d, 0), len(self.WIDTHS) - 1)]
        self.confirm_resize = False

    def planned_hidden(self):
        n, w = self.plan()
        return (w,) * n

    def resize_label(self):
        new, cur = self.planned_hidden(), self.brain_hidden()
        if new == cur:
            return "This is the current brain"
        if can_grow(cur, new) or not self.brain_meta():
            return "Grow brain (keeps what it learned)" if self.brain_meta() else "Use this brain"
        return "Click again: this starts a fresh brain" if self.confirm_resize else "Shrink brain (starts fresh)"

    def apply_resize(self):
        new, cur = self.planned_hidden(), self.brain_hidden()
        if new == cur:
            return
        if not can_grow(cur, new) and self.brain_meta() and not self.confirm_resize:
            self.confirm_resize = True
            return
        self.confirm_resize = False
        self.stop_training(wait=True)
        result = trainer.resize_brain(self.brain, new)
        self.reload_brain()
        self.brain_view = BrainView()
        self.resize_status = {"grown": "Grown. It flies almost exactly as before and learns from here.",
                              "reset": "New brain at that size. It needs training from the start.",
                              "same": ""}[result]

    def train_level(self):
        return int(self.brain_meta().get("level", 1))

    def start_train_view(self):
        self.new_train_round()

    def new_train_round(self):
        n = self.train_level()
        if self.focus_level:
            n = self.focus_level
        elif n == trainer.TOP_LEVEL:      # last level unlocked: show a random level each round, like training does
            n = int(self.rng.integers(1, n + 1))
        self.train_view_level = n
        base = int(self.rng.integers(1 << 30))

        def place(lv, r2):
            m = sim.MAP     # bigger maps spread the rockets wider
            lv.spawn = (float(np.clip(lv.spawn[0] + r2.uniform(-4, 4) * m, 2.5, sim.W - 2.5)),
                        float(r2.uniform(sim.H - 8, sim.H - 3)))
            lv.spawn_v = (float(r2.uniform(-1.5, 1.5)), float(r2.uniform(-2, 0)))
            if n == 1:
                lv.spawn = (float(np.clip(lv.pad_x + r2.uniform(-3, 3) * m, 2.5, sim.W - 2.5)),
                            float(r2.uniform(14, 20) * m))
            if levels.RANDOM_SPAWN:         # show the starts training uses
                respawn(lv, n, r2)

        self.flyers = (self.make_flyers(n, base, [base + i + 1 for i in range(self.cfg["rockets"])], self.policy, place)
                       or [Flyer(make_level(n, np.random.default_rng(base)), self.policy)])
        self.level = self.flyers[0].rocket.level
        self.round_wait = 0

    def make_flyers(self, n, seed, spawn_seeds, policy, place):
        """Rockets on copies of one level-n layout, each started its own way by place(lv, rng).
        Any that would start inside a block are left out."""
        route, flyers = RouteMap(), []
        for s in spawn_seeds:
            lv = make_level(n, np.random.default_rng(seed))
            r2 = np.random.default_rng(s)
            if lv.checkpoint:       # the Moon Mission launches every rocket off the pad, each with its own route map:
                respawn(lv, n, r2)  # it switches to the pad after the ring
                flyers.append(Flyer(lv, policy))
                continue
            place(lv, r2)
            if not self._spawn_blocked(lv):     # a pad that moves or jumps changes its route map, so that can't be shared
                flyers.append(Flyer(lv, policy, route if not (lv.pad_vx or lv.switch_kind == 1) else None))
        return flyers

    def update_train(self):
        for f in self.flyers:
            f.step()
        if all(f.rocket.done for f in self.flyers):
            self.round_wait += 1
            if self.round_wait > 40:
                self.new_train_round()

    # ------------------------------------------------------------ watch
    def start_watch(self):
        self.new_watch_round()

    def new_watch_round(self):
        n, base = self.watch_level_n, int(self.rng.integers(1 << 30))

        def place(lv, r2):
            lv.spawn = (float(np.clip(lv.spawn[0] + r2.uniform(-4, 4) * sim.MAP, 2.5, sim.W - 2.5)),
                        float(r2.uniform(sim.H - 8, sim.H - 3)))
            lv.spawn_v = (float(r2.uniform(-1.5, 1.5)), float(r2.uniform(-2, 0)))
            if not lv.tumble:
                lv.spawn_angle = float(r2.uniform(-0.15, 0.15))

        self.flyers = (self.make_flyers(n, base, [base + i + 1 for i in range(self.cfg["rockets"])], self.policy, place)
                       or [Flyer(make_level(n, np.random.default_rng(base)), self.policy)])
        self.level = self.flyers[0].rocket.level
        self.round_counted = False
        self.round_wait = 0

    @staticmethod
    def _spawn_blocked(lv):
        sx, sy = lv.spawn
        for x0, y0, x1, y1 in lv.obstacles:
            if x0 - 1 < sx < x1 + 1 and y0 - 1.5 < sy < y1 + 1.5:
                return True
        return False

    def update_watch(self):
        for f in self.flyers:
            f.step()
        if all(f.rocket.done for f in self.flyers):
            if not self.round_counted:
                self.round_counted = True
                self.watch_attempts += len(self.flyers)
                self.watch_landed += sum(f.rocket.result == "landed" for f in self.flyers)
            self.round_wait += 1
            if self.round_wait > 50:
                self.new_watch_round()

    # ------------------------------------------------------------ replay
    def start_replay(self):
        self.ckpts = sorted(glob.glob(os.path.join(self.brain, "checkpoints", "*.npz")))
        self.replay_seed = int(self.rng.integers(1 << 30))
        self.replay_idx = 0
        self.replay_policies = {}
        self.new_replay_batch()

    def focusing(self):
        return self.focus_level == self.replay_level_n

    def toggle_focus(self):
        """Train the shared brain mostly on the level shown, or go back to normal training."""
        self.focus_level = 0 if self.focusing() else self.replay_level_n
        if self.focus_level:
            self.sandbox_train = None
        if self.focus_level or self.training():
            self.stop_training(wait=True)
            self.start_training()
        self.start_replay()

    def replay_policy(self, idx):
        if idx not in self.replay_policies:
            self.replay_policies[idx] = NumpyPolicy(self.ckpts[idx])
        return self.replay_policies[idx]

    def new_replay_batch(self):
        if self.focusing():         # drilling this level: show the brain as it is now, not old snapshots
            pol, seed = self.policy, int(self.rng.integers(1 << 30))
        elif not self.ckpts:
            self.flyers = []
            return
        else:
            pol, seed = self.replay_policy(min(self.replay_idx, len(self.ckpts) - 1)), self.replay_seed

        def place(lv, r2):
            lv.spawn = (float(np.clip(lv.spawn[0] + r2.uniform(-3, 3) * sim.MAP, 2.5, sim.W - 2.5)), lv.spawn[1])
            lv.spawn_v = (float(r2.uniform(-1.5, 1.5)), float(r2.uniform(-2, 0)))

        self.flyers = self.make_flyers(self.replay_level_n, seed, [seed + 1000 * self.replay_idx + i for i in range(5)],
                                       pol, place)
        self.level = self.flyers[0].rocket.level if self.flyers else make_level(6, self.rng)
        self.round_wait = 0

    def update_replay(self):
        for f in self.flyers:
            f.step()
        if self.flyers and all(f.rocket.done for f in self.flyers):
            self.round_wait += 1
            if self.round_wait > 30:
                if self.replay_idx < len(self.ckpts) - 1:
                    self.replay_idx += 1
                self.new_replay_batch()

    def replay_meta(self):
        if self.focusing():
            return self.brain_meta()
        if not self.ckpts:
            return {}
        return self.replay_policy(min(self.replay_idx, len(self.ckpts) - 1)).meta

    # ------------------------------------------------------------ sandbox
    def start_sandbox(self):
        if self.edit is None:
            self.edit = Level(pad_x=13.0, pad_top=3.0, pad_w=3.0, spawn=(5.0, 26.0),
                              obstacles=[(0.0, 14.0, 7.0, 14.5), (10.5, 14.0, 20.0, 14.5)])
        self.edit_pad_speed = getattr(self, "edit_pad_speed", 0.0)
        self.auto_relaunch = getattr(self, "auto_relaunch", True)
        self.sandbox_results = getattr(self, "sandbox_results", [0, 0])
        self.launch()

    def launch(self):
        lv = self.edit
        lv.spawn_v = (0.0, -1.0)
        lv.spawn_angle = 0.0
        lv.pad_vx = self.edit_pad_speed
        self.flyers = [Flyer(lv, self.policy)]
        self.level = lv
        self.round_counted = False
        self.round_wait = 0

    def level_changed(self):
        self.sandbox_dirty = True
        for f in self.flyers:
            f.rocket.refresh_level()

    def update_sandbox(self):
        for f in self.flyers:
            f.step()
        if self.flyers and self.flyers[0].rocket.done:
            if not self.round_counted:
                self.round_counted = True
                self.sandbox_results[1] += 1
                self.sandbox_results[0] += self.flyers[0].rocket.result == "landed"
            self.round_wait += 1
            if self.auto_relaunch and self.round_wait > 45:
                self.launch()

    def sandbox_mouse_down(self, pos, button):
        x, y = self.s2w(*pos)
        if not (0 <= x <= sim.W and 0 <= y <= sim.H):
            return
        lv = self.edit
        sx, sy = lv.spawn
        if button == 1:
            if math.hypot(x - sx, y - sy) < 1.5:
                self.drag = ("spawn", x - sx, y - sy)
                return
            px0, py0, px1, py1 = lv.pad_rect()
            if px0 - 0.3 <= x <= px1 + 0.3 and py0 - 0.6 <= y <= py1 + 0.6:
                self.drag = ("pad", x - lv.pad_x, y - lv.pad_top)
                return
            for i, (x0, y0, x1, y1) in enumerate(lv.obstacles):
                if x0 <= x <= x1 and y0 - 0.2 <= y <= y1 + 0.2:
                    self.drag = ("move", i, x - x0, y - y0)
                    return
            self.drag = ("draw", x, y, x, y)
        elif button == 3:
            for i, (x0, y0, x1, y1) in enumerate(lv.obstacles):
                if x0 <= x <= x1 and y0 - 0.2 <= y <= y1 + 0.2:
                    lv.obstacles.pop(i)
                    self.level_changed()
                    return

    def sandbox_mouse_move(self, pos):
        if not self.drag:
            return
        x, y = self.s2w(*pos)
        x, y = min(max(x, 0), sim.W), min(max(y, 0), sim.H)
        lv = self.edit
        kind = self.drag[0]
        if kind == "spawn":
            lv.spawn = (min(max(x - self.drag[1], 1.5), sim.W - 1.5), min(max(y - self.drag[2], 3), sim.H - 2))
        elif kind == "pad":
            lv.pad_x = min(max(x - self.drag[1], lv.pad_w / 2), sim.W - lv.pad_w / 2)
            lv.pad_top = min(max(y - self.drag[2], 0.5), sim.H - 4)
            self.level_changed()
        elif kind == "move":
            i, dx, dy = self.drag[1:]
            x0, y0, x1, y1 = lv.obstacles[i]
            nx0, ny0 = x - dx, y - dy
            lv.obstacles[i] = (nx0, ny0, nx0 + x1 - x0, ny0 + y1 - y0)
            self.level_changed()
        elif kind == "draw":
            self.drag = ("draw", self.drag[1], self.drag[2], x, y)

    def sandbox_mouse_up(self):
        if self.drag and self.drag[0] == "spawn":
            self.sandbox_dirty = True
        if self.drag and self.drag[0] == "draw":
            _, x0, y0, x1, y1 = self.drag
            r = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            if r[2] - r[0] > 0.3 and r[3] - r[1] > 0.3:
                self.edit.obstacles.append(r)
                self.level_changed()
        self.drag = None

    def sandbox_training(self):
        return self.sandbox_train is not None and self.training()

    def toggle_sandbox_train(self):
        """Train the shared brain mostly on this scenario (or on the latest edits of it), or go back to normal."""
        if self.sandbox_training() and not self.sandbox_dirty:
            self.sandbox_train = None
        else:
            lv = dataclasses.replace(self.edit, pad_vx=self.edit_pad_speed, pad_dy=0.0)
            self.sandbox_train = dataclasses.asdict(lv)
            self.focus_level = 0
        self.sandbox_dirty = False
        if self.sandbox_train or self.training():
            self.stop_training(wait=True)
            self.start_training()

    def sandbox_preset(self, kind):
        lv = self.edit
        if kind == "clear":
            lv.obstacles = []
        elif kind == "gap":
            gx = float(self.rng.uniform(2, 14))
            gx = gx * sim.MAP
            lv.obstacles = [(0.0, 14.0, gx, 14.5), (gx + 3.5, 14.0, sim.W, 14.5)]
            lv.pad_top = min(lv.pad_top, 8.0)
        elif kind == "random":
            lv2 = make_level(11, self.rng)
            lv.obstacles, lv.pad_x, lv.pad_top, lv.pad_w = lv2.obstacles, lv2.pad_x, lv2.pad_top, lv2.pad_w
        self.level_changed()

    # ------------------------------------------------------------ updates
    def check_updates(self):
        if self.updating:
            return
        self.update_status = "Checking for updates..."

        def work():
            try:
                info = updater.check_latest()
                if info["newer"]:
                    self.update_info = info
                    self.update_dismissed = False
                    self.update_status = f"Version {info['version']} is available."
                    if self.cfg["auto_install_updates"] and info["url"] and updater.is_frozen():
                        self.install_update()
                else:
                    self.update_status = f"You're on the latest version ({__version__})."
            except urllib.error.HTTPError as e:
                self.update_status = ("No releases published yet." if e.code == 404
                                      else f"Couldn't check for updates (HTTP {e.code}).")
            except urllib.error.URLError as e:  # no internet, blocked, certificate problem...
                self.update_status = f"Couldn't reach GitHub to check for updates: {e.reason}"
            except Exception as e:
                self.update_status = f"Couldn't check for updates ({type(e).__name__}: {e})"

        threading.Thread(target=work, daemon=True).start()

    def install_update(self):
        info = self.update_info
        if not info or not (info.get("url") or info.get("assets", {}).get(f"manifest-{updater.edition()}.json")):
            self.update_status = "This release has no download for this edition yet."
            return
        if not updater.is_frozen():
            self.update_status = "Running from source: use 'git pull' to update."
            return
        if self.updating:
            return
        self.updating = True
        self.update_dismissed = True    # the banner's button would start another download
        self.stop_training(wait=True)   # save progress and don't leave a trainer running behind the restart
        self.creatures.stop(wait=True)  # same for creature evolution: a running process can hold the app's files

        def work():
            try:
                self.update_status = "Downloading update..."
                updater.install(info, progress=lambda p: setattr(self, "update_progress", p),
                                status=lambda m: setattr(self, "update_status", m))
            except Exception as e:
                self.update_status = f"Update failed: {e}"
                self.update_progress = None
                self.updating = False

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------ error log
    def error_log_path(self):
        return os.path.join(settings.app_dir(), "error.log")

    def read_error_log(self):
        try:
            with open(self.error_log_path(), errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def open_error_log(self):
        path = self.error_log_path()
        if not self.read_error_log().strip():
            self.log_status = "No errors logged. Nice."
            return
        try:
            if sys.platform == "win32":
                os.startfile(path)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])
            self.log_status = f"Opened {path}"
        except Exception as e:
            self.log_status = f"Couldn't open the log ({e}). It's at {path}"

    def copy_error_log(self):
        text = self.read_error_log()
        if not text.strip():
            self.log_status = "No errors logged. Nice."
            return
        text = text[-60000:]   # the latest errors are the useful ones
        try:
            if sys.platform == "win32":
                subprocess.run(["clip"], input=text.encode("utf-16"), check=True,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            elif sys.platform == "darwin":
                subprocess.run(["pbcopy"], input=text.encode(), check=True)
            else:
                pygame.scrap.init()
                pygame.scrap.put(pygame.SCRAP_TEXT, text.encode())
            self.log_status = f"Copied the error log ({len(text.splitlines())} lines). Paste it into the chat."
        except Exception as e:
            self.log_status = f"Couldn't copy the log ({e}). It's at {self.error_log_path()}"

    # ------------------------------------------------------------ drawing
    def _make_stripes(self):
        w, h = WIN_W, WIN_H       # big enough for any obstacle on screen
        s = pygame.Surface((w, h))
        s.fill(T.stripe_a)
        for x in range(-h, w, 22):
            pygame.draw.polygon(s, T.stripe_b, [(x, h), (x + 11, h), (x + 11 + h, 0), (x + h, 0)])
        return s

    def draw_world(self):
        scr = self.screen
        area = pygame.Rect(self.ox, self.oy, sim.W * self.scale, sim.H * self.scale)
        view = pygame.Rect(0, area.top, WIN_W - PANEL_W, area.height)
        pygame.draw.rect(scr, T.outside, view)     # wide screens: the backdrop carries on past the walls
        pygame.draw.rect(scr, T.world, area)
        step = 2.5
        i0, i1 = math.floor(self.s2w(0, 0)[0] / step), math.ceil(self.s2w(view.right, 0)[0] / step)
        if T.stars:            # dark mode: a faint star field, brighter and denser towards the top
            if getattr(self, "_stars", (None,))[0] != view.size:
                rng = np.random.default_rng(7)
                pts = [(rng.random() * view.w, rng.random() ** 1.6 * view.h * 0.75, int(rng.integers(50, 140)))
                       for _ in range(T.stars)]
                self._stars = (view.size, pts)
            for x, y, b in self._stars[1]:
                scr.set_at((int(view.x + x), int(view.y + y)), (b, b + 6, b + 16))
        for i in range(i0, i1 + 1):
            x, _ = self.w2s(i * step, 0)
            pygame.draw.line(scr, T.grid, (x, area.top), (x, area.bottom))
        for j in range(int(sim.H / step) + 1):
            _, y = self.w2s(0, j * step)
            pygame.draw.line(scr, T.grid, (view.left, y), (view.right, y))
        # side posts
        for x in (0, sim.W):
            sx, _ = self.w2s(x, 0)
            pygame.draw.rect(scr, T.post, (sx - 4 if x else sx, area.top, 4, area.height))
        lv = self.level
        live = next((f.rocket for f in self.flyers if not f.rocket.done), None)
        t = (live.steps if live else 0) * DT
        if lv.bob_amp:   # sea: water along the bottom and the barge's hull down into it
            pygame.draw.rect(scr, T.water, self.world_rect((0, 0, sim.W, 0.5)))
            px0, py0, px1, _ = lv.pad_rect()
            if py0 > 0.5:
                pygame.draw.rect(scr, T.hull, self.world_rect((px0 + 0.2, 0.3, px1 - 0.2, py0)))
        for r in lv.obstacles:
            rect = self.world_rect(r)
            if r == lv.moon:
                self.draw_moon(rect)
                continue
            scr.blit(self.stripes, rect.topleft, pygame.Rect(0, 0, rect.w, rect.h))
            pygame.draw.rect(scr, T.block_edge, rect, 1)
        # pad
        pr = self.world_rect(lv.pad_rect())
        pygame.draw.rect(scr, T.pad_shadow, pr.move(0, 3))
        pygame.draw.rect(scr, T.pad, pr)
        n = max(2, int(pr.w / 18))
        for k in range(n):
            cx = pr.left + (k + 0.5) * pr.w / n
            pygame.draw.rect(scr, T.pad_light, (cx - 4, pr.top + 3, 8, 4))
        if lv.checkpoint:      # blue ring until the rocket has been over the Moon, green after
            done = live is not None and not live.cp_left
            c = self.w2s(*lv.checkpoint)
            pygame.draw.circle(scr, T.cp_done if done else T.cp_todo, c, int(CP_RADIUS * self.scale), 3)
        wind = float(wind_at(lv, t)[0])
        if abs(wind) > 0.05:
            self.draw_wind(wind)
        notes = [f"{name} gravity" for name, g in WORLDS.items() if g == lv.gravity and g != G]
        if lv.wind_amp or lv.gust:
            notes.append(f"Wind {wind:+.1f}")
        if live and lv.checkpoint:
            notes.append("Fly over the Moon" if live.cp_left else "Now land back on Earth")
        main_out, side_out = engine_out(lv, t)
        if live and (main_out or side_out):
            notes.append("ENGINE OUT" if main_out else "SIDE THRUSTERS OUT")
        if lv.fuel and live:
            notes.append(f"Fuel {max(lv.fuel - live.fuel_used, 0) / lv.fuel * 100:.0f}%")
        if notes:
            self.text("   ".join(notes), self.w2s(sim.W - 0.4, 0.6), color=T.muted, anchor="bottomright")

    def draw_moon(self, rect):
        """The Moon block drawn as a grey rounded rock with a few craters (it still collides as its rect)."""
        scr = self.screen
        pygame.draw.rect(scr, T.moon, rect, border_radius=min(rect.w, rect.h) // 3)
        pygame.draw.rect(scr, T.moon_edge, rect, 2, border_radius=min(rect.w, rect.h) // 3)
        for fx, fy, fr in ((0.3, 0.35, 0.12), (0.65, 0.6, 0.16), (0.5, 0.2, 0.07), (0.25, 0.7, 0.08)):
            pygame.draw.circle(scr, T.crater, (rect.x + fx * rect.w, rect.y + fy * rect.h),
                               max(2, fr * min(rect.w, rect.h)))

    def draw_wind(self, wind):
        t = pygame.time.get_ticks() / 1000
        for k in range(10):
            y = sim.H * (0.15 + 0.08 * k)
            x = (k * 3.7 + t * wind * 2) % sim.W
            a = self.w2s(x, y)
            b = self.w2s(x - math.copysign(1.5, wind), y)
            pygame.draw.line(self.screen, T.wind, a, b, 2)
            pygame.draw.line(self.screen, T.wind, a,
                             (a[0] - math.copysign(6, wind), a[1] - 4), 2)

    def draw_rocket(self, r, alpha=255, rays=False, surf=None):
        surf = surf or self.screen
        c, s = math.cos(r.a), math.sin(r.a)

        def tp(px, py):
            return self.w2s(r.x + c * px - s * py, r.y + s * px + c * py)

        if rays and not r.done:
            d = ray_distances(r.x, r.y, r.all_rects)
            ang = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
            for k in range(N_RAYS):
                end = self.w2s(r.x + math.cos(ang[k]) * d[k], r.y + math.sin(ang[k]) * d[k])
                pygame.draw.line(surf, T.ray, self.w2s(r.x, r.y), end, 1)
        # flame
        if not r.done and r.throttle > 0.02:
            ln = 0.5 + 1.6 * r.throttle * (0.85 + 0.15 * math.sin(pygame.time.get_ticks() * 0.05))
            g = r.gimbal
            base_l, base_r = tp(-0.18, -1.05), tp(0.18, -1.05)
            tip = tp(math.sin(g) * ln, -1.05 - math.cos(g) * ln)
            pygame.draw.polygon(surf, (250, 120, 30, alpha), [base_l, base_r, tip])
            tip2 = tp(math.sin(g) * ln * 0.55, -1.05 - math.cos(g) * ln * 0.55)
            pygame.draw.polygon(surf, (255, 220, 90, alpha), [tp(-0.1, -1.05), tp(0.1, -1.05), tip2])
        # side thruster puff, on the side opposite the push
        if not r.done and abs(r.rcs) > 0.05:
            side = -math.copysign(1, r.rcs)
            ln = 0.25 + 0.6 * abs(r.rcs)
            pygame.draw.polygon(surf, (*T.puff, alpha), [tp(side * 0.25, 0.62), tp(side * 0.25, 0.78),
                                                                tp(side * (0.25 + ln), 0.7)])
        # legs
        for side in (-1, 1):
            pygame.draw.line(surf, (*T.rocket_dark, alpha), tp(side * 0.22, -0.55), tp(side * 0.6, -1.15), 3)
        # body
        body = [tp(-0.25, -0.95), tp(0.25, -0.95), tp(0.25, 0.95), tp(-0.25, 0.95)]
        pygame.draw.polygon(surf, (*T.rocket, alpha), body)
        pygame.draw.polygon(surf, (*T.rocket_dark, alpha), [tp(-0.25, 0.8), tp(0.25, 0.8), tp(0.25, 1.0), tp(-0.25, 1.0)])
        pygame.draw.polygon(surf, (*T.rocket_dark, alpha), [tp(-0.25, 0.2), tp(0.25, 0.2), tp(0.25, 0.3), tp(-0.25, 0.3)])
        pygame.draw.polygon(surf, (*T.rocket_dark, alpha), [tp(-0.2, -0.95), tp(0.2, -0.95), tp(0.14, -1.1), tp(-0.14, -1.1)])
        if r.result == "crashed":
            cx, cy = self.w2s(r.x, r.y)
            pygame.draw.circle(surf, (*T.fail, min(alpha, 160)), (cx, cy), 10, 3)

    def draw_flyers(self):
        for f in self.flyers:
            if self.cfg["trails"] and len(f.trail) > 1:
                pts = [self.w2s(*p) for p in f.trail[::2]]
                if len(pts) > 1:
                    col = T.trail_ok if f.rocket.result == "landed" else T.trail_bad
                    pygame.draw.lines(self.screen, col, False, pts, 1)
        ghosts = [f for f in self.flyers if f.rocket.done and f.rocket.result != "landed"]
        if ghosts:
            layer = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
            for f in ghosts:
                self.draw_rocket(f.rocket, alpha=int(70 * f.fade + 20), surf=layer)
            self.screen.blit(layer, (0, 0))
        for f in self.flyers:
            r = f.rocket
            if not r.done or r.result == "landed":
                self.draw_rocket(r, rays=self.cfg["show_rays"] and len(self.flyers) <= 2)

    def text(self, s, pos, font=None, color=None, anchor="topleft"):
        t = (font or self.f_small).render(s, True, color or T.ink)
        rect = t.get_rect(**{anchor: pos})
        self.screen.blit(t, rect)
        return rect

    def draw_counter(self, big, small, title):
        x, y = self.w2s(0.6, sim.H - 0.6)
        if title:
            self.text(title, (self.w2s(sim.W / 2, 0)[0], y + 4), self.f_med, T.ink, "midtop")
            y += 30
        self.text(big, (x, y), self.f_mono if T.dark else self.f_huge)
        self.text(small, (x + 2, y + 48), self.f_small, T.ok)

    # ------------------------------------------------------------ panel
    def panel_buttons(self):
        x0 = WIN_W - PANEL_W + 16
        bw = PANEL_W - 32
        btns = []
        y = TOP_H + 150
        if self.screen_name == "train":
            btns.append(Button((x0, TOP_H + 56, bw, 40),
                               lambda: "Stop training" if self.training() else "Start training",
                               lambda: self.stop_training() if self.training() else self.start_training(),
                               toggle=self.training))
            btns.append(Button((x0, WIN_H - 52, bw, 32),
                               lambda: "Click again to wipe all progress" if self.confirm_reset else "Reset brain",
                               self.reset_brain))
        elif self.screen_name in ("watch", "replay"):
            attr = "watch_level_n" if self.screen_name == "watch" else "replay_level_n"

            def setlv(n, a=attr):
                setattr(self, a, n)
                (self.new_watch_round if a == "watch_level_n" else self.start_replay)()

            for n in LEVEL_NAMES:
                col, row = (n - 1) % 2, (n - 1) // 2
                btns.append(Button((x0 + col * (bw // 2 + 4), y + row * 38, bw // 2 - 4, 32),
                                   f"{n}. {LEVEL_NAMES[n]}", lambda n=n: setlv(n),
                                   toggle=lambda n=n, a=attr: getattr(self, a) == n))
            y += (len(LEVEL_NAMES) + 1) // 2 * 38 + 12
            if self.screen_name == "watch":
                btns.append(Button((x0, y, bw, 32), "New layout", self.new_watch_round))
            else:
                btns.append(Button((x0, y, bw // 2 - 4, 32), "Restart", self.start_replay))
                btns.append(Button((x0 + bw // 2 + 4, y, bw // 2 - 4, 32), "Skip ahead",
                                   lambda: (setattr(self, "replay_idx", min(self.replay_idx + 5, len(self.ckpts) - 1)),
                                            self.new_replay_batch())))
                btns.append(Button((x0, y + 40, bw, 32),
                                   lambda: "Training on this level (click to stop)" if self.focusing()
                                   else "Train the brain on this level", self.toggle_focus, toggle=self.focusing))
        elif self.screen_name == "sandbox":
            y = TOP_H + 250
            btns.append(Button((x0, y, bw, 34), "Launch rocket", self.launch))
            y += 42
            btns.append(Button((x0, y, bw, 32), "Auto relaunch", lambda: setattr(self, "auto_relaunch", not self.auto_relaunch),
                               toggle=lambda: self.auto_relaunch))
            y += 60
            for i, (label, kind) in enumerate([("Gap", "gap"), ("Random", "random"), ("Clear", "clear")]):
                btns.append(Button((x0 + i * (bw // 3 + 2), y, bw // 3 - 4, 32), label,
                                   lambda k=kind: self.sandbox_preset(k)))
            y += 52

            def wind(d):
                self.edit.wind = round(min(max(self.edit.wind + d, -3.0), 3.0), 1)

            def pad_w(d):
                self.edit.pad_w = round(min(max(self.edit.pad_w + d, 1.6), 6.0), 1)
                self.level_changed()

            def pad_speed(d):
                self.edit_pad_speed = round(min(max(self.edit_pad_speed + d, -2.0), 2.0), 1)
                for f in self.flyers:
                    f.rocket.level.pad_vx = self.edit_pad_speed

            def swing(d):
                lv = self.edit
                lv.wind_amp = round(min(max(lv.wind_amp + d, 0.0), 3.0), 1)
                lv.gust, lv.wind_period = 0.3 * lv.wind_amp, 6.0

            def gravity(d):
                gs = list(WORLDS.values())
                i = gs.index(self.edit.gravity) if self.edit.gravity in gs else 2
                self.edit.gravity = gs[min(max(i + d, 0), len(gs) - 1)]

            def fuel(d):
                self.edit.fuel = float(min(max(self.edit.fuel + d, 0.0), 20.0))

            for fn, step in [(wind, 0.5), (pad_w, 0.2), (pad_speed, 0.25), (swing, 0.5), (gravity, 1), (fuel, 2.0)]:
                btns.append(Button((x0 + bw - 84, y, 38, 30), "-", lambda f=fn, s=step: (f(-s), self.level_changed())))
                btns.append(Button((x0 + bw - 40, y, 38, 30), "+", lambda f=fn, s=step: (f(s), self.level_changed())))
                y += 38

            def sea():
                lv = self.edit
                lv.bob_amp = 0.0 if lv.bob_amp else 0.35
                lv.pad_dy = 0.0
                self.sandbox_dirty = True
                self.launch()

            btns.append(Button((x0 + bw - 84, y, 84, 30), lambda: "On" if self.edit.bob_amp else "Off", sea,
                               toggle=lambda: bool(self.edit.bob_amp)))
            btns.append(Button((x0, WIN_H - 52, bw, 32),
                               lambda: "Train the brain on this" if not self.sandbox_training()
                               else "Train on my changes" if self.sandbox_dirty
                               else "Training on this (click to stop)",
                               self.toggle_sandbox_train, toggle=self.sandbox_training))
        elif self.screen_name == "brain":
            y = WIN_H - 210
            for fn in (self.plan_layers, self.plan_width):
                btns.append(Button((x0 + bw - 84, y, 38, 30), "-", lambda f=fn: f(-1)))
                btns.append(Button((x0 + bw - 40, y, 38, 30), "+", lambda f=fn: f(1)))
                y += 38
            btns.append(Button((x0, y + 4, bw, 34), self.resize_label, self.apply_resize))
        elif self.screen_name == "creatures":
            btns = self.creatures.panel_buttons(x0, TOP_H + 16, bw)
        elif self.screen_name == "settings":
            y = TOP_H + 90
            cfg = self.cfg

            def flip(k):
                cfg[k] = not cfg[k]
                settings.save(cfg)

            def bump(k, d, lo, hi):
                cfg[k] = min(max(cfg[k] + d, lo), hi)
                settings.save(cfg)

            for key in ("check_updates_on_start", "auto_install_updates", "trails", "show_rays"):
                btns.append(Button((x0 + bw - 70, y, 70, 30), lambda k=key: "On" if cfg[k] else "Off",
                                   lambda k=key: flip(k), toggle=lambda k=key: cfg[k]))
                y += SETTINGS_ROW
            for key, lo, hi in [("rockets", 1, 12), ("speed", 1, 8), ("train_workers", 0, 32)]:
                btns.append(Button((x0 + bw - 84, y, 38, 30), "-", lambda k=key, a=lo, b=hi: bump(k, -1, a, b)))
                btns.append(Button((x0 + bw - 40, y, 38, 30), "+", lambda k=key, a=lo, b=hi: bump(k, 1, a, b)))
                y += SETTINGS_ROW

            def flip_device():
                cfg["train_device"] = "cpu" if self.device() == "gpu" else "gpu"
                settings.save(cfg)

            btns.append(Button((x0 + bw - 84, y, 84, 30), lambda: "GPU" if self.device() == "gpu" else "CPU",
                               flip_device, toggle=lambda: self.device() == "gpu"))
            y += SETTINGS_ROW

            def next_method():
                keys = list(trainer.METHODS)
                cfg["train_method"] = keys[(keys.index(cfg.get("train_method", "ppo")) + 1) % len(keys)]
                settings.save(cfg)

            btns.append(Button((x0 + bw - 200, y, 200, 30), lambda: METHOD_LABELS.get(cfg.get("train_method"), "PPO"),
                               next_method))
            y += SETTINGS_ROW

            def bump_flight(d):
                i = FLIGHT_STEPS.index(sim.MAX_STEPS) if sim.MAX_STEPS in FLIGHT_STEPS else 1
                cfg["max_steps"] = FLIGHT_STEPS[min(max(i + d, 0), len(FLIGHT_STEPS) - 1)]
                sim.set_max_steps(cfg["max_steps"])
                settings.save(cfg)

            btns.append(Button((x0 + bw - 84, y, 38, 30), "-", lambda: bump_flight(-1)))
            btns.append(Button((x0 + bw - 40, y, 38, 30), "+", lambda: bump_flight(1)))
            y += SETTINGS_ROW
            btns.append(Button((x0 + bw - 70, y, 70, 30), lambda: "On" if cfg["random_spawn"] else "Off",
                               lambda: (flip("random_spawn"), trainer.apply_options(self.train_options())), toggle=lambda: cfg["random_spawn"]))
            y += SETTINGS_ROW

            def bump_map(d):
                sizes = sim.MAP_SIZES
                i = sizes.index(sim.MAP) if sim.MAP in sizes else 0
                cfg["map_size"] = sizes[min(max(i + d, 0), len(sizes) - 1)]
                settings.save(cfg)
                trainer.apply_options(self.train_options())
                self.layout()      # zoom the view out (or in) to fit the new world

            btns.append(Button((x0 + bw - 84, y, 38, 30), "-", lambda: bump_map(-1)))
            btns.append(Button((x0 + bw - 40, y, 38, 30), "+", lambda: bump_map(1)))
            y += SETTINGS_ROW
            btns.append(Button((x0 + bw - 70, y, 70, 30), lambda: "On" if cfg["engine_failures"] else "Off",
                               lambda: (flip("engine_failures"), trainer.apply_options(self.train_options())),
                               toggle=lambda: cfg["engine_failures"]))
            y += SETTINGS_ROW
            btns.append(Button((x0 + bw - 70, y, 70, 30), lambda: "On" if cfg["surprises"] else "Off",
                               lambda: (flip("surprises"), trainer.apply_options(self.train_options())),
                               toggle=lambda: cfg["surprises"]))
            y += SETTINGS_ROW
            y += 59
            btns.append(Button((x0, y, bw, 34), "Check for updates now", self.check_updates))
            if self.update_info and not self.updating:
                btns.append(Button((x0, y + 42, bw, 34), f"Install {self.update_info['version']} and restart",
                                   self.install_update))
            y = WIN_H - 84
            btns.append(Button((x0, y, bw // 2 - 4, 32), "Open error log", self.open_error_log))
            btns.append(Button((x0 + bw // 2 + 4, y, bw // 2 - 4, 32), "Copy error log", self.copy_error_log))
        btns.append(Button((WIN_W - 112, 8, 100, 30), lambda: "Light mode" if T.dark else "Dark mode", self.toggle_dark))
        return btns

    def draw_panel(self, mouse):
        scr = self.screen
        px = WIN_W - PANEL_W
        pygame.draw.rect(scr, T.panel, (px, TOP_H, PANEL_W, WIN_H - TOP_H))
        pygame.draw.line(scr, T.line, (px, TOP_H), (px, WIN_H))
        x0 = px + 16
        y = TOP_H + 16
        name = self.screen_name
        if name == "train":
            m = self.brain_meta()
            self.text("Train the AI", (x0, y), self.f_med)
            status = self.train_status
            if self.training() and self.train_sps:
                status += f", {self.train_sps:,.0f} steps/s"
            if self.training() and self.focus_level:
                status += f", drilling level {self.focus_level}"
            if self.training() and self.sandbox_train:
                status += ", drilling your Sandbox"
            for i, chunk in enumerate(self.wrap(status, PANEL_W - 32)):
                self.text(chunk, (x0, TOP_H + 106 + i * 20), color=T.muted)
            yy = TOP_H + 152
            lvl = int(m.get("level", 1))
            for label, val in [("Practice steps", f"{m.get('timesteps', 0):,}"),
                               ("Attempts", f"{m.get('episodes', 0):,}"),
                               ("Landings", f"{m.get('landings', 0):,}"),
                               ("Unlocked level", f"{lvl}. {LEVEL_NAMES[lvl]}")]:
                self.text(label, (x0, yy), color=T.muted)
                self.text(val, (WIN_W - 16, yy), anchor="topright")
                yy += 22
            yy += 12
            self.text("Landing rate per level (red line = unlock)", (x0, yy), color=T.muted)
            yy += 24
            rates = m.get("rates", {})
            bar_w = PANEL_W - 32 - 150
            for n in LEVEL_NAMES:
                r = rates.get(str(n))
                col = T.ink if n <= lvl else T.locked
                self.text(f"{n}. {LEVEL_NAMES[n]}", (x0, yy), color=col)
                bx = x0 + 140
                pygame.draw.rect(scr, T.track, (bx, yy + 4, bar_w, 10))
                if r is not None:
                    need = trainer.PASS_RATE[n]
                    pygame.draw.rect(scr, T.ok if r >= need else T.warn, (bx, yy + 4, int(bar_w * r), 10))
                    self.text(f"{r * 100:.0f}%", (WIN_W - 16, yy), anchor="topright")
                mark = bx + int(bar_w * trainer.PASS_RATE[n])
                pygame.draw.line(scr, T.fail, (mark, yy + 2), (mark, yy + 16))
                yy += 22
            yy += 10
            for line in self.train_log[-4:]:
                for chunk in self.wrap(line, PANEL_W - 32):
                    if yy < WIN_H - 76:          # stop above the Reset brain button
                        self.text(chunk, (x0, yy), color=T.ok)
                    yy += 20
            if not m:
                for i, chunk in enumerate(self.wrap("The rocket hasn't learned anything yet. Press Start training "
                                                    "and watch: it will crash a lot before it figures it out.", PANEL_W - 32)):
                    self.text(chunk, (x0, yy + i * 20), color=T.muted)
        elif name == "brain":
            m = self.brain_meta()
            self.text("The rocket's brain", (x0, y), self.f_med)
            n_params = sum(w.size + b.size for w, b in self.policy.weights)
            sizes = [self.policy.weights[0][0].shape[0]] + [w.shape[1] for w, _ in self.policy.weights]
            lines = [f"Layers: {' > '.join(str(s) for s in sizes)}",
                     f"Connections and biases: {n_params:,}",
                     f"Trained for {m.get('timesteps', 0):,} steps" if m else "Not trained yet",
                     "",
                     f"Left: the {sizes[0]} numbers it senses. Right: throttle, engine angle and side thrusters.",
                     "",
                     "Dots light up live as one rocket flies: orange positive, blue negative. With Live signal on, "
                     "lines are the connections carrying the most right now; off, the strongest weights. "
                     "Hover a dot or line to see what it is. Scroll to zoom in for every neuron and more lines. "
                     "Click a dot to trace its strongest chain from inputs to outputs. Confidence (top right) is "
                     "the critic's live guess of how the flight will go.",
                     "",
                     "The graph below shows one output against one input, with a polynomial that matches it. "
                     "Click an input or output dot to change it."]
            yy = y + 30
            for line in lines:
                for chunk in (self.wrap(line, PANEL_W - 32) or [""]):
                    self.text(chunk, (x0, yy), color=T.ink if yy < y + 100 else T.muted)
                    yy += 20
            n, w = self.plan()
            new = self.planned_hidden()
            work = lambda h: sum(a * b for a, b in zip((sizes[0],) + h, h + (ACT_DIM,)))
            self.text("Brain builder", (x0, WIN_H - 270), self.f_med)
            self.text(f"Size: {sum(a * b + b for a, b in zip((sizes[0],) + new, new + (ACT_DIM,))):,} weights, about "
                      f"{work(new) / work(DEFAULT_HIDDEN):.1f}x the work", (x0, WIN_H - 240), color=T.muted)
            self.text(f"Hidden layers: {n}", (x0, WIN_H - 204))
            self.text(f"Neurons per layer: {w}", (x0, WIN_H - 166))
            for i, chunk in enumerate(self.wrap(self.resize_status, PANEL_W - 32)[:2]):
                self.text(chunk, (x0, WIN_H - 82 + i * 18), color=T.ok)
        elif name == "watch":
            self.text("Watch the AI", (x0, y), self.f_med)
            self.text(f"Level: {self.watch_level_n}. {LEVEL_NAMES[self.watch_level_n]}", (x0, y + 30))
            rate = self.watch_landed / self.watch_attempts * 100 if self.watch_attempts else 0
            self.text(f"Landed {self.watch_landed} of {self.watch_attempts} ({rate:.0f}%)", (x0, y + 52))
            if self.level.twist:
                self.text(self.level.twist[:44], (x0, y + 74), color=T.muted)
            self.text("Pick a level:", (x0, y + 110), color=T.muted)
        elif name == "replay":
            m = self.replay_meta()
            self.text("Training Replay", (x0, y), self.f_med)
            if self.focusing():
                rate = m.get("rates", {}).get(str(self.replay_level_n))
                self.text("Drilling this level with the latest brain", (x0, y + 30))
                self.text(f"Landing rate here: {rate * 100:.0f}%" if rate is not None else "Landing rate here: -",
                          (x0, y + 52))
                self.text(self.train_status[:44], (x0, y + 74), color=T.muted)
            elif self.ckpts:
                self.text(f"Checkpoint {self.replay_idx + 1} of {len(self.ckpts)}", (x0, y + 30))
                self.text(f"Trained for {m.get('timesteps', 0):,} steps", (x0, y + 52))
                self.text(f"Curriculum level reached: {m.get('level', '?')}", (x0, y + 74))
            else:
                for i, chunk in enumerate(self.wrap("No checkpoints yet. Train for a while and a snapshot "
                                                    "is saved every 100,000 steps.", PANEL_W - 32)):
                    self.text(chunk, (x0, y + 30 + i * 20), color=T.muted)
            self.text("Level to replay:", (x0, y + 110), color=T.muted)
        elif name == "sandbox":
            self.text("Sandbox", (x0, y), self.f_med)
            lines = ["Drag the pad to move it.", "Drag empty space to draw a block.",
                     "Drag a block to move it.", "Right-click a block to delete it.",
                     "Drag the circle to move", "the launch point."]
            for i, line in enumerate(lines):
                self.text(line, (x0, y + 30 + i * 21), color=T.muted)
            ok, n = self.sandbox_results
            self.text(f"Landed {ok} of {n}", (x0, y + 168))
            rate = self.brain_meta().get("rates", {}).get("0")
            if self.sandbox_training() and rate is not None:
                self.text(f"Training lands {rate * 100:.0f}% here", (x0, y + 190), color=T.muted)
            self.text("Presets", (x0, TOP_H + 330), color=T.muted)
            yy = TOP_H + 404
            lv = self.edit
            world = next((n for n, g in WORLDS.items() if g == lv.gravity), f"{lv.gravity:.1f}")
            for label, val in [("Wind", f"{lv.wind:+.1f}"), ("Pad width", f"{lv.pad_w:.1f} m"),
                               ("Pad speed", f"{self.edit_pad_speed:+.2f} m/s"), ("Wind swing", f"{lv.wind_amp:.1f}"),
                               ("Gravity", f"{world} {lv.gravity:g}"),
                               ("Fuel", f"{lv.fuel:.0f} s" if lv.fuel else "No limit"), ("Sea barge", "")]:
                self.text(f"{label}: {val}", (x0, yy + 6))
                yy += 38
        elif name == "creatures":
            self.creatures.draw_panel(x0, y, PANEL_W - 32)
        elif name == "settings":
            self.text("Settings", (x0, y), self.f_med)
            self.text(f"Version {__version__}   F11: fullscreen", (x0, y + 30), color=T.muted)
            yy = TOP_H + 96
            for label in ["Check for updates on open", "Install updates automatically",
                          "Show flight trails", "Show sensor rays", "Rockets on screen", "Simulation speed",
                          "Training CPU processes", "Train on", "Method", "Flight time limit",
                          "Random start spots", "Map size", "Engine failures", "Surprises on every level"]:
                self.text(label, (x0, yy))
                yy += SETTINGS_ROW
            self.text(f"{self.cfg['rockets']}", (WIN_W - 110, TOP_H + 96 + 4 * SETTINGS_ROW), anchor="topright")
            self.text(f"{self.cfg['speed']}x", (WIN_W - 110, TOP_H + 96 + 5 * SETTINGS_ROW), anchor="topright")
            tw = self.cfg.get("train_workers", 0)
            self.text("Auto" if not tw else str(tw), (WIN_W - 110, TOP_H + 96 + 6 * SETTINGS_ROW), anchor="topright")
            self.text(f"{sim.flight_steps() * DT:.0f} s", (WIN_W - 110, TOP_H + 96 + 9 * SETTINGS_ROW), anchor="topright")
            self.text(f"{sim.W:.0f} x {sim.H:.0f} m", (WIN_W - 110, TOP_H + 96 + 11 * SETTINGS_ROW), anchor="topright")
            gpu_line = ("NVIDIA GPU: " + self.gpu_msg) if not self.gpu_ok else ("NVIDIA GPU ready. " + self.gpu_msg)
            for i, chunk in enumerate(self.wrap(gpu_line + " Training changes take effect when you leave Settings.", PANEL_W - 32)):
                self.text(chunk, (x0, TOP_H + 90 + 14 * SETTINGS_ROW + i * 18), color=T.muted)
            msg = self.update_status
            if self.update_progress is not None:
                msg = f"Downloading... {self.update_progress * 100:.0f}%"
            installable = self.update_info and not self.updating     # its button takes the first line's place
            for i, chunk in enumerate(self.wrap(msg, PANEL_W - 32)[:1 if installable else 3]):
                self.text(chunk, (x0, TOP_H + (716 if installable else 674) + i * 20), color=T.muted)
            for i, chunk in enumerate(self.wrap(self.log_status, PANEL_W - 32)[:2]):
                self.text(chunk, (x0, WIN_H - 44 + i * 18), color=T.muted)
        for b in self.buttons:
            b.draw(scr, self.f_small, mouse)

    def wrap(self, msg, width):
        words, lines, cur = msg.split(), [], ""
        for w_ in words:
            test = (cur + " " + w_).strip()
            if self.f_small.size(test)[0] > width and cur:
                lines.append(cur)
                cur = w_
            else:
                cur = test
        if cur:
            lines.append(cur)
        return lines

    def draw_update_banner(self, mouse):
        if not self.update_info or self.update_dismissed or self.screen_name == "settings":
            return []
        rect = pygame.Rect(WIN_W - PANEL_W + 10, WIN_H - 96, PANEL_W - 20, 86)
        pygame.draw.rect(self.screen, T.banner, rect, border_radius=3)
        pygame.draw.rect(self.screen, T.warn, rect, 1, border_radius=3)
        self.text(f"Update available: {self.update_info['version']}", (rect.x + 12, rect.y + 10), self.f_med)
        b1 = Button((rect.x + 12, rect.y + 44, 160, 30), "Install and restart", self.install_update)
        b2 = Button((rect.x + 180, rect.y + 44, 100, 30), "Later",
                    lambda: setattr(self, "update_dismissed", True))
        for b in (b1, b2):
            b.draw(self.screen, self.f_small, mouse)
        return [b1, b2]

    # ------------------------------------------------------------ loop
    def frame(self, events):
        self.poll_training()
        self.creatures.poll()
        mouse = pygame.mouse.get_pos()
        self.buttons = self.panel_buttons()
        for e in events:
            if e.type == pygame.MOUSEBUTTONDOWN and any(b.click(e.pos) for b in self.tabs + self.buttons
                                                         + getattr(self, "banner", [])):
                continue
            if self.screen_name == "brain":
                self.brain_view.handle(e)
            elif self.screen_name == "creatures" and self.creatures.brain_open():
                self.creatures.brain_view.handle(e)
            if e.type == pygame.MOUSEBUTTONDOWN:
                if self.screen_name == "sandbox":
                    self.sandbox_mouse_down(e.pos, e.button)
                elif self.screen_name == "creatures":
                    self.creatures.mouse_down(e.pos, e.button)
            elif e.type == pygame.MOUSEMOTION and self.screen_name == "sandbox":
                self.sandbox_mouse_move(e.pos)
            elif e.type == pygame.MOUSEMOTION and self.screen_name == "creatures":
                self.creatures.mouse_move(e.pos)
            elif e.type == pygame.MOUSEBUTTONUP and self.screen_name == "sandbox":
                self.sandbox_mouse_up()
            elif e.type == pygame.MOUSEBUTTONUP and self.screen_name == "creatures":
                self.creatures.mouse_up()
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE and self.screen_name == "sandbox":
                self.launch()
            elif e.type == pygame.KEYDOWN and (e.key == pygame.K_F11 or (e.key == pygame.K_ESCAPE
                                                                         and self.cfg.get("fullscreen"))):
                self.cfg["fullscreen"] = not self.cfg.get("fullscreen")
                settings.save(self.cfg)
                self.open_window()
            elif e.type == pygame.VIDEORESIZE and not self.cfg.get("fullscreen"):
                self.open_window(e.size)
        self.buttons = self.panel_buttons()

        speed = self.cfg["speed"] if self.screen_name != "replay" else max(2, self.cfg["speed"])
        for _ in range(speed):
            {"train": self.update_train, "watch": self.update_watch, "replay": self.update_replay,
             "sandbox": self.update_sandbox, "settings": self.update_train,
             "brain": self.update_train, "creatures": self.creatures.update}[self.screen_name]()

        self.screen.fill(T.screen)
        name = self.screen_name
        if name == "creatures":
            self.creatures.draw(self.screen, pygame.Rect(0, TOP_H + 1, WIN_W - PANEL_W, WIN_H - TOP_H - 1), mouse)
        elif name == "brain":
            area = pygame.Rect(0, TOP_H + 1, WIN_W - PANEL_W, WIN_H - TOP_H - 1)
            live = next((f for f in self.flyers if not f.rocket.done), self.flyers[0])
            obs = live.rocket.observe()
            self.brain_view.draw(self.screen, area, self.policy.weights, obs, mouse, (self.f_small, self.f_med),
                                 value=self.policy.value(obs))
        else:
            self.draw_world()
            self.draw_flyers()
        if name in ("train", "settings"):
            m = self.brain_meta()
            n = self.train_view_level
            self.draw_counter(f"#{m.get('episodes', 0):,}", f"{m.get('landings', 0):,} landings",
                              f"AI Rocket learns Level {n}: {LEVEL_NAMES[n]}")
        elif name == "watch":
            rate = self.watch_landed
            self.draw_counter(f"#{self.watch_attempts:,}", f"{rate:,} landings",
                              f"Level {self.watch_level_n}: {LEVEL_NAMES[self.watch_level_n]}")
        elif name == "replay":
            m = self.replay_meta()
            self.draw_counter(f"#{m.get('episodes', 0):,}", f"{m.get('landings', 0):,} landings during training",
                              f"AI Rocket learns Level {self.replay_level_n}: {LEVEL_NAMES[self.replay_level_n]}")
        elif name == "sandbox":
            sx, sy = self.w2s(*self.edit.spawn)
            pygame.draw.circle(self.screen, T.accent, (sx, sy), int(1.2 * self.scale), 1)
            if self.drag and self.drag[0] == "draw":
                _, x0, y0, x1, y1 = self.drag
                r = self.world_rect((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
                pygame.draw.rect(self.screen, T.accent, r, 2)
        # top bar
        pygame.draw.rect(self.screen, T.topbar, (0, 0, WIN_W, TOP_H))
        pygame.draw.line(self.screen, T.line, (0, TOP_H), (WIN_W, TOP_H))
        for t in self.tabs:
            t.draw(self.screen, self.f_small, mouse)
        self.draw_panel(mouse)
        self.banner = self.draw_update_banner(mouse)

    def run(self):
        while True:
            events = pygame.event.get()
            if any(e.type == pygame.QUIT for e in events):
                self.stop_training(wait=True)
                self.creatures.stop(wait=True)
                break
            self.frame(events)
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()


def train_check(seconds):
    """Headless check that background training starts, learns and stops (used by CI)."""
    import tempfile
    import time
    brain = tempfile.mkdtemp(prefix="rl_brain_")
    ctx = mp.get_context("spawn")
    cmd, out = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=trainer.background, args=(brain, cmd, out, 2))
    p.start()
    steps, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        try:
            msg = out.get(timeout=1)
            steps = msg.get("meta", {}).get("timesteps", steps)
        except queue.Empty:
            if not p.is_alive():
                break
    trainer.stop_background(p, cmd, out)
    ok = steps > 0 and os.path.exists(os.path.join(brain, "policy.npz"))
    print(f"train check: {steps} steps, saved={ok}")
    if not ok:
        sys.exit(1)


def main():
    args = sys.argv[1:]
    if "--gpu-info" in args:
        from .backend import diagnostics
        with open(args[args.index("--gpu-info") + 1], "w") as f:
            f.write(diagnostics())
        return
    if "--swap-check" in args:
        updater.swap_check(args[args.index("--swap-check") + 1])
        return
    if "--learn-bench" in args:
        from . import mlxlearn
        mlxlearn.bench()
        return
    if "--evolve-check" in args:
        evolver.evolve_check(float(args[args.index("--evolve-check") + 1]))
        return
    if "--train-check" in args:
        train_check(float(args[args.index("--train-check") + 1]))
        return
    if "--selftest" in args:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        app = App(selftest=True)
        out = args[args.index("--selftest") + 1] if len(args) > args.index("--selftest") + 1 else None
        for screen in ("watch", "replay", "sandbox", "brain", "creatures", "creatures_evolve", "creatures_gallery",
                       "settings"):
            app.goto(screen.split("_")[0])
            if screen.startswith("creatures_"):
                app.creatures.set_mode(screen.split("_")[1])
            for _ in range(120):
                app.frame([])
            if out:
                pygame.image.save(app.screen, f"{out}_{screen}.png")
        print("selftest ok")
        return
    App().run()
