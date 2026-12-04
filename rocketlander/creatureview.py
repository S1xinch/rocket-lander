"""The Creatures tab: build a creature from joints, bones and muscles, then watch it evolve."""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import queue
import threading

import numpy as np
import pygame

from . import evolver
from .brainview import BrainView
from .creatures import (BRAINS, MAX_JOINTS, MIN_LEN, MUSCLE_RANGE, PRESETS, TASKS, WORLDS, Body, input_names,
                        layer_sizes, make_world, n_genes, n_shape, random_genomes)
from .trainer import stop_background

INK = (33, 37, 45)
MUTED = (110, 116, 128)
LINE = (210, 214, 222)
GREEN = (30, 160, 90)
RED = (210, 60, 50)
ACCENT = (30, 90, 200)
BONE = (45, 48, 56)
GROUND = (226, 230, 236)
GHOST = (196, 200, 208)
WING = (40, 110, 190)
WATER = (205, 225, 245)

BUILD_SCALE = 80          # pixels per metre in the editor
EVOLVE_SCALE = 55
SNAP = 0.125
TOOLS = [("joint", "Joint"), ("bone", "Bone"), ("muscle", "Muscle"), ("wing", "Wing"), ("move", "Move"),
         ("delete", "Delete")]
KINDS = {"bone": "bones", "muscle": "muscles", "wing": "wings"}
TOOL_HELP = {
    "joint": "Click to add a joint. Drag a joint to move it.",
    "bone": "Click a joint, then another, to join them with a stiff bone. Click empty space to add a joint on the end.",
    "muscle": "Click a joint, then another, to join them with a muscle the brain can stretch and shorten.",
    "wing": "Like a bone, but air pushes on it when it moves sideways, so flapping can lift. Muscles flap it.",
    "move": "Drag joints around.",
    "delete": "Click a joint, bone or muscle to remove it.",
}
POP_MIN, POP_MAX = 20, 5000
GALLERY_ROWS = 14


def _seg_dist(p, a, b):
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy + 1e-9)))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


class CreatureScreen:
    def __init__(self, app):
        self.app = app
        self.dir = evolver.folder()
        self.body = evolver.load_body(self.dir)
        self.mode = "build"
        self.task_key = app.cfg.get("creature_task", "run")
        if self.task_key not in TASKS:
            self.task_key = "run"
        self.tool = "bone"
        self.sel = None
        self.drag = None
        self.proc = self.cmd = self.out = None
        self.stopping = None
        self.status = ""
        self.note = ""
        self.confirm_reset = False
        self.area = pygame.Rect(0, 0, 1, 1)
        self.rng = np.random.default_rng()
        self.info = None
        self.replay = None
        self.cam = [0.0, 1.0]
        self.items = []               # gallery entries
        self.pick = None              # the gallery entry being replayed
        self.confirm_delete = False
        self.show_brain = False
        self.brain_view = BrainView(outputs=[], last="tanh",
                                    label=lambda k, v: f"Muscle {k + 1}: {v * MUSCLE_RANGE * 100:+.0f}%")
        self.load_progress()

    # ------------------------------------------------------------ progress
    @property
    def pop(self):
        return int(self.app.cfg.get("creature_pop", 200))

    def task(self):
        return TASKS[self.task_key]

    def load_progress(self):
        evo = None
        if not self.body.problems():
            evo = evolver.load_evolution(self.dir, self.body, self.task_key, self.pop, fresh_ok=False,
                                         hidden=self.hidden, world=self.world, shape=self.shape)
        self.info = evolver.snapshot(evo) if evo else None
        self.new_replay()

    def running(self):
        return self.proc is not None and self.proc.is_alive()

    def start(self):
        if self.running() or self.stopping:
            return
        problem = self.body.problems()
        if problem:
            self.status = problem
            return
        ctx = mp.get_context("spawn")
        self.cmd, self.out = ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(target=evolver.background,
                                args=(self.dir, self.task_key, self.pop, self.app.device(), self.cmd, self.out,
                                      self.hidden, self.world, self.shape),
                                daemon=True)
        self.proc.start()
        self.status = "Starting..."
        self.note = ""

    def stop(self, wait=False):
        if not self.running():
            return
        proc, cmd, out = self.proc, self.cmd, self.out
        self.proc = None
        self.status = "Saving..."
        if wait:
            stop_background(proc, cmd, out)
            return
        self.stopping = threading.Thread(target=stop_background, args=(proc, cmd, out), daemon=True)
        self.stopping.start()

    def poll(self):
        if self.stopping and not self.stopping.is_alive():
            self.stopping = None
            self.status = "Not evolving"
            self.load_progress()
        if not self.proc:
            return
        while True:
            try:
                msg = self.out.get_nowait()
            except queue.Empty:
                break
            kind = msg.get("type")
            if kind == "started":
                self.status = f"Evolving on the {'GPU' if msg['device'] == 'gpu' else 'CPU'}"
                self.note = msg.get("note", "")
                self.info = msg
            elif kind == "gen":
                self.info = msg
                if self.replay and self.replay["fits"] is None:
                    self.new_replay()
                self.status = f"Evolving: {msg['secs']:.1f} s per generation of {msg['pop']:,}"
        if self.proc and not self.proc.is_alive():
            self.proc = None
            self.status = "Evolution stopped unexpectedly."

    # ------------------------------------------------------------ replay
    def new_replay(self):
        self.replay = None
        if self.mode == "gallery":
            e = self.pick
            if e:
                self.replay = self._replay(e["body"], TASKS[e["task"]], e["world"], e["hidden"], e["genome"][None],
                                           [e["fitness"]], e["gen"])
            return
        if self.body.problems():
            return
        sizes = layer_sizes(self.body, self.hidden)
        info = self.info
        width = n_genes(sizes) + n_shape(self.body, self.shape)
        if info is not None and info["top"].shape[1] == width:
            genomes, fits, gen = info["top"], info["top_fit"], info["gen"]
        else:
            genomes, fits, gen = random_genomes(6, sizes, self.rng), None, 0
            genomes = np.concatenate([genomes, np.zeros((6, width - n_genes(sizes)), np.float32)], axis=1)
        self.replay = self._replay(self.body, self.task(), self.world, self.hidden, genomes, fits, gen)

    def _replay(self, body, task, world, hidden, genomes, fits, gen):
        w, layers = make_world(body, task, genomes, layer_sizes(body, hidden), gravity=WORLDS[world][1])
        return {"world": w, "layers": layers, "brain": [(a[0], b[0]) for a, b in layers], "fits": fits, "gen": gen, "pause": 0, "body": body, "task": task,
                "place": WORLDS[world][0]}

    def update(self):
        if self.mode == "build" or not self.replay:
            return
        r = self.replay
        w = r["world"]
        if w.t < r["task"].seconds - 1e-9:
            w.tick(w.think(r["layers"]))
        else:
            r["pause"] += 1
            if r["pause"] > 45:
                self.new_replay()

    # ------------------------------------------------------------ editor
    def b2s(self, x, y):
        return (self.area.x + 150 + x * BUILD_SCALE, self.area.bottom - 90 - y * BUILD_SCALE)

    def s2b(self, px, py):
        x = (px - self.area.x - 150) / BUILD_SCALE
        y = (self.area.bottom - 90 - py) / BUILD_SCALE
        return round(x / SNAP) * SNAP, max(0.0, round(y / SNAP) * SNAP)

    def joint_at(self, pos):
        best, bd = None, 12
        for i, (x, y) in enumerate(self.body.joints):
            sx, sy = self.b2s(x, y)
            d = math.hypot(sx - pos[0], sy - pos[1])
            if d < bd:
                best, bd = i, d
        return best

    def link_at(self, pos):
        for kind in ("muscles", "wings", "bones"):
            for i, (a, b) in enumerate(getattr(self.body, kind)):
                if _seg_dist(pos, self.b2s(*self.body.joints[a]), self.b2s(*self.body.joints[b])) < 6:
                    return kind, i
        return None

    def editable(self):
        if self.running() or self.stopping:
            self.status = "Stop evolving to change the body."
            return False
        return True

    def changed(self):
        self.body.save(evolver.body_path(self.dir))
        if evolver.has_progress(self.dir):
            evolver.wipe(self.dir)
            self.note = "The body changed, so evolution starts over."
        self.info = None
        self.new_replay()

    def add_joint(self, x, y):
        if len(self.body.joints) >= MAX_JOINTS:
            self.status = f"That's the most joints a creature can have ({MAX_JOINTS})."
            return None
        if any(math.hypot(x - jx, y - jy) < 0.1 for jx, jy in self.body.joints):
            return None
        self.body.joints.append([x, y])
        return len(self.body.joints) - 1

    def add_link(self, kind, a, b):
        if a == b or a is None or b is None:
            return False
        if (a, b) in self.body.links() or (b, a) in self.body.links():
            self.status = "Those joints are already joined."
            return False
        if self.body.length(a, b) < MIN_LEN:
            self.status = "Too short: pull the joints further apart."
            return False
        getattr(self.body, kind).append([a, b])
        self.status = ""
        return True

    def delete_joint(self, i):
        b = self.body
        b.joints.pop(i)
        fix = lambda ls: [[x - (x > i), y - (y > i)] for x, y in ls if i not in (x, y)]
        b.bones, b.muscles, b.wings = fix(b.bones), fix(b.muscles), fix(b.wings)

    def delete_at(self, pos):
        j = self.joint_at(pos)
        if j is not None:
            self.delete_joint(j)
            return True
        hit = self.link_at(pos)
        if hit:
            getattr(self.body, hit[0]).pop(hit[1])
            return True
        return False

    def mouse_down(self, pos, button):
        if self.mode != "build" and self.show_brain:
            self.brain_view.click()
            return
        if self.mode != "build" or not self.area.collidepoint(pos) or not self.editable():
            return
        if button == 3 or self.tool == "delete":
            if self.delete_at(pos):
                self.sel = None
                self.changed()
            return
        j = self.joint_at(pos)
        if self.tool in ("joint", "move"):
            if j is not None:
                self.drag = j
            elif self.tool == "joint" and self.add_joint(*self.s2b(*pos)) is not None:
                self.changed()
            return
        kind = KINDS[self.tool]
        if j is None:
            new = self.add_joint(*self.s2b(*pos))
            if new is None:
                return
            if self.sel is not None and not self.add_link(kind, self.sel, new):
                self.delete_joint(new)
                return
            self.sel = new
            self.changed()
        elif self.sel is None or self.sel == j:
            self.sel = None if self.sel == j else j
        else:
            if self.add_link(kind, self.sel, j):
                self.changed()
            self.sel = j

    def mouse_move(self, pos):
        if self.drag is not None:
            self.body.joints[self.drag] = list(self.s2b(*pos))

    def mouse_up(self):
        if self.drag is not None:
            self.drag = None
            self.changed()

    def preset(self, name):
        if self.editable():
            self.body = PRESETS[name]()
            self.sel = None
            self.changed()

    def clear(self):
        if self.editable():
            self.body = Body([], [], [], "Creature")
            self.sel = None
            self.changed()

    # ------------------------------------------------------------ panel
    def set_mode(self, mode):
        self.mode = mode
        self.sel = None
        self.confirm_delete = False
        if mode == "gallery":
            self.items = evolver.gallery(self.dir)
            same = [e for e in self.items if self.pick and e["path"] == self.pick["path"]]
            self.pick = same[0] if same else (self.items[0] if self.items else None)
        if mode != "build":
            self.new_replay()

    # ------------------------------------------------------------ gallery
    def save_best(self):
        info = self.info
        if not info or not info.get("history"):
            self.note = "Evolve for at least one generation first."
            return
        evolver.save_to_gallery(self.dir, self.body, self.task_key, self.world, self.hidden, info["best_genome"],
                                info["best_ever"], info["gen"])
        self.note = "Saved the best creature so far to the gallery."

    def show(self, entry):
        self.pick = entry
        self.confirm_delete = False
        self.new_replay()

    def delete_pick(self):
        if not self.pick:
            return
        if not self.confirm_delete:
            self.confirm_delete = True
            return
        try:
            os.remove(self.pick["path"])
        except OSError as e:
            self.note = f"Couldn't delete it: {e}"
        self.pick = None
        self.set_mode("gallery")

    def entry_label(self, e):
        return f"{e['name']}: {TASKS[e['task']].name} on {WORLDS[e['world']][0]}, {e['fitness']:.2f}"

    def set_task(self, key):
        if key == self.task_key:
            return
        was = self.running()
        self.stop(wait=True)
        self.task_key = key
        self.app.cfg["creature_task"] = key
        self.app.save_cfg()
        self.status = "Not evolving"
        self.load_progress()
        if was:
            self.start()

    @property
    def hidden(self):
        h = tuple(self.app.cfg.get("creature_brain", (12,)))
        return h if h in BRAINS else (12,)

    def bump_brain(self, d):
        """Pick a brain size. A different size needs a new brain, so this task's evolution starts over."""
        i = min(max(BRAINS.index(self.hidden) + d, 0), len(BRAINS) - 1)
        if BRAINS[i] == self.hidden:
            return
        was = self.running()
        self.stop(wait=True)
        self.app.cfg["creature_brain"] = list(BRAINS[i])
        self.app.save_cfg()
        self.load_progress()
        if was:
            self.start()

    def brain_label(self):
        h = self.hidden
        return "No hidden layer" if not h else f"{len(h)} x {h[0]}"

    @property
    def world(self):
        w = self.app.cfg.get("creature_world", "earth")
        return w if w in WORLDS else "earth"

    @property
    def shape(self):
        return bool(self.app.cfg.get("creature_shape", False))

    def change_setup(self, key, value):
        """Switch world or body setting. Each combination keeps its own progress."""
        was = self.running()
        self.stop(wait=True)
        self.app.cfg[key] = value
        self.app.save_cfg()
        self.load_progress()
        if was:
            self.start()

    def bump_world(self, d):
        keys = list(WORLDS)
        i = min(max(keys.index(self.world) + d, 0), len(keys) - 1)
        if keys[i] != self.world:
            self.change_setup("creature_world", keys[i])

    def bump_pop(self, d):
        p = self.pop
        step = 50 if (p < 500 or (p == 500 and d < 0)) else 250
        self.app.cfg["creature_pop"] = min(max(p + d * step, POP_MIN), POP_MAX)
        self.app.save_cfg()

    def reset(self):
        if not self.confirm_reset:
            self.confirm_reset = True
            return
        self.confirm_reset = False
        self.stop(wait=True)
        evolver.wipe(self.dir, self.task_key, self.world, self.shape)
        self.status = "Not evolving"
        self.load_progress()

    def panel_buttons(self, x0, y0, bw):
        from .app import Button
        w3 = (bw - 8) // 3
        btns = [Button((x0 + i * (w3 + 4), y0 + 36, w3, 32), label, lambda m=m: self.set_mode(m),
                       toggle=lambda m=m: self.mode == m)
                for i, (m, label) in enumerate([("build", "Build"), ("evolve", "Evolve"), ("gallery", "Gallery")])]
        y = y0 + 110
        if self.mode != "build":
            a = self.area
            btns.append(Button((a.right - 120, a.y + 10, 110, 30), lambda: "Show creature" if self.show_brain
                               else "Show brain", lambda: setattr(self, "show_brain", not self.show_brain),
                               toggle=lambda: self.show_brain))
        if self.mode == "build":
            for i, (key, label) in enumerate(TOOLS):
                btns.append(Button((x0 + i % 3 * (w3 + 4), y + i // 3 * 34, w3, 30), label,
                                   lambda k=key: (setattr(self, "tool", k), setattr(self, "sel", None)),
                                   toggle=lambda k=key: self.tool == k))
            y += 170
            w5 = (bw - 16) // 5
            for i, name in enumerate(PRESETS):
                btns.append(Button((x0 + i * (w5 + 4), y, w5, 30), name, lambda n=name: self.preset(n)))
            y += 38
            btns.append(Button((x0, y, bw, 30), "Clear", self.clear))
        elif self.mode == "evolve":
            btns.append(Button((x0, y, bw, 40), lambda: "Stop evolving" if self.running() else "Start evolving",
                               lambda: self.stop() if self.running() else self.start(), toggle=self.running))
            y += 108
            for i, (key, t) in enumerate(TASKS.items()):
                btns.append(Button((x0 + i % 3 * (w3 + 4), y + i // 3 * 34, w3, 30), t.name,
                                   lambda k=key: self.set_task(k), toggle=lambda k=key: self.task_key == k))
            y += 116
            for bump in (self.bump_world, self.bump_pop, self.bump_brain):
                btns.append(Button((x0 + bw - 84, y, 38, 28), "-", lambda b=bump: b(-1)))
                btns.append(Button((x0 + bw - 40, y, 38, 28), "+", lambda b=bump: b(1)))
                y += 34
            btns.append(Button((x0 + bw - 84, y, 82, 28), lambda: "Evolves" if self.shape else "Fixed",
                               lambda: self.change_setup("creature_shape", not self.shape), toggle=lambda: self.shape))
            btns.append(Button((x0, self.app_h() - 90, bw, 32), "Save best to gallery", self.save_best))
            btns.append(Button((x0, self.app_h() - 52, bw, 32),
                               lambda: "Click again to wipe this task's progress" if self.confirm_reset
                               else "Reset evolution", self.reset))
        else:
            for i, e in enumerate(self.items[:GALLERY_ROWS]):
                btns.append(Button((x0, y + i * 34, bw, 30), self.entry_label(e), lambda e=e: self.show(e),
                                   toggle=lambda e=e: self.pick is e))
            if self.pick:
                btns.append(Button((x0, self.app_h() - 52, bw, 32),
                                   lambda: "Click again to delete it" if self.confirm_delete else "Delete this creature",
                                   self.delete_pick))
        return btns

    def app_h(self):
        return self.app.screen.get_height()

    def draw_panel(self, x0, y0, bw):
        app = self.app
        text = app.text
        text("Creatures", (x0, y0), app.f_med)
        y = y0 + 80
        if self.mode == "build":
            text("Tools (right-click deletes)", (x0, y + 6), color=MUTED)
            yy = y0 + 182
            for chunk in app.wrap(TOOL_HELP[self.tool], bw)[:3]:
                text(chunk, (x0, yy), color=MUTED)
                yy += 20
            text("Start from", (x0, y0 + 254), color=MUTED)
            b = self.body
            yy = y0 + 380
            text(f"{len(b.joints)} joints, {len(b.bones)} bones, {len(b.wings)} wings, {len(b.muscles)} muscles",
                 (x0, yy))
            yy += 28
            msgs = [m for m in (self.status, self.note) if m]
            for m in msgs:
                for chunk in app.wrap(m, bw):
                    text(chunk, (x0, yy), color=MUTED)
                    yy += 20
            yy += 8
            for chunk in app.wrap("Bones keep their length. Muscles are what the brain controls: it stretches and "
                                  "shortens each one by up to 35%. Wings are bones the air pushes on. A creature "
                                  "needs joints touching the ground to push off. Changing the body starts evolution "
                                  "over.", bw):
                text(chunk, (x0, yy), color=MUTED)
                yy += 20
            return
        if self.mode == "gallery":
            text("Saved creatures. Click one to replay it.", (x0, y + 6), color=MUTED)
            if not self.items:
                yy = y0 + 116
                for chunk in app.wrap("Nothing saved yet. In Evolve, press Save best to gallery to keep a creature "
                                      "you like.", bw):
                    text(chunk, (x0, yy), color=MUTED)
                    yy += 20
            elif len(self.items) > GALLERY_ROWS:
                text(f"Showing the newest {GALLERY_ROWS} of {len(self.items)}.",
                     (x0, y0 + 110 + GALLERY_ROWS * 34), color=MUTED)
            if self.note:
                for i, chunk in enumerate(app.wrap(self.note, bw)[:2]):
                    text(chunk, (x0, self.app_h() - 96 + i * 18), color=MUTED)
            return
        t = self.task()
        status = self.status or "Not evolving"
        for i, chunk in enumerate(app.wrap(status, bw)[:2]):
            text(chunk, (x0, y0 + 156 + i * 18), color=MUTED)
        text("Task", (x0, y0 + 196), color=MUTED)
        yy = y0 + 290
        for chunk in app.wrap(t.goal, bw)[:2]:
            text(chunk, (x0, yy), color=MUTED)
            yy += 18
        rows = [("World", f"{WORLDS[self.world][0]}, {WORLDS[self.world][1]:g} m/s²"),
                ("Population", f"{self.pop:,}"), ("Brain", self.brain_label())]
        for i, (label, val) in enumerate(rows):
            text(label, (x0, y0 + 338 + i * 34))
            text(val, (x0 + bw - 96, y0 + 338 + i * 34), anchor="topright")
        text("Body shape", (x0, y0 + 440))
        info = self.info or {}
        hist = info.get("history", [])
        yy = y0 + 476
        rows = [("Generations", f"{info.get('gen', 0):,}"),
                ("Best ever", f"{info['best_ever']:.2f} {t.score}" if hist else "-"),
                ("Latest best / average", f"{hist[-1][0]:.2f} / {hist[-1][1]:.2f}" if hist else "-")]
        for label, val in rows:
            text(label, (x0, yy), color=MUTED)
            text(val, (x0 + bw, yy), anchor="topright")
            yy += 22
        chart = pygame.Rect(x0, yy + 8, bw, 70)
        self.draw_chart(chart, hist)
        yy = chart.bottom + 8
        for chunk in app.wrap(self.note, bw)[:2] if self.note else []:
            text(chunk, (x0, yy), color=MUTED)
            yy += 18

    def draw_chart(self, rect, hist):
        scr = self.app.screen
        pygame.draw.rect(scr, (255, 255, 255), rect)
        pygame.draw.rect(scr, LINE, rect, 1)
        if len(hist) < 2:
            self.app.text("Best (green) and average (grey)", (rect.x + 8, rect.y + 8), color=MUTED)
            return
        h = np.array(hist[-400:])
        lo, hi = min(0.0, float(h.min())), max(0.1, float(h.max()))
        for col, series in ((GHOST, h[:, 1]), (GREEN, h[:, 0])):
            pts = [(rect.x + 4 + i * (rect.w - 8) / (len(series) - 1),
                    rect.bottom - 4 - (v - lo) / (hi - lo) * (rect.h - 8)) for i, v in enumerate(series)]
            pygame.draw.lines(scr, col, False, pts, 2)
        self.app.text(f"{hi:.1f}", (rect.x + 6, rect.y + 4), color=MUTED)

    # ------------------------------------------------------------ drawing
    def draw(self, scr, area, mouse):
        self.area = area
        pygame.draw.rect(scr, (255, 255, 255), area)
        if self.mode == "build":
            self.draw_build(scr, mouse)
        elif self.show_brain and self.replay:
            r = self.replay
            v = self.brain_view
            v.inputs = input_names(r["body"])
            v.outputs = [f"Muscle {i}" for i in range(1, len(r["body"].muscles) + 1)]
            v.draw(scr, area, r["brain"], r["world"].observe()[0], mouse, (self.app.f_small, self.app.f_med))
        else:
            self.draw_evolve(scr)

    def draw_body(self, scr, pts, act=None, ghost=False, joints=True, body=None):
        b = body or self.body
        for i, (a, c) in enumerate(b.muscles):
            if ghost:
                col = GHOST
            else:
                k = 0.5 if act is None else 0.5 - 0.5 * float(act[i])     # brighter red when contracting
                col = (int(235 - 40 * k), int(150 - 110 * k), int(150 - 110 * k))
            pygame.draw.line(scr, col, pts[a], pts[c], 4 if not ghost else 2)
        for a, c in b.bones:
            pygame.draw.line(scr, GHOST if ghost else BONE, pts[a], pts[c], 5 if not ghost else 2)
        for a, c in b.wings:
            pygame.draw.line(scr, GHOST if ghost else WING, pts[a], pts[c], 8 if not ghost else 3)
        if joints:
            for i, p in enumerate(pts):
                r = 3 if ghost else 6
                pygame.draw.circle(scr, (255, 255, 255), p, r)
                pygame.draw.circle(scr, GHOST if ghost else (ACCENT if i == self.sel else INK), p, r, 2)

    def draw_build(self, scr, mouse):
        a = self.area
        gx0, gy0 = self.b2s(0, 0)
        for i in range(-2, 40):
            x = self.b2s(i * 0.5, 0)[0]
            if a.x <= x <= a.right:
                pygame.draw.line(scr, (240, 242, 246), (x, a.y), (x, gy0))
        for i in range(0, 20):
            y = self.b2s(0, i * 0.5)[1]
            if y > a.y:
                pygame.draw.line(scr, (240, 242, 246), (a.x, y), (a.right, y))
        pygame.draw.rect(scr, GROUND, (a.x, gy0, a.w, a.bottom - gy0))
        pygame.draw.line(scr, MUTED, (a.x, gy0), (a.right, gy0), 2)
        pts = [self.b2s(x, y) for x, y in self.body.joints]
        if self.sel is not None and self.tool in ("bone", "muscle") and a.collidepoint(mouse):
            pygame.draw.line(scr, ACCENT, pts[self.sel], self.b2s(*self.s2b(*mouse)), 1)
        self.draw_body(scr, pts)
        app = self.app
        app.text("Build your creature. Ground is the grey strip; it will be dropped onto it.", (a.x + 16, a.y + 14),
                 color=MUTED)
        problem = self.body.problems()
        msg, col = (problem, RED) if problem else ("Ready. Switch to Evolve to start.", GREEN)
        app.text(msg, (a.x + 16, a.bottom - 34), color=col)

    def draw_evolve(self, scr):
        a, app, r = self.area, self.app, self.replay
        if not r:
            msg = self.body.problems() if self.mode == "evolve" else "Pick a saved creature on the right."
            app.text(msg or "", (a.x + 16, a.y + 14), color=RED if self.mode == "evolve" else MUTED)
            return
        t = r["task"]
        w = r["world"]
        p = w.p
        com = p[0].mean(0)
        self.cam[0] += (com[0] - self.cam[0]) * 0.15
        self.cam[1] += (com[1] - self.cam[1]) * 0.08

        def s(x, y):
            return (a.x + a.w * 0.4 + (x - self.cam[0]) * EVOLVE_SCALE,
                    a.y + a.h * 0.62 - (y - self.cam[1]) * EVOLVE_SCALE)
        x_lo = self.cam[0] - a.w * 0.4 / EVOLVE_SCALE - 1
        x_hi = x_lo + a.w / EVOLVE_SCALE + 2
        xs = np.array(t.xs)
        mid = xs[(xs > x_lo) & (xs < x_hi)]
        gxs = np.concatenate([[x_lo], mid, [x_hi]])
        gys = np.interp(gxs, t.xs, t.ys)
        poly = [s(x, y) for x, y in zip(gxs, gys)]
        if t.water:
            top = max(a.y, s(0, t.water)[1])
            pygame.draw.rect(scr, WATER, (a.x, top, a.w, a.bottom - top))
        pygame.draw.polygon(scr, GROUND, poly + [(poly[-1][0], a.bottom), (poly[0][0], a.bottom)])
        pygame.draw.lines(scr, MUTED, False, poly, 2)
        for m in range(math.ceil(x_lo), int(x_hi) + 1):
            gx, gy = s(m, float(np.interp(m, t.xs, t.ys)))
            big = m % 5 == 0
            pygame.draw.line(scr, MUTED, (gx, gy), (gx, gy + (10 if big else 5)), 1)
            if big:
                app.text(f"{m} m", (gx, gy + 12), color=MUTED, anchor="midtop")
        start = s(0, 0)
        pygame.draw.line(scr, ACCENT, (start[0], start[1] - 200), start, 1)
        for i in range(w.n - 1, -1, -1):
            pts = [s(x, y) for x, y in p[i]]
            self.draw_body(scr, pts, act=w.act[i], ghost=i > 0, joints=i == 0, body=r["body"])
        gen = r["gen"]
        if self.mode == "gallery":
            title = f"{r['body'].name}, generation {gen}: scored {r['fits'][0]:.2f} {t.score}"
        elif r["fits"] is None:
            title = "Random brains (generation 0). Press Start evolving."
        else:
            title = f"Generation {gen}: the top {w.n} creatures. Best scored {r['fits'][0]:.2f} {t.score}"
        app.text(title, (a.x + 16, a.y + 14), app.f_med)
        if t.key == "jump":
            label, now = "height", float(w.best_low[0])
        elif t.key == "fly":
            label, now = "average height", float(w.sum_low[0]) / max(w.steps, 1)
        else:
            label, now = "distance", float(w.com()[0, 0] - w.com0[0, 0])
        app.text(f"{t.name} on {r['place']}  {w.t:4.1f} / {t.seconds:.0f} s   leader {label} {now:.2f} m",
                 (a.x + 16, a.y + 42),
                 color=MUTED)
