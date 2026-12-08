"""Draws a neural network live (the rocket's or a creature's), explains whatever point you hover, and graphs
one output against one input with a polynomial that matches it."""
from __future__ import annotations

from collections import deque

import numpy as np
import pygame

from .sim import K_OBS, N_RAYS
from .theme import T

INPUT_NAMES = (["Speed sideways", "Speed up/down", "Tilt (sin)", "Tilt (cos)", "Spin",
                "Position across", "Height", "Wind",
                "Target: distance across", "Target: distance down", "Pad speed", "Pad width",
                "Speed compared to pad", "Route arrow across", "Route arrow up/down", "Route distance",
                "Wind changing", "Gravity", "Fuel left", "Pad speed up/down"]
               + [f"Distance sensor {int(i * 360 / N_RAYS)}°" for i in range(N_RAYS)]
               + [f"Block {k + 1}: {f}" for k in range(K_OBS)
                  for f in ("distance across", "distance up/down", "width", "height")]
               + ["Main engine out", "Side thrusters out", "Checkpoint to go"])
OUTPUT_NAMES = ["Throttle", "Engine angle", "Side thrusters"]
EDGES_PER_LAYER = 260     # connections drawn per layer at normal zoom; zooming in shows more
MAX_ZOOM = 20.0
GRAPH_H = 200             # height of the graph strip under the diagram
CHAIN_WIDTH = 6           # a traced chain keeps this many strongest links per layer on each side
DEGREE = 5                # polynomial degree; 5 matched every one-input curve we tried to within 0.02

SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def mix(c, t, base=None):
    base = base or T.panel
    t = float(min(max(t, 0.0), 1.0))
    return tuple(int(base[i] + (c[i] - base[i]) * t) for i in range(3))


def rocket_label(k, v):
    if k == 0:
        return f"Throttle {int((v + 1) * 50)}%"
    return f"Engine {v * 100:+.0f}%" if k == 1 else f"Side {v * 100:+.0f}%"


def sweep(layers, obs, k, m, lo, hi, last="clip", n=120):
    """Output m as input k runs from lo to hi, every other input held at obs. Returns xs, ys."""
    xs = np.linspace(lo, hi, n)
    x = np.repeat(np.asarray(obs, dtype=np.float64)[None], n, 0)
    x[:, k] = xs
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        x = np.tanh(x) if i < len(layers) - 1 or last == "tanh" else np.clip(x, -1, 1)
    return xs, x[:, m]


def formula(coef):
    """'0.12 + 0.80x − 0.30x²' from polyfit coefficients (highest power first); tiny terms left out."""
    terms = []
    for p, c in zip(range(len(coef) - 1, -1, -1), coef):
        if abs(c) < 0.005:
            continue
        mag = f"{abs(c):.2f}" + ("" if p == 0 else "x" if p == 1 else "x" + str(p).translate(SUP))
        terms.append((c < 0, mag))
    terms.reverse()                       # lowest power first reads more naturally
    if not terms:
        return "0"
    out = ("−" if terms[0][0] else "") + terms[0][1]
    return out + "".join((" − " if neg else " + ") + mag for neg, mag in terms[1:])


def seg_dist(p, a, b):
    """Distance from point p to each segment a[n]-b[n]."""
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return np.hypot(*(a + ab * t[:, None] - p).T)


class BrainView:
    def __init__(self, inputs=INPUT_NAMES, outputs=OUTPUT_NAMES, last="clip", label=rocket_label):
        self.inputs, self.outputs, self.last, self.label = inputs, outputs, last, label
        self.weights_id = self.edges_key = None
        self.edges = []
        self.hover = None
        self.pick = [0, 0]                # the input and output the graph shows
        self.zoom, self.pan = 1.0, np.zeros(2)
        self.live = True                  # lines show what flows right now (weight x value), not just weight
        self.drag = None                  # mouse position where a drag started, while it is held
        self.rect = self.live_btn = pygame.Rect(0, 0, 0, 0)
        self.edge_hover = None
        self.values = deque(maxlen=300)   # the critic's recent guesses, for the confidence meter
        self.focus = None                 # (layer, index) of the dot whose chain is traced, or None

    def layer_names(self, n_layers):
        hidden = [f"Hidden layer {i}" for i in range(1, n_layers)]
        return ["Inputs (what it senses)"] + hidden + ["Outputs (what it does)"]

    def forward(self, layers, obs):
        acts = [np.asarray(obs, dtype=np.float32)]
        x = acts[0]
        last = len(layers) - 1
        for i, (w, b) in enumerate(layers):
            x = x @ w + b
            x = np.tanh(x) if i < last or self.last == "tanh" else np.clip(x, -1, 1)
            acts.append(x)
        return acts

    def layout(self, layers, rect):
        sizes = [layers[0][0].shape[0]] + [w.shape[1] for w, _ in layers]
        cols = len(sizes)
        left, right = rect.left + 185, rect.right - 165
        pos = []
        for li, n in enumerate(sizes):
            x = left + (right - left) * li / (cols - 1)
            top, bottom = rect.top + 30, rect.bottom - 46     # clear of the column titles and the controls
            if n == 1:
                ys = [(top + bottom) / 2]
            else:
                span = min(bottom - top, n * 26) if n <= 4 else bottom - top
                start = (top + bottom - span) / 2
                ys = [start + span * k / (n - 1) for k in range(n)]
            pos.append([(x, y) for y in ys])
        return pos

    def strongest_edges(self, layers, acts, k):
        """Per layer: (from, to, weight, strength 0-1) for the k strongest connections. Strength is |weight| or,
        in live mode, |weight x the value coming in|, so the lines show what the brain is using right now."""
        key = (k, self.live)
        if not self.live and self.weights_id is layers and self.edges_key == key:
            return self.edges
        self.weights_id, self.edges_key = layers, key   # keep the object itself: a bare id() can be reused
        self.edges = []
        for li, (w, _) in enumerate(layers):
            flow = np.abs(w * np.asarray(acts[li])[:, None]) if self.live else np.abs(w)
            flat = flow.ravel()
            n = min(k, flat.size)
            top = np.argpartition(flat, -n)[-n:]
            i, j = np.divmod(top, w.shape[1])
            sign = np.sign(w[i, j] * (acts[li][i] if self.live else 1))
            self.edges.append((i, j, w[i, j], sign * flat[top] / (flat[top].max() or 1.0)))
        return self.edges

    def to_screen(self, p):
        """Diagram point at normal zoom to where it is now."""
        c = np.array(self.rect.center, dtype=float)
        return c + (np.asarray(p, dtype=float) - c) * self.zoom + self.pan

    def zoom_at(self, mouse, factor):
        """Zoom by factor keeping the point under the mouse where it is."""
        z = float(min(max(self.zoom * factor, 1.0), MAX_ZOOM))
        m = np.asarray(mouse, dtype=float) - self.rect.center
        self.pan = m - (m - self.pan) * (z / self.zoom)
        self.zoom = z
        self.clamp_pan()

    def clamp_pan(self):
        lim = (self.zoom - 1) * np.array(self.rect.size) / 2      # never drag the diagram's edge into view
        self.pan = np.clip(self.pan, -lim, lim)

    def handle(self, e):
        """Scroll zooms, dragging pans, a click without a drag picks a dot for the graph, L toggles live
        signal, 0 resets the zoom."""
        if e.type == pygame.MOUSEWHEEL and self.rect.collidepoint(pygame.mouse.get_pos()):
            self.zoom_at(pygame.mouse.get_pos(), 1.2 ** e.y)
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.rect.collidepoint(e.pos):
            self.drag = e.pos
        elif e.type == pygame.MOUSEMOTION and self.drag:
            self.pan = self.pan + e.rel
            self.clamp_pan()
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1 and self.drag:
            moved = abs(e.pos[0] - self.drag[0]) + abs(e.pos[1] - self.drag[1])
            self.drag = None
            if moved < 5:
                if self.live_btn.collidepoint(e.pos):
                    self.live = not self.live
                else:
                    self.click()
        elif e.type == pygame.KEYDOWN and e.key == pygame.K_l:
            self.live = not self.live
        elif e.type == pygame.KEYDOWN and e.key in (pygame.K_0, pygame.K_KP0):
            self.zoom, self.pan = 1.0, np.zeros(2)

    def chain(self, layers, acts, li, k):
        """The strongest paths through dot k of layer li: per layer, the CHAIN_WIDTH strongest links into the
        dots found so far (walking back to the inputs) and out of them (walking on to the outputs).
        Returns {layer: (from, to)} index arrays."""
        flow = lambda l: np.abs(layers[l][0] * np.asarray(acts[l])[:, None]) if self.live else np.abs(layers[l][0])
        out, back, fwd = {}, np.array([k]), np.array([k])
        for l in range(li - 1, -1, -1):
            f = flow(l)[:, back]
            top = np.argsort(-f, axis=None)[:CHAIN_WIDTH]
            i, j = np.unravel_index(top, f.shape)
            out[l] = (i, back[j])
            back = np.unique(i)
        for l in range(li, len(layers)):
            f = flow(l)[fwd]
            top = np.argsort(-f, axis=None)[:CHAIN_WIDTH]
            i, j = np.unravel_index(top, f.shape)
            out[l] = (fwd[i], j)
            fwd = np.unique(j)
        return out

    def click(self):
        """Clicking a dot traces its chain (click it again or empty space to stop); input and output dots
        are also picked for the graph."""
        self.focus = self.hover if self.hover != self.focus else None
        if self.hover and self.hover[0] == 0:
            self.pick[0] = self.hover[1]
        elif self.hover and self.hover[0] == self.n_layers:
            self.pick[1] = self.hover[1]

    def draw(self, scr, full, layers, obs, mouse, fonts, value=None):
        f_small, f_med = fonts
        pygame.draw.rect(scr, T.panel, full)
        rect = self.rect = pygame.Rect(full.x, full.y, full.w, full.h - GRAPH_H)
        self.clamp_pan()                  # the window may have been resized
        self.n_layers = len(layers)
        self.pick = [min(self.pick[0], layers[0][0].shape[0] - 1), min(self.pick[1], layers[-1][0].shape[1] - 1)]
        acts = self.forward(layers, obs)
        pos = [self.to_screen(p) for p in self.layout(layers, rect)]
        names = self.layer_names(len(layers))
        if self.focus and (self.focus[0] >= len(pos) or self.focus[1] >= len(pos[self.focus[0]])):
            self.focus = None             # a different brain is showing
        scr.set_clip(rect)
        drawn, best_edge = [], (6.0, None)   # an edge counts as hovered within 6 px
        k = int(EDGES_PER_LAYER * self.zoom ** 0.5)
        for li, (ii, jj, ww, mm) in enumerate(self.strongest_edges(layers, acts, k)):
            a, b = pos[li][ii], pos[li + 1][jj]
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            seen = (hi[:, 0] >= rect.left) & (lo[:, 0] <= rect.right) & (hi[:, 1] >= rect.top) & (lo[:, 1] <= rect.bottom)
            for n in np.flatnonzero(seen):
                col = T.line if self.focus else mix(T.pos if mm[n] > 0 else T.neg, 0.15 + 0.6 * abs(mm[n]))
                pygame.draw.aaline(scr, col, a[n], b[n])
            if seen.any():
                d = seg_dist(np.asarray(mouse, dtype=float), a[seen], b[seen])
                n = int(d.argmin())
                if d[n] < best_edge[0]:
                    at = np.flatnonzero(seen)[n]
                    best_edge = (float(d[n]), (li, int(ii[at]), int(jj[at])))
        if self.focus:
            for l, (ii, jj) in self.chain(layers, acts, *self.focus).items():
                w = layers[l][0][ii, jj] * (np.asarray(acts[l])[ii] if self.live else 1)
                for a, b, v in zip(pos[l][ii], pos[l + 1][jj], w):
                    pygame.draw.line(scr, T.pos if v > 0 else T.neg, a, b, 2)
        hover, best = None, 9.0
        for li, pts in enumerate(pos):
            gap = pts[1][1] - pts[0][1] if len(pts) > 1 else 99.0
            r = 6 if li in (0, len(pos) - 1) else int(min(3 + gap / 6, 7))
            for k_, (x, y) in enumerate(pts):
                if not rect.inflate(20, 20).collidepoint(x, y):
                    continue
                v = float(acts[li][k_])
                col = mix(T.pos if v > 0 else T.neg, 0.25 + 0.75 * min(abs(v), 1.0))
                pygame.draw.circle(scr, col, (int(x), int(y)), r)
                picked = (li, k_) in ((0, self.pick[0]), (len(pos) - 1, self.pick[1]))
                pygame.draw.circle(scr, T.ink if picked else T.muted, (int(x), int(y)), r + picked, 1 + picked)
                if 0 < li < len(pos) - 1 and gap >= 16:          # zoomed in: show what each neuron is doing
                    t = f_small.render(f"{v:+.2f}", True, T.muted)
                    scr.blit(t, t.get_rect(midleft=(x + r + 4, y)))
                d = ((mouse[0] - x) ** 2 + (mouse[1] - y) ** 2) ** 0.5
                if d < best:
                    hover, best = (li, k_), d
        if self.focus:
            x, y = pos[self.focus[0]][self.focus[1]]
            pygame.draw.circle(scr, T.ink, (int(x), int(y)), 10, 2)
        # labels for inputs and outputs: every one once there is room
        gap = pos[0][1][1] - pos[0][0][1] if len(pos[0]) > 1 else 99.0
        step = max(1, int(np.ceil(12 / gap)))
        for k_, (x, y) in enumerate(pos[0]):
            if k_ % step == 0 and rect.top < y < rect.bottom:
                t = f_small.render(self.name_of(names, 0, k_), True, T.muted)
                scr.blit(t, t.get_rect(midright=(x - 10, y)))
        for k_, (x, y) in enumerate(pos[-1]):
            v = float(acts[-1][k_])
            t = f_med.render(self.label(k_, v), True, T.ink)
            scr.blit(t, t.get_rect(midleft=(x + 12, y)))
        self.hover = hover if best < 9.0 and rect.collidepoint(mouse) else None
        self.edge_hover = best_edge[1] if not self.hover and rect.collidepoint(mouse) else None
        if self.edge_hover:
            li, i, j = self.edge_hover
            pygame.draw.line(scr, T.ink, pos[li][i], pos[li + 1][j], 2)
        pygame.draw.rect(scr, T.panel, (rect.x, rect.y, rect.w, 22))      # titles stay readable when zoomed
        for li, pts in enumerate(pos):
            t = f_small.render(names[li].split(" (")[0], True, T.muted)
            scr.blit(t, t.get_rect(midbottom=(pts[0][0], rect.top + 18)))
        self.draw_controls(scr, rect, f_small)
        meter = self.draw_meter(scr, rect, value, f_small)
        if meter and meter.collidepoint(mouse):
            self.hover = self.edge_hover = None
        scr.set_clip(None)
        self.draw_graph(scr, pygame.Rect(full.x + 16, rect.bottom, full.w - 32, GRAPH_H - 12), layers, obs, names,
                        fonts)
        if meter and meter.collidepoint(mouse):
            self.tooltip(scr, full, mouse, ["Confidence", "The critic's guess of the reward still to come",
                                            "on this flight. It's the brain's teacher during",
                                            "training. It drops just before a crash and",
                                            "climbs when a landing is lined up."], f_small)
        elif self.hover:
            li, k_ = self.hover
            x, y = pos[li][k_]
            pygame.draw.circle(scr, T.ink, (int(x), int(y)), 9, 2)
            self.tooltip(scr, full, mouse, self.describe(layers, acts, names, li, k_), f_small)
        elif self.edge_hover:
            self.tooltip(scr, full, mouse, self.describe_edge(layers, acts, names, *self.edge_hover), f_small)

    def draw_controls(self, scr, rect, font):
        """Live signal toggle and a hint, bottom left of the diagram."""
        pygame.draw.rect(scr, T.panel, (rect.x, rect.bottom - 40, rect.w, 40))
        label = font.render(f"Live signal: {'On' if self.live else 'Off'}", True,
                            T.btn_on_text if self.live else T.ink)
        self.live_btn = pygame.Rect(rect.x + 12, rect.bottom - 34, label.get_width() + 20, 26)
        pygame.draw.rect(scr, T.btn_on if self.live else T.btn, self.live_btn, border_radius=4)
        pygame.draw.rect(scr, T.btn_line, self.live_btn, 1, border_radius=4)
        scr.blit(label, label.get_rect(center=self.live_btn.center))
        zoom = f"Zoom {self.zoom:.1f}x. " if self.zoom > 1 else ""
        hint = font.render(f"{zoom}Scroll: zoom. Drag: move. 0: reset. Click a dot: trace its chain.", True, T.muted)
        scr.blit(hint, hint.get_rect(midleft=(self.live_btn.right + 12, self.live_btn.centery)))

    def draw_meter(self, scr, rect, value, font):
        """Confidence: the critic's live guess and its last few seconds, top right of the diagram. Returns its box."""
        if value is None:
            self.values.clear()
            return None
        self.values.append(value)
        box = pygame.Rect(rect.right - 182, rect.top + 26, 170, 84)
        pygame.draw.rect(scr, T.card, box, border_radius=4)
        pygame.draw.rect(scr, T.line, box, 1, border_radius=4)
        scr.blit(font.render("Confidence", True, T.muted), (box.x + 10, box.y + 6))
        t = font.render(f"{value:+.1f}", True, T.ink)
        scr.blit(t, t.get_rect(topright=(box.right - 10, box.y + 6)))
        lo, hi = min(self.values), max(self.values)
        mid, span = (lo + hi) / 2, max(hi - lo, 1.0)        # never stretch tiny wobbles to full height
        plot = pygame.Rect(box.x + 10, box.y + 30, box.w - 20, box.h - 40)
        pts = [(plot.x + plot.w * i / (self.values.maxlen - 1), plot.centery - (v - mid) / span * plot.h)
               for i, v in enumerate(self.values)]
        if len(pts) > 1:
            pygame.draw.lines(scr, T.accent, False, pts, 2)
        return box

    def describe_edge(self, layers, acts, names, li, i, j):
        w = float(layers[li][0][i, j])
        v = float(acts[li][i])
        return ["Connection",
                f"{self.name_of(names, li, i)} → {self.name_of(names, li + 1, j)}",
                f"Weight: {w:+.3f}",
                f"Signal now: {v:+.2f} x {w:+.2f} = {v * w:+.2f}",
                "Positive pushes the next dot up, negative pushes it down"]

    def draw_graph(self, scr, box, layers, obs, names, fonts):
        """The picked output against the picked input: the real curve, and a polynomial drawn over it."""
        f_small, f_med = fonts
        k, m = self.pick
        now = float(obs[k])
        lo, hi = min(-1.0, now - 0.5), max(1.0, now + 0.5)
        xs, ys = sweep(layers, obs, k, m, lo, hi, self.last)
        coef = np.polyfit(xs, ys, DEGREE)
        fit = np.polyval(coef, xs)
        pygame.draw.rect(scr, T.card, box)
        pygame.draw.rect(scr, T.line, box, 1)
        plot = pygame.Rect(box.x + 40, box.y + 50, box.w - 56, box.h - 74)
        to_px = lambda x, y: (plot.x + (x - lo) / (hi - lo) * plot.w, plot.centery - y / 1.05 * plot.h / 2)
        for y in (-1, 0, 1):
            pygame.draw.line(scr, T.grid, to_px(lo, y), to_px(hi, y))
            t = f_small.render(f"{y:+d}" if y else "0", True, T.muted)
            scr.blit(t, t.get_rect(midright=(plot.x - 6, to_px(lo, y)[1])))
        pygame.draw.lines(scr, T.muted, False, [to_px(x, y) for x, y in zip(xs, ys)], 5)
        pygame.draw.lines(scr, T.pos, False, [to_px(x, y) for x, y in zip(xs, fit)], 2)
        cx, cy = to_px(now, float(np.interp(now, xs, ys)))
        pygame.draw.circle(scr, T.ink, (int(cx), int(cy)), 5)
        out, inp = self.name_of(names, len(names) - 1, m), self.name_of(names, 0, k)
        scr.blit(f_med.render(f"{out} vs {inp}", True, T.ink), (box.x + 10, box.y + 6))
        gap = float(np.abs(fit - ys).max())
        info = f_small.render(f"≈ {formula(coef)}   (x = {inp}, now {now:+.2f}; biggest gap {gap:.3f})", True, T.pos)
        if info.get_width() > box.w - 20:          # long formulas: drop the note rather than run off the box
            info = f_small.render(f"≈ {formula(coef)}", True, T.pos)
        scr.blit(info, (box.x + 10, box.y + 30))
        for x, a in ((lo, "midleft"), (hi, "midright")):
            t = f_small.render(f"{x:+.2f}", True, T.muted)
            scr.blit(t, t.get_rect(**{a: (to_px(x, 0)[0], plot.bottom + 12)}))
        hint = f_small.render("Grey: the real brain. Orange: the polynomial.", True, T.muted)
        scr.blit(hint, hint.get_rect(topright=(box.right - 10, box.y + 9)))

    def describe(self, layers, acts, names, li, k):
        last = len(acts) - 1
        v = float(acts[li][k])
        lines = [names[li]]
        if li == 0:
            lines += [self.name_of(names, 0, k), f"Value now: {v:+.2f}", "Click to graph this input"]
        elif li == last:
            lines += [self.name_of(names, li, k), f"Output now: {v:+.2f}",
                      f"Bias: {float(layers[li - 1][1][k]):+.2f}", "Click to graph this output"]
        else:
            lines += [f"Neuron {k + 1} of {len(acts[li])}", f"Firing now: {v:+.2f} (range -1 to +1)",
                      f"Bias: {float(layers[li - 1][1][k]):+.2f}"]
        if li > 0:
            w = layers[li - 1][0][:, k]
            src = acts[li - 1]
            push = w * src                       # how much each input is pushing this point right now
            lines.append("Biggest pushes right now:")
            for i in np.argsort(-np.abs(push))[:3]:
                lines.append(f"  {self.name_of(names, li - 1, int(i))}: {push[i]:+.2f}")
        if li < last:
            w = layers[li][0][k]
            lines.append("Feeds most into:")
            for j in np.argsort(-np.abs(w))[:3]:
                lines.append(f"  {self.name_of(names, li + 1, int(j))} (weight {w[j]:+.2f})")
        return lines

    def name_of(self, names, li, k):
        if li == 0:
            return self.inputs[k] if k < len(self.inputs) else f"input {k}"
        if li == len(names) - 1:
            return self.outputs[k] if k < len(self.outputs) else f"output {k}"
        return f"H{li} #{k + 1}"

    def tooltip(self, scr, rect, mouse, lines, font):
        surfs = [font.render(s, True, T.ink) for s in lines]
        w = max(s.get_width() for s in surfs) + 20
        h = sum(s.get_height() + 2 for s in surfs) + 14
        x = mouse[0] + 16 if mouse[0] + 16 + w < rect.right else mouse[0] - 16 - w
        y = min(mouse[1] + 12, rect.bottom - h)
        box = pygame.Rect(x, y, w, h)
        pygame.draw.rect(scr, T.card, box, border_radius=4)
        pygame.draw.rect(scr, T.line, box, 1, border_radius=4)
        yy = y + 7
        for i, s in enumerate(surfs):
            if i == 0:
                s = font.render(lines[0], True, T.muted)
            scr.blit(s, (x + 10, yy))
            yy += s.get_height() + 2
