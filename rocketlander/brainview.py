"""Draws a neural network live (the rocket's or a creature's), explains whatever point you hover, and graphs
one output against one input with a polynomial that matches it."""
from __future__ import annotations

import numpy as np
import pygame

from .sim import K_OBS, N_RAYS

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
EDGES_PER_LAYER = 260
GRAPH_H = 200             # height of the graph strip under the diagram
DEGREE = 5                # polynomial degree; 5 matched every one-input curve we tried to within 0.02

SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
POS = (235, 140, 30)      # positive: orange
NEG = (40, 110, 220)      # negative: blue
BG = (250, 251, 253)
INK = (33, 37, 45)
MUTED = (110, 116, 128)


def mix(c, t, base=BG):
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


class BrainView:
    def __init__(self, inputs=INPUT_NAMES, outputs=OUTPUT_NAMES, last="clip", label=rocket_label):
        self.inputs, self.outputs, self.last, self.label = inputs, outputs, last, label
        self.weights_id = None
        self.edges = []
        self.hover = None
        self.pick = [0, 0]                # the input and output the graph shows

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
            top, bottom = rect.top + 20, rect.bottom - 20
            if n == 1:
                ys = [(top + bottom) / 2]
            else:
                span = min(bottom - top, n * 26) if n <= 4 else bottom - top
                start = (top + bottom - span) / 2
                ys = [start + span * k / (n - 1) for k in range(n)]
            pos.append([(x, y) for y in ys])
        return pos

    def strongest_edges(self, layers):
        if self.weights_id is layers:
            return self.edges
        self.weights_id = layers          # keep the object itself: a bare id() can be reused after it is freed
        self.edges = []
        for li, (w, _) in enumerate(layers):
            flat = np.abs(w).ravel()
            k = min(EDGES_PER_LAYER, flat.size)
            top = np.argpartition(flat, -k)[-k:]
            biggest = flat[top].max() or 1.0
            for idx in top:
                i, j = divmod(int(idx), w.shape[1])
                self.edges.append((li, i, j, float(w[i, j]), float(flat[idx] / biggest)))
        return self.edges

    def click(self):
        """Clicking an input or output dot picks it for the graph."""
        if self.hover and self.hover[0] == 0:
            self.pick[0] = self.hover[1]
        elif self.hover and self.hover[0] == self.n_layers:
            self.pick[1] = self.hover[1]

    def draw(self, scr, full, layers, obs, mouse, fonts):
        f_small, f_med = fonts
        pygame.draw.rect(scr, BG, full)
        rect = pygame.Rect(full.x, full.y, full.w, full.h - GRAPH_H)
        self.n_layers = len(layers)
        self.pick = [min(self.pick[0], layers[0][0].shape[0] - 1), min(self.pick[1], layers[-1][0].shape[1] - 1)]
        acts = self.forward(layers, obs)
        pos = self.layout(layers, rect)
        names = self.layer_names(len(layers))
        for li, i, j, w, m in self.strongest_edges(layers):
            a, b = pos[li][i], pos[li + 1][j]
            pygame.draw.aaline(scr, mix(POS if w > 0 else NEG, 0.15 + 0.6 * m), a, b)
        # columns, titles
        for li, pts in enumerate(pos):
            x = pts[0][0]
            t = f_small.render(names[li].split(" (")[0], True, MUTED)
            scr.blit(t, t.get_rect(midbottom=(x, rect.top + 16)))
        hover, best = None, 9.0
        for li, pts in enumerate(pos):
            for k, (x, y) in enumerate(pts):
                v = float(acts[li][k])
                col = mix(POS if v > 0 else NEG, 0.25 + 0.75 * min(abs(v), 1.0))
                r = 6 if li in (0, len(pos) - 1) else 3
                pygame.draw.circle(scr, col, (int(x), int(y)), r)
                picked = (li, k) in ((0, self.pick[0]), (len(pos) - 1, self.pick[1]))
                pygame.draw.circle(scr, INK if picked else (150, 155, 165), (int(x), int(y)), r + picked, 1 + picked)
                d = ((mouse[0] - x) ** 2 + (mouse[1] - y) ** 2) ** 0.5
                if d < best:
                    hover, best = (li, k), d
        # labels for inputs and outputs
        for k, (x, y) in enumerate(pos[0]):
            if k % 2 == 0 or len(pos[0]) < 30:
                t = f_small.render(self.name_of(names, 0, k), True, MUTED)
                scr.blit(t, t.get_rect(midright=(x - 10, y)))
        for k, (x, y) in enumerate(pos[-1]):
            v = float(acts[-1][k])
            t = f_med.render(self.label(k, v), True, INK)
            scr.blit(t, t.get_rect(midleft=(x + 12, y)))
        self.hover = hover if best < 9.0 else None
        self.draw_graph(scr, pygame.Rect(full.x + 16, rect.bottom, full.w - 32, GRAPH_H - 12), layers, obs, names,
                        fonts)
        if self.hover:
            li, k = self.hover
            x, y = pos[li][k]
            pygame.draw.circle(scr, INK, (int(x), int(y)), 9, 2)
            self.tooltip(scr, full, mouse, self.describe(layers, acts, names, li, k), f_small)

    def draw_graph(self, scr, box, layers, obs, names, fonts):
        """The picked output against the picked input: the real curve, and a polynomial drawn over it."""
        f_small, f_med = fonts
        k, m = self.pick
        now = float(obs[k])
        lo, hi = min(-1.0, now - 0.5), max(1.0, now + 0.5)
        xs, ys = sweep(layers, obs, k, m, lo, hi, self.last)
        coef = np.polyfit(xs, ys, DEGREE)
        fit = np.polyval(coef, xs)
        pygame.draw.rect(scr, (255, 255, 255), box)
        pygame.draw.rect(scr, (200, 204, 212), box, 1)
        plot = pygame.Rect(box.x + 40, box.y + 50, box.w - 56, box.h - 74)
        to_px = lambda x, y: (plot.x + (x - lo) / (hi - lo) * plot.w, plot.centery - y / 1.05 * plot.h / 2)
        for y in (-1, 0, 1):
            pygame.draw.line(scr, (232, 234, 238), to_px(lo, y), to_px(hi, y))
            t = f_small.render(f"{y:+d}" if y else "0", True, MUTED)
            scr.blit(t, t.get_rect(midright=(plot.x - 6, to_px(lo, y)[1])))
        pygame.draw.lines(scr, (150, 155, 165), False, [to_px(x, y) for x, y in zip(xs, ys)], 5)
        pygame.draw.lines(scr, POS, False, [to_px(x, y) for x, y in zip(xs, fit)], 2)
        cx, cy = to_px(now, float(np.interp(now, xs, ys)))
        pygame.draw.circle(scr, INK, (int(cx), int(cy)), 5)
        out, inp = self.name_of(names, len(names) - 1, m), self.name_of(names, 0, k)
        scr.blit(f_med.render(f"{out} vs {inp}", True, INK), (box.x + 10, box.y + 6))
        gap = float(np.abs(fit - ys).max())
        info = f"≈ {formula(coef)}   (x = {inp}, now {now:+.2f}; biggest gap {gap:.3f})"
        scr.blit(f_small.render(info, True, POS), (box.x + 10, box.y + 30))
        for x, a in ((lo, "midleft"), (hi, "midright")):
            t = f_small.render(f"{x:+.2f}", True, MUTED)
            scr.blit(t, t.get_rect(**{a: (to_px(x, 0)[0], plot.bottom + 12)}))
        hint = f_small.render("Grey: the real brain. Orange: the polynomial.", True, MUTED)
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
        surfs = [font.render(s, True, INK) for s in lines]
        w = max(s.get_width() for s in surfs) + 20
        h = sum(s.get_height() + 2 for s in surfs) + 14
        x = mouse[0] + 16 if mouse[0] + 16 + w < rect.right else mouse[0] - 16 - w
        y = min(mouse[1] + 12, rect.bottom - h)
        box = pygame.Rect(x, y, w, h)
        pygame.draw.rect(scr, (255, 255, 255), box, border_radius=4)
        pygame.draw.rect(scr, (200, 204, 212), box, 1, border_radius=4)
        yy = y + 7
        for i, s in enumerate(surfs):
            if i == 0:
                s = font.render(lines[0], True, MUTED)
            scr.blit(s, (x + 10, yy))
            yy += s.get_height() + 2
