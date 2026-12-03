"""Brain tab: draws the rocket's neural network live and explains whatever point you hover."""
from __future__ import annotations

import numpy as np
import pygame

from .sim import K_OBS, N_RAYS

INPUT_NAMES = (["Speed sideways", "Speed up/down", "Tilt (sin)", "Tilt (cos)", "Spin",
                "Position across", "Height", "Wind",
                "Pad: distance across", "Pad: distance down", "Pad speed", "Pad width",
                "Speed compared to pad", "Route arrow across", "Route arrow up/down", "Route distance",
                "Wind changing", "Gravity", "Fuel left", "Pad speed up/down"]
               + [f"Distance sensor {int(i * 360 / N_RAYS)}°" for i in range(N_RAYS)]
               + [f"Block {k + 1}: {f}" for k in range(K_OBS)
                  for f in ("distance across", "distance up/down", "width", "height")])
OUTPUT_NAMES = ["Throttle", "Engine angle"]
EDGES_PER_LAYER = 260

POS = (235, 140, 30)      # positive: orange
NEG = (40, 110, 220)      # negative: blue
BG = (250, 251, 253)
INK = (33, 37, 45)
MUTED = (110, 116, 128)


def mix(c, t, base=BG):
    t = float(min(max(t, 0.0), 1.0))
    return tuple(int(base[i] + (c[i] - base[i]) * t) for i in range(3))


class BrainView:
    def __init__(self):
        self.weights_id = None
        self.edges = []
        self.hover = None

    def layer_names(self, n_layers):
        hidden = [f"Hidden layer {i}" for i in range(1, n_layers)]
        return ["Inputs (what it senses)"] + hidden + ["Outputs (what it does)"]

    def forward(self, policy, obs):
        acts = [np.asarray(obs, dtype=np.float32)]
        x = acts[0]
        last = len(policy.weights) - 1
        for i, (w, b) in enumerate(policy.weights):
            x = x @ w + b
            x = np.tanh(x) if i < last else np.clip(x, -1, 1)
            acts.append(x)
        return acts

    def layout(self, policy, rect):
        sizes = [policy.weights[0][0].shape[0]] + [w.shape[1] for w, _ in policy.weights]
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

    def strongest_edges(self, policy):
        if self.weights_id == id(policy.weights):
            return self.edges
        self.weights_id = id(policy.weights)
        self.edges = []
        for li, (w, _) in enumerate(policy.weights):
            flat = np.abs(w).ravel()
            k = min(EDGES_PER_LAYER, flat.size)
            top = np.argpartition(flat, -k)[-k:]
            biggest = flat[top].max() or 1.0
            for idx in top:
                i, j = divmod(int(idx), w.shape[1])
                self.edges.append((li, i, j, float(w[i, j]), float(flat[idx] / biggest)))
        return self.edges

    def draw(self, scr, rect, policy, obs, mouse, fonts):
        f_small, f_med = fonts
        pygame.draw.rect(scr, BG, rect)
        acts = self.forward(policy, obs)
        pos = self.layout(policy, rect)
        names = self.layer_names(len(policy.weights))
        for li, i, j, w, m in self.strongest_edges(policy):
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
                pygame.draw.circle(scr, (150, 155, 165), (int(x), int(y)), r, 1)
                d = ((mouse[0] - x) ** 2 + (mouse[1] - y) ** 2) ** 0.5
                if d < best:
                    hover, best = (li, k), d
        # labels for inputs and outputs
        for k, (x, y) in enumerate(pos[0]):
            if k % 2 == 0 or len(pos[0]) < 30:
                t = f_small.render(INPUT_NAMES[k] if k < len(INPUT_NAMES) else f"input {k}", True, MUTED)
                scr.blit(t, t.get_rect(midright=(x - 10, y)))
        for k, (x, y) in enumerate(pos[-1]):
            v = float(acts[-1][k])
            label = f"Throttle {int((v + 1) * 50)}%" if k == 0 else f"Engine {v * 100:+.0f}%"
            t = f_med.render(label, True, INK)
            scr.blit(t, t.get_rect(midleft=(x + 12, y)))
        self.hover = hover
        if hover:
            li, k = hover
            x, y = pos[li][k]
            pygame.draw.circle(scr, INK, (int(x), int(y)), 9, 2)
            self.tooltip(scr, rect, mouse, self.describe(policy, acts, names, li, k), f_small)

    def describe(self, policy, acts, names, li, k):
        last = len(acts) - 1
        v = float(acts[li][k])
        lines = [names[li]]
        if li == 0:
            lines += [INPUT_NAMES[k] if k < len(INPUT_NAMES) else f"Input {k}", f"Value now: {v:+.2f}"]
        elif li == last:
            lines += [OUTPUT_NAMES[k], f"Output now: {v:+.2f}",
                      f"Bias: {float(policy.weights[li - 1][1][k]):+.2f}"]
        else:
            lines += [f"Neuron {k + 1} of {len(acts[li])}", f"Firing now: {v:+.2f} (range -1 to +1)",
                      f"Bias: {float(policy.weights[li - 1][1][k]):+.2f}"]
        if li > 0:
            w = policy.weights[li - 1][0][:, k]
            src = acts[li - 1]
            push = w * src                       # how much each input is pushing this point right now
            lines.append("Biggest pushes right now:")
            for i in np.argsort(-np.abs(push))[:3]:
                lines.append(f"  {self.name_of(names, li - 1, int(i))}: {push[i]:+.2f}")
        if li < last:
            w = policy.weights[li][0][k]
            lines.append("Feeds most into:")
            for j in np.argsort(-np.abs(w))[:3]:
                lines.append(f"  {self.name_of(names, li + 1, int(j))} (weight {w[j]:+.2f})")
        return lines

    def name_of(self, names, li, k):
        if li == 0:
            return INPUT_NAMES[k] if k < len(INPUT_NAMES) else f"input {k}"
        if li == len(names) - 1:
            return OUTPUT_NAMES[k]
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
