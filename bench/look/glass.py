"""Gläserner Aufbau für Pyrit und Blender, Dateiformat wie shapes.py: Kugel, Ring, Prisma, bunte Scheiben,
Quader und eine Reihe aneinanderstoßender Blöcke vor einer gestreiften Wand.

python3 glass.py <Datei>"""
import sys
import numpy as np

X, Z, G = 256.0, 256.0, 50.0
MATTE, METAL, GLASS = 0, 2, 3
stuff = [(.62, .60, .56, MATTE), (.75, .12, .08, MATTE), (.10, .25, .65, MATTE), (.80, .78, .72, MATTE), (.95, .72, .35, METAL),
         (.97, .985, .98, GLASS), (.90, .12, .08, GLASS), (.08, .35, .90, GLASS), (.15, .80, .25, GLASS), (.95, .65, .08, GLASS), (.55, .85, .80, GLASS)]


def lattice(p, n, m, close=True):
    """Fläche aus einem Gitter p[i, j] mit Normalen n[i, j]"""
    a, b, c, d = [q.reshape(-1, 3) for q in (p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:])]
    e, f, g, h = [q.reshape(-1, 3) for q in (n[:-1, :-1], n[1:, :-1], n[1:, 1:], n[:-1, 1:])]
    t = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    k = np.concatenate([np.stack([e, f, g], 1), np.stack([e, g, h], 1)])
    area = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    keep = np.linalg.norm(area, axis=1) > 1e-10
    turned = (area * k.sum(1)).sum(1) < 0  # von außen gegen den Uhrzeiger
    t[turned], k[turned] = t[turned][:, ::-1], k[turned][:, ::-1]
    return t[keep], k[keep]


def ball(n=128):
    a, b = np.meshgrid(np.linspace(0, np.pi, n + 1), np.linspace(0, 2 * np.pi, 2 * n + 1), indexing="ij")
    p = np.stack([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)], -1)
    return lattice(p, p, None)


def ring(r=.38, n=160):
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, 2 * np.pi, n // 2 + 1), indexing="ij")
    n_ = np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)], -1)
    return lattice(np.stack([np.cos(a), np.sin(a), 0 * a], -1) + r * n_, n_, None)


def hull(corners, faces):
    """Ebene Vielecke, Normalen je Fläche"""
    c = np.asarray(corners, float); mid = c.mean(0); t = []
    for f in faces:
        for i in range(1, len(f) - 1): t.append(c[[f[0], f[i], f[i + 1]]])
    t = np.array(t); n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    out = (n * (t.mean(1) - mid)).sum(1) < 0
    t[out] = t[out][:, ::-1]; n[out] *= -1
    n /= np.linalg.norm(n, axis=1)[:, None]
    return t, np.repeat(n[:, None], 3, 1)


cube = hull([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)])
prism = hull([(-1, 0, 0), (1, 0, 0), (0, 1.7, 0), (-1, 0, 2.6), (1, 0, 2.6), (0, 1.7, 2.6)], [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (0, 2, 5, 3)])
shapes, placed = [], []


def put(geometry, m, size, at, angle=0.0):
    for k, (g, q) in enumerate(shapes):
        if g is geometry and q == m: break
    else: k = len(shapes); shapes.append((geometry, m))
    c, s = np.cos(angle), np.sin(angle)
    placed.append((k, np.concatenate([np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) * size, np.array([[X, G, Z]]).T + np.array([at]).T], 1)))


BALL, RING = ball(), ring()
for i in range(16): put(cube, 1 + i % 3 if i % 3 else 3, (1, 5, .5), (i - 8, 0, -6))  # Wand
put(BALL, 5, 1.3, (0, 1.32, 0))
put(RING, 5, 1.0, (3.3, 1.4, -.6), .5)
put(prism, 5, 1.0, (-3.6, 0, -1.8), .6)
put(cube, 10, 1.4, (-1.2, 0, 2.6), .35)
for i in range(4): put(cube, 6 + i, (1.1, 2.4, .12), (-7.2 + 1.35 * i, 0, 2.2 - .35 * i), .45)
for i in range(3): put(cube, 5, 1.0, (3 + i, 0, 2.6))  # stoßen aneinander: keine Naht
put(BALL, 4, .5, (1.6, .5, 1.9))
put(BALL, 1, .45, (.9, .45, -3.2))
put(BALL, 7, .55, (2.1, .56, 3.9))

with open(sys.argv[1], "wb") as f:
    w = lambda x, t: np.asarray(x, t).tofile(f)
    w([len(stuff), len(shapes), len(placed), 0], "<u4")
    for *c, kind in stuff: w(c, "<f4"); w([kind], "<u4")
    for (t, n), m in shapes: w([0, len(t)], "<u4"); w(t, "<f4"); w(n, "<f4"); w([m + 1], "<u4")
    for k, m in placed: w([k], "<u4"); w(m, "<f4")
