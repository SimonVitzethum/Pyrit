"""Szene aus schwierigen Formen, für Pyrit und Blender dieselbe Datei.

python shapes.py Ausgabe.bin [round]   Suzanne holt sich das Skript aus einem Blender ohne Fenster
round: Gitterwerk, Korallen, Seeigel und Knäuel aus runden Strecken statt Dreiecken (nicht für cycles.py)
Danach: pyrit-demo --shapes Ausgabe.bin --out bild.ppm und cycles.py mit der Datei als Szene.

Aufbau (alles 4 Byte breit): Zahl der Stoffe, Netze, Instanzen, Zellen;
Stoffe: r g b, Art (0 matt, 2 Metall); Netze: Formzelle?, Dreiecke, Ecken 3x3, Normalen 3x3, Stoff;
Runde Netze: 2 (3 = Formzelle), Punkte, Strecken, Punkte x y z Radius, erster Punkt je Strecke, Stoff;
Instanzen: Netz, Matrix 3x4; Zellen: x y z, Netz."""
import subprocess, sys, tempfile
import numpy as np

rng = np.random.default_rng(7)
G = 50.0  # Höhe des Bodens
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def surface(f, n, lo=0.0, hi=1.0, cap=False):
    """Fläche f = 0 (innen < 0) über Tetraeder; Normalen aus dem Gradienten"""
    g = np.linspace(lo, hi, n + 1)
    p = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).astype(np.float32)
    v = f(p).astype(np.float32)
    if cap:  # am Rand geschlossen
        for a in range(3):
            for e in (0, n):
                s = [slice(None)] * 3
                s[a] = e
                v[tuple(s)] = np.maximum(v[tuple(s)], 1e-4)
    c = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    out = []
    stride = np.array([(n + 1) ** 2, n + 1, 1])
    P, V = p.reshape(-1, 3), v.ravel()
    base = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) @ stride)
    for t in ((0, 5, 1, 6), (0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6)):
        k = base[:, None] + (c[list(t)] @ stride)[None]
        q = V[k]
        count = (q < 0).sum(1)
        for m in (1, 2, 3):
            i = np.flatnonzero(count == m)
            if not len(i):
                continue
            order = np.argsort(q[i], axis=1)
            kk, qq = np.take_along_axis(k[i], order, 1), np.take_along_axis(q[i], order, 1)
            def cut(a, b):
                w = (qq[:, a] / (qq[:, a] - qq[:, b]))[:, None]
                return P[kk[:, a]] * (1 - w) + P[kk[:, b]] * w
            if m == 1: out.append(np.stack([cut(0, 1), cut(0, 2), cut(0, 3)], 1))
            elif m == 3: out.append(np.stack([cut(0, 3), cut(1, 3), cut(2, 3)], 1))
            else:
                a, b, d, e = cut(0, 2), cut(0, 3), cut(1, 3), cut(1, 2)
                out += [np.stack([a, b, d], 1), np.stack([a, d, e], 1)]
    t = np.concatenate(out)
    h = (hi - lo) / n * 0.5
    grad = lambda x: unit(np.stack([f(x + e) - f(x - e) for e in np.eye(3, dtype=np.float32) * h], -1))
    normal = grad(t.reshape(-1, 3)).reshape(t.shape)
    if cap:  # Deckel sind eben
        for a in range(3):
            for e, s in ((lo, -1), (hi, 1)):
                flat = (abs(t[..., a] - e) < 1e-6 * (hi - lo) + 1e-4 * h).all(1)
                normal[flat] = np.eye(3)[a] * s
    return clean(t, normal)


def clean(t, normal):
    face = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    turn = (face * normal.mean(1)).sum(-1) < 0
    t[turn], normal[turn] = t[turn][:, ::-1], normal[turn][:, ::-1]
    keep = np.linalg.norm(face, axis=-1) > 1e-12
    return t[keep].astype(np.float32), normal[keep].astype(np.float32)


def flat(t):
    n = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
    return t.astype(np.float32), np.repeat(n[:, None], 3, 1).astype(np.float32)


def grid(p, n):
    """Dreiecke aus einem Gitter von Punkten und Normalen (u, v, 3)"""
    q = lambda x: np.stack([x[:-1, :-1], x[1:, :-1], x[1:, 1:], x[:-1, :-1], x[1:, 1:], x[:-1, 1:]], 2).reshape(-1, 3, 3)
    return clean(q(p), q(n))


strands = []  # was tube zuletzt gezeichnet hat, als runde Strecken


def tube(path, radius, sides=8):
    """Schlauch um einen Linienzug (n, 3), Radius fest oder je Punkt"""
    strands.append(np.c_[path, np.broadcast_to(np.asarray(radius), len(path))])
    d = unit(np.gradient(path, axis=0))
    up = np.where(abs(d[:, 1:2]) < 0.9, [[0, 1, 0]], [[1, 0, 0]])
    a = unit(np.cross(d, up)); b = np.cross(d, a)
    w = np.linspace(0, 2 * np.pi, sides + 1)
    n = np.cos(w)[None, :, None] * a[:, None] + np.sin(w)[None, :, None] * b[:, None]
    return grid(path[:, None] + n * np.broadcast_to(np.asarray(radius), len(path))[:, None, None], n)


join = lambda parts: tuple(np.concatenate(x) for x in zip(*parts))


def menger(level):
    n = 3 ** level
    i = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1)
    solid = np.ones((n,) * 3, bool)
    for l in range(level):
        solid &= ((i // 3 ** l % 3 == 1).sum(-1) < 2)
    s = np.pad(solid, 1)
    out = []
    for a in range(3):
        b, c = np.eye(3)[(a + 1) % 3], np.eye(3)[(a + 2) % 3]
        for e in (0, 1):
            open_ = solid & ~np.roll(s, 1 - 2 * e, a)[1:-1, 1:-1, 1:-1]
            o = np.argwhere(open_) + e * np.eye(3)[a]
            q = np.stack([o, o + b, o + b + c, o + c], 1) / n
            if not e: q = q[:, ::-1]
            out += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    return flat(np.concatenate(out))


def truss():
    """Oktettgitter: Kanten, Flächendiagonalen und ihre Knoten, setzt sich über Zellen fort"""
    k = [np.array(x, float) for x in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1))]
    m = [np.array(x, float) for x in ((.5, .5, 0), (.5, .5, 1), (.5, 0, .5), (.5, 1, .5), (0, .5, .5), (1, .5, .5))]
    rods = [(a, b) for a in k for b in m if abs(np.linalg.norm(a - b) - .5 ** .5) < 1e-6] + [(a, b) for i, a in enumerate(m) for b in m[i + 1:] if abs(np.linalg.norm(a - b) - .5 ** .5) < 1e-6]
    strands.extend([np.c_[[a, b], [.035, .035]] for a, b in rods] + [np.c_[[a, a + [0, 1e-3, 0]], [.075, .075]] for a in k + m])
    def f(p):
        d = np.full(p.shape[:-1], 9.0, np.float32)
        for a, b in rods:
            w = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)[..., None]
            d = np.minimum(d, np.linalg.norm(p - a - w * (b - a), axis=-1) - 0.035)
        for a in k + m: d = np.minimum(d, np.linalg.norm(p - a, axis=-1) - 0.075)
        return d
    return surface(f, 64)


def coral():
    parts, stack = [], [(np.array([.5, 0, .5]), np.array([0, 1., 0]), .30, .045, 0)]
    while stack:
        o, d, l, r, g = stack.pop()
        s = np.linspace(0, 1, 9)[:, None]
        side = unit(np.cross(d, rng.normal(size=3)))
        path = o + d * l * s + side * 0.12 * l * np.sin(s * np.pi)
        parts.append(tube(path, r * (1 - 0.35 * s[:, 0]), 10))
        if g < 6:
            for _ in range(3 if g < 2 else 2):
                e = unit(d + rng.normal(size=3) * 0.55 + [0, .12, 0])
                stack.append((path[-1], e, l * .72, r * .65, g + 1))
    t, n = join(parts)
    lo, hi = t.min((0, 1)), t.max((0, 1))
    s = 1 / max((hi - lo).max(), 1)
    for q in strands: q[:] = np.c_[(q[:, :3] - [(lo[0] + hi[0]) / 2, 0, (lo[2] + hi[2]) / 2]) * s + [.5, 0, .5], q[:, 3] * s]
    return (((t - [(lo[0] + hi[0]) / 2, 0, (lo[2] + hi[2]) / 2]) * s + [.5, 0, .5]).clip(0, 1).astype(np.float32), n)


def urchin():
    i = np.arange(420) + .5
    y, a = 1 - 2 * i / 420, i * 2.39996
    d = np.stack([np.sqrt(1 - y * y) * np.cos(a), y, np.sqrt(1 - y * y) * np.sin(a)], -1)
    parts = [tube(np.array([.5, .5, .5]) + e * np.linspace(.2, .49, 5)[:, None], np.linspace(.011, .0005, 5), 7) for e in d]
    u, v = np.meshgrid(np.linspace(0, np.pi, 33), np.linspace(0, 2 * np.pi, 65), indexing="ij")
    n = np.stack([np.sin(u) * np.cos(v), np.cos(u), np.sin(u) * np.sin(v)], -1)
    strands.append(np.array([[.5, .4995, .5, .22], [.5, .5005, .5, .22]]))
    return join(parts + [grid(.5 + .22 * n, n)])


def bulb(n):
    def f(p):
        z, r, d = p.copy(), np.linalg.norm(p, axis=-1), np.ones(p.shape[:-1], np.float32)
        for _ in range(7):
            go = r < 2
            th, ph = np.arccos(np.clip(z[..., 2] / np.maximum(r, 1e-9), -1, 1)) * 8, np.arctan2(z[..., 1], z[..., 0]) * 8
            q = r ** 7 * 8 * d + 1
            new = (r ** 8)[..., None] * np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1) + p
            z = np.where(go[..., None], new, z); d = np.where(go, q, d); r = np.where(go, np.linalg.norm(z, axis=-1), r)
        return (0.5 * np.log(np.maximum(r, 1e-9)) * r / d - 0.0025).astype(np.float32)
    return surface(f, n, -1.25, 1.25)


def knot():
    parts = []
    t = np.linspace(0, 2 * np.pi, 1801)
    r = 1 + .42 * np.cos(3 * t)
    c = np.stack([r * np.cos(2 * t), .55 * np.sin(3 * t), r * np.sin(2 * t)], -1)
    d = unit(np.roll(c[:-1], -1, 0) - np.roll(c[:-1], 1, 0)); d = np.concatenate([d, d[:1]])
    a = unit(np.cross(d, unit(-c * [1, 0, 1]) + [0, .3, 0])); b = np.cross(d, a)
    for k in range(5):  # fünf Stränge, umeinander geflochten
        w = 40 * t + k * 2 * np.pi / 5
        parts.append(tube(c + .13 * (np.cos(w)[:, None] * a + np.sin(w)[:, None] * b * (.6 + .4 * np.cos(2 * w)[:, None])), .058, 20))
    return join(parts)


def tangle(n):
    parts = []
    s = np.linspace(0, 1, 90)[:, None]
    for _ in range(n):
        q = rng.normal(size=(6, 3)); q = unit(q) * rng.uniform(.5, 1, (6, 1))
        w = sum(q[k] * [np.cos, np.sin][k & 1](2 * np.pi * s * (k // 2 + 1) + k) for k in range(6))
        parts.append(tube(unit(w) * (.55 + .45 * np.linalg.norm(w, axis=-1, keepdims=True) / 3), .0045, 5))
    return join(parts)


def suzanne():
    with tempfile.NamedTemporaryFile(suffix=".npz") as f:
        code = f"""import bpy, numpy as np
bpy.ops.mesh.primitive_monkey_add(); o = bpy.context.object
m = o.modifiers.new('s', 'SUBSURF'); m.levels = m.render_levels = 5
e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles()
v = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get('co', v)
n = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get('normal', n)
i = np.empty(len(e.loop_triangles) * 3, np.int32); e.loop_triangles.foreach_get('vertices', i)
np.savez({f.name!r}, v=v.reshape(-1, 3), n=n.reshape(-1, 3), i=i.reshape(-1, 3))"""
        subprocess.run(["blender", "-b", "--factory-startup", "--python-expr", code], check=True, stdout=subprocess.DEVNULL)
        d = np.load(f.name)
        up = lambda x: np.stack([x[..., 0], x[..., 2], -x[..., 1]], -1)
        return clean(up(d["v"])[d["i"]], up(d["n"])[d["i"]])


def turn(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


stuff = [(.52, .47, .40, 0), (.78, .74, .68, 0), (.62, .16, .09, 0), (.08, .30, .42, 0), (.75, .33, .30, 0), (.16, .12, .22, 0), (.45, .50, .20, 0), (.95, .66, .27, 2), (.72, .70, .66, 0), (.80, .42, .10, 0)]
gyroid = lambda p: abs(np.sin(2 * np.pi * p[..., 0]) * np.cos(2 * np.pi * p[..., 1]) + np.sin(2 * np.pi * p[..., 1]) * np.cos(2 * np.pi * p[..., 2]) + np.sin(2 * np.pi * p[..., 2]) * np.cos(2 * np.pi * p[..., 0])) - .32


def rounded(t):  # Dreiecke und dazu die Strecken, aus denen sie entstanden sind
    q = strands[:]; strands.clear()
    first = np.cumsum([0] + [len(x) for x in q])
    return t, np.concatenate(q), np.concatenate([np.arange(a, a + len(x) - 1) for a, x in zip(first, q)])


shapes = [("Gyroid", 1, surface(gyroid, 56), 1), ("Menger-Schwamm", 1, menger(3), 2), ("Gitterwerk", 1, rounded(truss()), 3), ("Koralle", 1, rounded(coral()), 4), ("Seeigel", 1, rounded(urchin()), 5),
          ("Mandelbulb", 0, bulb(300), 6), ("Suzanne", 0, suzanne(), 8), ("Knoten", 0, knot(), 7), ("Knäuel", 0, (strands.clear(), rounded(tangle(700)))[1], 9)]
S = {s[0]: k for k, s in enumerate(shapes)}
X, Z = 256, 256
cells = []
for y in range(6):  # Wand aus einem einzigen Gyroid
    for x in range(-9, 10):
        for z in range(2):
            if not (abs(x) < 2.5 and y < 3): cells.append((X + x, G + y, Z - 8 + z, S["Gyroid"]))
for (x, z), h in {(-7, -3): 4, (7, -3): 4, (-7, 2): 3, (7, 2): 3}.items():
    cells += [(X + x + i, G + y, Z + z + j, S["Menger-Schwamm"]) for y in range(h) for i in range(2) for j in range(2)]
cells += [(X - 5 + x, G + 4, Z - 3 + z, S["Gitterwerk"]) for x in range(12) for z in range(2)]
for _ in range(90):
    x, z = rng.integers(-12, 13), rng.integers(-5, 12)
    c = (X + x, G, Z + z, S["Koralle"] if rng.random() < .6 else S["Seeigel"])
    near = min(np.hypot(x - a, z - b) for a, b in ((-3.5, 1), (0, -1), (3.5, 1), (0, 4)))
    if near > 1.9 and all(c[:3] != d[:3] for d in cells) and not (abs(x) in (6, 7, 8) and -4 < z < 5): cells.append(c)
put = lambda k, s, a, x, y, z: (S[k], np.concatenate([turn(a) * s, [[X + x], [G + y], [Z + z]]], 1))
placed = [put("Mandelbulb", 1.35, .4, .5, 1.62, -.8), put("Suzanne", 1.15, .5, -3.2, 1.1, 1.4), put("Knoten", 1.0, .3, 4.0, 1.05, 1.4), put("Knäuel", .95, 0, .5, .95, 4.4)]

with open(sys.argv[1], "wb") as f:
    w = lambda x, t: np.asarray(x, t).tofile(f)
    w([len(stuff), len(shapes), len(placed), len(cells)], "<u4")
    for *c, kind in stuff: w(c, "<f4"); w([kind], "<u4")
    for name, cell, geometry, m in shapes:
        if len(geometry) == 3:
            (t, n), points, first = geometry
            if sys.argv[2:] == ["round"]:
                print(f"{name}: {len(first)} Strecken statt {len(t)} Dreiecken")
                w([2 + cell, len(points), len(first)], "<u4"); w(points, "<f4"); w(first, "<u4"); w([m + 1], "<u4")
                continue
        else: t, n = geometry
        print(f"{name}: {len(t)} Dreiecke")
        assert np.isfinite(t).all() and np.isfinite(n).all() and (not cell or t.min() >= 0 and t.max() <= 1)
        w([cell, len(t)], "<u4"); w(t, "<f4"); w(n, "<f4"); w([m + 1], "<u4")
    for k, m in placed: w([k], "<u4"); w(m, "<f4")
    w(cells, "<i4")
count = lambda s: len((s[2][0] if len(s[2]) == 3 else s[2])[0])
print(len(cells), "Formzellen,", len(placed), "Instanzen, zusammen", sum(count(shapes[c[3]]) for c in cells) + sum(count(shapes[k]) for k, _ in placed), "sichtbare Dreiecke")
