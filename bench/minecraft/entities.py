"""Wesen aus den Texturen eines Minecraft-Clients: python entities.py ORDNER client.jar
Schreibt ORDNER/wesen.bin: je Modell `frames` Haltungen eines Laufzyklus als farbige Dreiecke.
"""
import io, sys, zipfile
import numpy as np
from PIL import Image

frames = 48
Q = np.pi / 2
# Teil: Ecke der Abwicklung, Quader (Ecke, Größe), Drehpunkt, Neigung, Ausschlag, Zugabe rundum
def biped(w, x, arm):
    leg = [((0, 16), (-w / 2, 0, -w / 2, w, 12, w), (s * x, 12, 0), 0, s * 0.7, 0) for s in (-1, 1)]
    arms = [((40, 16), (-w / 2 + s * (w / 2 - 1), -2, -w / 2, w, 12, w), (s * 5, 2, 0), arm, -s * (0.1 if arm else 0.6), 0) for s in (-1, 1)]
    return [((0, 0), (-4, -8, -4, 8, 8, 8), (0, 0, 0), 0, 0, 0), ((16, 16), (-4, 0, -2, 8, 12, 4), (0, 0, 0), 0, 0, 0)] + leg + arms
def legs(x, back, front, h, swing=0.6, grow=0, size=None):
    n = size or h
    return [((0, 16), (-2, 0, -2, 4, n, 4), (sx * x, 24 - h, z), 0, sx * s * swing, grow) for z, s in ((back, 1), (front, -1)) for sx in (-1, 1)]
E = "assets/minecraft/textures/entity/"
sheep = [((0, 0), (-3, -4, -6, 6, 6, 8), (0, 6, -8), 0, 0, 0), ((28, 8), (-4, -10, -7, 8, 16, 6), (0, 5, 2), Q, 0, 0)] + legs(3, 7, -5, 12)
wool = [((0, 0), (-3, -4, -4, 6, 6, 6), (0, 6, -8), 0, 0, 0.6), ((28, 8), (-4, -10, -7, 8, 16, 6), (0, 5, 2), Q, 0, 1.75)] + legs(3, 7, -5, 12, grow=0.5, size=6)
models = [
    [("cow/cow_temperate", [((0, 0), (-4, -4, -6, 8, 8, 6), (0, 4, -8), 0, 0, 0), ((22, 0), (-5, -5, -5, 1, 3, 1), (0, 4, -8), 0, 0, 0), ((22, 0), (4, -5, -5, 1, 3, 1), (0, 4, -8), 0, 0, 0),
        ((18, 4), (-6, -10, -7, 12, 18, 10), (0, 5, 2), Q, 0, 0), ((52, 0), (-2, 2, -8, 4, 6, 1), (0, 5, 2), Q, 0, 0)] + legs(4, 7, -6, 12))],
    [("pig/pig_temperate", [((0, 0), (-4, -4, -8, 8, 8, 8), (0, 12, -6), 0, 0, 0), ((16, 16), (-2, 0, -9, 4, 3, 1), (0, 12, -6), 0, 0, 0), ((28, 8), (-5, -10, -7, 10, 16, 8), (0, 11, 2), Q, 0, 0)] + legs(3, 7, -5, 6))],
    [("sheep/sheep", sheep), ("sheep/sheep_wool", wool)],
    [("chicken/chicken_temperate", [((0, 0), (-2, -6, -2, 4, 6, 3), (0, 15, -4), 0, 0, 0), ((14, 0), (-2, -4, -4, 4, 2, 2), (0, 15, -4), 0, 0, 0), ((14, 4), (-1, -2, -3, 2, 2, 2), (0, 15, -4), 0, 0, 0),
        ((0, 9), (-3, -4, -3, 6, 8, 6), (0, 16, 0), Q, 0, 0), ((24, 13), (0, 0, -3, 1, 4, 6), (-4, 13, 0), 0, 0, 0), ((24, 13), (-1, 0, -3, 1, 4, 6), (4, 13, 0), 0, 0, 0),
        ((26, 0), (-1, 0, -3, 3, 5, 3), (-2, 19, 1), 0, 0.7, 0), ((26, 0), (-1, 0, -3, 3, 5, 3), (1, 19, 1), 0, -0.7, 0)])],
    [("creeper/creeper", [((0, 0), (-4, -8, -4, 8, 8, 8), (0, 6, 0), 0, 0, 0), ((16, 16), (-4, 0, -2, 8, 12, 4), (0, 6, 0), 0, 0, 0)] + legs(2, 4, -4, 6))],
    [("zombie/zombie", biped(4, 1.9, -Q))],
    [("skeleton/skeleton", biped(2, 2, 0))],
]

def faces(uv, box, grow):
    """Je Fläche: Ecke der Textur, Zahl der Punkte, Ursprung und die zwei Schritte im Raum"""
    (u, v), (x, y, z, w, h, d) = uv, box
    w, h, d = int(w), int(h), int(d)
    g = grow
    X, Y, Z = w + 2 * g, h + 2 * g, d + 2 * g
    x, y, z = x - g, y - g, z - g
    f = lambda tu, tv, nu, nv, o, a, b: (tu, tv, nu, nv, np.array(o, float), np.array(a, float) / nu, np.array(b, float) / nv)
    return [
        f(u + d, v, w, d, (x, y, z + Z), (X, 0, 0), (0, 0, -Z)),
        f(u + d + w, v, w, d, (x, y + Y, z + Z), (X, 0, 0), (0, 0, -Z)),
        f(u, v + d, d, h, (x, y, z + Z), (0, 0, -Z), (0, Y, 0)),
        f(u + d, v + d, w, h, (x, y, z), (X, 0, 0), (0, Y, 0)),
        f(u + d + w, v + d, d, h, (x + X, y, z), (0, 0, Z), (0, Y, 0)),
        f(u + 2 * d + w, v + d, w, h, (x + X, y, z + Z), (-X, 0, 0), (0, Y, 0)),
    ]

def main():
    out, jar = sys.argv[1:3]
    jar = zipfile.ZipFile(jar)
    names = set(jar.namelist())
    done = []
    for model in models:
        poses = [[] for _ in range(frames)]
        for texture, parts in model:
            path = E + texture + ".png"
            if path not in names:
                print("fehlt:", path)
                continue
            img = np.asarray(Image.open(io.BytesIO(jar.read(path))).convert("RGBA"), float) / 255
            rgb = np.where(img[..., :3] <= 0.04045, img[..., :3] / 12.92, ((img[..., :3] + 0.055) / 1.055) ** 2.4)
            for uv, box, pivot, tilt, swing, grow in parts:
                tri, col = [], []
                for tu, tv, nu, nv, o, a, b in faces(uv, box, grow):
                    j, i = np.mgrid[0:nv, 0:nu]
                    i, j = i.ravel(), j.ravel()
                    ok = (tv + j < img.shape[0]) & (tu + i < img.shape[1])
                    i, j = i[ok], j[ok]
                    seen = img[tv + j, tu + i, 3] > 0.5
                    i, j = i[seen], j[seen]
                    p = lambda di, dj: o + (i + di)[:, None] * a + (j + dj)[:, None] * b
                    tri += [np.stack([p(0, 0), p(1, 0), p(1, 1)], 1), np.stack([p(0, 0), p(1, 1), p(0, 1)], 1)]
                    col += [rgb[tv + j, tu + i]] * 2
                tri, col = np.concatenate(tri), np.concatenate(col)
                for k in range(frames):
                    r = tilt + swing * np.sin(2 * np.pi * k / frames)
                    m = np.array([[1, 0, 0], [0, np.cos(r), np.sin(r)], [0, -np.sin(r), np.cos(r)]])  # Zeilenvektoren
                    q = tri @ m + np.array(pivot, float)
                    poses[k].append((np.stack([-q[..., 0], 24 - q[..., 1], q[..., 2]], -1) / 16, col))
        if poses[0]:
            done.append([(np.concatenate([a for a, _ in x]), np.concatenate([b for _, b in x])) for x in poses])
    kind = np.dtype([("p", "<f4", (3, 3)), ("c", "<f4", 3), ("m", "<u4")])
    with open(out + "/wesen.bin", "wb") as f:
        f.write(np.array([0x53455357, len(done), frames, 0], "<u4").tobytes())
        f.write(np.array([[len(p) for p, _ in m] for m in done], "<u4").tobytes())
        for m in done:
            for p, c in m:
                x = np.zeros(len(p), kind)
                x["p"], x["c"] = p, c
                f.write(x.tobytes())
    print(len(done), "Wesen,", sum(len(m[0][0]) for m in done), "Dreiecke je Haltung")

main()
