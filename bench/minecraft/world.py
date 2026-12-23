"""Stoffe und Zellen einer Minecraft-Welt für Pyrit, mit den Texturen eines PBR-Packs (LabPBR).

pyrit-demo --scan ORDNER REGION-ORDNER x z   Regionen (x, z) bis (x + 31, z + 31) durchsehen
python world.py ORDNER CLIENT.jar PACK.zip   daraus stoffe.bin
pyrit-demo --bake ORDNER                     das Feld: die ganze Welt für die GPU
pyrit-demo --minecraft ORDNER --texture 512

Blockmodelle werden auf 16^3 Voxel gerastert, Löcher in Blättern und Pflanzen kommen aus dem
Alphakanal. Alles vom Spiel bleibt lokal: die Ausgabe enthält Texturen Dritter.

Aufbau von stoffe.bin (4 Byte breit, wenn nicht anders gesagt): Zahl der Texturen, Stoffe, Zellen,
Blockzustände, Nummer des Stoffs der Tiefe; Texturen: 64x64 RGBA8 Farbe und Höhe, 64x64 RGBA8 Oberfläche
(Normale x y, Rauheit, F0 oder ab 230 Metall); Stoffe: Texturen Seite oben unten, Art (0 matt 1
Wasser), Leuchten f4; Zellen: 4096 Stoffe u2; je Zustand u2: Zelle + 1, dieselbe unter Wasser,
Stoff als ganzer Würfel, Stoff als dünner Belag, flüssig, 0; dann f4: Lichtstärke r g b."""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

T = 64


class Pack:
    def __init__(s, jar, pack):
        s.jar, s.pack, s.names = zipfile.ZipFile(jar), zipfile.ZipFile(pack), None
        s.have = set(s.pack.namelist())
        s.cache = {}

    def json(s, path):
        try: return json.loads(s.jar.read("assets/minecraft/" + path))
        except KeyError: return None

    def png(s, name, kind=""):
        path = f"assets/minecraft/textures/{name}{kind}.png"
        z = s.pack if path in s.have else s.jar
        try: im = Image.open(io.BytesIO(z.read(path))).convert("RGBA")
        except KeyError: return None
        im = im.crop((0, 0, im.width, im.width))  # erstes Bild einer Animation
        return np.asarray(im.resize((T, T), Image.NEAREST if im.width < T else Image.BOX), np.float32) / 255

    def texture(s, name, tint, full=False):
        """(Farbe rgba, Oberfläche rgba) in 0..1"""
        c = s.png(name)
        if c is None: c = np.ones((T, T, 4), np.float32) * [1, 0, 1, 1]
        c = c.copy()
        c[..., :3] *= tint
        if name == "block/grass_block_side":
            o = s.png("block/grass_block_side_overlay")
            c[..., :3] = c[..., :3] * (1 - o[..., 3:]) + o[..., :3] * GRASS * o[..., 3:]
        own = f"assets/minecraft/textures/{name}.png" in s.have
        n, m = (s.png(name, "_n"), s.png(name, "_s")) if own else (None, None)
        f = np.zeros_like(c); f[:] = [.5, .5, .85, .04]
        if n is not None:
            f[..., :2] = n[..., :2]
            c[..., :3] *= (0.4 + 0.6 * n[..., 2:3])  # Verdeckung
        if m is not None: f[..., 2] = 1 - m[..., 0]; f[..., 3] = np.maximum(m[..., 1], .02)
        hole = c[..., 3] < .1
        # In den Zellen sind Löcher schon Luft. Ein voller Würfel für die Ferne braucht sie im Bild:
        # durch sie sieht man ins Dunkle
        if hole.any() and not hole.all(): c[hole, :3] = c[~hole, :3].mean(0) * (.36 if full else 1)
        # Höhe: die des Packs ist sehr flach, hier dreimal so tief
        h = 1 - (1 - n[..., 3]) * 3 if n is not None else np.ones((T, T))
        return c, f, h.clip(0, 1)

    def model(s, name):
        name = name.split(":")[-1]
        if name in s.cache: return s.cache[name]
        m = s.json(f"models/{name}.json") or {}
        up = s.model(m["parent"]) if "parent" in m and "builtin" not in m["parent"] else ({}, None)
        s.cache[name] = r = ({**up[0], **m.get("textures", {})}, m.get("elements", up[1]))
        return r

    def variants(s, name, props):
        b = s.json(f"blockstates/{name}.json")
        if not b: return []
        # neuere Welten lassen Eigenschaften weg, wenn sie den Grundwert haben
        given = props
        props = {"axis": "y", "facing": "north", "half": "lower" if "door" in name or "tall" in name else "bottom", "type": "bottom", "face": "wall", "shape": "straight" if "stairs" in name else "north_south", "leaves": "none", "hinge": "left", "attachment": "floor", "part": "foot", "orientation": "north_up",
                 "age": "0", "layers": "1", "level": "0", "moisture": "0", "bites": "0", "delay": "1", "eggs": "1", "hatch": "0", "candles": "1", "pickles": "1", "flower_amount": "1", "segment_amount": "1", "stage": "0", "rotation": "0", "power": "0", **props}
        has = lambda k: props.get(k, "true" if k == "lit" and "campfire" in name or name.startswith("redstone_") and k == "lit" and "torch" in name else "false")
        def fits(c):
            if "OR" in c: return any(map(fits, c["OR"]))
            if "AND" in c: return all(map(fits, c["AND"]))
            return all(has(k) in str(v).lower().split("|") for k, v in c.items())
        first = lambda a: a[0] if isinstance(a, list) else a
        if "variants" in b:
            for k, v in b["variants"].items():
                if all(has(q.split("=")[0]) == q.split("=")[1] for q in k.split(",") if q): return [first(v)]
            for k, v in b["variants"].items():  # sonst die erste, die nicht widerspricht
                if all(given.get(q.split("=")[0], q.split("=")[1]) == q.split("=")[1] for q in k.split(",") if q): return [first(v)]
            return []
        return [first(q["apply"]) for q in b["multipart"] if "when" not in q or fits(q["when"])]


GRASS, LEAF = np.array([.475, .753, .353]), np.array([.349, .682, .188])
TINT = {"spruce_leaves": np.array([.38, .6, .38]), "birch_leaves": np.array([.5, .655, .333]), "lily_pad": np.array([.125, .5, .19]), "redstone_wire": np.array([.6, 0, 0])}
GLOW = {"torch": 14, "wall_torch": 14, "lantern": 15, "glowstone": 15, "sea_lantern": 15, "shroomlight": 15, "lava": 15, "fire": 15, "campfire": 15, "jack_o_lantern": 15, "redstone_torch": 7, "magma_block": 3, "glow_lichen": 7, "end_rod": 14, "soul_lantern": 10}


def bends(name, image):
    """Was Licht bricht: (je Einheit übrig rgb, Brechungsindex), sonst None. Die Farbe kommt aus der Textur"""
    index = {"ice": 1.31, "frosted_ice": 1.31, "slime_block": 1.4, "honey_block": 1.5}.get(name, 1.5 if name.endswith(("glass", "glass_pane")) else 0)
    if index == 0: return None
    if name in ("glass", "glass_pane"): return .95, .98, .97, index
    c, a = image[..., :3].reshape(-1, 3), image[..., 3].reshape(-1)
    c = ((c * a[:, None]).sum(0) / max(a.sum(), 1e-6)) ** 2.2
    c = .97 * (c / max(c.max(), 1e-4)) ** (.35 if index == 1.31 else .7) * min(c.max() * 6, 1)
    if name.endswith("pane"): c = c ** 4  # 2/16 dick und doch sichtlich gefärbt
    return *np.maximum(c, 1e-4).tolist(), index


class Shapes:
    def __init__(s, pack):
        s.pack, s.materials, s.textures, s.images, s.cells, s.done = pack, {}, {}, [], {}, {}

    def tex(s, name, tint, full=False):
        k = (name, tuple(np.round(tint, 3))) + ("voll",) * full
        if k not in s.textures:
            s.textures[k] = len(s.images); s.images.append(s.pack.texture(name, tint, full))
        return s.textures[k]

    def material(s, side, top, bottom, kind=0, glow=0.0, clear=(0.0, 0.0, 0.0, 0.0)):
        k = (side, top, bottom, kind, glow, clear)
        if k not in s.materials:
            s.materials[k] = len(s.materials) + 1
        return s.materials[k]

    def far(s, m):
        """Derselbe Stoff für einen vollen Würfel"""
        if m == 0: return 0
        *ids, kind, glow, clear = list(s.materials)[m - 1]
        if kind != 0: return m
        names = list(s.textures)
        holes = lambda i: (s.images[i][0][..., 3] < .1).any() and len(names[i]) == 2
        return s.material(*[s.tex(names[i][0], np.array(names[i][1]), True) if holes(i) else i for i in ids], kind, glow)

    def voxels(s, name, props):
        """(16, 16, 16) Stoffe, Achsen z y x"""
        v = np.zeros((16, 16, 16), np.uint16)
        one = np.ones(3)
        if name in ("air", "cave_air", "void_air", "barrier", "light", "structure_void", "moving_piston"): return v
        if name in ("water", "bubble_column", "seagrass", "tall_seagrass", "kelp", "kelp_plant") or name == "lava":
            t = s.tex("block/lava_still" if name == "lava" else "block/water_still", one)
            v[:, :16 if props.get("above") else 14] = s.material(t, t, t, int(name != "lava"), 6.0 if name == "lava" else 0.0)
            return v
        glow = 3.0 if name in GLOW and name != "magma_block" and props.get("lit", "true") == "true" else 0.0
        for a in s.pack.variants(name, props):
            tx, elements = s.pack.model(a["model"])
            def look(k):
                for _ in range(8):
                    if isinstance(k, dict): k = k.get("sprite", "")
                    if not k.startswith("#"): break
                    k = tx.get(k[1:], "")
                return k.split(":")[-1]
            part = np.zeros_like(v)
            for e in elements or []:
                f = e.get("faces", {})
                if not f: continue
                if name == "grass_block" and look(next(iter(f.values()))["texture"]).endswith("overlay"): continue
                tint = lambda q: (TINT.get(name, LEAF if name.endswith("leaves") or name == "vine" else GRASS) if "tintindex" in q else one)
                any_ = next(iter(f.values()))
                side = next((f[k] for k in ("north", "south", "east", "west") if k in f), any_)
                names = [look(q["texture"]) for q in (side, f.get("up", side), f.get("down", side))]
                ids = [s.tex(n, tint(q)) for n, q in zip(names, (side, f.get("up", side), f.get("down", side)))]
                glass = bends(name, s.images[ids[0]][0])
                m = s.material(*ids, 3, glow, glass) if glass else s.material(*ids, 0, glow)
                alpha = [np.asarray(s.images[i][0][2::4, 2::4, 3]) > .1 for i in ids] if not glass else [np.ones((16, 16), bool)] * 3
                lo, hi = np.array(e["from"], float), np.array(e["to"], float)
                if "rotation" in e and abs(e["rotation"].get("angle", 0)) == 45:  # gekreuzte Pflanzen
                    for y in range(max(0, int(lo[1])), min(16, int(np.ceil(hi[1])))):
                        for x in range(16):
                            if alpha[0][15 - y, x]:
                                z = x if hi[2] - lo[2] < hi[0] - lo[0] else 15 - x
                                part[z, y, x] = m
                    continue
                a0 = np.clip(np.floor(lo + 1e-3), 0, 15).astype(int)
                a1 = np.maximum(np.clip(np.ceil(hi - 1e-3), 1, 16).astype(int), a0 + 1)
                z, y, x = np.meshgrid(*[np.arange(16)] * 3, indexing="ij")
                box = (x >= a0[0]) & (x < a1[0]) & (y >= a0[1]) & (y < a1[1]) & (z >= a0[2]) & (z < a1[2])
                if not all(q.all() for q in alpha):  # Löcher: nur die Haut, wo die Textur deckt
                    skin = ((x == a0[0]) | (x == a1[0] - 1)) & alpha[0][15 - y, z] | ((z == a0[2]) | (z == a1[2] - 1)) & alpha[0][15 - y, x]
                    if a1[1] - a0[1] <= 2 or name.endswith("leaves"): skin |= ((y == a0[1]) | (y == a1[1] - 1)) & alpha[1][z, x]
                    box &= skin
                part[box] = m
            for _ in range(a.get("x", 0) // 90): part = np.rot90(part, 1, (1, 0))
            for _ in range(a.get("y", 0) // 90): part = np.rot90(part, -1, (2, 0)).copy()
            v = np.where(part > 0, part, v)
        if props.get("waterlogged") == "true":
            t = s.tex("block/water_still", one); v[v == 0] = s.material(t, t, t, 1, 0.0)
        return v

    def cell(s, name, props):
        k = (name, props)
        if k not in s.done:
            v = s.voxels(name, dict(props))
            s.done[k] = 0 if not v.any() else s.cells.setdefault(v.tobytes(), len(s.cells) + 1)
        return s.done[k]


def cube(v, name):
    """(Stoff als ganzer Würfel, Stoff als dünner Belag), 0 = keiner"""
    n = np.bincount(v.ravel())
    n[0] = 0
    if not n.any(): return 0, 0
    m, high = int(n.argmax()), (v > 0).any(axis=(0, 2)).nonzero()[0].max()
    if (v > 0).mean() >= .4 or name.endswith("leaves"): return m, 0
    return 0, m if (v > 0).any(axis=1).mean() > .9 and high < 8 else 0


if __name__ == "__main__":
    folder, jar, pack = sys.argv[1:]
    s = Shapes(Pack(jar, pack))
    states = []
    for line in Path(folder, "zustaende.txt").read_text().splitlines():
        name, *props = line.split("|")
        name, props = name.split(":")[-1], tuple(sorted(tuple(q.split("=")) for q in props))
        cell = s.cell(name, props)
        full = s.cell(name, (("above", 1),)) if name in ("water", "lava") else cell
        liquid = name in ("water", "lava", "bubble_column", "seagrass", "tall_seagrass", "kelp", "kelp_plant")
        light = GLOW[name] / 4 if name in GLOW and name != "magma_block" and dict(props).get("lit", "true") == "true" else 0
        whole, cover = cube(s.voxels(name, dict(props)), name)
        states.append((cell, full, s.far(whole), s.far(cover), int(liquid), 0, light, (.4, .8, 1) if "soul" in name or "sea" in name else (1, .72, .42)))
        if name == "deepslate" or name == "stone" and "rock" not in vars(): rock = states[-1][2]
    used, own = len(s.images), len(s.materials)
    rest = sorted(n[len("assets/minecraft/textures/"):-4] for n in s.pack.have if n.startswith("assets/minecraft/textures/block/") and n.endswith(".png") and n[:-4] + "_s.png" in s.pack.have)
    rest = [n for n in rest if (n, (1.0, 1.0, 1.0)) not in s.textures]
    while len(rest) >= 3:  # der übrige Pack liegt wie im Spiel mit im Speicher
        s.material(*[s.tex(rest.pop(), np.ones(3)) for _ in range(3)])
    assert len(s.materials) < 4096 and len(s.cells) < 65535
    with open(Path(folder, "stoffe.bin"), "wb") as f:
        w = lambda x, t: np.asarray(x, t).tofile(f)
        w([len(s.images), len(s.materials), len(s.cells), len(states), rock], "<u4")
        for c, m, h in s.images:
            c = np.concatenate([c[..., :3], h[..., None]], 2)
            w((c * 255 + .5).clip(0, 255), "u1"); w((m * 255 + .5).clip(0, 255), "u1")
        for a, b, c, kind, glow, clear in s.materials: w([a, b, c, kind], "<u4"); w([glow, *clear], "<f4")
        for v in s.cells: f.write(v)
        for *a, light, col in states: w(a, "<u2"); w([light, *col], "<f4")
    print(f"{len(states)} Blockzustände, {len(s.cells)} Zellen, {own} Stoffe mit {used} Texturen in der Welt, {len(s.materials)} mit {len(s.images)} geladen")
