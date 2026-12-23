"""Ausschnitt einer Minecraft-Welt für Pyrit, mit den Texturen eines PBR-Packs (LabPBR).

python world.py REGION-ORDNER CLIENT.jar PACK.zip x0 z0 Chunks-x Chunks-z Ausgabe.bin
Danach: pyrit-demo --minecraft Ausgabe.bin --texture 512

Blockmodelle werden auf 16^3 Voxel gerastert, Löcher in Blättern und Pflanzen kommen aus dem
Alphakanal. Alles vom Spiel bleibt lokal: die Ausgabe enthält Texturen Dritter.

Aufbau (4 Byte breit, wenn nicht anders gesagt): x z Blöcke, Zahl der Texturen, Stoffe,
Zellen, Lampen; Texturen: 64x64 RGBA8 Farbe, 64x64 RGBA8 Oberfläche (Normale x y, Rauheit, F0 oder ab
230 Metall); Stoffe: Texturen Seite oben unten, Art (0 matt 1 Wasser), Leuchten f4; Zellen: 4096
Byte Stoffe; Lampen: x y z Stärke r g b; Zellnummer + 1 je Block, u2, (y, z, x) mit y ab -64."""
import io, json, struct, sys, zipfile, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

HEIGHT = 384
T = 64


def nbt(b):
    """Kleiner NBT-Leser: dict, list, Zahlen, bytes"""
    p = 0
    def num(f):
        nonlocal p
        s = struct.Struct(">" + f); v = s.unpack_from(b, p)[0]; p += s.size
        return v
    def text():
        nonlocal p
        n = num("H"); p += n
        return b[p - n:p].decode("utf-8", "replace")
    def value(t):
        nonlocal p
        if t in (1, 2, 3, 4, 5, 6): return num("bhiqfd"[t - 1])
        if t == 8: return text()
        if t == 9:
            k, n = num("b"), num("i")
            return [value(k) for _ in range(n)]
        if t == 10:
            d = {}
            while (k := num("b")) != 0:
                name = text(); d[name] = value(k)
            return d
        w = {7: 1, 11: 4, 12: 8}[t]
        n = num("i") * w; p += n
        return np.frombuffer(b, {1: "u1", 4: ">i4", 8: ">u8"}[w], n // w, p - n)
    num("b"); text()
    return value(10)


def region(job):
    """Blockzustände einer Regionsdatei: [(chunk x, chunk z, Palette, Nummern)]"""
    path, want = job
    f = Path(path).read_bytes()
    out = []
    for cx, cz in want:
        o = struct.unpack_from(">I", f, 4 * ((cx & 31) + 32 * (cz & 31)))[0]
        if o == 0: continue
        at = (o >> 8) * 4096
        n, kind = struct.unpack_from(">IB", f, at)
        if kind != 2: raise SystemExit(f"Kompression {kind} nicht unterstützt")
        c = nbt(zlib.decompress(f[at + 5:at + 4 + n]))
        if not str(c.get("Status", "")).endswith("full"): continue
        names, grid = {}, np.zeros((HEIGHT, 16, 16), np.uint16)
        for s in c["sections"]:
            y = (s["Y"] + 4) * 16
            if "block_states" not in s or not 0 <= y < HEIGHT: continue
            pal = [q[""] if isinstance(q, dict) and "" in q else q for q in s["block_states"]["palette"]]
            pal = [(q, {}) if isinstance(q, str) else (q.get("Name") or q["id"], q.get("Properties") or q.get("properties", {})) for q in pal]  # alte und neue Schreibweise
            ids = np.array([names.setdefault((q.split(":")[1], tuple(sorted(r.items()))), len(names)) for q, r in pal], np.uint16)
            if "data" in s["block_states"]:
                bits = max(4, (len(pal) - 1).bit_length())
                w = s["block_states"]["data"].astype(np.uint64)
                k = (w[:, None] >> (np.arange(64 // bits, dtype=np.uint64) * np.uint64(bits))) & np.uint64((1 << bits) - 1)
                grid[y:y + 16] = ids[k.ravel()[:4096].astype(int)].reshape(16, 16, 16)
            else: grid[y:y + 16] = ids[0]
        out.append((cx, cz, list(names), grid))
    return out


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

    def texture(s, name, tint):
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
        if hole.any() and not hole.all(): c[hole, :3] = c[~hole, :3].mean(0)
        return c, f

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


class Shapes:
    def __init__(s, pack):
        s.pack, s.materials, s.textures, s.images, s.cells, s.done, s.short = pack, {}, {}, [], {}, {}, set()

    def tex(s, name, tint):
        k = (name, tuple(np.round(tint, 3)))
        if k not in s.textures:
            s.textures[k] = len(s.images); s.images.append(s.pack.texture(name, tint))
        return s.textures[k]

    def material(s, side, top, bottom, kind=0, glow=0.0):
        k = (side, top, bottom, kind, glow)
        if k not in s.materials:
            if len(s.materials) >= 255:  # voll: der farblich nächste
                s.short.add(k)
                mean = lambda q: np.concatenate([s.images[i][0][..., :3].mean((0, 1)) for i in q[:3]])
                return s.materials[min((q for q in s.materials if q[3] == kind and (q[4] > 0) == (glow > 0)), key=lambda q: ((mean(q) - mean(k)) ** 2).sum())]
            s.materials[k] = len(s.materials) + 1
        return s.materials[k]

    def voxels(s, name, props):
        """(16, 16, 16) Stoffe, Achsen z y x"""
        v = np.zeros((16, 16, 16), np.uint8)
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
                m = s.material(*ids, 0, glow)
                alpha = [np.asarray(s.images[i][0][2::4, 2::4, 3]) > .1 for i in ids]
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
                    if a1[1] - a0[1] <= 2 or name.endswith("leaves") or "glass" in name: skin |= ((y == a0[1]) | (y == a1[1] - 1)) & alpha[1][z, x]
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


if __name__ == "__main__":
    folder, jar, pack, x0, z0, nx, nz, out = sys.argv[1:]
    x0, z0, nx, nz = map(int, (x0, z0, nx, nz))
    jobs = {}
    for cx in range(x0, x0 + nx):
        for cz in range(z0, z0 + nz): jobs.setdefault(f"{folder}/r.{cx >> 5}.{cz >> 5}.mca", []).append((cx, cz))
    split = [(p, w[i::8]) for p, w in jobs.items() if Path(p).exists() for i in range(8) if w[i::8]]
    s = Shapes(Pack(jar, pack))
    grid = np.zeros((HEIGHT, nz * 16, nx * 16), np.uint16)
    lights, count, seen = [], 0, {}
    with ProcessPoolExecutor(6) as ex:
        for chunks in ex.map(region, split):
            for cx, cz, names, g in chunks:
                count += 1
                table = np.array([s.cell(*n) for n in names], np.uint16)
                X, Z = (cx - x0) * 16, (cz - z0) * 16
                for i, (n, p) in enumerate(names):
                    seen[n] = seen.get(n, 0) + 1
                    if n in GLOW and n != "magma_block" and dict(p).get("lit", "true") == "true":
                        for y, z, x in np.argwhere(g == i)[::1 if n != "lava" else 7]:
                            if n == "lava" and y < 96: continue  # Lavaseen der Tiefe leuchten nur selbst
                            col = (.4, .8, 1) if "soul" in n or "sea" in n else (1, .72, .42)
                            lights.append([X + x + .5, y + .7, Z + z + .5, GLOW[n] / 4, *col])
                t = table[g]
                for i, (n, p) in enumerate(names):  # Wasser unter Wasser reicht bis oben
                    if n in ("water", "lava"):
                        m = g == i; over = np.zeros_like(m); over[:-1] = m[:-1] & np.isin(g[1:], [k for k, q in enumerate(names) if q[0] in ("water", "lava", "seagrass", "kelp", "kelp_plant", "tall_seagrass")])
                        t[over] = s.cell(n, (("above", 1),))
                grid[:, Z:Z + 16, X:X + 16] = t
    used = len(s.images)
    rest = sorted(n[len("assets/minecraft/textures/"):-4] for n in s.pack.have if n.startswith("assets/minecraft/textures/block/") and n.endswith(".png") and n[:-4] + "_s.png" in s.pack.have)
    rest = [n for n in rest if (n, (1.0, 1.0, 1.0)) not in s.textures]
    own = len(s.materials)
    while len(s.materials) < 255 and len(rest) >= 3:  # der übrige Pack liegt wie im Spiel mit im Speicher
        s.material(*[s.tex(rest.pop(), np.ones(3)) for _ in range(3)])
    with open(out, "wb") as f:
        w = lambda x, t: np.asarray(x, t).tofile(f)
        w([nx * 16, nz * 16, len(s.images), len(s.materials), len(s.cells), len(lights)], "<u4")
        for c, m in s.images: w((c * 255 + .5).clip(0, 255), "u1"); w((m * 255 + .5).clip(0, 255), "u1")
        for a, b, c, kind, glow in s.materials: w([a, b, c, kind], "<u4"); w([glow], "<f4")
        for v in s.cells: f.write(v)
        w(lights, "<f4")
        grid.tofile(f)
    print(f"{count} von {nx * nz} Chunks, {len(s.cells)} Zellen, {own} Stoffe mit {used} Texturen in der Welt, {len(s.images)} geladen, {len(lights)} Lampen, {(grid > 0).sum() / 1e6:.1f} Mio. Blöcke, {len(s.short)} Stoffe zu viel")
