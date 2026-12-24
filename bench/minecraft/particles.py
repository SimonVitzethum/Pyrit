"""Bilder der Teilchen: explosion_0..15, generic_0..7 (Rauch), flame

python particles.py data client.jar [pack.zip]
"""
import io, struct, sys, zipfile
import numpy as np
from PIL import Image

NAMES = [f"explosion_{i}" for i in range(16)] + [f"generic_{i}" for i in range(8)] + ["flame"]


def spread(a):
    """Farbe auch dort, wo nichts ist: sonst wird der Rand beim Verkleinern dunkel"""
    seen = a[..., 3] > 0
    c = a[..., :3].astype(float) * seen[..., None]
    while not seen.all() and seen.any():
        near = [(np.roll(seen, d, x), np.roll(c, d, x)) for x in (0, 1) for d in (1, -1)]
        n = sum(s.astype(int) for s, _ in near)
        new = ~seen & (n > 0)
        c[new] = sum(v * s[..., None] for s, v in near)[new] / n[new][:, None]
        seen = seen | new
    a[..., :3] = c.round()
    return a


def main():
    folder, *zips = sys.argv[1:]
    zips = [zipfile.ZipFile(z) for z in reversed(zips)]
    out = [struct.pack("<II", 0x4C494554, len(NAMES))]
    for name in NAMES:
        path = f"assets/minecraft/textures/particle/{name}.png"
        z = next(z for z in zips if path in z.namelist())
        im = Image.open(io.BytesIO(z.read(path))).convert("RGBA")
        im = im.crop((0, 0, im.width, im.width))
        out += [struct.pack("<I", im.width), spread(np.array(im)).tobytes()]
    with open(f"{folder}/teilchen.bin", "wb") as f:
        f.write(b"".join(out))


main()
