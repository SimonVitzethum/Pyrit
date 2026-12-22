"""compare.py Referenz.npy Bild... : Abweichung von der Referenz (.npy linear, .png fertig)

Lineare Bilder bekommen dieselbe Tonkurve wie Pyrit (ACES nach Hill, Belichtung 0,92)."""
import sys
import numpy as np
from PIL import Image


def tone(x):
    x = x * 0.92 @ np.array([[0.59719, 0.35458, 0.04823], [0.076, 0.90834, 0.01566], [0.0284, 0.13383, 0.83777]]).T
    x = (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.432951) + 0.238081)
    x = np.clip(x @ np.array([[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]]).T, 0, 1)
    return 255 * np.where(x < 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - 0.055)


def load(p):
    return tone(np.load(p).astype(np.float64)) if p.endswith(".npy") else np.asarray(Image.open(p).convert("RGB"), np.float64)


def box(x, n):  # Mittel über n x n Pixel
    h, w = x.shape[0] // n * n, x.shape[1] // n * n
    return x[:h, :w].reshape(h // n, n, w // n, n, 3).mean((1, 3))


def ssim(a, b):  # auf der Helligkeit, Fenster 8 x 8
    g = np.array([0.2126, 0.7152, 0.0722])
    a, b = a @ g, b @ g
    def m(x):
        c = np.pad(x.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return (c[8:, 8:] - c[:-8, 8:] - c[8:, :-8] + c[:-8, :-8]) / 64
    p, q = m(a), m(b)
    va, vb, ab = m(a * a) - p * p, m(b * b) - q * q, m(a * b) - p * q
    return ((2 * p * q + 6.5) * (2 * ab + 58.5) / ((p * p + q * q + 6.5) * (va + vb + 58.5))).mean()


if __name__ == "__main__":
    ref = load(sys.argv[1])
    sky = None
    print(f"{'Bild':28} {'mittlere Abw.':>13} {'RMSE':>6} {'RMSE 16x16':>10} {'SSIM':>6} {'Helligkeit':>10}")
    for p in sys.argv[2:]:
        x = load(p)
        d = x - ref
        print(f"{p.split('/')[-1]:28} {abs(d).mean():13.2f} {np.sqrt((d ** 2).mean()):6.2f} {np.sqrt(((box(x, 16) - box(ref, 16)) ** 2).mean()):10.2f} {ssim(x, ref):6.3f} {x.mean() / ref.mean() * 100 - 100:+9.2f}%")
