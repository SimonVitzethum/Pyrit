"""Dieselbe Szene in Blender Cycles, als Maßstab für das Licht.

blender -b --factory-startup -P cycles.py -- <Datenordner> <Kamera> <Ausgabe.npy> <Proben> [entrauschen]
Daten: pyrit-demo --compare --region 96 --middle 240,328 --export Ordner
Kamera: die sechs Zahlen, die pyrit-demo --compare --out ausgibt. Ausgabe: lineares RGB."""
import json, sys, time
from pathlib import Path
import bpy
import numpy as np

data, camera, out, samples, *rest = sys.argv[sys.argv.index("--") + 1:]
data = Path(data)
camera = np.array([float(x) for x in camera.split(",")])
W, H = 1920, 1080
swap = lambda v: np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1)  # y oben -> z oben

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

material = bpy.data.materials.new("matt")
material.use_nodes = True
t = material.node_tree
t.nodes.clear()
color, diffuse, end = (t.nodes.new(k) for k in ("ShaderNodeVertexColor", "ShaderNodeBsdfDiffuse", "ShaderNodeOutputMaterial"))
color.layer_name = "farbe"
t.links.new(color.outputs[0], diffuse.inputs[0])
t.links.new(diffuse.outputs[0], end.inputs[0])

total = 0
for name, a, b in json.loads((data / "index.json").read_text()):
    raw = np.fromfile(data / name, np.uint8).reshape(-1, 16)
    at = swap(raw[:, :6].copy().view(np.uint16).astype(np.float32) / 16)
    n = len(raw) // 4
    total += 2 * n
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(4 * n)
    mesh.vertices.foreach_set("co", at.ravel())
    mesh.loops.add(4 * n)
    mesh.loops.foreach_set("vertex_index", np.arange(4 * n, dtype=np.int32))
    mesh.polygons.add(n)
    mesh.polygons.foreach_set("loop_start", np.arange(0, 4 * n, 4, dtype=np.int32))
    tone = np.ones((n, 4), np.float32)
    tone[:, :3] = (raw[::4, 12:15].astype(np.float32) / 255) ** 2
    mesh.attributes.new("farbe", "FLOAT_COLOR", "FACE").data.foreach_set("color", tone.ravel())
    mesh.materials.append(material)
    mesh.update()
    scene.collection.objects.link(bpy.data.objects.new(name, mesh))

# Himmel: oktaedrische Karte -> Längen und Breiten
size = 2048
sky = np.fromfile(data / "sky.bin", np.float32).reshape(size, size, 4)
w, h = 4096, 2048
lon = ((np.arange(w) + 0.5) / w - 0.5) * -2 * np.pi
lat = ((np.arange(h) + 0.5) / h - 0.5) * np.pi
x, y, z = np.cos(lat)[:, None] * np.cos(lon), np.sin(lat)[:, None] * np.ones(w), -np.cos(lat)[:, None] * np.sin(lon)
s = abs(x) + abs(y) + abs(z)
u, v = x / s, z / s
under = y < 0
u, v = np.where(under, np.copysign(1 - abs(v), u), u), np.where(under, np.copysign(1 - abs(u), v), v)
fu, fv = (np.clip((k + 1) / 2 * size - 0.5, 0, size - 1.001) for k in (u, v))
i, j = fu.astype(int), fv.astype(int)
fu, fv = (fu - i)[..., None], (fv - j)[..., None]
px = (sky[j, i] * (1 - fu) + sky[j, i + 1] * fu) * (1 - fv) + (sky[j + 1, i] * (1 - fu) + sky[j + 1, i + 1] * fu) * fv
px[..., 3] = 1
image = bpy.data.images.new("himmel", w, h, float_buffer=True)
image.colorspace_settings.name = "Linear Rec.709"
image.pixels.foreach_set(px.astype(np.float32).ravel())
image.pack()
world = scene.world = bpy.data.worlds.new("himmel")
world.use_nodes = True
t = world.node_tree
t.nodes.clear()
tex, back, end = (t.nodes.new(k) for k in ("ShaderNodeTexEnvironment", "ShaderNodeBackground", "ShaderNodeOutputWorld"))
tex.image = image
t.links.new(tex.outputs[0], back.inputs[0])
t.links.new(back.outputs[0], end.inputs[0])

from mathutils import Matrix, Vector
sun = np.fromfile(data / "sun.bin", np.float32)
lamp = bpy.data.lights.new("sonne", "SUN")
lamp.angle = 2 * 0.0047
lamp.energy = np.pi * float(sun[3:].max())  # Pyrit rechnet Farbe * Kosinus, Cycles / pi
lamp.color = sun[3:] / sun[3:].max()
o = bpy.data.objects.new("sonne", lamp)
o.rotation_euler = Vector(swap(sun[:3])).to_track_quat("Z", "Y").to_euler()
scene.collection.objects.link(o)

cam = bpy.data.cameras.new("kamera")
cam.sensor_fit = "VERTICAL"
cam.angle = 1.05
cam.clip_start, cam.clip_end = 0.01, 5000
o = bpy.data.objects.new("kamera", cam)
o.matrix_world = Matrix.Translation(swap(camera[:3])) @ Vector(swap(camera[3:])).to_track_quat("-Z", "Y").to_matrix().to_4x4()
scene.collection.objects.link(o)
scene.camera = o

prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "OPTIX"
scene.render.engine = "CYCLES"
c = scene.cycles
c.device = "GPU"
c.samples = int(samples)
c.use_adaptive_sampling = False
c.use_denoising = bool(rest)
if rest:
    c.denoiser = "OPTIX"
c.max_bounces = c.diffuse_bounces = 32
c.sample_clamp_direct = c.sample_clamp_indirect = 0
c.pixel_filter_type = "BOX"
r = scene.render
r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
r.use_persistent_data = False
r.image_settings.file_format = "OPEN_EXR"
r.image_settings.color_depth = "32"
scene.view_settings.view_transform = "Raw" if "Raw" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Standard"
r.filepath = str(Path(out).with_suffix(".exr").resolve())


def render(n):
    c.samples = n
    start = time.time()
    bpy.ops.render.render(write_still=True)
    return time.time() - start


# Ohne persistent_data: sonst übernimmt Blender die neue Probenzahl nicht
base = render(1)
full = render(int(samples))
print(f"Cycles: {total} Dreiecke, {samples} Proben, {full:.2f} s, mit einer Probe {base:.2f} s (fast nur Aufbau)")
got = bpy.data.images.load(r.filepath)
got.colorspace_settings.name = "Non-Color"
p = np.empty(W * H * 4, np.float32)
got.pixels.foreach_get(p)
np.save(out, p.reshape(H, W, 4)[::-1, :, :3])
