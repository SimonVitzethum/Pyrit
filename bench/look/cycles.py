"""Dieselbe Szene in Blender Cycles, als Maßstab für das Licht.

blender -b --factory-startup -P cycles.py -- <Datenordner> <Kamera> <Ausgabe.npy> <Proben> [entrauschen]
Daten: pyrit-demo --compare --region 96 --middle 240,328 --export Ordner
      oder eine Datei aus shapes.py; daneben sky.bin und sun.bin aus dem Export
Kamera: die sechs Zahlen, die pyrit-demo --compare --out ausgibt. Ausgabe: lineares RGB."""
import json, sys, time
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Vector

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


def shapes(path):
    """Szene aus shapes.py: Netze einmal, Formzellen und Instanzen als Verweise darauf"""
    global total
    f = np.fromfile(path, np.float32)
    w = f.view(np.uint32)
    stuffs, meshes, placed, cells = (int(k) for k in w[:4])
    at, made, look = 4, [], []
    for k in range(stuffs):
        m = bpy.data.materials.new(f"stoff{k}")
        m.use_nodes = True
        t = m.node_tree
        t.nodes.clear()
        end = t.nodes.new("ShaderNodeOutputMaterial")
        if w[at + 3] == 2:  # getönter Spiegel, streifend weiß
            b = t.nodes.new("ShaderNodeBsdfPrincipled")
            b.inputs["Metallic"].default_value, b.inputs["Roughness"].default_value = 1, 0
            c = b.inputs["Base Color"]
        elif w[at + 3] == 3:  # Glas: je Einheit bleibt so viel übrig
            b = t.nodes.new("ShaderNodeBsdfGlass")
            b.inputs["Roughness"].default_value, b.inputs["IOR"].default_value = 0, 1.5
            c = b.inputs["Color"]
            v = t.nodes.new("ShaderNodeVolumeAbsorption")
            lost = -np.log(np.maximum(f[at:at + 3], 1e-4))
            v.inputs["Density"].default_value = float(lost.max())
            v.inputs["Color"].default_value = (*map(float, 1 - lost / lost.max()), 1)
            t.links.new(v.outputs[0], end.inputs[1])
        else:
            b = t.nodes.new("ShaderNodeBsdfDiffuse")
            c = b.inputs[0]
        c.default_value = (1, 1, 1, 1) if w[at + 3] == 3 else (*map(float, f[at:at + 3]), 1)
        t.links.new(b.outputs[0], end.inputs[0])
        look.append(m)
        at += 4
    def build(name, tris, normals, m):
        n = tris.size // 9
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(3 * n)
        mesh.vertices.foreach_set("co", swap(tris.reshape(-1, 3)).ravel())
        mesh.loops.add(3 * n)
        mesh.loops.foreach_set("vertex_index", np.arange(3 * n, dtype=np.int32))
        mesh.polygons.add(n)
        mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * n, 3, dtype=np.int32))
        mesh.materials.append(look[m])
        mesh.update()
        if normals is not None:
            mesh.normals_split_custom_set_from_vertices(swap(normals.reshape(-1, 3)))
        return mesh
    def place(mesh, m):
        q = np.eye(4)
        q[:3] = m
        turn = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        o = bpy.data.objects.new(mesh.name, mesh)
        o.matrix_world = Matrix((turn @ q @ turn.T).tolist())
        scene.collection.objects.link(o)
    count = []
    for k in range(meshes):
        n = int(w[at + 1])
        made.append(build(f"form{k}", f[at + 2:at + 2 + 9 * n], f[at + 2 + 9 * n:at + 2 + 18 * n], int(w[at + 2 + 18 * n]) - 1))
        count.append(n)
        at += 3 + 18 * n
    for _ in range(placed):
        place(made[w[at]], f[at + 1:at + 13].reshape(3, 4))
        total += count[w[at]]
        at += 13
    for x, y, z, k in f[at:at + 4 * cells].view(np.int32).reshape(-1, 4):
        place(made[k], np.concatenate([np.eye(3), [[x], [y], [z]]], 1))
        total += count[k]
    a, b, h = 224, 288, 50
    place(build("boden", np.array([[[a, h, a], [a, h, b], [b, h, b]], [[a, h, a], [b, h, b], [b, h, a]]], np.float32), None, 0), np.eye(4)[:3])


if data.is_file():
    shapes(data)
    data = data.parent
else:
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
