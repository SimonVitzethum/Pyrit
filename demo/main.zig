//! Pyrit-Demo.
//!
//!   zig build demo                      Fenster (Wayland)
//!   zig build demo -- --bench           ohne Fenster: Rundflug und Änderungen messen
//!   zig build demo -- --out bild.ppm    Bild ohne Fenster; Ansicht mit --at 0..1 (Rundflug)
//!                                       oder --view x,h,z,Richtung,Neigung (h über Grund)
//!                                       --move s fährt s Einheiten je Bild seitwärts
//!   zig build demo -- --shapes datei     Szene aus bench/look/shapes.py statt der Landschaft
//!   zig build demo -- --minecraft ordner --texture 512
//!                                       Minecraft-Welt mit 512 Chunks Sichtweite, Texturen mit
//!                                       512x512 Pixeln je Block (0: nur Farben); Vorbereitung
//!                                       mit --scan und --bake: siehe bench/minecraft/world.py
//!   Weitere Optionen: --size 1920x1080, --frames 480
//!
//! Steuerung: W/A/S/D fliegen, Leertaste hoch, Umschalt runter, Strg schneller,
//! linke Maustaste ziehen dreht, rechts entfernt den Block im Fadenkreuz, Mitte
//! setzt einen, X sprengt eine Kugel aus Voxeln, F11 Vollbild, Esc beendet.

const std = @import("std");
const p = @import("pyrit");
const wl = @import("wayland.zig");
const win = @import("window.zig");
const worldm = @import("world.zig");
const minecraft = @import("minecraft.zig");
const regions = @import("regions.zig");
const check = worldm.check;
const print = std.debug.print;

var io: std.Io = undefined;
fn now() f64 {
    return @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds())) / 1e6;
}

const Options = struct { bench: bool = false, width: u32 = 0, height: u32 = 0, frames: u32 = 480, out: ?[]const u8 = null, at: f32 = 0.75, view: ?[5]f32 = null, move: f32 = 0, region: i32 = 0, spin: bool = false, dump: ?[]const u8 = null, shapes: ?[]const u8 = null, minecraft: ?[]const u8 = null, texture: u32 = 512, pixels: f32 = 1.4 };

fn parse(args: []const [:0]const u8) !Options {
    var o = Options{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--bench")) {
            o.bench = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--spin")) {
            o.spin = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--compare")) {
            worldm.plain = true;
            continue;
        }
        i += 1;
        if (i == args.len) return error.Usage;
        if (std.mem.eql(u8, a, "--size")) {
            const x = std.mem.indexOfScalar(u8, args[i], 'x') orelse return error.Usage;
            o.width = try std.fmt.parseInt(u32, args[i][0..x], 10);
            o.height = try std.fmt.parseInt(u32, args[i][x + 1 ..], 10);
        } else if (std.mem.eql(u8, a, "--frames")) {
            o.frames = @max(1, try std.fmt.parseInt(u32, args[i], 10));
        } else if (std.mem.eql(u8, a, "--at")) {
            o.at = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--region")) {
            o.region = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--middle")) {
            const k = std.mem.indexOfScalar(u8, args[i], ',') orelse return error.Usage;
            worldm.middle = .{ try std.fmt.parseInt(i32, args[i][0..k], 10), try std.fmt.parseInt(i32, args[i][k + 1 ..], 10) };
        } else if (std.mem.eql(u8, a, "--shapes")) {
            o.shapes = args[i];
            worldm.plain = true;
        } else if (std.mem.eql(u8, a, "--minecraft")) {
            o.minecraft = args[i];
        } else if (std.mem.eql(u8, a, "--texture")) {
            o.texture = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--sight")) {
            minecraft.sight = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--window")) {
            const n = try std.fmt.parseInt(u32, args[i], 10);
            if (n < 64 or n % 32 != 0) return error.Usage;
            minecraft.window[0] = n;
            minecraft.window[2] = n;
        } else if (std.mem.eql(u8, a, "--pixels")) {
            o.pixels = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--export")) {
            o.dump = args[i];
        } else if (std.mem.eql(u8, a, "--move")) {
            o.move = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--view")) {
            var it = std.mem.splitScalar(u8, args[i], ',');
            var v: [5]f32 = undefined;
            for (&v) |*x| x.* = try std.fmt.parseFloat(f32, it.next() orelse return error.Usage);
            o.view = v;
        } else if (std.mem.eql(u8, a, "--out")) {
            o.out = args[i];
        } else return error.Usage;
    }
    if (o.width == 0) {
        o.width = if (o.bench or o.out != null) 1920 else 1280;
        o.height = if (o.bench or o.out != null) 1080 else 720;
    }
    return o;
}

pub fn main(init: std.process.Init) !void {
    io = init.io;
    if (try prepare(init.gpa, try init.minimal.args.toSlice(init.arena.allocator()))) return;
    const o = parse(try init.minimal.args.toSlice(init.arena.allocator())) catch {
        print("Optionen: [--bench] [--size 1920x1080] [--frames 480] [--out bild.ppm]\n", .{});
        std.process.exit(2);
    };
    var c: ?*p.Context = null;
    const t0 = now();
    const size: [3]u32 = if (o.minecraft != null) minecraft.window else @bitCast(worldm.size);
    try check(p.pyr_create(&.{ .cells = .{ size[0], size[1], size[2] }, .width = o.width, .height = o.height }, &c));
    const ctx = c.?;
    defer p.pyr_destroy(ctx);
    var world = if (o.minecraft) |dir| try over(init.gpa, ctx, dir, o) else if (o.shapes) |path| try worldm.World.shapes(init.gpa, ctx, path) else try worldm.World.build(init.gpa, ctx, o.region, o.dump);
    defer world.deinit();
    const t1 = now();
    var st: p.CommitStats = undefined;
    try check(p.pyr_commit(ctx, &st));
    print("Welt {d}x{d}x{d} Voxel, {d} Lichter: erzeugt in {d:.0} ms, auf der GPU in {d:.0} ms\n", .{ size[0] * 16, size[1] * 16, size[2] * 16, world.lights.items.len, t1 - t0, st.ms });
    print("HashDAG {d:.1} MB, {d} Abschnitte, {d} Dreiecke, {d} Instanzen, RT-Strukturen {d:.0} MB\n", .{ mb(st.dag_bytes), st.sections, st.triangles, st.instances, mb(st.gpu_bytes) });
    if (o.bench) try bench(init.gpa, ctx, &world, o);
    if (o.out) |path| try picture(init.gpa, ctx, &world, o, path);
    if (!o.bench and o.out == null) try interactive(ctx, &world);
}
/// Unterbefehle, die nur Dateien vorbereiten
fn prepare(gpa: std.mem.Allocator, args: []const [:0]const u8) !bool {
    if (args.len == 6 and std.mem.eql(u8, args[1], "--scan")) {
        try regions.scan(gpa, args[3], try std.fmt.parseInt(i32, args[4], 10), try std.fmt.parseInt(i32, args[5], 10), args[2]);
    } else if (args.len == 3 and std.mem.eql(u8, args[1], "--bake")) {
        const pack = try minecraft.Pack.open(gpa, args[2]);
        try regions.bake(gpa, args[2], pack.states, pack.water, pack.rock, pack.looks);
    } else return false;
    return true;
}

var loader: minecraft.Stream.Loader = undefined;
/// Öffnet eine Minecraft-Welt dort, wo der Flug beginnt
fn over(gpa: std.mem.Allocator, ctx: *p.Context, dir: []const u8, o: Options) !worldm.World {
    const s = try minecraft.Stream.open(gpa, ctx, dir, o.texture);
    s.view(overland_fov, o.height, o.pixels);
    var w = worldm.World{ .gpa = gpa, .ctx = ctx, .corner = try gpa.alloc(i16, 0), .stream = s, .block = s.ids[1] };
    loader = .{ .s = s };
    const eye = if (o.view) |v| [3]f32{ v[0], 0, v[2] } else overland(&w, if (o.bench) 0 else o.at * 1000).eye;
    var t = now();
    var first = (try s.plan(eye[0], eye[2])).?;
    defer first.deinit();
    print("Würfel bis {d:.2} Bildpunkte, Ringe bis {any}, {d:.1} Dreiecke je Säule\n", .{ s.used, s.reach, s.density });
    print("Gelesen und zerlegt in {d:.0} ms", .{now() - t});
    t = now();
    _ = try s.apply(&first, std.math.inf(f64));
    print(", übergeben in {d:.0} ms\n", .{now() - t});
    return w;
}
const overland_fov = 2 * std.math.atan(@as(f32, 0.62));
/// Flug geradeaus über das Land, `d` Blöcke nach dem Start
fn overland(w: *const worldm.World, d: f32) p.Camera {
    const mid = w.stream.?.middle();
    const dir = worldm.norm(.{ 1, 0, 0.35 });
    const x = mid[0] + dir[0] * (d - 500);
    const z = mid[1] + dir[2] * (d - 500);
    var y: f32 = 0;
    for (0..225) |i| y += w.height(x + (@as(f32, @floatFromInt(i % 15)) - 7) * 10, z + (@as(f32, @floatFromInt(i / 15)) - 7) * 10);
    return .{ .eye = .{ x, y / 225 + 40, z }, .forward = worldm.norm(.{ dir[0], -0.16, dir[2] }), .up = .{ 0, 1, 0 }, .fov_y = overland_fov };
}

fn mb(x: u64) f64 {
    return @as(f64, @floatFromInt(x)) / 1e6;
}

const V3 = worldm.V3;

/// Rundflug um See und Skulptur, s in 0..1
fn flight(w: *const worldm.World, s: f32) p.Camera {
    const a = s * std.math.tau;
    if (w.stream != null) return overland(w, s * 1000);
    var eye = [3]f32{ 256 + 118 * @cos(a), 0, 256 + 100 * @sin(a) };
    var ground: f32 = 0;
    for (0..13) |j| for (0..13) |i| {
        ground += w.height(eye[0] + (@as(f32, @floatFromInt(i)) - 6) * 2, eye[2] + (@as(f32, @floatFromInt(j)) - 6) * 2);
    };
    eye[1] = ground / 169 + 15 + 5 * @sin(3 * a);
    const at = V3{ 256 + 30 * @cos(a + 1.9), 60, 256 + 30 * @sin(a + 1.9) };
    return .{ .eye = eye, .forward = worldm.norm(at - @as(V3, eye)), .up = .{ 0, 1, 0 }, .fov_y = 2 * std.math.atan(@as(f32, 0.62)) };
}

/// Drehung auf der Stelle über der Mitte, für den Vergleich in bench/three
fn panorama(s: f32) p.Camera {
    const a = s * std.math.tau;
    return .{ .eye = .{ 256, 66, 300 }, .forward = .{ @cos(a), -0.22, @sin(a) }, .up = .{ 0, 1, 0 }, .fov_y = 1.05 };
}

fn look(time: f32) p.Settings {
    if (worldm.plain) return .{ .exposure = 0.92 };
    return .{ .exposure = 0.92, .adapt = 0.4, .time = time };
}

const Stats = struct {
    v: []f64,
    fn at(s: Stats, q: f64) f64 {
        return s.v[@intFromFloat(@as(f64, @floatFromInt(s.v.len - 1)) * q)];
    }
    fn mean(s: Stats) f64 {
        var x: f64 = 0;
        for (s.v) |a| x += a;
        return x / @as(f64, @floatFromInt(s.v.len));
    }
};
fn sorted(v: []f64) Stats {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    return .{ .v = v };
}

fn bench(gpa: std.mem.Allocator, ctx: *p.Context, w: *worldm.World, o: Options) !void {
    if (w.stream != null) {
        try journey(gpa, ctx, w, o, false);
        try journey(gpa, ctx, w, o, true);
    } else try tour(gpa, ctx, w, o, "Rundflug");
    const mid: [2]f32 = if (w.stream) |s| blk: {
        const q = s.square.?[0];
        break :blk .{ @floatFromInt(@divExact(q.lo[0] + q.hi[0], 2)), @floatFromInt(@divExact(q.lo[1] + q.hi[1], 2)) };
    } else .{ @floatFromInt(w.width / 2), @floatFromInt(w.depth / 2) };
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    var edit: [200]f64 = undefined;
    for ([_]bool{ false, true }) |big| {
        var sections: u32 = 0;
        for (&edit) |*t| {
            const x = @as(i32, @intFromFloat(mid[0])) + r.intRangeLessThan(i32, -76, 74);
            const z = @as(i32, @intFromFloat(mid[1])) + r.intRangeLessThan(i32, -76, 74);
            const y: i32 = @intFromFloat(w.height(@floatFromInt(x), @floatFromInt(z)));
            const start = now();
            if (big) try w.blast(.{ x * 16 + 5, y * 16 + 9, z * 16 + 3 }, 40) else try w.setBlock(.{ x, y, z }, r.boolean());
            var st: p.CommitStats = undefined;
            try check(p.pyr_commit(ctx, &st));
            t.* = now() - start;
            sections += st.sections;
        }
        const e = sorted(&edit);
        print("{s}: Median {d:.2} ms, p99 {d:.2}, max {d:.2} ms, {d:.1} Abschnitte je Änderung\n", .{ if (big) "Kugel aus 268 000 Voxeln entfernen" else "Block ändern", e.at(0.5), e.at(0.99), e.at(1), @as(f64, @floatFromInt(sections)) / edit.len });
    }
    if (w.stream == null) try tour(gpa, ctx, w, o, "Rundflug nach 400 Änderungen");
}

/// Flug über Land mit Nachladen: 10 s bei 160 Bildern und 40 Blöcken je Sekunde; mit `edit`
/// geht es weiter und alle 20 Bilder fehlt ein Block mehr
fn journey(gpa: std.mem.Allocator, ctx: *p.Context, w: *worldm.World, o: Options, edit: bool) !void {
    const frames = @max(o.frames, 1600);
    const pictures = try gpa.alloc(f64, frames);
    defer gpa.free(pictures);
    const whole = try gpa.alloc(f64, frames);
    defer gpa.free(whole);
    var loads: std.ArrayList(f64) = .empty;
    defer loads.deinit(gpa);
    var edits: std.ArrayList(f64) = .empty;
    defer edits.deinit(gpa);
    var slow = [2]u32{ 0, 0 };
    var missed: u32 = 0;
    var most: f64 = 0;
    for (pictures, whole, 0..) |*t, *a, i| {
        const cam = overland(w, @as(f32, @floatFromInt(if (edit) frames + i else i)) * 0.25);
        const start = now();
        var s: p.RenderStats = undefined;
        try check(p.pyr_render(ctx, &cam, &look(@as(f32, @floatFromInt(i)) / 160), &s));
        t.* = s.trace_ms + s.filter_ms;
        const before = now();
        if (edit and i % 20 == 0) {
            const t0 = now();
            const x = cam.eye[0] + cam.forward[0] * 40;
            const z = cam.eye[2] + cam.forward[2] * 40;
            const at = [3]i32{ @intFromFloat(x), @intFromFloat(w.height(x, z) - 1), @intFromFloat(z) };
            missed += @intFromBool(!w.has(at));
            try w.setBlock(at, false);
            try loader.show(0.5);
            try edits.append(gpa, now() - t0);
        }
        // was das Bild von 6,25 ms übrig ließ
        const shows = try loader.follow(cam.eye[0], cam.eye[2], std.math.clamp(6.25 - 1.0 - (now() - start), 0.5, 4));
        a.* = now() - start;
        if (shows) try loads.append(gpa, now() - before);
        most = @max(most, now() - before);
        slow[0] += @intFromBool(t.* > 6.25);
        slow[1] += @intFromBool(a.* > 6.25);
        while (now() - start < 6.25) {} // im Takt, sonst lädt der Hintergrund langsamer als der Flug
    }
    while (loader.thread != null or loader.next != null or loader.waiting) _ = try loader.follow(loader.at[0], loader.at[1], 100);
    const f = sorted(pictures);
    if (edit) {
        const e = sorted(edits.items);
        print("Mit {d} Änderungen im Flug: je Block Median {d:.2} ms, max {d:.2} ms, {d} vor dem Ausschnitt\n  ", .{ e.v.len, e.at(0.5), e.at(1), missed });
    }
    print("Flug {d}x{d}, {d} Bilder: Mittel {d:.2} ms ({d:.0} FPS), p99 {d:.2}, max {d:.2} ms, {d} über 6,25 ms\n", .{ o.width, o.height, frames, f.mean(), 1000 / f.mean(), f.at(0.99), f.at(1), slow[0] });
    const g = sorted(whole);
    print("  mit Nachladen: Mittel {d:.2} ms, p99 {d:.2}, max {d:.2} ms, {d} über 6,25 ms\n", .{ g.mean(), g.at(0.99), g.at(1), slow[1] });
    if (loads.items.len == 0) return;
    const l = sorted(loads.items);
    print("  {d} Mal nachgeladen: Umschalten Median {d:.2} ms, max {d:.2} ms; längste Scheibe {d:.2} ms\n", .{ l.v.len, l.at(0.5), l.at(1), most });
}

fn tour(gpa: std.mem.Allocator, ctx: *p.Context, w: *worldm.World, o: Options, name: []const u8) !void {
    const total = try gpa.alloc(f64, o.frames);
    defer gpa.free(total);
    var trace: f64 = 0;
    var slow: u32 = 0;
    for (total, 0..) |*t, i| {
        var s: p.RenderStats = undefined;
        try check(p.pyr_render(ctx, &(if (o.spin) panorama(@as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(o.frames))) else flight(w, @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(o.frames)))), &look(@as(f32, @floatFromInt(i)) / 60), &s));
        t.* = s.trace_ms + s.filter_ms;
        trace += s.trace_ms;
        slow += @intFromBool(t.* > 6.25);
    }
    const f = sorted(total);
    print("{s} {d}x{d}, {d} Bilder: Mittel {d:.2} ms ({d:.0} FPS, Pfade {d:.2} ms), p99 {d:.2}, max {d:.2} ms, {d} über 6,25 ms\n", .{ name, o.width, o.height, o.frames, f.mean(), 1000 / f.mean(), trace / @as(f64, @floatFromInt(o.frames)), f.at(0.99), f.at(1), slow });
}

/// Rendert eine ruhige Ansicht und schreibt sie als PPM.
fn picture(gpa: std.mem.Allocator, ctx: *p.Context, w: *worldm.World, o: Options, path: []const u8) !void {
    var cam = if (o.spin) panorama(o.at) else flight(w, o.at);
    if (o.view) |v| {
        cam.eye = .{ v[0], v[1] + w.height(v[0], v[2]), v[2] }; // Höhe über Grund
        cam.forward = .{ @cos(v[4]) * @cos(v[3]), @sin(v[4]), @cos(v[4]) * @sin(v[3]) };
        cam.fov_y = 1.05;
    }
    if (worldm.plain) print("Kamera {d},{d},{d},{d},{d},{d}\n", .{ cam.eye[0], cam.eye[1], cam.eye[2], cam.forward[0], cam.forward[1], cam.forward[2] });
    const goal: V3 = cam.eye;
    const side = worldm.norm(.{ -cam.forward[2], 0, cam.forward[0] });
    var ms: f64 = 0;
    for (0..o.frames) |i| {
        var s: p.RenderStats = undefined;
        cam.eye = goal - side * @as(V3, @splat(o.move * @as(f32, @floatFromInt(o.frames - 1 - i))));
        try check(p.pyr_render(ctx, &cam, &look(@as(f32, @floatFromInt(i)) / 60), &s));
        ms += s.trace_ms + s.filter_ms;
    }
    print("{d} Bilder, Mittel {d:.2} ms\n", .{ o.frames, ms / @as(f64, @floatFromInt(o.frames)) });
    const n = @as(usize, o.width) * o.height;
    const img = try gpa.alloc([4]u8, n);
    defer gpa.free(img);
    try check(p.pyr_read_image(ctx, @ptrCast(img.ptr), n * 4));
    var ppm: std.ArrayList(u8) = .empty;
    defer ppm.deinit(gpa);
    var head: [40]u8 = undefined;
    try ppm.appendSlice(gpa, try std.fmt.bufPrint(&head, "P6 {d} {d} 255\n", .{ o.width, o.height }));
    for (img) |x| try ppm.appendSlice(gpa, &.{ x[2], x[1], x[0] });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = ppm.items });
}

fn interactive(ctx: *p.Context, world: *worldm.World) !void {
    const W = &win.W;
    var width: u32 = 1280;
    var height: u32 = 720;
    try win.openWindow("Pyrit", width, height);
    width = 0; // erste Runde legt alles passend an
    const first = flight(world, 0.75);
    var eye: V3 = first.eye;
    var yaw = std.math.atan2(first.forward[2], first.forward[0]);
    var pitch = std.math.asin(first.forward[1]);
    const begin = now();
    var last = begin;
    var shown = last;
    var frames: u32 = 0;
    while (W.running and !W.esc) {
        if (W.toggle_full) {
            W.toggle_full = false;
            win.setFullscreen(!W.fullscreen);
        }
        if (W.width != width or W.height != height) {
            width = W.width;
            height = W.height;
            try check(p.pyr_resize(ctx, width, height));
            if (world.stream) |x| loader.image = .{ .fov_y = 1.1, .height = height, .pixels = x.pixels };
            try win.resizeBuffers(width, height);
        }
        const t = now();
        const dt: f32 = @floatCast(@min(t - last, 100) / 1000);
        last = t;
        yaw += W.dyaw * 0.004;
        pitch = std.math.clamp(pitch - W.dpitch * 0.004, -1.55, 1.55);
        W.dyaw = 0;
        W.dpitch = 0;
        const forward = V3{ @cos(pitch) * @cos(yaw), @sin(pitch), @cos(pitch) * @sin(yaw) };
        const right = V3{ -@sin(yaw), 0, @cos(yaw) };
        var move: V3 = @splat(0);
        if (W.keys[wl.key_w]) move += forward;
        if (W.keys[wl.key_s]) move -= forward;
        if (W.keys[wl.key_d]) move += right;
        if (W.keys[wl.key_a]) move -= right;
        if (W.keys[wl.key_space]) move[1] += 1;
        if (W.keys[wl.key_leftshift]) move[1] -= 1;
        eye += move * @as(V3, @splat(dt * @as(f32, if (W.keys[wl.key_leftctrl]) 60 else 14)));

        if (W.remove or W.place or W.blast) {
            var hit: p.Hit = undefined;
            var found: c_int = 0;
            try check(p.pyr_raycast(ctx, &@as([3]f32, eye), &@as([3]f32, forward), 200, &hit, &found));
            if (found != 0) {
                var at: [3]i32 = undefined;
                for (&at, hit.voxel) |*a, v| a.* = v >> 4;
                if (W.blast) try world.blast(hit.voxel, 40);
                if (W.remove) try world.setBlock(at, false);
                if (W.place) {
                    for (&at, hit.voxel, hit.normal) |*a, v, n| a.* = (v + n) >> 4;
                    try world.setBlock(at, true);
                }
                if (world.stream != null) try loader.show(3) else try check(p.pyr_commit(ctx, null));
            }
            W.remove = false;
            W.place = false;
            W.blast = false;
        }

        try check(p.pyr_render(ctx, &.{ .eye = eye, .forward = forward, .up = .{ 0, 1, 0 }, .fov_y = 1.1 }, &look(@floatCast((t - begin) / 1000)), null));
        const k = try win.acquireBuffer();
        const bytes = @as(usize, width) * height * 4;
        const out = W.mem[bytes * k ..][0..bytes];
        try check(p.pyr_read_image(ctx, out.ptr, bytes));
        crosshair(out, width, height);
        if (world.stream != null) _ = try loader.follow(eye[0], eye[2], 2);
        while (!W.frame_done and W.running) if (W.c.display_dispatch(W.display) < 0) return error.WaylandLost;
        win.present(k, true);
        if (W.c.display_roundtrip(W.display) < 0) return error.WaylandLost;
        frames += 1;
        if (t - shown > 1000) {
            var title: [64]u8 = undefined;
            const s = try std.fmt.bufPrintSentinel(&title, "Pyrit: {d:.0} FPS", .{@as(f64, @floatFromInt(frames)) * 1000 / (t - shown)}, 0);
            _ = W.marshal(W.toplevel.?, wl.toplevel_set_title, null, .{s.ptr});
            shown = t;
            frames = 0;
        }
    }
}

fn crosshair(img: []u8, width: u32, height: u32) void {
    if (width < 20 or height < 20) return;
    for (0..15) |i| for ([2][2]usize{ .{ width / 2 - 7 + i, height / 2 }, .{ width / 2, height / 2 - 7 + i } }) |q| {
        const px = img[(q[1] * width + q[0]) * 4 ..][0..3];
        for (px) |*c| c.* = 255 - c.*;
    };
}
