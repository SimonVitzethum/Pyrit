//! Pyrit-Demo.
//!
//!   zig build demo                      Fenster (Wayland)
//!   zig build demo -- --bench           ohne Fenster: Rundflug und Änderungen messen
//!   Weitere Optionen: --size 1920x1080, --frames 480, --out bild.ppm
//!
//! Steuerung: W/A/S/D fliegen, Leertaste hoch, Umschalt runter, Strg schneller,
//! linke Maustaste ziehen dreht, rechts entfernt den Block im Fadenkreuz, Mitte
//! setzt einen, X sprengt eine Kugel aus Voxeln, F11 Vollbild, Esc beendet.

const std = @import("std");
const p = @import("pyrit");
const wl = @import("wayland.zig");
const win = @import("window.zig");
const worldm = @import("world.zig");
const check = worldm.check;
const print = std.debug.print;

var io: std.Io = undefined;
fn now() f64 {
    return @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds())) / 1e6;
}

const Options = struct { bench: bool = false, width: u32 = 0, height: u32 = 0, frames: u32 = 480, out: ?[]const u8 = null };

fn parse(args: []const [:0]const u8) !Options {
    var o = Options{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--bench")) {
            o.bench = true;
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
        } else if (std.mem.eql(u8, a, "--out")) {
            o.out = args[i];
        } else return error.Usage;
    }
    if (o.width == 0) {
        o.width = if (o.bench) 1920 else 1280;
        o.height = if (o.bench) 1080 else 720;
    }
    return o;
}

pub fn main(init: std.process.Init) !void {
    io = init.io;
    const o = parse(try init.minimal.args.toSlice(init.arena.allocator())) catch {
        print("Optionen: [--bench] [--size 1920x1080] [--frames 480] [--out bild.ppm]\n", .{});
        std.process.exit(2);
    };
    var c: ?*p.Context = null;
    try check(p.pyr_create(&.{ .cells = .{ worldm.size[0], worldm.size[1], worldm.size[2] }, .width = o.width, .height = o.height }, &c));
    const ctx = c.?;
    defer p.pyr_destroy(ctx);
    const t0 = now();
    var world = try worldm.World.build(init.gpa, ctx);
    defer world.deinit();
    const t1 = now();
    var st: p.CommitStats = undefined;
    try check(p.pyr_commit(ctx, &st));
    print("Welt {d}x{d}x{d} Voxel, {d} Lichter: erzeugt in {d:.0} ms, auf der GPU in {d:.0} ms\n", .{ worldm.size[0] * 16, worldm.size[1] * 16, worldm.size[2] * 16, world.lights.items.len, t1 - t0, st.ms });
    print("HashDAG {d:.1} MB, {d} Abschnitte, {d} Dreiecke, {d} Instanzen, RT-Strukturen {d:.0} MB\n", .{ mb(st.dag_bytes), st.sections, st.triangles, st.instances, mb(st.gpu_bytes) });
    if (o.bench) try bench(init.gpa, ctx, &world, o) else try interactive(ctx, &world);
}
fn mb(x: u64) f64 {
    return @as(f64, @floatFromInt(x)) / 1e6;
}

const V3 = @Vector(3, f32);
fn norm(a: V3) V3 {
    return a / @as(V3, @splat(@sqrt(@reduce(.Add, a * a))));
}

/// Rundflug um die Skulptur, s in 0..1
fn flight(w: *const worldm.World, s: f32) p.Camera {
    const a = s * std.math.tau;
    var eye = [3]f32{ 256 + 118 * @cos(a), 0, 256 + 100 * @sin(a) };
    var ground: f32 = 0;
    for (0..13) |j| for (0..13) |i| {
        const x: i32 = @intFromFloat(eye[0] + (@as(f32, @floatFromInt(i)) - 6) * 2);
        const z: i32 = @intFromFloat(eye[2] + (@as(f32, @floatFromInt(j)) - 6) * 2);
        ground += @floatFromInt(w.height(x, z));
    };
    eye[1] = ground / 169 + 17 + 5 * @sin(3 * a);
    const at = V3{ 256 + 30 * @cos(a + 1.9), 66, 256 + 30 * @sin(a + 1.9) };
    return .{ .eye = eye, .forward = norm(at - @as(V3, eye)), .up = .{ 0, 1, 0 }, .fov_y = 2 * std.math.atan(@as(f32, 0.62)) };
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
    const total = try gpa.alloc(f64, o.frames);
    defer gpa.free(total);
    var trace: f64 = 0;
    var slow: u32 = 0;
    for (total, 0..) |*t, i| {
        var s: p.RenderStats = undefined;
        try check(p.pyr_render(ctx, &flight(w, @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(o.frames))), null, &s));
        t.* = s.trace_ms + s.filter_ms;
        trace += s.trace_ms;
        slow += @intFromBool(t.* > 6.25);
    }
    const f = sorted(total);
    print("Rundflug {d}x{d}, {d} Bilder: Mittel {d:.2} ms ({d:.0} FPS, Pfade {d:.2} ms), p99 {d:.2}, max {d:.2} ms, {d} über 6,25 ms\n", .{ o.width, o.height, o.frames, f.mean(), 1000 / f.mean(), trace / @as(f64, @floatFromInt(o.frames)), f.at(0.99), f.at(1), slow });

    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    var edit: [200]f64 = undefined;
    for ([_]bool{ false, true }) |big| {
        var sections: u32 = 0;
        for (&edit) |*t| {
            const x = r.intRangeLessThan(i32, 180, 330);
            const z = r.intRangeLessThan(i32, 180, 330);
            const y = w.height(x, z);
            const start = now();
            if (big) try w.blast(.{ x * 16 + 5, y * 16 + 9, z * 16 + 3 }, 40) else try w.setBlock(.{ x, y, z }, if (r.boolean()) .air else .plank);
            var st: p.CommitStats = undefined;
            try check(p.pyr_commit(ctx, &st));
            t.* = now() - start;
            sections += st.sections;
        }
        const e = sorted(&edit);
        print("{s}: Median {d:.2} ms, p99 {d:.2}, max {d:.2} ms, {d:.1} Abschnitte je Änderung\n", .{ if (big) "Kugel aus 268 000 Voxeln entfernen" else "Block ändern", e.at(0.5), e.at(0.99), e.at(1), @as(f64, @floatFromInt(sections)) / edit.len });
    }

    const path = o.out orelse return;
    for (0..60) |_| try check(p.pyr_render(ctx, &flight(w, 0.12), null, null));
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
    const first = flight(world, 0.12);
    var eye: V3 = first.eye;
    var yaw = std.math.atan2(first.forward[2], first.forward[0]);
    var pitch = std.math.asin(first.forward[1]);
    var last = now();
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
                if (W.remove) try world.setBlock(at, .air);
                if (W.place) {
                    for (&at, hit.voxel, hit.normal) |*a, v, n| a.* = (v + n) >> 4;
                    const inside = for (at, worldm.size) |a, s| {
                        if (a < 0 or a >= s) break false;
                    } else true;
                    if (inside) try world.setBlock(at, .plank);
                }
                try check(p.pyr_commit(ctx, null));
            }
            W.remove = false;
            W.place = false;
            W.blast = false;
        }

        try check(p.pyr_render(ctx, &.{ .eye = eye, .forward = forward, .up = .{ 0, 1, 0 }, .fov_y = 1.1 }, null, null));
        const k = try win.acquireBuffer();
        const bytes = @as(usize, width) * height * 4;
        const out = W.mem[bytes * k ..][0..bytes];
        try check(p.pyr_read_image(ctx, out.ptr, bytes));
        crosshair(out, width, height);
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
