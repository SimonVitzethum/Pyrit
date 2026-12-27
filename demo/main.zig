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
//!                                       --rain 50000 oder --snow 50000 Teilchen, --fire Lagerfeuer,
//!                                       --crater r Explosion --since n Bilder vor dem letzten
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
const regions = @import("regions.zig");
const landm = @import("land.zig");
const herdm = @import("herd.zig");
const dustm = @import("dust.zig");
const tntm = @import("tnt.zig");
const check = worldm.check;
const print = std.debug.print;

var io: std.Io = undefined;
fn now() f64 {
    return @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds())) / 1e6;
}

const Options = struct { bench: bool = false, width: u32 = 0, height: u32 = 0, frames: u32 = 480, out: ?[]const u8 = null, at: f32 = 0.75, view: ?[5]f32 = null, move: f32 = 0, region: i32 = 0, spin: bool = false, dump: ?[]const u8 = null, shapes: ?[]const u8 = null, minecraft: ?[]const u8 = null, texture: u32 = 512, speed: f32 = 40, storm: bool = false, crater: i32 = 0, turn: f32 = 0, beings: u32 = 0, reach: f32 = 256, rain: u32 = 0, snow: u32 = 0, fire: bool = false, since: u32 = 10, scale: f32 = 1, tnt: u32 = 0 };

fn parse(args: []const [:0]const u8) !Options {
    var o = Options{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--bench")) {
            o.bench = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--serial")) {
            serial = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--storm")) {
            o.bench = true;
            o.storm = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--fire")) {
            o.fire = true;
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
        } else if (std.mem.eql(u8, a, "--near")) {
            const n = try std.fmt.parseInt(u32, args[i], 10);
            landm.Land.window[0] = n;
            landm.Land.window[2] = n;
        } else if (std.mem.eql(u8, a, "--crater")) {
            o.crater = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--tnt")) {
            o.tnt = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--turn")) {
            o.turn = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--beings")) {
            o.beings = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--rain")) {
            o.rain = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--snow")) {
            o.snow = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--scale")) {
            o.scale = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--since")) {
            o.since = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--reach")) {
            o.reach = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--speed")) {
            o.speed = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--export")) {
            o.dump = args[i];
        } else if (std.mem.eql(u8, a, "--move")) {
            o.move = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--view")) {
            var it = std.mem.splitScalar(u8, args[i], ',');
            var v: [5]f32 = undefined;
            for (&v) |*x| x.* = try std.fmt.parseFloat(f32, it.next() orelse return error.Usage);
            o.view = v;
        } else if (std.mem.eql(u8, a, "--effects")) {
            var it = std.mem.splitScalar(u8, args[i], ',');
            next: while (it.next()) |entry| {
                const eq = std.mem.indexOfScalar(u8, entry, '=') orelse return error.Usage;
                inline for (@typeInfo(Effects).@"struct".field_names) |name| if (std.mem.eql(u8, name, entry[0..eq])) {
                    @field(effects, name) = try std.fmt.parseFloat(f32, entry[eq + 1 ..]);
                    continue :next;
                };
                return error.Usage;
            }
        } else if (std.mem.eql(u8, a, "--sun")) {
            var it = std.mem.splitScalar(u8, args[i], ',');
            for (&worldm.sun_direction) |*x| x.* = try std.fmt.parseFloat(f32, it.next() orelse return error.Usage);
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
    const size: [3]u32 = if (o.minecraft != null) landm.Land.window else @bitCast(worldm.size);
    try check(p.pyr_create(&.{ .cells = .{ size[0], size[1], size[2] }, .width = o.width, .height = o.height }, &c));
    try check(p.pyr_set_scale(c.?, o.scale));
    const ctx = c.?;
    scene = ctx;
    defer p.pyr_destroy(ctx);
    var world = if (o.minecraft) |dir| try over(init.gpa, ctx, dir, o) else if (o.shapes) |path| try worldm.World.shapes(init.gpa, ctx, path) else try worldm.World.build(init.gpa, ctx, o.region, o.dump);
    defer world.deinit();
    const t1 = now();
    var st: p.CommitStats = undefined;
    try check(p.pyr_commit(ctx, &st));
    if (world.land != null and landm.Land.window[0] != 16) {
        const eye = if (o.view) |v| [3]f32{ v[0], 0, v[2] } else overland(&world, if (o.bench) 0 else o.at * 1000).eye;
        const t2 = now();
        var done: c_int = 0;
        while (done == 0) try check(p.pyr_follow(ctx, &eye, 200, &done));
        try check(p.pyr_commit(ctx, &st));
        print("Umgebung als Dreiecke: {d:.0} ms\n", .{now() - t2});
    }
    if (world.land) |l| if (o.beings != 0) {
        const eye = if (o.view) |v| [3]f32{ v[0], 0, v[2] } else overland(&world, if (o.bench) 0 else o.at * 1000).eye;
        const t2 = now();
        herd = try .open(init.gpa, ctx, o.minecraft.?, l, o.beings, o.reach, eye);
        print("{d} Wesen: {d:.0} ms\n", .{ o.beings, now() - t2 });
    };
    print("Welt {d}x{d}x{d} Voxel, {d} Lichter: erzeugt in {d:.0} ms, auf der GPU in {d:.0} ms\n", .{ size[0] * 16, size[1] * 16, size[2] * 16, world.lights.items.len, t1 - t0, st.ms });
    print("HashDAG {d:.1} MB, {d} Abschnitte, {d} Dreiecke, {d} Instanzen, RT-Strukturen {d:.0} MB\n", .{ mb(st.dag_bytes), st.sections, st.triangles, st.instances, mb(st.gpu_bytes) });
    if (o.rain != 0) try check(p.pyr_set_wet(ctx, 0.85, 0.7));
    dust = .{ .gpa = init.gpa, .ctx = ctx, .world = &world, .weather = if (o.rain != 0) .rain else if (o.snow != 0) .snow else .none, .drops = o.rain + o.snow };
    defer dust.deinit();
    try dust.open(o.minecraft);
    if (o.bench) try bench(init.gpa, ctx, &world, o);
    if (o.out) |path| try picture(init.gpa, ctx, &world, o, path);
    if (!o.bench and o.out == null) try interactive(ctx, &world);
}
var herd: ?herdm.Herd = null;
var dust: dustm.Swarm = undefined;
/// Unterbefehle, die nur Dateien vorbereiten
fn prepare(gpa: std.mem.Allocator, args: []const [:0]const u8) !bool {
    if (args.len == 6 and std.mem.eql(u8, args[1], "--scan")) {
        try regions.scan(gpa, args[3], try std.fmt.parseInt(i32, args[4], 10), try std.fmt.parseInt(i32, args[5], 10), args[2]);
    } else if (args.len == 3 and std.mem.eql(u8, args[1], "--bake")) {
        try landm.bake(gpa, args[2]);
    } else return false;
    return true;
}

/// Öffnet eine Minecraft-Welt
fn over(gpa: std.mem.Allocator, ctx: *p.Context, dir: []const u8, o: Options) !worldm.World {
    const s = try landm.Land.open(gpa, ctx, dir, o.texture);
    const w = worldm.World{ .gpa = gpa, .ctx = ctx, .corner = try gpa.alloc(i16, 0), .land = s, .block = 0 };
    const eye = if (o.view) |v| [3]f32{ v[0], 0, v[2] } else overland(&w, if (o.bench) 0 else o.at * 1000).eye;
    _ = try s.light(eye[0], eye[2]);
    return w;
}
const overland_fov = 2 * std.math.atan(@as(f32, 0.62));
/// Flug geradeaus über das Land, `d` Blöcke nach dem Start
fn overland(w: *const worldm.World, far: f32) p.Camera {
    const lap = 3500; // hin und zurück, damit es bei jedem Tempo über Land geht
    const d = lap - @abs(@mod(far, 2 * lap) - lap);
    const mid = w.land.?.middle();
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
    if (w.land != null) return overland(w, s * 1000);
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

var serial = false; // `--serial`: Bilder überlappen sich nicht, zum Vergleich
/// Was `--effects` einstellt, etwa "clouds=0.3,snow=1,rainbow=1,aurora=1,flash=1,foam=1"; clouds unter -1: keine
const Effects = struct { clouds: f32 = 0.05, snow: f32 = 0, rainbow: f32 = 0, aurora: f32 = 0, flash: f32 = 0, foam: f32 = 1, wake: f32 = 0 };
var effects: Effects = .{};
var scene: *p.Context = undefined;
fn weather(time: f32) !void {
    const e = effects;
    try check(p.pyr_set_clouds(scene, if (e.clouds < -1) null else &.{ .low = 1300, .high = 2700, .size = 1150, .cover = e.clouds, .drift = .{ time * 9, time * 5 }, .change = time * 0.004, .shadow = 1 }));
    try check(p.pyr_set_heavens(scene, e.rainbow, e.aurora));
    try check(p.pyr_set_snow(scene, e.snow));
    try check(p.pyr_set_flash(scene, &.{ 600, 500, -300 }, &.{ 9 * e.flash, 10 * e.flash, 13 * e.flash }));
    var rings: [24]p.Ripple = undefined;
    for (&rings, 0..) |*r, i| {
        const t = @floor(time * 8) / 8 - @as(f32, @floatFromInt(i)) / 8;
        r.* = .{ .position = .{ worldm.wake[0] + 6 * @cos(t * 0.5), worldm.wake[1], worldm.wake[2] + 6 * @sin(t * 0.5) }, .age = (time - t) / 3.2, .strength = 0.8 };
    }
    try check(p.pyr_set_foam(scene, e.foam, &rings, if (e.wake != 0) rings.len else 0));
}
fn look(time: f32) p.Settings {
    if (worldm.plain) return .{ .exposure = 0.92 };
    weather(time) catch |e| std.debug.panic("{t}", .{e});
    return .{ .exposure = 0.92, .adapt = 0.4, .time = time, .budget_ms = 8, .flags = if (serial) 0 else p.overlap };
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

/// Je Bild eine große Änderung: `change(k)` bis es false gibt, danach laufen `after` Bilder weiter
fn storm(gpa: std.mem.Allocator, ctx: *p.Context, eye: [3]f32, name: []const u8, frames: u32, every: u32, context: anytype, comptime change: fn (@TypeOf(context), u32) anyerror!void) !void {
    var whole: std.ArrayList(f64) = .empty;
    defer whole.deinit(gpa);
    var parts: [3]std.ArrayList(f64) = @splat(.empty); // Welt ändern, übernehmen, Bild
    defer for (&parts) |*x| x.deinit(gpa);
    var done: c_int = 0;
    var most: u32 = 0;
    var i: u32 = 0;
    while (i < frames or (done == 0 and i < frames + 2000)) : (i += 1) {
        const start = now();
        const cam = p.Camera{ .eye = eye, .forward = worldm.norm(.{ @cos(@as(f32, @floatFromInt(i)) * 0.005), -0.35, @sin(@as(f32, @floatFromInt(i)) * 0.005) }), .up = .{ 0, 1, 0 }, .fov_y = overland_fov };
        try check(p.pyr_begin_render(ctx, &cam, &look(@as(f32, @floatFromInt(i)) / 160)));
        if (herd) |*h| try h.wait();
        if (i < frames and i % every == 0) {
            const t0 = now();
            try change(context, i / every);
            const t1 = now();
            try check(p.pyr_commit(ctx, null));
            try parts[0].append(gpa, t1 - t0);
            try parts[1].append(gpa, now() - t1);
        }
        try check(p.pyr_follow(ctx, &eye, 1, &done));
        try dust.step(eye, 1.0 / 160.0);
        if (herd) |*h| try h.step(eye, 1.0 / 160.0);
        most = @max(most, dust.count);
        var s: p.RenderStats = undefined;
        try check(p.pyr_finish_render(ctx, &s));
        try parts[2].append(gpa, s.trace_ms + s.filter_ms);
        if (i < frames) try whole.append(gpa, now() - start);
    }
    const w = sorted(whole.items);
    const a = sorted(parts[0].items);
    const b = sorted(parts[1].items);
    const f = sorted(parts[2].items);
    print("{s}: Bild mit allem Mittel {d:.2}, p99 {d:.2}, max {d:.2} ms; ändern {d:.2}/{d:.2}, übernehmen {d:.2}/{d:.2}, zeichnen {d:.2}/{d:.2} (Mittel/max); nach {d} Bildern alles vernetzt, bis {d} Teilchen\n", .{ name, w.mean(), w.at(0.99), w.at(1), a.mean(), a.at(1), b.mean(), b.at(1), f.mean(), f.at(1), i - frames, most });
}
const Storm = struct {
    w: *worldm.World,
    mid: [2]f32,
    r: i32,
    /// Krater an zufälliger Stelle
    fn explode(s: *const Storm, k: u32) !void {
        var prng = std.Random.DefaultPrng.init(k + 77);
        const r = prng.random();
        const x = s.mid[0] + (r.float(f32) - 0.5) * 240;
        const z = s.mid[1] + (r.float(f32) - 0.5) * 240;
        try dust.blast(.{ x, s.w.height(x, z), z }, @floatFromInt(s.r));
        try s.w.blast(.{ @as(i32, @intFromFloat(x)) * 16, @as(i32, @intFromFloat(s.w.height(x, z))) * 16, @as(i32, @intFromFloat(z)) * 16 }, s.r * 16);
    }
    /// Pinsel, der weiterwandert und den Boden hebt
    fn raise(s: *const Storm, k: u32) !void {
        const l = s.w.land.?;
        const t = @as(f32, @floatFromInt(k)) * 0.03;
        const x: i32 = @intFromFloat(s.mid[0] + 60 * @cos(t));
        const z: i32 = @intFromFloat(s.mid[1] + 60 * @sin(t));
        const n: usize = @intCast(2 * s.r + 1);
        var spots: [1024][3]i32 = undefined;
        var count: usize = 0;
        for (0..n * n) |i| {
            const d = [2]i32{ @as(i32, @intCast(i % n)) - s.r, @as(i32, @intCast(i / n)) - s.r };
            if (d[0] * d[0] + d[1] * d[1] > s.r * s.r) continue;
            spots[count] = .{ x + d[0], @intFromFloat(try l.ground(.{ x + d[0], z + d[1] })), z + d[1] };
            count += @intFromBool(spots[count][1] > 0);
        }
        for (spots[0..count]) |q| try l.set(q, try l.get(.{ q[0], q[1] - 1, q[2] }));
        try l.show();
    }
    /// Neues Land: Abschnitte, die eben noch fehlten, erscheinen, `r` je Bild
    fn grow(s: *const Storm, k: u32) !void {
        const l = s.w.land.?;
        try l.appear(.{ @intFromFloat(s.mid[0]), @intFromFloat(s.mid[1]) }, k, @intCast(s.r));
    }
};

/// Ein Würfel aus TNT `ahead` Blöcke vor `eye`
fn stack(gpa: std.mem.Allocator, ctx: *p.Context, w: *worldm.World, o: Options, eye: V3, forward: V3) !*tntm.Tnt {
    const l = w.land orelse return error.Usage;
    const flat = worldm.norm(.{ forward[0], 0, forward[2] });
    const far = @as(f32, @floatFromInt(o.tnt)) * 1.35 + 12;
    const q = eye + @as(V3, flat) * @as(V3, @splat(far));
    const t = try tntm.Tnt.open(gpa, ctx, o.minecraft.?, l, .{ @intFromFloat(@floor(q[0])), @intFromFloat(l.height(q[0], q[2])), @intFromFloat(@floor(q[2])) }, o.tnt);
    var done: c_int = 0;
    try check(p.pyr_commit(ctx, null));
    const at: [3]f32 = eye;
    while (done == 0) try check(p.pyr_follow(ctx, &at, 200, &done));
    try check(p.pyr_commit(ctx, null));
    // Die Programme für Teilchen entstehen beim ersten Gebrauch: nicht erst mitten in der Explosion
    try check(p.pyr_set_particles(ctx, &.{.{ .position = eye - forward, .size = 0.01, .color = @splat(0) }}, 1));
    try check(p.pyr_render(ctx, &.{ .eye = eye, .forward = forward, .up = .{ 0, 1, 0 }, .fov_y = overland_fov }, &look(0), null));
    return t;
}
/// Der ganze Brand eines Würfels aus TNT, jedes Bild mit allem gemessen
fn chain(gpa: std.mem.Allocator, ctx: *p.Context, w: *worldm.World, o: Options) !void {
    var cam = overland(w, 100);
    if (o.view) |v| {
        cam.eye = .{ v[0], v[1] + w.height(v[0], v[2]), v[2] };
        cam.forward = .{ @cos(v[4]) * @cos(v[3]), @sin(v[4]), @cos(v[4]) * @sin(v[3]) };
    }
    const tnt = try stack(gpa, ctx, w, o, cam.eye, cam.forward);
    defer tnt.deinit();
    const goal: V3 = cam.eye;
    const side = worldm.norm(.{ -cam.forward[2], 0, cam.forward[0] });
    var whole: std.ArrayList(f64) = .empty;
    defer whole.deinit(gpa);
    var drawn: std.ArrayList(f64) = .empty;
    defer drawn.deinit(gpa);
    var before: usize = 0;
    var after: u32 = 0;
    var cost: [4]f64 = @splat(0);
    var i: u32 = 0;
    while (after < 400) : (i += 1) {
        cam.eye = goal + side * @as(V3, @splat(@as(f32, @floatFromInt(i)) * 0.03));
        const start = now();
        try check(p.pyr_begin_render(ctx, &cam, &look(@as(f32, @floatFromInt(i)) / 160)));
        if (i >= 60) try tnt.step(&dust, cam.eye, 1.0 / 160.0, false);
        const t1 = now();
        try check(p.pyr_follow(ctx, &cam.eye, 1, null));
        const t2 = now();
        try dust.step(cam.eye, 1.0 / 160.0);
        const t3 = now();
        var s: p.RenderStats = undefined;
        try check(p.pyr_finish_render(ctx, &s));
        try drawn.append(gpa, s.trace_ms + s.filter_ms);
        try whole.append(gpa, now() - start);
        cost[0] += t1 - start;
        cost[1] += t2 - t1;
        cost[2] += t3 - t2;
        cost[3] += s.trace_ms;
        after += @intFromBool(tnt.over);
        if (whole.items.len - before == 160 or after == 400) {
            const a = sorted(whole.items[before..]);
            const b = sorted(drawn.items[before..]);
            print("  Bild {d:5}: alles {d:5.2} p99 {d:5.2} max {d:5.2}; zeichnen {d:5.2} max {d:5.2}, davon Pfade {d:5.2}; CPU: TNT {d:.2}, Netze {d:.2}, Teilchen {d:.2}; {d} gezündet, {d} übrig, {d} Teilchen, Takt {d:.0} ms\n", .{ i, a.mean(), a.at(0.99), a.at(1), b.mean(), b.at(1), cost[3] / 160, cost[0] / 160, cost[1] / 160, cost[2] / 160, tnt.primed.items.len, tnt.left, dust.count, tnt.now.ms });
            before = whole.items.len;
            cost = @splat(0);
        }
    }
    var slow: usize = 0;
    for (whole.items) |x| slow += @intFromBool(x > 10);
    const a = sorted(whole.items);
    const b = sorted(drawn.items);
    print("{d} TNT, {d} Bilder: alles Mittel {d:.2}, p99 {d:.2}, max {d:.2} ms, {d} über 10; zeichnen {d:.2}, p99 {d:.2}, max {d:.2}; bis {d} gezündet, Takt bis {d:.0} ms\n", .{ o.tnt * o.tnt * o.tnt, whole.items.len, a.mean(), a.at(0.99), a.at(1), slow, b.mean(), b.at(0.99), b.at(1), tnt.most, tnt.slowest });
}

fn bench(gpa: std.mem.Allocator, ctx: *p.Context, w: *worldm.World, o: Options) !void {
    if (o.tnt != 0) return chain(gpa, ctx, w, o);
    if (o.storm) {
        const l = w.land.?;
        var eye = overland(w, 100).eye;
        eye[1] += 20;
        var done: c_int = 0;
        while (done == 0) try check(p.pyr_follow(ctx, &eye, 200, &done));
        try check(p.pyr_commit(ctx, null));
        const mid = [2]f32{ eye[0], eye[2] };
        for ([_]i32{ 4, 10, 20, 30, 50 }) |r| {
            var name: [80]u8 = undefined;
            try storm(gpa, ctx, eye, try std.fmt.bufPrint(&name, "Explosion, Radius {d} Blöcke, alle 20 Bilder", .{r}), 200, 20, &Storm{ .w = w, .mid = mid, .r = r }, Storm.explode);
        }
        try storm(gpa, ctx, eye, "Kettenreaktion, Radius 6, jedes Bild", 200, 1, &Storm{ .w = w, .mid = mid, .r = 6 }, Storm.explode);
        try storm(gpa, ctx, eye, "Boden heben, Pinsel 7, jedes Bild", 300, 1, &Storm{ .w = w, .mid = mid, .r = 7 }, Storm.raise);
        try l.vanish(.{ @intFromFloat(mid[0]), @intFromFloat(mid[1]) });
        try check(p.pyr_commit(ctx, null));
        try storm(gpa, ctx, eye, "Neues Land, 200 Abschnitte je Bild", 192, 1, &Storm{ .w = w, .mid = mid, .r = 200 }, Storm.grow);
        return;
    }
    if (w.land != null) {
        try journey(gpa, ctx, w, o, false);
        try journey(gpa, ctx, w, o, true);
    } else try tour(gpa, ctx, w, o, "Rundflug");
    const mid: [2]f32 = if (w.land != null) blk: {
        const e = overland(w, 2 * @as(f32, @floatFromInt(@max(o.frames, 1600))) / 160 * o.speed).eye;
        break :blk .{ e[0], e[2] };
    } else .{ @floatFromInt(w.width / 2), @floatFromInt(w.depth / 2) };
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    if (w.land) |l| { // wie jemand, der hier schon eine Weile steht
        const eye = [3]f32{ mid[0], w.height(mid[0], mid[1]), mid[1] };
        while (!l.ready(eye)) _ = try l.prepare(eye);
        var done: c_int = 0;
        while (done == 0) try check(p.pyr_follow(ctx, &eye, 200, &done));
        try check(p.pyr_commit(ctx, null));
    }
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
            if (w.land != null) try check(p.pyr_follow(ctx, &.{ mid[0], 0, mid[1] }, 1, null)); // wie je Bild
            sections += st.sections;
        }
        const e = sorted(&edit);
        print("{s}: Median {d:.2} ms, p99 {d:.2}, max {d:.2} ms, {d:.1} Abschnitte je Änderung\n", .{ if (big) "Kugel aus 268 000 Voxeln entfernen" else "Block ändern", e.at(0.5), e.at(0.99), e.at(1), @as(f64, @floatFromInt(sections)) / edit.len });
    }
    if (w.land == null) try tour(gpa, ctx, w, o, "Rundflug nach 400 Änderungen");
}

/// Flug über Land bei 160 Bildern je Sekunde, `--speed` Blöcke je Sekunde weit; mit `edit` geht es
/// weiter und alle 20 Bilder fehlt ein Block mehr
fn journey(gpa: std.mem.Allocator, ctx: *p.Context, w: *worldm.World, o: Options, edit: bool) !void {
    const frames = @max(o.frames, 1600);
    const pictures = try gpa.alloc(f64, frames);
    defer gpa.free(pictures);
    const whole = try gpa.alloc(f64, frames);
    defer gpa.free(whole);
    var edits: std.ArrayList(f64) = .empty;
    defer edits.deinit(gpa);
    var trace: f64 = 0;
    var slow = [2]u32{ 0, 0 };
    var lights: u32 = 0;
    var alive: f64 = 0;
    var cpu: f64 = 0;
    var dusty: f64 = 0;
    const step = o.speed / 160;
    if (herd) |*h| for (0..2) |_| { // zum Start versammeln, zählt nicht mit
        try h.step(overland(w, @as(f32, @floatFromInt(if (edit) frames else 0)) * step).eye, 0);
        try h.wait();
    };
    const far: f32 = @floatFromInt(if (edit) frames else 0);
    var next = overland(w, far * step);
    for (pictures, whole, 0..) |*t, *a, i| {
        const cam = next;
        const x = cam.eye[0] + cam.forward[0] * 40;
        const z = cam.eye[2] + cam.forward[2] * 40;
        const at = [3]i32{ @intFromFloat(x), @intFromFloat(w.height(x, z) - 1), @intFromFloat(z) };
        const start = now();
        try check(p.pyr_begin_render(ctx, &cam, &look(@as(f32, @floatFromInt(i)) / 160)));
        // ab hier arbeitet die GPU, und die CPU macht alles für das nächste Bild fertig
        if (herd) |*h| try h.wait();
        next = overland(w, (far + @as(f32, @floatFromInt(i + 1))) * step);
        _ = try w.land.?.prepare(cam.eye); // ändert nichts Sichtbares
        const new = try w.land.?.light(cam.eye[0], cam.eye[2]);
        lights += @intFromBool(new);
        if (edit and i % 20 == 0) {
            const t0 = now();
            try w.setBlock(at, false);
            try check(p.pyr_commit(ctx, null));
            try edits.append(gpa, now() - t0);
        } else if (new) try check(p.pyr_commit(ctx, null));
        if (landm.Land.window[0] != 16) try check(p.pyr_follow(ctx, &cam.eye, 1, null));
        const t1 = now();
        try dust.step(cam.eye, 1.0 / 160.0);
        dusty += now() - t1;
        if (herd) |*h| {
            const t0 = now();
            try h.step(cam.eye, 1.0 / 160.0);
            alive += now() - t0;
        }
        cpu += now() - start;
        var s: p.RenderStats = undefined;
        try check(p.pyr_finish_render(ctx, &s));
        t.* = s.trace_ms + s.filter_ms;
        trace += s.trace_ms;
        a.* = now() - start;
        slow[0] += @intFromBool(t.* > 6.25);
        slow[1] += @intFromBool(a.* > 6.25);
    }
    const f = sorted(pictures);
    if (edit) {
        const e = sorted(edits.items);
        print("Mit {d} Änderungen im Flug: je Block Median {d:.2} ms, max {d:.2} ms\n  ", .{ e.v.len, e.at(0.5), e.at(1) });
    }
    print("Flug {d}x{d} mit {d} Blöcken/s, {d} Bilder: Mittel {d:.2} ms ({d:.0} FPS, Pfade {d:.2} ms), p99 {d:.2}, max {d:.2} ms, {d} über 6,25 ms\n", .{ o.width, o.height, o.speed, frames, f.mean(), 1000 / f.mean(), trace / @as(f64, @floatFromInt(frames)), f.at(0.99), f.at(1), slow[0] });
    if (herd != null) print("  Wesen bewegen und übergeben: Mittel {d:.2} ms\n", .{alive / @as(f64, @floatFromInt(frames))});
    if (dust.count != 0) print("  {d} Teilchen bewegen und übergeben: Mittel {d:.2} ms\n", .{ dust.count, dusty / @as(f64, @floatFromInt(frames)) });
    const g = sorted(whole);
    print("  mit allem auf der CPU: Mittel {d:.2} ms, p99 {d:.2}, max {d:.2} ms, {d} über 6,25 ms, davon CPU neben dem Bild {d:.2} ms; {d} Mal andere Lichter\n", .{ g.mean(), g.at(0.99), g.at(1), slow[1], cpu / @as(f64, @floatFromInt(frames)), lights });
}

fn tour(gpa: std.mem.Allocator, ctx: *p.Context, w: *worldm.World, o: Options, name: []const u8) !void {
    const total = try gpa.alloc(f64, o.frames);
    defer gpa.free(total);
    var trace: f64 = 0;
    var slow: u32 = 0;
    for (total, 0..) |*t, i| {
        var s: p.RenderStats = undefined;
        try check(p.pyr_render(ctx, &(if (o.spin) panorama(@as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(o.frames))) else flight(w, @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(o.frames)))), &look(@as(f32, @floatFromInt(i)) / 60), &s));
        if (herd) |*h| try h.wait();
        t.* = s.trace_ms + s.filter_ms;
        trace += s.trace_ms;
        slow += @intFromBool(t.* > 6.25);
    }
    const f = sorted(total);
    print("{s} {d}x{d}, {d} Bilder: Mittel {d:.2} ms ({d:.0} FPS, Pfade {d:.2} ms), p99 {d:.2}, max {d:.2} ms, {d} über 6,25 ms\n", .{ name, o.width, o.height, o.frames, f.mean(), 1000 / f.mean(), trace / @as(f64, @floatFromInt(o.frames)), f.at(0.99), f.at(1), slow });
}

/// Rendert eine ruhige Ansicht und schreibt sie als PPM.
/// Der Boden, auf den ein Blick trifft
fn aim(w: *worldm.World, eye: V3, forward: V3) !?V3 {
    if (w.land) |l| {
        const q = (try l.pick(eye, forward, 300) orelse return null)[1];
        return .{ @as(f32, @floatFromInt(q[0])) + 0.5, @floatFromInt(q[1]), @as(f32, @floatFromInt(q[2])) + 0.5 };
    }
    var t: f32 = 0;
    while (t < 300) : (t += 1.0 / 16.0) {
        const q = eye + forward * @as(V3, @splat(t));
        if (q[1] <= w.height(q[0], q[2])) return q;
    }
    return null;
}

fn picture(gpa: std.mem.Allocator, ctx: *p.Context, w: *worldm.World, o: Options, path: []const u8) !void {
    var cam = if (o.spin) panorama(o.at) else flight(w, o.at);
    if (o.view) |v| {
        cam.eye = .{ v[0], v[1] + w.height(v[0], v[2]), v[2] }; // Höhe über Grund
        cam.forward = .{ @cos(v[4]) * @cos(v[3]), @sin(v[4]), @cos(v[4]) * @sin(v[3]) };
        cam.fov_y = 1.05;
    }
    if (worldm.plain) print("Kamera {d},{d},{d},{d},{d},{d}\n", .{ cam.eye[0], cam.eye[1], cam.eye[2], cam.forward[0], cam.forward[1], cam.forward[2] });
    const goal: V3 = cam.eye;
    const ahead = cam.forward;
    const side = worldm.norm(.{ -cam.forward[2], 0, cam.forward[0] });
    if (o.fire) if (try aim(w, goal, ahead)) |q| {
        dust.fire = q + V3{ 0, 0.1, 0 };
    };
    var tnt: ?*tntm.Tnt = if (o.tnt != 0) try stack(gpa, ctx, w, o, cam.eye, cam.forward) else null;
    defer if (tnt) |t| t.deinit();
    if (tnt) |_| cam.eye = goal;
    var ms: f64 = 0;
    for (0..o.frames) |i| {
        var s: p.RenderStats = undefined;
        cam.eye = goal - side * @as(V3, @splat(o.move * @as(f32, @floatFromInt(o.frames - 1 - i))));
        if (o.crater != 0 and i + o.since == o.frames) if (try aim(w, goal, ahead)) |q| { // kurz vor Schluss
            try dust.blast(q, @floatFromInt(o.crater));
            try w.blast(.{ @intFromFloat(q[0] * 16), @intFromFloat(q[1] * 16), @intFromFloat(q[2] * 16) }, o.crater * 16);
            try check(p.pyr_commit(ctx, null));
        };
        const yaw = o.turn * @as(f32, @floatFromInt(o.frames - 1 - i));
        cam.forward = .{ ahead[0] * @cos(yaw) - ahead[2] * @sin(yaw), ahead[1], ahead[0] * @sin(yaw) + ahead[2] * @cos(yaw) };
        if (tnt) |*t| if (i + o.since >= o.frames) try t.*.step(&dust, cam.eye, 1.0 / 60.0, true);
        if (w.land != null) try check(p.pyr_follow(ctx, &cam.eye, 1, null)); // vernetzt neu, was sich geändert hat
        try dust.step(cam.eye, 1.0 / 60.0);
        if (herd) |*h| try h.step(cam.eye, 1.0 / 160.0);
        try check(p.pyr_render(ctx, &cam, &look(@as(f32, @floatFromInt(i)) / 60), &s));
        if (herd) |*h| try h.wait();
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

        try check(p.pyr_begin_render(ctx, &.{ .eye = eye, .forward = forward, .up = .{ 0, 1, 0 }, .fov_y = 1.1 }, &look(@floatCast((t - begin) / 1000))));
        if (herd) |*h| try h.wait();
        if (W.remove or W.place or W.blast) {
            if (world.land) |l| {
                if (try l.pick(eye, forward, 200)) |q| {
                    if (W.blast) try dust.blast(.{ @floatFromInt(q[0][0]), @floatFromInt(q[0][1]), @floatFromInt(q[0][2]) }, 2.5);
                    if (W.blast) try world.blast(.{ q[0][0] * 16, q[0][1] * 16, q[0][2] * 16 }, 40);
                    if (W.remove) try dust.shatter(.{ @floatFromInt(q[0][0]), @floatFromInt(q[0][1]), @floatFromInt(q[0][2]) });
                    if (W.remove) try world.setBlock(q[0], false);
                    if (W.place) try world.setBlock(q[1], true);
                    try check(p.pyr_commit(ctx, null));
                }
                W.remove = false;
                W.place = false;
                W.blast = false;
            }
        }
        if (W.remove or W.place or W.blast) {
            var hit: p.Hit = undefined;
            var found: c_int = 0;
            try check(p.pyr_raycast(ctx, &@as([3]f32, eye), &@as([3]f32, forward), 200, &hit, &found));
            if (found != 0) {
                var at: [3]i32 = undefined;
                for (&at, hit.voxel) |*a, v| a.* = v >> 4;
                if (W.blast) try dust.blast(@as(V3, eye) + @as(V3, forward) * @as(V3, @splat(hit.t)), 2.5);
                if (W.blast) try world.blast(hit.voxel, 40);
                if (W.remove) try world.setBlock(at, false);
                if (W.place) {
                    for (&at, hit.voxel, hit.normal) |*a, v, n| a.* = (v + n) >> 4;
                    try world.setBlock(at, true);
                }
                try check(p.pyr_commit(ctx, null));
            }
            W.remove = false;
            W.place = false;
            W.blast = false;
        }

        if (world.land) |l| {
            const at: [3]f32 = eye;
            _ = try l.prepare(at);
            if (landm.Land.window[0] != 16) try check(p.pyr_follow(ctx, &at, 1, null));
            if (try l.light(at[0], at[2])) try check(p.pyr_commit(ctx, null));
        }
        try dust.step(eye, dt);
        if (herd) |*h| try h.step(eye, dt);
        try check(p.pyr_finish_render(ctx, null));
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
