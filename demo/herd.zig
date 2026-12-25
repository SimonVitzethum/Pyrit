//! Viele Wesen aus wesen.bin (bench/minecraft/entities.py), die um die Kamera über das Land laufen

const std = @import("std");
const p = @import("pyrit");
const landm = @import("land.zig");
const regions = @import("regions.zig");
const worldm = @import("world.zig");
const check = worldm.check;

const Being = struct { x: f32, y: f32, z: f32, heading: f32, turn: f32, speed: f32, phase: f32, model: u32, ground: f32, column: [2]i32 };

pub const Herd = struct {
    gpa: std.mem.Allocator,
    ctx: *p.Context,
    land: *landm.Land,
    meshes: []u32, // je Modell `frames` Haltungen
    frames: u32,
    models: u32,
    beings: []Being,
    movers: []p.Mover,
    r: std.Random.DefaultPrng = .init(11),
    /// so weit reichen sie nach jeder Seite; wer zurückbleibt, kommt vorn wieder dazu
    reach: f32,
    worker: ?std.Thread = null, // rechnet das nächste Bild, während dieses gezeichnet wird
    failed: bool = false,

    pub fn open(gpa: std.mem.Allocator, ctx: *p.Context, dir: []const u8, land: *landm.Land, count: u32, reach: f32, eye: [3]f32) !Herd {
        const data = try regions.load(gpa, dir, "wesen.bin");
        defer gpa.free(data);
        const head = std.mem.bytesAsSlice(u32, data[0..16]);
        if (head[0] != 0x53455357) return error.BadFile;
        const n = head[1] * head[2];
        const sizes = std.mem.bytesAsSlice(u32, data[16..][0 .. n * 4]);
        var h = Herd{ .gpa = gpa, .ctx = ctx, .land = land, .meshes = try gpa.alloc(u32, n), .frames = head[2], .models = head[1], .beings = try gpa.alloc(Being, count), .movers = try gpa.alloc(p.Mover, count), .reach = reach };
        var at: usize = 16 + n * 4;
        for (h.meshes, sizes) |*m, k| {
            try check(p.pyr_create_facet_mesh(ctx, @ptrCast(@alignCast(data.ptr + at)), k, m));
            at += k * @sizeOf(p.Facet);
        }
        const r = h.r.random();
        for (h.beings) |*b| {
            const x = eye[0] + (r.float(f32) * 2 - 1) * reach;
            const z = eye[2] + (r.float(f32) * 2 - 1) * reach;
            b.* = .{ .x = x, .y = 0, .z = z, .heading = r.float(f32) * std.math.tau, .turn = 0, .speed = 0.7 + r.float(f32), .phase = r.float(f32), .model = r.uintLessThan(u32, h.models), .ground = 0, .column = .{ @intFromFloat(@floor(x)), @intFromFloat(@floor(z)) } };
            b.ground = try land.ground(b.column);
            b.y = b.ground;
        }
        return h;
    }

    /// Übergibt alle für das nächste Bild und bewegt sie nebenher um `dt` Sekunden weiter; das
    /// Land darf sich solange nicht ändern, also vor Änderungen `wait`.
    pub fn step(h: *Herd, eye: [3]f32, dt: f32) !void {
        if (h.worker == null) try h.advance(eye, dt);
        try h.wait();
        try check(p.pyr_set_movers(h.ctx, h.movers.ptr, @intCast(h.movers.len)));
        h.worker = try std.Thread.spawn(.{}, run, .{ h, eye, dt });
    }
    pub fn wait(h: *Herd) !void {
        if (h.worker) |t| t.join();
        h.worker = null;
        if (h.failed) return error.OutOfMemory;
    }
    fn run(h: *Herd, eye: [3]f32, dt: f32) void {
        h.advance(eye, dt) catch {
            h.failed = true;
        };
    }
    fn advance(h: *Herd, eye: [3]f32, dt: f32) !void {
        const r = h.r.random();
        var turned: [2][wide]f32 = undefined;
        for (h.beings, h.movers, 0..) |*b, *m, i| {
            if (i % wide == 0) { // die Drehung für die nächsten auf einmal
                var heading: [wide]f32 = @splat(0);
                for (h.beings[i..@min(i + wide, h.beings.len)], heading[0..@min(wide, h.beings.len - i)]) |*q, *a| {
                    if (r.uintLessThan(u32, 256) == 0) q.turn = (r.float(f32) - 0.5) * 2;
                    q.heading += q.turn * dt;
                    a.* = q.heading;
                }
                turned = sincos(heading);
            }
            const s = turned[0][i % wide];
            const c = turned[1][i % wide];
            var x = b.x - s * b.speed * dt; // vorn ist -z
            var z = b.z - c * b.speed * dt;
            var far = false;
            for ([2]*f32{ &x, &z }, [2]f32{ eye[0], eye[2] }) |v, e| if (@abs(v.* - e) > h.reach) {
                v.* += if (v.* < e) 2 * h.reach else -2 * h.reach;
                if (@abs(v.* - e) > h.reach) v.* = e + (r.float(f32) * 2 - 1) * h.reach;
                far = true;
            };
            const q = [2]i32{ @intFromFloat(@floor(x)), @intFromFloat(@floor(z)) };
            if (q[0] != b.column[0] or q[1] != b.column[1]) {
                const g = try h.land.ground(q);
                if (!far and @abs(g - b.ground) > 1.5) { // Wand oder Abgrund: umkehren
                    b.heading += std.math.pi * (0.6 + 0.8 * r.float(f32));
                    x = b.x;
                    z = b.z;
                } else {
                    b.ground = g;
                    b.column = q;
                }
            }
            b.x = x;
            b.z = z;
            b.y = if (far) b.ground else b.y + (b.ground - b.y) * @min(1, dt * 12);
            b.phase = @mod(b.phase + b.speed * dt * 0.9, 1);
            const pose: u32 = @min(h.frames - 1, @as(u32, @intFromFloat(b.phase * @as(f32, @floatFromInt(h.frames)))));
            m.* = .{ .mesh = h.meshes[b.model * h.frames + pose], .id = @intCast(i), .transform = .{ c, 0, s, x, 0, 1, 0, b.y, -s, 0, c, z } };
        }
    }
};

const wide = 16;
/// Auf 1e-6 genau: auf ein Viertel des Kreises gebracht, dort die Reihe
fn sincos(a: [wide]f32) [2][wide]f32 {
    const V = @Vector(wide, f32);
    const I = @Vector(wide, i32);
    const x: V = a;
    const quarter = @round(x * @as(V, @splat(2.0 / std.math.pi)));
    // Pi/2 in zwei Teilen, damit beim Abziehen nichts verloren geht
    const y = x - quarter * @as(V, @splat(1.5703125)) - quarter * @as(V, @splat(4.83826794897e-4));
    const z = y * y;
    const s = y + y * z * (@as(V, @splat(-1.6666654611e-1)) + z * (@as(V, @splat(8.3321608736e-3)) + z * @as(V, @splat(-1.9515295891e-4))));
    const c = @as(V, @splat(1)) - z * @as(V, @splat(0.5)) + z * z * (@as(V, @splat(4.166664568298827e-2)) + z * (@as(V, @splat(-1.388731625493765e-3)) + z * @as(V, @splat(2.443315711809948e-5))));
    const q: I = @intFromFloat(quarter);
    const swap = q & @as(I, @splat(1)) != @as(I, @splat(0));
    const one: I = @splat(1);
    const minus_s = q & @as(I, @splat(2)) != @as(I, @splat(0));
    const minus_c = (q + one) & @as(I, @splat(2)) != @as(I, @splat(0));
    const u = @select(f32, swap, c, s);
    const v = @select(f32, swap, s, c);
    return .{ @select(f32, minus_s, -u, u), @select(f32, minus_c, -v, v) };
}

test "Sinus und Kosinus auf einmal" {
    var a: [wide]f32 = undefined;
    for (0..4000) |k| {
        for (&a, 0..) |*x, i| x.* = (@as(f32, @floatFromInt(k * wide + i)) - 32000) * 0.003;
        const got = sincos(a);
        for (a, got[0], got[1]) |x, s, c| {
            try std.testing.expectApproxEqAbs(@sin(x), s, 2e-6);
            try std.testing.expectApproxEqAbs(@cos(x), c, 2e-6);
        }
    }
}
