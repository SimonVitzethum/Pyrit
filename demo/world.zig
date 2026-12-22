//! Beispielwelt: Gelände aus 512x128x512 Zellen (1024 Chunks) mit Bäumen und
//! Häusern, eine Voxel-Skulptur abseits jedes Rasters und freie Dreiecksnetze.
//! Pyrit kennt nichts davon; für den Renderer sind es Voxel, Netze und Lichter.

const std = @import("std");
const p = @import("pyrit");
const Allocator = std.mem.Allocator;

pub const size = [3]i32{ 512, 128, 512 };
const nx = 512;
const ny = 128;
const nz = 512;
const sea = 42;

const grass = 1;
const dirt = 2;
const stone = 3;
const sand = 4;
const water = 5;
const log = 6;
const plank = 7;
const leaf = 8;
const snow = 9;
const cobble = 10;
const plant = 11;
const flower = 12;
const flame = 13;
const marble = 14;
const gold = 15;
const brick = 16;
const copper = 17;
const jade = 18;

pub const Block = enum(u8) { air, grass, dirt, stone, sand, water, log, plank, leaf0, leaf1, leaf2, snow, cobble, tall0, tall1, flower, torch, stair0, stair1, slab, brick, fence };
const block_count = @typeInfo(Block).@"enum".field_names.len;

pub fn check(r: c_int) !void {
    if (r == 0) return;
    std.debug.print("Pyrit: {s}\n", .{p.pyr_error()});
    return error.Pyrit;
}

fn hash(a: u32) u32 {
    var x = a;
    x ^= x >> 16;
    x *%= 0x7feb352d;
    x ^= x >> 15;
    x *%= 0x846ca68b;
    return x ^ x >> 16;
}
fn h3(x: i32, y: i32, z: i32) u32 {
    const u = struct {
        fn f(a: i32) u32 {
            return @bitCast(a);
        }
    }.f;
    return hash(u(x) *% 73856093 ^ hash(u(y) *% 19349663 ^ hash(u(z) *% 83492791 +% 77)));
}
fn r3(x: i32, y: i32, z: i32) f32 {
    return @as(f32, @floatFromInt(h3(x, y, z) >> 8)) / 16777216;
}
fn noise(x: f32, z: f32, s: i32) f32 {
    const i: i32 = @intFromFloat(@floor(x));
    const j: i32 = @intFromFloat(@floor(z));
    var f = x - @floor(x);
    var g = z - @floor(z);
    f = f * f * (3 - 2 * f);
    g = g * g * (3 - 2 * g);
    return (r3(i, s, j) * (1 - f) + r3(i + 1, s, j) * f) * (1 - g) + (r3(i, s, j + 1) * (1 - f) + r3(i + 1, s, j + 1) * f) * g;
}
fn float(x: anytype) f32 {
    return @floatFromInt(x);
}

/// Jeder Stoff hat vier Farbtöne: Material 4 * Stoff + 0..3
fn tone(m: u32, x: i32, y: i32, z: i32) u8 {
    return @intCast(m * 4 + (h3(x, y, z) & 3));
}

fn blockVoxel(b: Block, x: i32, y: i32, z: i32) u8 {
    const r = (x - 8) * (x - 8) + (z - 8) * (z - 8);
    const bricks = @divFloor(y, 4);
    switch (b) {
        .air => return 0,
        .grass => return if (y >= 13 - @as(i32, @intCast(h3(x, 1, z) % 3))) tone(grass, x, y, z) else tone(dirt, x, y, z),
        .dirt => return tone(dirt, x, y, z),
        .stone => return tone(stone, @divFloor(x, 3), @divFloor(y, 2), @divFloor(z, 3)),
        .sand => return tone(sand, x, y, z),
        .water => return water * 4,
        .log => return if (r > 0) @intCast(log * 4 + @mod(@divFloor((x + z) * 5, 2) + (y >> 3), 4)) else log * 4,
        .plank => return if (@mod(y, 4) == 0) plank * 4 else @intCast(plank * 4 + 1 + h3(@divFloor(x, 5), bricks, @divFloor(z, 5)) % 3),
        .leaf0, .leaf1, .leaf2 => {
            const t: i32 = @backingInt(b);
            return if (h3((x >> 2) + t * 9, y >> 2, z >> 2) % 100 < 26) 0 else tone(leaf, x >> 1, (y >> 1) + t, z >> 1);
        },
        .snow => return tone(snow, x, y, z),
        .cobble => return tone(cobble, (x + bricks) >> 2, bricks, (z + @divFloor(y, 3)) >> 2),
        .tall0, .tall1 => {
            const t: i32 = @backingInt(b);
            return if (h3(x, t, z) % 100 < 9 and y < 5 + @as(i32, @intCast(h3(x, t + 5, z) % 10))) tone(plant, x, @divFloor(y, 3), z) else 0;
        },
        .flower => return if (y < 8) (if (x == 8 and z == 8) plant * 4 + 1 else 0) else if (r + (y - 9) * (y - 9) * 2 < 7) tone(flower, x, y, z) else 0,
        .torch => return if (x < 7 or x > 8 or z < 7 or z > 8) 0 else if (y < 9) log * 4 + 1 else if (y < 11) flame * 4 + 3 else 0,
        .stair0, .stair1 => return if (y < 8 or (x >= 8) == (b == .stair0)) tone(brick, (x + bricks * 4) >> 3, bricks, z >> 3) else 0,
        .slab => return if (y < 8) tone(plank, x >> 2, y, z) else 0,
        .brick => return if (@mod(y, 4) == 0) stone * 4 + 3 else tone(brick, (x + z + bricks * 4) >> 3, bricks, 0),
        .fence => return if ((x > 5 and x < 10 and z > 5 and z < 10) or (((y > 11 and y < 14) or (y > 5 and y < 8)) and z > 6 and z < 9)) tone(log, x, y, z) else 0,
    }
}

const center = [3]f32{ 256.37, 86.21, 256.83 };
const radius = 17;

/// Gyroid in einer Kugel mit goldenem Kern
fn sculpture(x: f32, y: f32, z: f32) u8 {
    const d = [3]f32{ x - center[0], y - center[1], z - center[2] };
    const r = @sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (r > radius - 0.5) return 0;
    if (r < 4) return tone(gold, @intFromFloat(x * 16), @intFromFloat(y * 16), @intFromFloat(z * 16));
    const g = @sin(d[0] * 0.8) * @cos(d[1] * 0.8) + @sin(d[1] * 0.8) * @cos(d[2] * 0.8) + @sin(d[2] * 0.8) * @cos(d[0] * 0.8);
    return if (@abs(g) < 0.28 and r > 9) tone(marble, @intFromFloat(x * 4), @intFromFloat(y * 4), @intFromFloat(z * 4)) else 0;
}

pub const World = struct {
    gpa: Allocator,
    ctx: *p.Context,
    top: []i32,
    lights: std.ArrayList(p.Light) = .empty,
    handles: [block_count]u32 = @splat(0),

    pub fn build(gpa: Allocator, ctx: *p.Context) !World {
        var w = World{ .gpa = gpa, .ctx = ctx, .top = try gpa.alloc(i32, nx * nz) };
        errdefer w.deinit();
        try materials(ctx);
        for (&w.handles, 0..) |*h, b| {
            var v: [4096]u8 = undefined;
            for (&v, 0..) |*x, i| x.* = blockVoxel(@fromBackingInt(@intCast(b)), @intCast(i & 15), @intCast(i >> 4 & 15), @intCast(i >> 8));
            try check(p.pyr_create_cell(ctx, &v, h));
        }
        {
            const blocks = try gpa.alloc(Block, nx * ny * nz);
            defer gpa.free(blocks);
            @memset(blocks, .air);
            var t = Terrain{ .w = &w, .blocks = blocks };
            try t.generate();
            // Scheiben statt eines Felds für alles: 4 statt 134 MB
            const slab = try gpa.alloc(u32, nx * ny * 16);
            defer gpa.free(slab);
            var z: i32 = 0;
            while (z < nz) : (z += 16) {
                for (slab, blocks[@as(usize, @intCast(z)) * nx * ny ..][0..slab.len]) |*s, b| s.* = w.handles[@backingInt(b)];
                try check(p.pyr_set_cells(ctx, &.{ 0, 0, z }, &.{ nx, ny, 16 }, slab.ptr));
            }
        }
        try w.placeSculpture();
        try w.placeMeshes();
        try check(p.pyr_set_lights(ctx, w.lights.items.ptr, @intCast(w.lights.items.len)));
        return w;
    }

    pub fn deinit(w: *World) void {
        w.gpa.free(w.top);
        w.lights.deinit(w.gpa);
    }

    pub fn height(w: *const World, x: i32, z: i32) i32 {
        if (x < 0 or z < 0 or x >= nx or z >= nz) return sea;
        return @max(sea, w.top[@intCast(x + nx * z)]);
    }

    fn placeSculpture(w: *World) !void {
        var v: [4096]u8 = undefined;
        const lo = [3]i32{ @as(i32, @intFromFloat(center[0])) - radius - 1, @as(i32, @intFromFloat(center[1])) - radius - 1, @as(i32, @intFromFloat(center[2])) - radius - 1 };
        for (0..2 * radius + 3) |c| for (0..2 * radius + 3) |b| for (0..2 * radius + 3) |a| {
            const o = [3]i32{ lo[0] + @as(i32, @intCast(a)), lo[1] + @as(i32, @intCast(b)), lo[2] + @as(i32, @intCast(c)) };
            var any: u8 = 0;
            for (&v, 0..) |*x, i| {
                x.* = sculpture(float(o[0]) + (float(i & 15) + 0.5) / 16, float(o[1]) + (float(i >> 4 & 15) + 0.5) / 16, float(o[2]) + (float(i >> 8) + 0.5) / 16);
                any |= x.*;
            }
            if (any == 0) continue;
            var h: u32 = 0;
            try check(p.pyr_create_cell(w.ctx, &v, &h));
            try check(p.pyr_set_cells(w.ctx, &o, &.{ 1, 1, 1 }, @ptrCast(&h)));
        };
    }

    fn placeMeshes(w: *World) !void {
        var id: u32 = 0;
        try w.instance(try w.surface(knot, .{ 2, 3 }, 1200, 96, copper * 4), 3.2, .{ 300, 96, 300 }, &id);
        try w.instance(try w.surface(knot, .{ 3, 5 }, 1200, 96, jade * 4), 2.8, .{ 196, 90, 310 }, &id);
        for (0..8) |i| {
            const s: i32 = @intCast(i);
            const m: u32 = if (s & 1 != 0) stone else if (s & 2 != 0) jade else copper;
            const mesh = try w.surface(blob, .{ 0.05 + 0.02 * float(s), 0 }, 96, 48, @intCast(m * 4 + (i & 3)));
            for (0..180) |k| {
                const j: i32 = @intCast(k);
                const x: i32 = @intCast(h3(j, s, 61) % nx);
                const z: i32 = @intCast(h3(j, s, 62) % nz);
                const r = 0.4 + 1.6 * r3(j, s, 63);
                try w.instance(mesh, r, .{ float(x) + 0.37, float(w.top[@intCast(x + nx * z)]) + 0.6 + r * 0.4, float(z) + 0.61 }, &id);
            }
        }
    }

    fn instance(w: *World, mesh: u32, s: f32, o: [3]f32, id: *u32) !void {
        try check(p.pyr_add_instance(w.ctx, mesh, &.{ s, 0, 0, o[0], 0, s, 0, o[1], 0, 0, s, o[2] }, id));
    }

    fn surface(w: *World, f: *const fn (f32, f32, [2]f32) V3, q: [2]f32, nu: u32, nv: u32, material: u8) !u32 {
        const pos = try w.gpa.alloc([3]f32, (nu + 1) * (nv + 1));
        defer w.gpa.free(pos);
        const index = try w.gpa.alloc([6]u32, nu * nv);
        defer w.gpa.free(index);
        const mats = try w.gpa.alloc(u8, nu * nv * 2);
        defer w.gpa.free(mats);
        @memset(mats, material);
        for (pos, 0..) |*x, i| x.* = f(float(i % (nu + 1)) / float(nu), float(i / (nu + 1)) / float(nv), q);
        for (index, 0..) |*x, i| {
            const a: u32 = @intCast(i / nu * (nu + 1) + i % nu);
            x.* = .{ a, a + 1, a + nu + 2, a, a + nu + 2, a + nu + 1 };
        }
        var mesh: u32 = 0;
        try check(p.pyr_create_mesh(w.ctx, pos.ptr, @intCast(pos.len), @ptrCast(index.ptr), @intCast(mats.len), mats.ptr, &mesh));
        return mesh;
    }

    /// Ändert einen Block; Lichter ohne Flamme erlöschen.
    pub fn setBlock(w: *World, at: [3]i32, b: Block) !void {
        try check(p.pyr_set_cells(w.ctx, &at, &.{ 1, 1, 1 }, @ptrCast(&w.handles[@backingInt(b)])));
        try w.updateLights();
    }

    /// Schneidet eine Kugel aus einzelnen Voxeln heraus, quer durch alle Blöcke.
    pub fn blast(w: *World, at: [3]i32, r: i32) !void {
        var list: std.ArrayList(p.Voxel) = .empty;
        defer list.deinit(w.gpa);
        const n: usize = @intCast(2 * r + 1);
        for (0..n) |k| for (0..n) |j| for (0..n) |i| {
            const d = [3]i32{ @as(i32, @intCast(i)) - r, @as(i32, @intCast(j)) - r, @as(i32, @intCast(k)) - r };
            if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > r * r) continue;
            const v = [3]i32{ at[0] + d[0], at[1] + d[1], at[2] + d[2] };
            const inside = for (v, size) |a, s| {
                if (a < 0 or a >= s * 16) break false;
            } else true;
            if (inside) try list.append(w.gpa, .{ .x = v[0], .y = v[1], .z = v[2], .material = 0 });
        };
        try check(p.pyr_set_voxels(w.ctx, list.items.ptr, list.items.len));
        try w.updateLights();
    }

    fn updateLights(w: *World) !void {
        const before = w.lights.items.len;
        var i: usize = 0;
        while (i < w.lights.items.len) {
            const o = w.lights.items[i].position;
            var m: u32 = 0;
            try check(p.pyr_get_voxel(w.ctx, @intFromFloat(o[0] * 16), @intFromFloat((o[1] - 0.2) * 16), @intFromFloat(o[2] * 16), &m));
            if (m == 0) _ = w.lights.swapRemove(i) else i += 1;
        }
        if (before != w.lights.items.len) try check(p.pyr_set_lights(w.ctx, w.lights.items.ptr, @intCast(w.lights.items.len)));
    }
};

fn materials(ctx: *p.Context) !void {
    const M = struct { u32, [3]f32, f32 };
    const list = [_]M{
        .{ grass, .{ 0.23, 0.42, 0.10 }, 0.22 }, .{ dirt, .{ 0.33, 0.21, 0.13 }, 0.2 },   .{ stone, .{ 0.36, 0.36, 0.37 }, 0.14 },
        .{ sand, .{ 0.72, 0.64, 0.43 }, 0.08 },  .{ log, .{ 0.27, 0.19, 0.11 }, 0.3 },    .{ plank, .{ 0.55, 0.40, 0.22 }, 0.22 },
        .{ leaf, .{ 0.13, 0.31, 0.07 }, 0.35 },  .{ snow, .{ 0.86, 0.88, 0.92 }, 0.04 },  .{ cobble, .{ 0.32, 0.32, 0.32 }, 0.35 },
        .{ plant, .{ 0.25, 0.50, 0.12 }, 0.25 }, .{ flower, .{ 0.75, 0.16, 0.13 }, 0.3 }, .{ marble, .{ 0.80, 0.77, 0.74 }, 0.05 },
        .{ gold, .{ 0.85, 0.58, 0.18 }, 0.08 },  .{ brick, .{ 0.48, 0.20, 0.15 }, 0.18 }, .{ copper, .{ 0.78, 0.40, 0.26 }, 0 },
        .{ jade, .{ 0.22, 0.60, 0.42 }, 0 },
    };
    for (list) |m| for (0..4) |s| {
        const f = 1 + m[2] * (float(s) - 1.5) / 1.5;
        try check(p.pyr_set_material(ctx, @intCast(m[0] * 4 + s), &.{ .color = .{ m[1][0] * f, m[1][1] * f, m[1][2] * f } }));
    };
    try check(p.pyr_set_material(ctx, water * 4, &.{ .color = .{ 0.02, 0.075, 0.10 }, .kind = 1 }));
    try check(p.pyr_set_material(ctx, flame * 4 + 3, &.{ .color = .{ 1, 0.62, 0.22 }, .emission = 9 }));
    try check(p.pyr_set_sun(ctx, &.{ -0.62, 0.42, 0.48 }, &.{ 3.6, 2.9, 2.0 }));
}

const Terrain = struct {
    w: *World,
    blocks: []Block,

    fn at(x: i32, y: i32, z: i32) ?usize {
        if (x < 0 or y < 0 or z < 0 or x >= nx or y >= ny or z >= nz) return null;
        return @intCast(x + nx * (y + ny * z));
    }
    fn put(t: *Terrain, x: i32, y: i32, z: i32, b: Block) void {
        if (at(x, y, z)) |i| t.blocks[i] = b;
    }
    fn get(t: *const Terrain, x: i32, y: i32, z: i32) Block {
        return if (at(x, y, z)) |i| t.blocks[i] else .air;
    }
    fn torch(t: *Terrain, x: i32, y: i32, z: i32) !void {
        switch (t.get(x, y, z)) {
            .air, .tall0, .tall1, .flower => {},
            else => return,
        }
        t.put(x, y, z, .torch);
        try t.w.lights.append(t.w.gpa, .{ .position = .{ float(x) + 0.5, float(y) + 0.80, float(z) + 0.5 }, .intensity = 9, .color = .{ 1, 0.58, 0.24 } });
    }

    fn altitude(x: i32, z: i32) i32 {
        var a: f32 = 0;
        var f: f32 = 1.0 / 160.0;
        var amp: f32 = 1;
        for (0..5) |i| {
            a += amp * (noise(float(x) * f + 31, float(z) * f + 7, @intCast(i)) - 0.5);
            f *= 2.1;
            amp *= 0.5;
        }
        const m = noise(float(x) / 210 + 3, float(z) / 210 + 9, 55);
        return std.math.clamp(@as(i32, @intFromFloat(46 + a * (28 + 70 * m * m))), 8, 104);
    }

    fn generate(t: *Terrain) !void {
        const top = t.w.top;
        for (0..nz) |zu| for (0..nx) |xu| {
            const x: i32 = @intCast(xu);
            const z: i32 = @intCast(zu);
            const h = altitude(x, z);
            top[xu + nx * zu] = h;
            var y: i32 = 0;
            while (y <= h) : (y += 1) t.put(x, y, z, if (y < h - 3) .stone else if (h <= sea + 1) .sand else if (y < h) .dirt else if (h > 84) .snow else if (h > 76) .stone else .grass);
            while (y <= sea) : (y += 1) t.put(x, y, z, .water);
            const r = h3(x, 900, z) % 1000;
            if (h > sea + 1 and h <= 76) {
                if (r < 130) t.put(x, h + 1, z, if (r & 1 != 0) .tall0 else .tall1) else if (r < 150) t.put(x, h + 1, z, .flower);
            }
        };
        for (4..nz - 4) |zu| for (4..nx - 4) |xu| t.tree(@intCast(xu), @intCast(zu), top[xu + nx * zu]);
        for (0..260) |i| try t.house(@intCast(i));
        for (0..700) |i| {
            const x = h3(@intCast(i), 7, 1) % nx;
            const z = h3(@intCast(i), 8, 1) % nz;
            const h = top[x + nx * z];
            if (h > sea + 1) try t.torch(@intCast(x), h + 1, @intCast(z));
        }
    }

    fn tree(t: *Terrain, x: i32, z: i32, h: i32) void {
        if (h <= sea + 1 or h > 74) return;
        const dense = noise(float(x) / 40, float(z) / 40, 77) > 0.55;
        if (h3(x, 901, z) % 1000 >= @as(u32, if (dense) 22 else 3)) return;
        const tall: i32 = @intCast(4 + h3(x, 902, z) % 4);
        var y = tall - 2;
        while (y <= tall + 2) : (y += 1) {
            const r: i32 = if (y < tall + 1) 2 else 1;
            var a = -r;
            while (a <= r) : (a += 1) {
                var b = -r;
                while (b <= r) : (b += 1) {
                    if (@abs(a) == r and @abs(b) == r and h3(x + a, y, z + b) & 1 != 0) continue;
                    if (t.get(x + a, h + y, z + b) == .air) t.put(x + a, h + y, z + b, @fromBackingInt(@intCast(@backingInt(Block.leaf0) + h3(x + a, y + h, z + b) % 3)));
                }
            }
        }
        y = 1;
        while (y <= tall) : (y += 1) t.put(x, h + y, z, .log);
    }

    fn house(t: *Terrain, i: i32) !void {
        const x: i32 = @intCast(12 + h3(i, 1, 5) % (nx - 24));
        const z: i32 = @intCast(12 + h3(i, 2, 5) % (nz - 24));
        const h = t.w.top[@intCast(x + 3 + nx * (z + 3))];
        if (h <= sea + 1 or h > 74) return;
        for (0..8) |b| for (0..8) |a| {
            const other = t.w.top[@as(usize, @intCast(x + nx * z)) + a + nx * b];
            if (@abs(other - h) >= 3) return;
        };
        for (0..10) |a| for (0..8) |b| for (1..13) |y| t.put(x - 1 + @as(i32, @intCast(a)), h + @as(i32, @intCast(y)), z + @as(i32, @intCast(b)), .air);
        for (0..8) |a| for (0..8) |b| {
            const px = x + @as(i32, @intCast(a));
            const pz = z + @as(i32, @intCast(b));
            var y = h - 3;
            while (y <= h) : (y += 1) t.put(px, y, pz, .cobble);
            const ea = a == 0 or a == 7;
            const eb = b == 0 or b == 7;
            if (!ea and !eb) continue;
            for (1..5) |k| {
                const window = (k == 2 or k == 3) and (a == 3 or a == 4 or b == 3 or b == 4);
                const door = b == 0 and a == 2 and k < 3;
                if (!window and !door) t.put(px, h + @as(i32, @intCast(k)), pz, if (ea and eb) .log else if (k == 1) .cobble else .plank);
            }
        };
        for (0..5) |ku| for (0..8) |b| {
            const k: i32 = @intCast(ku);
            const pz = z + @as(i32, @intCast(b));
            t.put(x - 1 + k, h + 5 + k, pz, .stair0);
            t.put(x + 8 - k, h + 5 + k, pz, .stair1);
            if (b == 0 or b == 7) {
                var a = x + k;
                while (a < x + 8 - k) : (a += 1) t.put(a, h + 5 + k, pz, .brick);
            }
        };
        try t.torch(x + 3, h + 1, z + 4);
        try t.torch(x + 1, h + 1, z - 1);
        try t.torch(x + 6, h + 1, z + 8);
        for (0..8) |a| if (t.get(x + @as(i32, @intCast(a)), h + 1, z + 10) == .air) t.put(x + @as(i32, @intCast(a)), h + 1, z + 10, .fence);
    }
};

// ---------------------------------------------------------------- Flächen

const V3 = @Vector(3, f32);
fn scale(a: V3, s: f32) V3 {
    return a * @as(V3, @splat(s));
}
fn norm(a: V3) V3 {
    return scale(a, 1 / @sqrt(@reduce(.Add, a * a) + 1e-30));
}
fn cross(a: V3, b: V3) V3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
fn torus(a: f32, q: [2]f32) V3 {
    const r = 2 + @cos(q[1] * a);
    return .{ r * @cos(q[0] * a), -@sin(q[1] * a), r * @sin(q[0] * a) };
}
fn knot(u: f32, v: f32, q: [2]f32) V3 {
    const a = u * std.math.tau;
    const t = v * std.math.tau;
    const c = torus(a, q);
    const d = torus(a + 1e-2, q);
    const tangent = norm(d - c);
    const n = norm(cross(tangent, d + c));
    const b = cross(n, tangent);
    const r = 0.42 * (1 + 0.12 * @sin(9 * t + 40 * a));
    return c + scale(scale(n, @cos(t)) + scale(b, @sin(t)), r);
}
fn blob(u: f32, v: f32, q: [2]f32) V3 {
    const a = u * std.math.tau;
    const b = (v * 0.998 + 0.001) * std.math.pi;
    const r = 1 + q[0] * @sin(12 * a) * @sin(11 * b);
    return .{ r * @sin(b) * @cos(a), r * @cos(b), r * @sin(b) * @sin(a) };
}
