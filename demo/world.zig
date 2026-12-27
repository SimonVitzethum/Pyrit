//! Landschaft der Demo: 512x128x512 Zellen, 1024 Chunks. Gelände, Bäume, Felsen
//! und Häuser sind aus Voxeln von 1/16 Einheit geformt; Zellen mit gleichem Inhalt
//! teilt Pyrit selbst. Dazu freie Dreiecksnetze. Für den Renderer ist alles nur
//! Voxel, Netz oder Licht.

const landm = @import("land.zig");
const std = @import("std");
const p = @import("pyrit");
const sky = @import("sky.zig");
const exporter = @import("export.zig");
const Allocator = std.mem.Allocator;

pub const size = [3]i32{ nx, ny, nz };
const nx: comptime_int = @import("options").world; // Vielfaches von 32, zwischen 512 und 1024
const ny = 128;
const nz = nx;
const share = nx * nz / (512 * 512); // Fläche gegenüber der üblichen Welt
const sea = 42;
pub var sun_direction: [3]f32 = [3]f32{ -0.665, 0.44, 0.60 };
pub const wake = [3]f32{ 256, sea, 190 };

/// Stoffe; jeder hat vier Farbtöne: Material 4 * Stoff + 0..3
const Stuff = enum(u8) { air, grass, grass_dry, dirt, stone, stone_dark, sand, snow, water, bark, birch, leaf, leaf_light, blossom, needle, flower_red, flower_yellow, flower_blue, plaster, timber, tile, brick, plank, glow, marble, gold, copper, jade, lamp, moss, autumn };

pub fn check(r: c_int) !void {
    if (r == 0) return;
    std.debug.print("Pyrit: {s}\n", .{p.pyr_error()});
    return error.Pyrit;
}

// ---------------------------------------------------------------- Zufall

fn hash(a: u32) u32 {
    var x = a;
    x ^= x >> 16;
    x *%= 0x7feb352d;
    x ^= x >> 15;
    x *%= 0x846ca68b;
    return x ^ x >> 16;
}
fn h3(x: i32, y: i32, z: i32) u32 {
    const a: u32 = @bitCast(x);
    const b: u32 = @bitCast(y);
    const c: u32 = @bitCast(z);
    return hash(a *% 73856093 ^ hash(b *% 19349663 ^ hash(c *% 83492791 +% 77)));
}
fn r3(x: i32, y: i32, z: i32) f32 {
    return @as(f32, @floatFromInt(h3(x, y, z) >> 8)) / 16777216;
}
fn noise(x: f32, z: f32, s: i32) f32 {
    const i: i32 = @intFromFloat(@floor(x));
    const j: i32 = @intFromFloat(@floor(z));
    const a = x - @floor(x);
    const b = z - @floor(z);
    const f = a * a * a * (a * (a * 6 - 15) + 10);
    const g = b * b * b * (b * (b * 6 - 15) + 10);
    return (r3(i, s, j) * (1 - f) + r3(i + 1, s, j) * f) * (1 - g) + (r3(i, s, j + 1) * (1 - f) + r3(i + 1, s, j + 1) * f) * g;
}
fn fbm(x: f32, z: f32, octaves: i32, seed: i32) f32 {
    var sum: f32 = 0;
    var amp: f32 = 0.5;
    var f: f32 = 1;
    var o: i32 = 0;
    while (o < octaves) : (o += 1) {
        sum += amp * noise(x * f + 17.3 * float(o), z * f - 9.1 * float(o), seed + o);
        amp *= 0.5;
        f *= 2.03;
    }
    return sum;
}
fn float(x: anytype) f32 {
    return @floatFromInt(x);
}
fn int(x: f32) i32 {
    return @intFromFloat(@floor(x));
}
fn smooth(a: f32, b: f32, x: f32) f32 {
    const t = std.math.clamp((x - a) / (b - a), 0, 1);
    return t * t * (3 - 2 * t);
}
fn tone(s: Stuff, x: i32, y: i32, z: i32) u16 {
    return @intCast(@as(u32, @backingInt(s)) * 4 + (h3(x, y, z) & 3));
}
/// Farbe eines Voxels, für den Export
pub fn colorOf(m: u16) [3]f32 {
    for (palette) |r| if (@backingInt(r[0]) == m >> 2) {
        const f = 1 + r[2] * (float(m & 3) - 1.5) / 1.5;
        return .{ r[1][0] * f, r[1][1] * f, r[1][2] * f };
    };
    return switch (@as(Stuff, @fromBackingInt(@intCast(m >> 2)))) {
        .gold => .{ 0.95, 0.66, 0.27 },
        .water => .{ 0.02, 0.10, 0.12 },
        else => .{ 1, 0.6, 0.3 },
    };
}
pub fn isWater(m: u16) bool {
    return m >> 2 == @backingInt(Stuff.water);
}
fn flat(s: Stuff, t: u32) u16 {
    return @intCast(@as(u32, @backingInt(s)) * 4 + t);
}

const Voxels = [4096]u16;
fn index(x: usize, y: usize, z: usize) usize {
    return x + 16 * (y + 16 * z);
}

// ---------------------------------------------------------------- Vorlagen

/// Voxelmodell in Zellen, Ursprung bei (0, 0, 0), darf ins Negative reichen.
const Model = struct {
    const Part = struct { voxels: Voxels = @splat(0), trunk: bool = false, id: u32 = 0 };
    cells: std.AutoHashMapUnmanaged([3]i32, *Part) = .empty,
    lights: [4][3]f32 = undefined,
    light_count: usize = 0,

    fn put(m: *Model, a: Allocator, x: i32, y: i32, z: i32, v: u16, over: bool, trunk: bool) !void {
        const e = try m.cells.getOrPut(a, .{ x >> 4, y >> 4, z >> 4 });
        if (!e.found_existing) {
            e.value_ptr.* = try a.create(Part);
            e.value_ptr.*.* = .{};
        }
        const c = e.value_ptr.*;
        const at = &c.voxels[index(@intCast(x & 15), @intCast(y & 15), @intCast(z & 15))];
        if (over or at.* == 0) at.* = v;
        c.trunk = c.trunk or trunk and y < 32; // nur unten mit dem Gelände verschmelzen
    }

    fn capsule(m: *Model, a: Allocator, from: V3, to: V3, r0: f32, r1: f32, s: Stuff) !void {
        const r = @max(r0, r1) + 1;
        const lo = @min(from, to) - splat(r);
        const hi = @max(from, to) + splat(r);
        const d = to - from;
        const l2 = @max(dot(d, d), 1e-3);
        var z = int(lo[2]);
        while (z <= int(hi[2])) : (z += 1) {
            var y = int(lo[1]);
            while (y <= int(hi[1])) : (y += 1) {
                var x = int(lo[0]);
                while (x <= int(hi[0])) : (x += 1) {
                    const q = V3{ float(x) + 0.5, float(y) + 0.5, float(z) + 0.5 };
                    const t = std.math.clamp(dot(q - from, d) / l2, 0, 1);
                    const e = q - from - d * splat(t);
                    const angle = std.math.atan2(e[2], e[0]);
                    const rr = (r0 + (r1 - r0) * t) * (1 + 0.10 * @sin(angle * 5 + float(y) * 0.12));
                    if (dot(e, e) > rr * rr) continue;
                    const c = if (s == .birch and h3(x >> 1, y >> 1, z >> 1) % 9 == 0) flat(.stone_dark, 0) else flat(s, (h3(int(angle * 4), y >> 3, 5) & 3));
                    try m.put(a, x, y, z, c, true, true);
                }
            }
        }
    }

    /// Laubballen: lockere Hülle aus kleinen Blattgruppen, innen hohl
    fn foliage(m: *Model, a: Allocator, c: V3, r: V3, s: Stuff, light: Stuff, dense: f32) !void {
        var z = int(c[2] - r[2]) >> 1;
        while (z <= int(c[2] + r[2]) >> 1) : (z += 1) {
            var y = int(c[1] - r[1]) >> 1;
            while (y <= int(c[1] + r[1]) >> 1) : (y += 1) {
                var x = int(c[0] - r[0]) >> 1;
                while (x <= int(c[0] + r[0]) >> 1) : (x += 1) {
                    const q = (V3{ float(x * 2) + 1, float(y * 2) + 1, float(z * 2) + 1 } - c) / r;
                    const d = @sqrt(dot(q, q)) + 0.22 * (r3(x >> 2, y >> 2, z >> 2) - 0.5);
                    if (d > 1 or d < 0.62) continue;
                    if (r3(x, y, z) > dense * (1.25 - 0.55 * d)) continue;
                    // oben und außen heller
                    const bright = q[1] * 0.5 + 0.35 * r3(x >> 1, y >> 1, z >> 1) > 0.32;
                    const v = tone(if (bright) light else s, x, y, z);
                    for (0..8) |k| {
                        if (h3(x * 2 + @as(i32, @intCast(k & 1)), y * 2 + @as(i32, @intCast(k >> 1 & 1)), z * 2 + @as(i32, @intCast(k >> 2))) % 7 == 0) continue;
                        try m.put(a, x * 2 + @as(i32, @intCast(k & 1)), y * 2 + @as(i32, @intCast(k >> 1 & 1)), z * 2 + @as(i32, @intCast(k >> 2)), v, false, false);
                    }
                }
            }
        }
    }

    fn broadleaf(a: Allocator, seed: i32, kind: enum { oak, birch, cherry, autumn }) !Model {
        var m = Model{};
        const bark: Stuff = if (kind == .birch) .birch else .bark;
        const dark: Stuff = switch (kind) {
            .oak, .birch => .leaf,
            .cherry => .blossom,
            .autumn => .autumn,
        };
        const light: Stuff = switch (kind) {
            .oak, .birch => .leaf_light,
            else => dark,
        };
        const slim: f32 = if (kind == .birch) 0.7 else 1;
        const tall = (70 + 34 * r3(seed, 1, 0)) * (if (kind == .birch) @as(f32, 1.25) else 1);
        const lean = V3{ (r3(seed, 2, 0) - 0.5) * 16, 0, (r3(seed, 3, 0) - 0.5) * 16 };
        const base = V3{ 8, -26, 8 };
        const fork = V3{ 8, tall * 0.55, 8 } + lean * splat(0.5);
        const top = V3{ 8, tall, 8 } + lean;
        try m.capsule(a, base, .{ 8, 6, 8 }, 7.4 * slim, 5.2 * slim, bark);
        try m.capsule(a, .{ 8, 4, 8 }, fork, 5.4 * slim, 4.2 * slim, bark);
        try m.capsule(a, fork, top, 4.2 * slim, 2, bark);
        for (0..3) |i| { // Wurzelansätze
            const w = (float(i) + r3(seed, 9, @intCast(i))) * std.math.tau / 3;
            try m.capsule(a, .{ 8, 8, 8 }, .{ 8 + 6 * @cos(w), -7, 8 + 6 * @sin(w) }, 3 * slim, 1.4, bark);
        }
        const wide: f32 = if (kind == .birch) 0.72 else 1;
        const branches: usize = 6;
        for (0..branches) |i| {
            const k: i32 = @intCast(i);
            const w = (float(i) + 0.7 * r3(seed, 4, k)) * 2.4;
            const h = 0.48 + 0.42 * float(i) / branches;
            const from = V3{ 8, tall * h, 8 } + lean * splat(h * 0.9);
            const reach = (34 - 16 * float(i) / branches + 9 * r3(seed, 5, k)) * wide;
            const to = from + V3{ @cos(w) * reach, 13 + 12 * r3(seed, 6, k), @sin(w) * reach };
            try m.capsule(a, from, to, 2.8 * slim, 1.1, bark);
            const r = (17 + 7 * r3(seed, 7, k)) * wide;
            try m.foliage(a, to, .{ r, r * 0.78, r }, dark, light, 0.62);
        }
        const r = (23 + 5 * r3(seed, 8, 1)) * wide;
        try m.foliage(a, top + V3{ 0, 5, 0 }, .{ r, r * 0.85, r }, dark, light, 0.62);
        return m;
    }

    fn pine(a: Allocator, seed: i32) !Model {
        var m = Model{};
        const tall = 150 + 60 * r3(seed, 1, 3);
        try m.capsule(a, .{ 8, -26, 8 }, .{ 8, tall, 8 }, 6, 1, .bark);
        const rows = 9;
        for (0..rows) |i| { // Schichten hängender Zweige
            const f = float(i) / rows;
            const y = 30 + (tall - 26) * f;
            const r = 38 * (1 - f) + 7;
            const h: i32 = int(17 * (1 - f) + 9);
            var z: i32 = -int(r) >> 1;
            while (z <= int(r) >> 1) : (z += 1) {
                var x: i32 = -int(r) >> 1;
                while (x <= int(r) >> 1) : (x += 1) {
                    const d = @sqrt(float(x * x + z * z)) * 2 / r;
                    const w = std.math.atan2(float(z), float(x));
                    const edge = 0.80 + 0.20 * @sin(w * 9 + float(i) * 2.3);
                    if (d > edge) continue;
                    const drop = (1 - d) * float(h);
                    if (r3(x + @as(i32, @intCast(i)) * 31, 7, z) > 0.80) continue;
                    const yy = int(y + drop - 5 * d + 3 * r3(x, @intCast(i), z)) >> 1;
                    for (0..2) |t| {
                        const v = if (d > edge - 0.18) flat(.needle, 3) else tone(.needle, x >> 1, yy, z >> 1);
                        for (0..8) |k| {
                            if (h3(x * 2 + @as(i32, @intCast(k & 1)), yy * 2 + @as(i32, @intCast(k >> 1 & 1)), z * 2 + @as(i32, @intCast(k >> 2))) % 6 == 0) continue;
                            try m.put(a, 8 + x * 2 + @as(i32, @intCast(k & 1)), (yy - @as(i32, @intCast(t))) * 2 + @as(i32, @intCast(k >> 1 & 1)), 8 + z * 2 + @as(i32, @intCast(k >> 2)), v, false, false);
                        }
                    }
                }
            }
        }
        return m;
    }

    fn boulder(a: Allocator, seed: i32) !Model {
        var m = Model{};
        const r = V3{ 13 + 14 * r3(seed, 1, 9), 10 + 9 * r3(seed, 2, 9), 13 + 12 * r3(seed, 3, 9) };
        var z: i32 = -30;
        while (z <= 30) : (z += 1) {
            var y: i32 = -26;
            while (y <= 24) : (y += 1) {
                var x: i32 = -30;
                while (x <= 30) : (x += 1) {
                    const q = V3{ float(x), float(y), float(z) } / r;
                    const n = noise(float(x) * 0.11 + float(y) * 0.05, float(z) * 0.11 - float(y) * 0.07, seed) - 0.5;
                    if (dot(q, q) > 0.8 + 0.7 * n) continue;
                    const mossy = y > 2 and noise(float(x) * 0.2, float(z) * 0.2, seed + 5) > 0.45 and dot(q, q) > 0.5 and q[1] > 0.45;
                    try m.put(a, 8 + x, y, 8 + z, if (mossy) tone(.moss, x, y, z) else tone(.stone, x >> 2, y >> 1, z >> 2), true, true);
                }
            }
        }
        return m;
    }

    fn lamp(a: Allocator) !Model {
        var m = Model{};
        var y: i32 = -20;
        while (y < 44) : (y += 1) for (0..8) |zi| for (0..8) |xi| {
            const x = @as(i32, @intCast(xi)) - 4;
            const z = @as(i32, @intCast(zi)) - 4;
            const e = @max(@abs(2 * x + 1), @abs(2 * z + 1));
            const v: u16 = if (y < 32) (if (e <= (if (y < 4) @as(u32, 5) else 3)) flat(.timber, 1) else 0) else if (y == 32 or y == 41) (if (e <= 7) flat(.timber, 0) else 0) else if (y > 41) (if (e <= 5) flat(.timber, 0) else 0) else if (e <= 3) flat(.lamp, 0) else if (@abs(2 * x + 1) == 7 and @abs(2 * z + 1) == 7) flat(.timber, 0) else 0;
            if (v != 0) try m.put(a, 8 + x, y, 8 + z, v, true, true);
        };
        m.lights[0] = .{ 0.5, 37.0 / 16.0, 0.5 };
        m.light_count = 1;
        return m;
    }

    const house_x = 176; // Maße in Voxeln, Giebel an den x-Enden
    const house_z = 128;

    /// Fachwerkhaus als Funktion des Orts; `kind` wählt Größe und Farben.
    fn houseVoxel(x: i32, y: i32, z: i32, kind: i32) u16 {
        const wall_top: i32 = if (kind == 1) 100 else 58;
        const lx = house_x;
        const lz = house_z;
        const inside = x >= 0 and x < lx and z >= 0 and z < lz;
        // Dach: Satteldach mit Überstand, Ziegelreihen als Stufen
        const mid = lz / 2;
        const off = @as(i32, @intCast(@abs(2 * z + 1 - 2 * mid))); // 1..: doppelter Abstand zum First
        const row = @divFloor(off, 12);
        const roof = wall_top + mid + 8 - @divFloor(off, 2) + (if (@mod(off, 12) > 7) @as(i32, 1) else 0);
        const over = x >= -9 and x < lx + 9 and off < lz + 18;
        // Schornstein
        if (x >= 34 and x < 50 and z >= 34 and z < 50 and y > 0 and y < wall_top + mid + 22) {
            const rim = y >= wall_top + mid + 18;
            if (x >= 38 and x < 46 and z >= 38 and z < 46 and y > wall_top + mid + 10) return 0;
            return if (rim) tone(.stone_dark, x >> 2, y >> 2, z >> 2) else if (@mod(y, 5) == 0) flat(.stone, 3) else tone(.brick, (x + z + @divFloor(y, 5) * 5) >> 3, @divFloor(y, 5), 1);
        }
        if (over and y <= roof and y > roof - 6) {
            if (y <= roof - 4) return flat(.timber, 1);
            if (x < -6 or x >= lx + 6) return flat(.timber, 0);
            return tone(.tile, @divFloor(x + @mod(row, 2) * 5, 9), row, 3);
        }
        if (over and y == roof + 1 and off < 6) return flat(.tile, 0);
        if (!inside or y > roof - 6) return lampAtDoor(x, y, z);
        if (y < 9) { // Sockel; nach unten im Boden versenkt
            const course = @divFloor(y, 5);
            return if (@mod(y, 5) == 0 or @mod(x + z + course * 4, 9) == 0) flat(.stone_dark, 1) else tone(.stone, @divFloor(x + z + course * 4, 9), course, 2);
        }
        const depth = @min(@min(x, lx - 1 - x), @min(z, lz - 1 - z));
        if (depth >= 6) return if (y < 11) tone(.plank, x >> 3, 0, z >> 5) else 0;
        const gable = x < 6 or x >= lx - 6;
        const u = if (gable) z else x; // entlang der Wand
        const len: i32 = if (gable) lz else lx;
        const level = @mod(y - 9, 49);
        // Tür vorn
        if (!gable and z < 6 and u >= 78 and u < 98 and y < 46) {
            if (u < 80 or u >= 96 or y >= 44) return if (depth <= 2) flat(.timber, 0) else 0;
            return if (depth == 2 or depth == 3) (if (u == 93 and y == 26) flat(.gold, 0) else tone(.plank, u >> 2, 9, 1)) else 0;
        }
        // Fenster
        const slot = @mod(u - 8, 40);
        const in_window = slot >= 11 and slot < 29 and level >= 16 and level < 38 and u > 10 and u < len - 10 and y < wall_top + 34 and !(gable and y > wall_top and (u < 40 or u > len - 40));
        if (in_window) {
            const frame = slot == 11 or slot == 28 or level == 16 or level == 37;
            if (frame) return if (depth <= 3) flat(.timber, 0) else 0;
            if (slot == 19 or slot == 20 or level == 27) return if (depth == 2) flat(.timber, 0) else if (depth == 3) flat(.glow, 1) else 0;
            return if (depth == 3) flat(.glow, h3(@divFloor(u, 40), @divFloor(y, 49), kind) & 1) else 0;
        }
        // Balken
        const post = u < 7 or u >= len - 7 or @mod(u, 44) < 5;
        const beam = level < 5 or y >= wall_top - 4 and y < wall_top + 1;
        const cell_u = @mod(u, 44);
        const brace = !gable and @abs(cell_u - level) < 3 and level < 40 and (h3(@divFloor(u, 44), @divFloor(y, 49), 8) & 1 == 0) and !(slot >= 9 and slot < 31 and level >= 14 and level < 40);
        if (post or beam or brace) return if (depth <= 5) tone(.timber, u >> 1, y >> 4, 7) else 0;
        return if (depth >= 1) tone(.plaster, x >> 2, y >> 2, z >> 2) else 0;
    }
    fn lampAtDoor(x: i32, y: i32, z: i32) u16 {
        if (x < 101 or x > 106 or z < -7 or z >= 0 or y < 36 or y > 47) return 0;
        if (y == 46 and x >= 103 and x <= 104) return flat(.timber, 0);
        if (z < -6 or z > -1) return 0;
        if (y == 45 or y == 37) return flat(.timber, 0);
        if (y < 45 and y > 37 and x > 101 and x < 106 and z > -6 and z < -1) return flat(.lamp, 0);
        return 0;
    }

    fn house(a: Allocator, kind: i32, turn: u2) !Model {
        var m = Model{};
        var z: i32 = -16;
        while (z < house_z + 16) : (z += 1) {
            var y: i32 = -40;
            while (y < 200) : (y += 1) {
                var x: i32 = -16;
                while (x < house_x + 16) : (x += 1) {
                    const v = houseVoxel(x, y, z, kind);
                    if (v == 0) continue;
                    const q = rotate(x, z, turn);
                    try m.put(a, q[0], y, q[1], v, true, true);
                }
            }
        }
        for ([_][2]f32{ .{ 104, -14 }, .{ 88, 64 } }, 0..) |l, i| {
            const q = rotate(int(l[0]), int(l[1]), turn);
            m.lights[i] = .{ float(q[0]) / 16, 41.0 / 16.0, float(q[1]) / 16 };
        }
        m.light_count = 2;
        return m;
    }
    /// Drehung um die Mitte (in Zellen), das Haus bleibt am Zellraster
    fn rotate(x: i32, z: i32, turn: u2) [2]i32 {
        const cx = house_x / 2;
        const cz = house_z / 2;
        return switch (turn) {
            0 => .{ x, z },
            1 => .{ cx + cz - 1 - z, x - cx + cz },
            2 => .{ house_x - 1 - x, house_z - 1 - z },
            3 => .{ z - cz + cx, cx + cz - 1 - x },
        };
    }
};

// ---------------------------------------------------------------- Welt

const sculpture_at = V3{ 256, 84, 256 };
const sculpture_radius = 15;

/// Gyroid (Periode 8 Einheiten) in einer Kugel mit goldenem Kern
fn sculpture(x: f32, y: f32, z: f32) u16 {
    const d = V3{ x, y, z } - sculpture_at;
    const r = @sqrt(dot(d, d));
    if (r > sculpture_radius - 0.5) return 0;
    if (r < 5) return flat(.gold, 0);
    const wave = std.math.pi / 4.0;
    const g = @sin(d[0] * wave) * @cos(d[1] * wave) + @sin(d[1] * wave) * @cos(d[2] * wave) + @sin(d[2] * wave) * @cos(d[0] * wave);
    return if (@abs(g) < 0.28 and r > 8.5) tone(.marble, int(x * 4) & 31, int(y * 4) & 31, int(z * 4) & 31) else 0;
}

const Ground = enum(u8) { sand, shore, grass, meadow, stony, rock, frost, snow };
/// Inhalt einer Geländezelle: Eckhöhen in Voxeln relativ zur Zelle
const GroundKey = struct { h: [4]i16, ground: Ground, variant: u8, wet: bool };

/// Für den Bildvergleich mit anderen Renderern (bench/look): nur Voxel, alles matt,
/// keine Lampen, kein Dunst. Was dann abweicht, liegt am Licht und nicht am Stoff.
pub var plain = false;
/// Mitte des Ausschnitts bei `region`
pub var middle = [2]i32{ 256, 256 };

pub const World = struct {
    gpa: Allocator,
    ctx: *p.Context,
    corner: []i16, // Geländehöhe an den Zellecken in Voxeln
    width: usize = nx, // Grundfläche in Zellen
    depth: usize = nz,
    tall: usize = ny,
    land: ?*landm.Land = null, // statt der eigenen Landschaft
    lights: std.ArrayList(p.Light) = .empty,
    block: u32 = 0,

    /// `region`: nur die mittleren region x region Zellen; `out`: dorthin die Dreiecke für bench/three
    pub fn build(gpa: Allocator, ctx: *p.Context, region: i32, out: ?[]const u8) !World {
        var w = World{ .gpa = gpa, .ctx = ctx, .corner = try gpa.alloc(i16, (nx + 1) * (nz + 1)) };
        errdefer w.deinit();
        try materials(gpa, ctx);
        {
            var arena = std.heap.ArenaAllocator.init(gpa);
            defer arena.deinit();
            var b = Builder{ .w = &w, .a = arena.allocator(), .grid = try gpa.alloc(u32, nx * ny * nz) };
            defer gpa.free(b.grid);
            defer b.cells.deinit(gpa);
            try b.generate();
            if (region != 0) b.crop(region);
            if (out) |dir| if (plain) try writeLight(gpa, dir);
            if (out) |dir| return exporter.write(gpa, b.grid, b.cells.items, nx, ny, nz, region, dir);
            try b.upload();
            if (!plain) try b.plants();
        }
        var v: Voxels = undefined;
        for (&v, 0..) |*x, i| x.* = if (i >> 4 & 3 == 0) flat(.plank, 0) else tone(.plank, @intCast((i & 15) / 5), @intCast((i >> 4 & 15) / 4), @intCast((i >> 8) / 5));
        try check(p.pyr_create_cell(ctx, &v, &w.block));
        if (plain) return w;
        try w.meshes(if (region == 0) 0 else 256 - @divFloor(region, 2));
        try check(p.pyr_set_lights(ctx, w.lights.items.ptr, @intCast(w.lights.items.len)));
        return w;
    }

    /// Szene aus bench/look/shapes.py (Aufbau der Datei: siehe dort) auf einem Boden aus Voxeln
    pub fn shapes(gpa: Allocator, ctx: *p.Context, path: []const u8) !World {
        const io = std.Io.Threaded.global_single_threaded.io();
        const data = try std.Io.Dir.cwd().readFileAllocOptions(io, path, gpa, .limited(2 << 30), .@"4", null);
        defer gpa.free(data);
        const f: []const [4]u8 = @ptrCast(data);
        const words: []const u32 = @ptrCast(@alignCast(f));
        const floats: []const f32 = @ptrCast(@alignCast(f));
        var w = World{ .gpa = gpa, .ctx = ctx, .corner = try gpa.alloc(i16, (nx + 1) * (nz + 1)) };
        errdefer w.deinit();
        @memset(w.corner, 50 * 16);
        try materials(gpa, ctx);
        const count = words[0..4];
        var i: usize = 4;
        for (0..count[0]) |k| {
            try check(p.pyr_set_material(ctx, @intCast(k + 1), &.{ .color = floats[i..][0..3].*, .kind = words[i + 3] }));
            i += 4;
        }
        const ids = try gpa.alloc(u32, count[1]);
        defer gpa.free(ids);
        for (ids) |*id| {
            const n = words[i + 1];
            if (words[i] >= 2) { // runde Strecken: Punkte, Strecken, Stoff
                const m = words[i + 2];
                const mats = try gpa.alloc(u16, m);
                defer gpa.free(mats);
                @memset(mats, @intCast(words[i + 3 + n * 4 + m]));
                const create = if (words[i] == 3) &p.pyr_create_round_shape else &p.pyr_create_round_mesh;
                try check(create(ctx, @ptrCast(floats[i + 3 ..].ptr), n, words[i + 3 + n * 4 ..].ptr, m, mats.ptr, id));
                i += 4 + n * 4 + m;
                continue;
            }
            const mats = try gpa.alloc(u16, n);
            defer gpa.free(mats);
            @memset(mats, @intCast(words[i + 2 + n * 18]));
            const at: [*]const [3]f32 = @ptrCast(floats[i + 2 ..].ptr);
            const normals: [*]const [3]f32 = @ptrCast(floats[i + 2 + n * 9 ..].ptr);
            try check(if (words[i] != 0) p.pyr_create_shape(ctx, at, n * 3, null, normals, n, mats.ptr, null, id) else p.pyr_create_mesh(ctx, at, n * 3, null, normals, n, mats.ptr, id));
            i += 3 + n * 18;
        }
        for (0..count[2]) |_| {
            var id: u32 = 0;
            try check(p.pyr_add_instance(ctx, ids[words[i]], floats[i + 1 ..][0..12], &id));
            i += 13;
        }
        var solid: u32 = 0;
        const v: Voxels = @splat(1);
        try check(p.pyr_create_cell(ctx, &v, &solid));
        const floor: [64 * 64]u32 = @splat(solid);
        try check(p.pyr_set_cells(ctx, &.{ 224, 49, 224 }, &.{ 64, 1, 64 }, &floor));
        for (0..count[3]) |_| {
            const c: [4]i32 = @bitCast(words[i..][0..4].*);
            try check(p.pyr_set_cells(ctx, c[0..3], &.{ 1, 1, 1 }, ids[@intCast(c[3])..][0..1]));
            i += 4;
        }
        return w;
    }

    pub fn deinit(w: *World) void {
        w.gpa.free(w.corner);
        w.lights.deinit(w.gpa);
    }

    /// Höhe von Gelände oder Wasser in Einheiten
    pub fn height(w: *const World, x: f32, z: f32) f32 {
        if (w.land) |q| return q.height(x, z);
        const a = std.math.clamp(x, 0, float(w.width - 1));
        const b = std.math.clamp(z, 0, float(w.depth - 1));
        const i: usize = @intFromFloat(a);
        const j: usize = @intFromFloat(b);
        const f = a - @floor(a);
        const g = b - @floor(b);
        const c = w.corner[i + (w.width + 1) * j ..];
        const d = w.corner[i + (w.width + 1) * (j + 1) ..];
        const h = (float(c[0]) * (1 - f) + float(c[1]) * f) * (1 - g) + (float(d[0]) * (1 - f) + float(d[1]) * f) * g;
        return @max(sea, h / 16);
    }

    fn meshes(w: *World, border: i32) !void {
        const copper = try w.surface(knot, .{ 2, 3 }, 900, 72, flat(.copper, 0));
        try w.place(copper, 3.4, .{ 300, 92, 292 });
        const jade = try w.surface(knot, .{ 3, 5 }, 1100, 64, flat(.jade, 1));
        try w.place(jade, 2.6, .{ 205, 88, 300 });
        const ball = try w.surface(blob, .{ 0, 0 }, 128, 64, flat(.gold, 0));
        for (0..5) |i| {
            const a = float(i) * std.math.tau / 5 + 0.4;
            try w.place(ball, 1.6, .{ sculpture_at[0] + 23 * @cos(a), sculpture_at[1] + 5 * @sin(a * 2), sculpture_at[2] + 23 * @sin(a) });
        }
        for (0..6) |i| { // glatte Findlinge aus Dreiecken zwischen den Voxeln
            const s: i32 = @intCast(i);
            const stone = try w.surface(rock, .{ float(s) * 7.3, 0.3 }, 96, 48, flat(.stone, @intCast(i & 3)));
            for (0..70 * share) |k| {
                const j: i32 = @intCast(k);
                const x = r3(j, s, 61) * (nx - 8) + 4;
                const z = r3(j, s, 62) * (nz - 8) + 4;
                const r = 0.35 + 1.5 * r3(j, s, 63) * r3(j, s, 64);
                const y = w.ground(x, z);
                const e = float(border);
                if (x < e or z < e or border != 0 and (x > 512 - e or z > 512 - e)) continue;
                if (y < 88) try w.place(stone, r, .{ x, y + r * 0.15, z });
            }
        }
    }
    fn ground(w: *const World, x: f32, z: f32) f32 {
        const c = w.corner[@as(usize, @intFromFloat(x)) + (nx + 1) * @as(usize, @intFromFloat(z)) ..];
        return float(c[0]) / 16;
    }

    fn place(w: *World, mesh: u32, s: f32, o: [3]f32) !void {
        var id: u32 = 0;
        try check(p.pyr_add_instance(w.ctx, mesh, &.{ s, 0, 0, o[0], 0, s, 0, o[1], 0, 0, s, o[2] }, &id));
    }

    fn surface(w: *World, f: *const fn (f32, f32, [2]f32) V3, q: [2]f32, nu: u32, nv: u32, material: u16) !u32 {
        const pos = try w.gpa.alloc([3]f32, (nu + 1) * (nv + 1));
        defer w.gpa.free(pos);
        const normal = try w.gpa.alloc([3]f32, pos.len);
        defer w.gpa.free(normal);
        const list = try w.gpa.alloc([6]u32, nu * nv);
        defer w.gpa.free(list);
        const mats = try w.gpa.alloc(u16, nu * nv * 2);
        defer w.gpa.free(mats);
        @memset(mats, material);
        for (pos, normal, 0..) |*x, *n, i| {
            const u = float(i % (nu + 1)) / float(nu);
            const v = float(i / (nu + 1)) / float(nv);
            x.* = f(u, v, q);
            const e = 2e-3;
            n.* = norm(cross(f(u, v + e, q) - f(u, v - e, q), f(u + e, v, q) - f(u - e, v, q)));
        }
        for (list, 0..) |*x, i| {
            const a: u32 = @intCast(i / nu * (nu + 1) + i % nu);
            x.* = .{ a, a + 1, a + nu + 2, a, a + nu + 2, a + nu + 1 };
        }
        var mesh: u32 = 0;
        try check(p.pyr_create_mesh(w.ctx, pos.ptr, @intCast(pos.len), @ptrCast(list.ptr), normal.ptr, @intCast(mats.len), mats.ptr, &mesh));
        return mesh;
    }

    /// Setzt oder entfernt eine ganze Zelle; Lichter ohne Flamme erlöschen.
    /// Gibt es diese Zelle? In einer Minecraft-Welt nur im wandernden Ausschnitt
    pub fn has(w: *const World, at: [3]i32) bool {
        if (w.land != null) return at[1] >= 0 and at[1] < 384;
        const lo = [3]i32{ 0, 0, 0 };
        const n = [3]usize{ w.width, w.tall, w.depth };
        for (at, lo, n) |a, l, m| if (a < l or a >= l + @as(i32, @intCast(m))) return false;
        return true;
    }

    /// Außerhalb der Welt geschieht nichts.
    pub fn setBlock(w: *World, at: [3]i32, solid: bool) !void {
        if (!w.has(at)) return;
        if (w.land) |l| {
            try l.set(at, @intFromBool(solid));
            return l.show();
        }
        const id: u32 = if (solid) w.block else 0;
        try check(p.pyr_set_cells(w.ctx, &at, &.{ 1, 1, 1 }, @ptrCast(&id)));
        try w.updateLights();
    }

    /// Schneidet eine Kugel aus einzelnen Voxeln heraus.
    pub fn blast(w: *World, at: [3]i32, r: i32) !void {
        if (w.land) |l| {
            // hier in ganzen Blöcken
            const e = @divFloor(r, 16);
            const mid = [3]i32{ at[0] >> 4, at[1] >> 4, at[2] >> 4 };
            const Ball = struct { mid: [3]i32, r2: i32 };
            try l.change(.{ mid[0] - e, mid[1] - e, mid[2] - e }, .{ mid[0] + e, mid[1] + e, mid[2] + e }, Ball{ .mid = mid, .r2 = e * e + 1 }, struct {
                fn f(b: Ball, q: [3]i32, k: u16) u16 {
                    const d = [3]i32{ q[0] - b.mid[0], q[1] - b.mid[1], q[2] - b.mid[2] };
                    return if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= b.r2) 0 else k;
                }
            }.f);
            return l.show();
        }
        var list: std.ArrayList(p.Voxel) = .empty;
        defer list.deinit(w.gpa);
        const n: usize = @intCast(2 * r + 1);
        for (0..n) |k| for (0..n) |j| for (0..n) |i| {
            const d = [3]i32{ @as(i32, @intCast(i)) - r, @as(i32, @intCast(j)) - r, @as(i32, @intCast(k)) - r };
            if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > r * r) continue;
            const v = [3]i32{ at[0] + d[0], at[1] + d[1], at[2] + d[2] };
            if (w.has(.{ v[0] >> 4, v[1] >> 4, v[2] >> 4 })) try list.append(w.gpa, .{ .x = v[0], .y = v[1], .z = v[2], .material = 0 });
        };
        try check(p.pyr_set_voxels(w.ctx, list.items.ptr, list.items.len));
        try w.updateLights();
    }

    /// Ein Licht gilt, solange in seiner Nähe ein Leuchtvoxel steht.
    fn updateLights(w: *World) !void {
        if (w.land != null) return;
        const before = w.lights.items.len;
        var i: usize = 0;
        while (i < w.lights.items.len) {
            const o = w.lights.items[i].position;
            var lit = false;
            for (0..5) |z| for (0..5) |y| for (0..5) |x| {
                var m: u32 = 0;
                const s = 5;
                try check(p.pyr_get_voxel(w.ctx, int(o[0] * 16) + (@as(i32, @intCast(x)) - 2) * s, int(o[1] * 16) + (@as(i32, @intCast(y)) - 2) * s, int(o[2] * 16) + (@as(i32, @intCast(z)) - 2) * s, &m));
                lit = lit or m >> 2 == @backingInt(Stuff.lamp) or m >> 2 == @backingInt(Stuff.timber);
            };
            if (!lit) _ = w.lights.swapRemove(i) else i += 1;
        }
        if (before != w.lights.items.len) try check(p.pyr_set_lights(w.ctx, w.lights.items.ptr, @intCast(w.lights.items.len)));
    }
};

const Builder = struct {
    w: *World,
    a: Allocator, // lebt bis zum Hochladen
    grid: []u32, // Zelle -> Nummer in `cells`
    cells: std.ArrayList(Voxels) = .empty,
    known: std.AutoHashMapUnmanaged(GroundKey, u32) = .empty,
    planted: u32 = 0,
    taken: std.ArrayList([3]f32) = .empty, // belegte Kreise: Häuser

    fn at(x: i32, y: i32, z: i32) ?usize {
        if (x < 0 or y < 0 or z < 0 or x >= nx or y >= ny or z >= nz) return null;
        return @intCast(x + nx * (y + ny * z));
    }
    fn add(b: *Builder, v: *const Voxels) !u32 {
        try b.cells.append(b.w.gpa, v.*);
        return @intCast(b.cells.items.len - 1);
    }

    /// Geländehöhe in Einheiten: Tal mit See, Hügel, im Norden Berge
    fn altitude(x: f32, z: f32) f32 {
        const wx = x + 26 * (fbm(x / 95, z / 95, 3, 40) - 0.44);
        const wz = z + 26 * (fbm(x / 95 + 9, z / 95 + 4, 3, 50) - 0.44);
        const hills = fbm(wx / 120 + 3, wz / 120 + 1, 6, 1);
        const ridge = 1 - @abs(2 * fbm(wx / 150 + 7, wz / 150, 5, 20) - 0.97);
        const mountain = smooth(0.50, 0.72, fbm(x / 230 + 1.3, z / 230 + 5.1, 2, 30) + 0.30 * smooth(300, 480, z) + 0.12);
        const lake = smooth(105, 30, @sqrt((x - 250) * (x - 250) + (z - 225) * (z - 225) * 1.5) + 46 * (fbm(x / 60, z / 60, 3, 60) - 0.44));
        var h = 37 + 26 * hills;
        h += mountain * (ridge * ridge * ridge * 46 + 5);
        h -= lake * (h - 32.5);
        // flache Ufer
        const d = h - sea;
        if (@abs(d) < 3) h = sea + d * (0.45 + 0.55 * @abs(d) / 3);
        return std.math.clamp(h, 6, 118);
    }

    fn generate(b: *Builder) !void {
        const c = b.w.corner;
        @memset(b.grid, 0);
        _ = try b.add(&@as(Voxels, @splat(0)));
        const raw = try b.a.alloc(f32, c.len);
        for (raw, 0..) |*h, i| h.* = altitude(float(i % (nx + 1)), float(i / (nx + 1)));
        for (c, 0..) |*q, i| {
            // sanft: Stufen von 1/4 Einheit, steil: gröber; so wiederholen sich Zellen oft
            const x = i % (nx + 1);
            const right = raw[if (x < nx) i + 1 else i - 1];
            const down = raw[if (i + nx + 1 < c.len) i + nx + 1 else i - nx - 1];
            const slope = @max(@abs(right - raw[i]), @abs(down - raw[i]));
            const step: f32 = if (raw[i] < sea - 0.5 and slope < 0.9) 1 else if (slope > 0.9) 8 else 4;
            q.* = @intFromFloat(@round(raw[i] * 16 / step) * step);
        }
        try b.terrain();
        try b.houses();
        try b.trees();
        try b.sculptures();
    }

    fn terrain(b: *Builder) !void {
        var full: [4]u32 = undefined;
        for ([_]Stuff{ .dirt, .stone, .water, .sand }, &full) |s, *id| {
            var v: Voxels = undefined;
            for (&v, 0..) |*m, i| m.* = if (s == .water) flat(.water, 0) else tone(s, @intCast(i % 16 / 3), @intCast(i / 16 % 16 / 2), @intCast(i / 256 / 3));
            id.* = try b.add(&v);
        }
        for (0..nz) |zi| for (0..nx) |xi| {
            const c = b.w.corner[xi + (nx + 1) * zi ..];
            const d = b.w.corner[xi + (nx + 1) * (zi + 1) ..];
            const h = [4]i32{ c[0], c[1], d[0], d[1] };
            const lo = @min(@min(h[0], h[1]), @min(h[2], h[3]));
            const hi = @max(@max(h[0], h[1]), @max(h[2], h[3]));
            const x: i32 = @intCast(xi);
            const z: i32 = @intCast(zi);
            const ground = groundAt(x, z, float(lo + hi) / 32, float(hi - lo) / 16);
            const first = @divFloor(lo - 4, 16);
            const last = @divFloor(hi + 9, 16);
            var y: i32 = 0;
            while (y < ny) : (y += 1) {
                const g = &b.grid[at(x, y, z).?];
                if (y < first) {
                    g.* = if (y > first - 3) (if (ground == .sand) full[3] else full[0]) else full[1];
                } else if (y <= last) {
                    var key = GroundKey{ .h = undefined, .ground = ground, .variant = @intCast(h3(x, y, z) % @as(u32, switch (ground) {
                        .grass, .meadow => 4,
                        .rock, .stony, .frost => 3,
                        else => 2,
                    })), .wet = y < sea };
                    // weit über oder unter der Zelle ist die genaue Höhe gleichgültig
                    for (&key.h, h) |*q, v| q.* = @intCast(v - 16 * y);
                    if (lo - 16 * y > 34) key.h = @splat(34);
                    const e = try b.known.getOrPut(b.a, key);
                    if (!e.found_existing) e.value_ptr.* = try b.add(&groundCell(key));
                    g.* = e.value_ptr.*;
                } else if (y < sea) {
                    g.* = full[2];
                } else break;
            }
        };
    }

    fn groundAt(x: i32, z: i32, h: f32, slope: f32) Ground {
        const n = r3(x, 71, z) - 0.5;
        if (h < sea - 0.6) return .sand;
        const big = noise(float(x) / 9, float(z) / 9, 72) - 0.5;
        const high = h + 9 * big + 5 * n;
        if (slope > 1.55 + 0.5 * n) return if (high > 92) .frost else .rock;
        if (slope > 1.1 + 0.4 * n) return if (high > 86) .frost else .stony;
        if (high > 88) return .snow;
        if (high > 80) return .frost;
        if (high > 73) return .stony;
        if (h < sea + 0.55 + 0.7 * big + 0.3 * n) return .sand;
        if (h < sea + 1.0 + 0.8 * big + 0.4 * n) return .shore;
        return if (noise(float(x) / 23, float(z) / 23, 73) + 0.25 * n > 0.56) .meadow else .grass;
    }

    fn groundCell(k: GroundKey) Voxels {
        var out: Voxels = @splat(0);
        const v: i32 = k.variant;
        for (0..16) |zi| for (0..16) |xi| {
            const x: i32 = @intCast(xi);
            const z: i32 = @intCast(zi);
            const f = (float(x) + 0.5) / 16;
            const g = (float(z) + 0.5) / 16;
            const h = (float(k.h[0]) * (1 - f) + float(k.h[1]) * f) * (1 - g) + (float(k.h[2]) * (1 - f) + float(k.h[3]) * f) * g;
            const rough: i32 = switch (k.ground) {
                .rock => @intCast(h3((x + v) >> 2, v, z >> 2) % 4),
                .stony, .frost => if (h3(x >> 2, v, z >> 2) % 5 == 0) @as(i32, 2) else 0,
                else => 0,
            };
            const top = int(h) + rough;
            const patch = noise(float(x) / 5 + float(v) * 3.1, float(z) / 5, 80);
            for (0..16) |yi| {
                const y: i32 = @intCast(yi);
                if (y > top) break;
                const depth = top - y;
                const s: Stuff = switch (k.ground) {
                    .sand => .sand,
                    .shore => if (depth < 2 and patch > 0.5) .grass_dry else .sand,
                    .grass, .meadow => if (depth < 2) (if (patch > 0.66) .grass_dry else .grass) else if (depth < 14) .dirt else .stone,
                    .stony => if (rough == 0 and patch > 0.42 and depth < 2) .grass_dry else .stone,
                    .rock => if (h3(x >> 3, y >> 2, z >> 3) % 4 == 0) .stone_dark else .stone,
                    .frost => if (patch > 0.40 and depth < 2) .snow else .stone,
                    .snow => .snow,
                };
                const coarse: i32 = if (s == .grass or s == .grass_dry) 0 else 1;
                const slice: i32 = if (s == .grass or s == .grass_dry) 0 else y;
                out[index(xi, yi, zi)] = tone(s, x >> @intCast(coarse), slice + v * 16, z >> @intCast(coarse));
            }
            if (k.wet) {
                for (0..16) |yi| {
                    const m = &out[index(xi, yi, zi)];
                    if (m.* == 0) m.* = flat(.water, 0);
                }
                continue;
            }
            // Halme und Blumen
            const r = h3(x, 500 + v, z) % 1000;
            const chance: u32 = switch (k.ground) {
                .grass => 105,
                .meadow => 190,
                .shore, .stony => 28,
                else => 0,
            };
            if (r >= chance) continue;
            const bloom = k.ground == .meadow and r < 9;
            const tall: i32 = if (bloom) 5 else 1 + @as(i32, @intCast(h3(x, 510 + v, z) % (if (k.ground == .meadow) @as(u32, 6) else 4)));
            var y = top + 1;
            while (y <= top + tall) : (y += 1) {
                if (y < 0) continue;
                if (y > 15) break;
                const kind: Stuff = switch (@mod(v, 3)) {
                    0 => .flower_red,
                    1 => .flower_yellow,
                    else => .flower_blue,
                };
                out[index(xi, @intCast(y), zi)] = if (bloom and y >= top + 4) flat(kind, r & 3) else flat(if (r % 3 == 0) .grass_dry else .grass, 3);
            }
        };
        return out;
    }

    /// Überträgt ein Modell; Teile, die den Boden schneiden, werden mit ihm verschmolzen.
    fn stamp(b: *Builder, m: *const Model, x: i32, y: i32, z: i32) !void {
        var it = m.cells.iterator();
        while (it.next()) |e| {
            const o = e.key_ptr.*;
            const part = e.value_ptr.*;
            const g = &b.grid[at(x + o[0], y + o[1], z + o[2]) orelse continue];
            if (g.* == 0) {
                if (part.id == 0) part.id = try b.add(&part.voxels);
                g.* = part.id;
            } else if (part.trunk and g.* > 4) { // Stamm in vollen Bodenzellen sieht niemand
                var v = b.cells.items[g.*];
                var changed = false;
                for (&v, part.voxels) |*q, n| if (n != 0 and q.* != n) {
                    q.* = n;
                    changed = true;
                };
                if (changed) g.* = try b.add(&v);
            }
        }
        for (m.lights[0..m.light_count]) |l| try b.w.lights.append(b.w.gpa, .{ .position = .{ float(x) + l[0], float(y) + l[1], float(z) + l[2] }, .intensity = 7, .color = .{ 1, 0.55, 0.22 } });
    }

    fn free(b: *const Builder, x: f32, z: f32, r: f32) bool {
        return for (b.taken.items) |c| {
            const d = (c[0] - x) * (c[0] - x) + (c[1] - z) * (c[1] - z);
            if (d < (c[2] + r) * (c[2] + r)) break false;
        } else true;
    }

    fn houses(b: *Builder) !void {
        var models: [2][4]Model = undefined;
        for (&models, 0..) |*k, i| for (k, 0..) |*m, t| {
            m.* = try Model.house(b.a, @intCast(i), @intCast(t));
        };
        var lamp = try Model.lamp(b.a);
        var built: u32 = 0;
        for (0..6000 * share) |i| {
            const s: i32 = @intCast(i);
            const x: i32 = @intCast(16 + h3(s, 1, 5) % (nx - 36));
            const z: i32 = @intCast(16 + h3(s, 2, 5) % (nz - 34));
            // Dörfer statt gleichmäßiger Streuung
            if (noise(float(x) / 48, float(z) / 48, 90) < 0.60) continue;
            const mx = float(x) + 5.5;
            const mz = float(z) + 4;
            if (!b.free(mx, mz, 8.5)) continue;
            var lo: f32 = 1000;
            var hi: f32 = 0;
            for (0..13) |j| for (0..13) |k| {
                const h = b.w.ground(mx - 6 + float(k), mz - 6 + float(j));
                lo = @min(lo, h);
                hi = @max(hi, h);
            };
            if (lo < sea + 1.2 or hi > 72 or hi - lo > 2.4) continue;
            const y: i32 = int((lo + hi) / 2 + 0.4);
            // Baugrund freiräumen
            var cz = z;
            while (cz < z + 8) : (cz += 1) {
                var cx = x;
                while (cx < x + 11) : (cx += 1) {
                    for (0..3) |k| b.grid[at(cx, y + 1 + @as(i32, @intCast(k)), cz).?] = 0;
                }
            }
            const turn = h3(s, 4, 5) & 3;
            try b.stamp(&models[h3(s, 3, 5) % 3 / 2][turn], x, y, z);
            try b.taken.append(b.a, .{ mx, mz, 9 });
            for (0..2) |k| {
                const a = r3(s, 6, @intCast(k)) * std.math.tau;
                const lx = int(mx + 10.5 * @cos(a));
                const lz = int(mz + 10.5 * @sin(a));
                const g = b.w.ground(float(lx), float(lz));
                if (g < sea + 0.6) continue;
                try b.stamp(&lamp, lx, int(g + 0.3), lz);
                try b.taken.append(b.a, .{ float(lx) + 0.5, float(lz) + 0.5, 1.2 });
            }
            built += 1;
            if (built == 110 * share) break;
        }
    }

    fn trees(b: *Builder) !void {
        var broad: [8]Model = undefined;
        for (&broad, 0..) |*m, i| m.* = try Model.broadleaf(b.a, @intCast(i * 13 + 5), switch (i) {
            0...3 => .oak,
            4, 5 => .birch,
            6 => .cherry,
            else => .autumn,
        });
        var pines: [3]Model = undefined;
        for (&pines, 0..) |*m, i| m.* = try Model.pine(b.a, @intCast(i * 7 + 2));
        var rocks: [4]Model = undefined;
        for (&rocks, 0..) |*m, i| m.* = try Model.boulder(b.a, @intCast(i * 5 + 1));

        var used = std.AutoHashMap([2]i32, void).init(b.a);
        for (0..52000 * share) |i| {
            const s: i32 = @intCast(i);
            const x: i32 = @intCast(5 + h3(s, 11, 6) % (nx - 10));
            const z: i32 = @intCast(5 + h3(s, 12, 6) % (nz - 10));
            const h = b.w.ground(float(x) + 0.5, float(z) + 0.5);
            const slope = @abs(b.w.ground(float(x) + 1, float(z)) - b.w.ground(float(x) - 1, float(z))) + @abs(b.w.ground(float(x), float(z) + 1) - b.w.ground(float(x), float(z) - 1));
            if (h < sea + 1.1 or slope > 2.6) continue;
            const y = int(h);
            if (h3(s, 13, 6) % 40 == 0 and b.free(float(x), float(z), 2)) {
                try b.stamp(&rocks[h3(s, 14, 6) & 3], x, y, z);
                continue;
            }
            const forest = noise(float(x) / 38, float(z) / 38, 91) + 0.3 * (noise(float(x) / 13, float(z) / 13, 92) - 0.5);
            if (h > 82 or r3(s, 15, 6) > 0.8 * smooth(0.47, 0.68, forest) + 0.02) continue;
            if (!b.free(float(x), float(z), 3.5)) continue;
            // Abstand: in jedem 4x4-Feld höchstens ein Baum
            const e = try used.getOrPut(.{ x >> 2, z >> 2 });
            if (e.found_existing) continue;
            const conifer = h + 14 * (noise(float(x) / 30, float(z) / 30, 93) - 0.5) > 62;
            const pick = h3(s, 16, 6);
            const grove = noise(float(x) / 26, float(z) / 26, 94);
            const m = if (conifer) &pines[pick % 3] else if (grove > 0.74) &broad[6] else if (grove < 0.24) &broad[7] else if (grove < 0.40) &broad[4 + pick % 2] else &broad[pick % 4];
            try b.stamp(m, x, y, z);
        }
    }

    fn crop(b: *Builder, region: i32) void {
        const lo = [2]i32{ middle[0] - @divFloor(region, 2), middle[1] - @divFloor(region, 2) };
        for (b.grid, 0..) |*g, i| {
            const x: i32 = @intCast(i % nx);
            const z: i32 = @intCast(i / (nx * ny));
            if (x < lo[0] or z < lo[1] or x >= lo[0] + region or z >= lo[1] + region) g.* = 0;
        }
        var i: usize = 0;
        while (i < b.w.lights.items.len) {
            const o = b.w.lights.items[i].position;
            if (o[0] < float(lo[0]) or o[2] < float(lo[1]) or o[0] > float(lo[0] + region) or o[2] > float(lo[1] + region)) _ = b.w.lights.swapRemove(i) else i += 1;
        }
    }

    fn sculptures(b: *Builder) !void {
        const r = sculpture_radius + 1;
        const lo = [3]i32{ int(sculpture_at[0]) - r, int(sculpture_at[1]) - r, int(sculpture_at[2]) - r };
        for (0..2 * r + 1) |k| for (0..2 * r + 1) |j| for (0..2 * r + 1) |i| {
            const o = [3]i32{ lo[0] + @as(i32, @intCast(i)), lo[1] + @as(i32, @intCast(j)), lo[2] + @as(i32, @intCast(k)) };
            var v: Voxels = undefined;
            var any: u16 = 0;
            for (&v, 0..) |*x, n| {
                x.* = sculpture(float(o[0]) + (float(n & 15) + 0.5) / 16, float(o[1]) + (float(n >> 4 & 15) + 0.5) / 16, float(o[2]) + (float(n >> 8) + 0.5) / 16);
                any |= x.*;
            }
            if (any != 0) b.grid[at(o[0], o[1], o[2]).?] = try b.add(&v);
        };
    }

    /// Seerosen und Farne: Formzellen, die im selben Raster stehen wie die Voxel
    fn plants(b: *Builder) !void {
        var lilies: [6]u32 = undefined;
        var ferns: [6]u32 = undefined;
        for (0..6) |i| {
            var l = Plant{ .a = b.a };
            try l.lily(@intCast(i));
            lilies[i] = try l.create(b.w.ctx);
            var f = Plant{ .a = b.a };
            try f.fern(@intCast(i));
            ferns[i] = try f.create(b.w.ctx);
        }
        for (0..nz) |zi| for (0..nx) |xi| {
            const x: i32 = @intCast(xi);
            const z: i32 = @intCast(zi);
            const c = b.w.corner[xi + (nx + 1) * zi ..];
            const d = b.w.corner[xi + (nx + 1) * (zi + 1) ..];
            const lo = @min(@min(c[0], c[1]), @min(d[0], d[1]));
            const hi = @max(@max(c[0], c[1]), @max(d[0], d[1]));
            const r = r3(x, 700, z);
            var y: i32 = sea;
            var id: u32 = 0;
            if (hi < sea * 16) {
                const near = smooth(sea - 4.5, sea - 1, float(lo) / 16); // Ufernähe
                if (r > 1.6 * near * smooth(0.60, 0.72, noise(float(x) / 11, float(z) / 11, 95))) continue;
                id = lilies[h3(x, 701, z) % 6];
            } else {
                y = @divFloor(hi, 16) + 1;
                // nur wo der Boden knapp unter der Zellgrenze endet
                if (lo < (sea + 1) * 16 or lo < y * 16 - 5 or hi > 70 * 16) continue;
                if (r > 1.3 * smooth(0.46, 0.62, noise(float(x) / 38, float(z) / 38, 91))) continue;
                id = ferns[h3(x, 701, z) % 6];
            }
            if (b.grid[at(x, y - 1, z) orelse continue] == 0) continue;
            // Halme darf die Pflanze ersetzen, sonst nichts
            const taken = for (b.cells.items[b.grid[at(x, y, z) orelse continue]]) |m| {
                if (m != 0) switch (@as(Stuff, @fromBackingInt(@intCast(m >> 2)))) {
                    .grass, .grass_dry, .flower_red, .flower_yellow, .flower_blue => {},
                    else => break true,
                };
            } else false;
            if (taken) continue;
            try check(p.pyr_set_cells(b.w.ctx, &.{ x, y, z }, &.{ 1, 1, 1 }, @ptrCast(&id)));
            b.planted += 1;
        };
        std.debug.print("{d} Pflanzen aus 12 Formzellen\n", .{b.planted});
    }

    fn upload(b: *Builder) !void {
        const handles = try b.a.alloc(u32, b.cells.items.len);
        for (handles, b.cells.items) |*h, *v| try check(p.pyr_create_cell(b.w.ctx, v, h));
        // Scheiben statt eines Felds für alles: 4 statt 134 MB
        const slab = try b.a.alloc(u32, nx * ny * 16);
        var z: i32 = 0;
        while (z < nz) : (z += 16) {
            for (slab, b.grid[@as(usize, @intCast(z)) * nx * ny ..][0..slab.len]) |*s, id| s.* = handles[id];
            try check(p.pyr_set_cells(b.w.ctx, &.{ 0, 0, z }, &.{ nx, ny, 16 }, slab.ptr));
        }
    }
};

/// Baut eine Formzelle: Dreiecke in [0, 1]^3 mit Eckennormalen
const Plant = struct {
    pos: std.ArrayList(V3) = .empty,
    normal: std.ArrayList([3]f32) = .empty,
    mats: std.ArrayList(u16) = .empty,
    a: Allocator,

    fn tri(m: *Plant, q: [3]V3, n: ?[3]V3, material: u16) !void {
        const f = norm(cross(q[1] - q[0], q[2] - q[0]));
        for (q, 0..) |x, i| {
            try m.pos.append(m.a, .{ std.math.clamp(x[0], 0, 1), std.math.clamp(x[1], 0, 1), std.math.clamp(x[2], 0, 1) });
            try m.normal.append(m.a, if (n) |k| k[i] else f);
        }
        try m.mats.append(m.a, material);
    }

    fn create(m: *const Plant, ctx: *p.Context) !u32 {
        const list = try m.a.alloc([3]f32, m.pos.items.len);
        for (list, m.pos.items) |*x, q| x.* = q;
        var id: u32 = 0;
        try check(p.pyr_create_shape(ctx, list.ptr, @intCast(list.len), null, m.normal.items.ptr, @intCast(m.mats.items.len), m.mats.items.ptr, null, &id));
        return id;
    }

    /// Schwimmblätter mit Kerbe, bei jeder zweiten Sorte eine Blüte
    fn lily(m: *Plant, seed: i32) !void {
        const n = 22;
        for (0..3) |k| {
            const s: i32 = @intCast(k);
            const turn = float(s) * 2.2 + 6 * r3(seed, 1, 0);
            const r = 0.17 + 0.09 * r3(seed, 2, s);
            const c = V3{ 0.5 + 0.23 * @cos(turn), 0.03 + 0.012 * float(s), 0.5 + 0.23 * @sin(turn) };
            const notch = 6 * r3(seed, 3, s);
            for (0..n) |i| {
                var rim: [2][2]V3 = undefined;
                var up: [2][2]V3 = undefined;
                for (0..2) |j| {
                    const a = notch + 0.22 + float(i + j) / n * (std.math.tau - 0.44);
                    const d = V3{ @cos(a), 0, @sin(a) };
                    rim[j] = .{ c + d * splat(r * 0.8), c + d * splat(r) + V3{ 0, 0.018, 0 } };
                    up[j] = .{ norm(V3{ 0, 1, 0 } + d * splat(0.1 * @sin(a * 9))), norm(V3{ 0, 1, 0 } - d * splat(0.7)) };
                }
                const m0 = flat(.leaf_light, @intCast((i / 3 + k) & 1));
                try m.tri(.{ c, rim[0][0], rim[1][0] }, .{ .{ 0, 1, 0 }, up[0][0], up[1][0] }, m0);
                try m.tri(.{ rim[0][0], rim[0][1], rim[1][1] }, .{ up[0][0], up[0][1], up[1][1] }, m0);
                try m.tri(.{ rim[0][0], rim[1][1], rim[1][0] }, .{ up[0][0], up[1][1], up[1][0] }, m0);
            }
        }
        if (seed & 1 == 0) return;
        const c = V3{ 0.5, 0.05, 0.5 };
        for (0..3) |ring| for (0..9) |i| {
            const a = (float(i) + 0.5 * float(ring)) / 9 * std.math.tau;
            const d = V3{ @cos(a), 0, @sin(a) };
            const e = V3{ -@sin(a), 0, @cos(a) };
            const lift = 0.05 + 0.055 * float(ring);
            const long = 0.15 - 0.03 * float(ring);
            const mid = c + d * splat(long * 0.55) + V3{ 0, lift * 0.45, 0 };
            const tip = c + d * splat(long) + V3{ 0, lift + 0.03, 0 };
            const color: Stuff = if (seed & 2 == 0) .blossom else .snow;
            try m.tri(.{ c, mid - e * splat(0.032), mid + e * splat(0.032) }, null, flat(color, 1));
            try m.tri(.{ mid - e * splat(0.032), tip, mid + e * splat(0.032) }, null, flat(color, 2));
        };
        for (0..8) |i| {
            const a = float(i) / 8 * std.math.tau;
            const b = float(i + 1) / 8 * std.math.tau;
            try m.tri(.{ c + V3{ 0, 0.09, 0 }, c + V3{ 0.035 * @cos(b), 0.06, 0.035 * @sin(b) }, c + V3{ 0.035 * @cos(a), 0.06, 0.035 * @sin(a) } }, null, flat(.flower_yellow, 1));
        }
    }

    /// Wedel aus Fiederblättchen, die nach außen überhängen
    fn fern(m: *Plant, seed: i32) !void {
        const fronds = 11;
        for (0..fronds) |k| {
            const s: i32 = @intCast(k);
            const a = (float(s) + 0.6 * r3(seed, 4, s)) / fronds * std.math.tau;
            const d = V3{ @cos(a), 0, @sin(a) };
            const e = V3{ -@sin(a), 0, @cos(a) };
            const long = 0.34 + 0.13 * r3(seed, 5, s);
            const high = 0.35 + 0.4 * r3(seed, 6, s);
            const color = flat(if (r3(seed, 7, s) < 0.3) .leaf_light else .leaf, @intCast(k & 3));
            const steps = 13;
            for (0..steps) |i| {
                const t0 = float(i) / steps;
                const t1 = float(i + 1) / steps;
                const q0 = V3{ 0.5, 0, 0.5 } + d * splat(long * t0) + V3{ 0, high * @sin(t0 * 2.3), 0 };
                const q1 = V3{ 0.5, 0, 0.5 } + d * splat(long * t1) + V3{ 0, high * @sin(t1 * 2.3), 0 };
                const wide = 0.13 * @sin(std.math.pi * @min(1, t0 * 0.9 + 0.12)) + 0.006;
                for ([_]f32{ -1, 1 }) |side| {
                    const tip = (q0 + q1) * splat(0.5) + d * splat(0.03) + e * splat(side * wide) - V3{ 0, 0.25 * wide, 0 };
                    if (side > 0) try m.tri(.{ q0, tip, q1 }, null, color) else try m.tri(.{ q0, q1, tip }, null, color);
                }
            }
        }
    }
};

const Row = struct { Stuff, [3]f32, f32 };
const palette = [_]Row{
    .{ .grass, .{ 0.115, 0.215, 0.035 }, 0.30 },      .{ .grass_dry, .{ 0.24, 0.27, 0.065 }, 0.25 },
    .{ .dirt, .{ 0.17, 0.105, 0.06 }, 0.22 },         .{ .stone, .{ 0.27, 0.255, 0.235 }, 0.20 },
    .{ .stone_dark, .{ 0.155, 0.15, 0.145 }, 0.22 },  .{ .sand, .{ 0.58, 0.46, 0.29 }, 0.08 },
    .{ .snow, .{ 0.84, 0.87, 0.92 }, 0.03 },          .{ .bark, .{ 0.125, 0.082, 0.052 }, 0.30 },
    .{ .birch, .{ 0.66, 0.63, 0.57 }, 0.10 },         .{ .leaf, .{ 0.110, 0.225, 0.040 }, 0.28 },
    .{ .leaf_light, .{ 0.200, 0.325, 0.060 }, 0.24 }, .{ .blossom, .{ 0.80, 0.40, 0.48 }, 0.22 },
    .{ .needle, .{ 0.060, 0.145, 0.066 }, 0.42 },     .{ .flower_red, .{ 0.75, 0.07, 0.05 }, 0.2 },
    .{ .flower_yellow, .{ 0.88, 0.62, 0.06 }, 0.12 }, .{ .flower_blue, .{ 0.22, 0.20, 0.78 }, 0.2 },
    .{ .plaster, .{ 0.74, 0.67, 0.55 }, 0.045 },      .{ .timber, .{ 0.13, 0.078, 0.045 }, 0.28 },
    .{ .tile, .{ 0.42, 0.125, 0.072 }, 0.28 },        .{ .brick, .{ 0.38, 0.15, 0.10 }, 0.22 },
    .{ .plank, .{ 0.36, 0.23, 0.12 }, 0.20 },         .{ .marble, .{ 0.80, 0.77, 0.73 }, 0.03 },
    .{ .jade, .{ 0.10, 0.42, 0.26 }, 0.05 },          .{ .moss, .{ 0.13, 0.19, 0.045 }, 0.25 },
    .{ .autumn, .{ 0.62, 0.235, 0.035 }, 0.32 },
};

/// Himmelskarte (Kantenlänge 2048, siehe pyr_set_environment) und Farbe der Sonne
fn writeLight(gpa: Allocator, dir: []const u8) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    const map = try sky.build(gpa, 2048, norm(sun_direction), sun_strength, 0);
    defer gpa.free(map);
    var name: [512]u8 = undefined;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "{s}/sky.bin", .{dir}), .data = std.mem.sliceAsBytes(map) });
    const color: [3]f32 = sky.sunlight(norm(sun_direction)) * splat(sun_strength);
    const sun = [2][3]f32{ sun_direction, color };
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "{s}/sun.bin", .{dir}), .data = std.mem.asBytes(&sun) });
}

const sun_strength = 7.5;

/// Sonne und Himmel
pub fn daylight(gpa: Allocator, ctx: *p.Context) !void {
    const strength = sun_strength;
    const color = sky.sunlight(norm(sun_direction)) * splat(strength);
    try check(p.pyr_set_sun(ctx, &sun_direction, &@as([3]f32, color)));
    const map = try sky.build(gpa, 2048, norm(sun_direction), strength, 0);
    defer gpa.free(map);
    try check(p.pyr_set_environment(ctx, 2048, map.ptr));
}
fn materials(gpa: Allocator, ctx: *p.Context) !void {
    for (palette) |m| for (0..4) |s| {
        const f = 1 + m[2] * (float(s) - 1.5) / 1.5;
        try check(p.pyr_set_material(ctx, flat(m[0], @intCast(s)), &.{ .color = .{ m[1][0] * f, m[1][1] * f, m[1][2] * f } }));
    };
    for ([_]Stuff{ .leaf, .leaf_light, .blossom, .needle, .autumn }) |m| for (0..4) |v| try check(p.pyr_set_trait(ctx, flat(m, @intCast(v)), &.{ .through = 0.55, .depth = 0.9, .loose = 1, .stain = if (m == .blossom or m == .autumn) .{ 1.2, 1.1, 1 } else .{ 1.25, 1.3, 0.5 } }));
    try check(p.pyr_set_material(ctx, flat(.water, 0), &.{ .color = .{ 0.012, 0.070, 0.085 }, .kind = 1 }));
    try check(p.pyr_set_material(ctx, flat(.gold, 0), &.{ .color = .{ 0.95, 0.66, 0.27 }, .kind = 2 }));
    try check(p.pyr_set_material(ctx, flat(.copper, 0), &.{ .color = .{ 0.92, 0.54, 0.38 }, .kind = 2 }));
    try check(p.pyr_set_material(ctx, flat(.glow, 0), &.{ .color = .{ 1.0, 0.52, 0.18 }, .emission = 3.2 }));
    try check(p.pyr_set_material(ctx, flat(.glow, 1), &.{ .color = .{ 1.0, 0.45, 0.14 }, .emission = 1.5 }));
    try check(p.pyr_set_material(ctx, flat(.lamp, 0), &.{ .color = .{ 1.0, 0.56, 0.22 }, .emission = 14 }));
    try daylight(gpa, ctx);
    if (plain) {
        for (4..4 * (@as(usize, @backingInt(Stuff.autumn)) + 1)) |m| try check(p.pyr_set_material(ctx, @intCast(m), &.{ .color = colorOf(@intCast(m)) }));
    } else try check(p.pyr_set_fog(ctx, 0.0030, sea, 26));
}

// ---------------------------------------------------------------- Flächen

pub const V3 = @Vector(3, f32);
fn splat(s: f32) V3 {
    return @splat(s);
}
fn dot(a: V3, b: V3) f32 {
    return @reduce(.Add, a * b);
}
pub fn norm(a: V3) V3 {
    return a * splat(1 / @sqrt(dot(a, a) + 1e-30));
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
    const r = 0.42 * (1 + 0.10 * @sin(6 * t + 40 * a));
    return c + (n * splat(@cos(t)) + b * splat(@sin(t))) * splat(r);
}
fn blob(u: f32, v: f32, q: [2]f32) V3 {
    const a = u * std.math.tau;
    const b = (v * 0.998 + 0.001) * std.math.pi;
    const r = 1 + q[0];
    return .{ r * @sin(b) * @cos(a), r * @cos(b), r * @sin(b) * @sin(a) };
}
fn rock(u: f32, v: f32, q: [2]f32) V3 {
    const d = blob(u, v, .{ 0, 0 });
    const n = @sin(d[0] * 2.1 + q[0]) * @sin(d[1] * 2.7 + q[0] * 1.7) + 0.5 * @sin(d[2] * 4.3 + q[0]) * @sin(d[0] * 3.9 - q[0]) + 0.2 * @sin(d[1] * 9 + q[0]) * @sin(d[2] * 8);
    return d * V3{ 1, 0.72, 0.85 } * splat(1 + q[1] * n);
}
