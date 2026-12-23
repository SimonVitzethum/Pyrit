//! Lädt einen Weltausschnitt aus bench/minecraft/world.py (Aufbau der Datei: siehe dort).
//! Dessen Texturen haben 64x64 Pixel; größere entstehen hier durch Vergrößern plus feines
//! Korn, damit Speicher, Mipmaps und Zugriffe denen eines echten Pakets dieser Größe entsprechen.

const std = @import("std");
const Allocator = std.mem.Allocator;
const p = @import("pyrit");
const worldm = @import("world.zig");
const check = worldm.check;

const Material = extern struct { faces: [3]u32, kind: u32, glow: f32 };
const Pixels = [64 * 64][4]u8;
const tall = 384;

pub const File = struct {
    data: []align(4) u8,
    pub fn open(gpa: Allocator, path: []const u8) !File {
        const io = std.Io.Threaded.global_single_threaded.io();
        const f = File{ .data = try std.Io.Dir.cwd().readFileAllocOptions(io, path, gpa, .limited(2 << 30), .@"4", null) };
        errdefer gpa.free(f.data);
        if (f.data.len < 24 or f.data.len != f.bytes()) return error.BadFile;
        return f;
    }
    fn head(f: File) *const [6]u32 {
        return @ptrCast(f.data.ptr);
    }
    fn bytes(f: File) usize {
        const h = f.head();
        return 24 + @as(usize, h[2]) * 2 * @sizeOf(Pixels) + @as(usize, h[3]) * 20 + @as(usize, h[4]) * 8192 + @as(usize, h[5]) * 28 + @as(usize, h[0]) * h[1] * tall * 2;
    }
    pub fn size(f: File) [3]i32 {
        return .{ @intCast(f.head()[0]), tall, @intCast(f.head()[1]) };
    }
};

/// `texture`: Kantenlänge in Pixeln, 0 = nur Farben
pub fn load(gpa: Allocator, ctx: *p.Context, f: File, texture: u32) !worldm.World {
    const h = f.head();
    const width = h[0];
    const depth = h[1];
    var rest: []align(1) const u8 = f.data[24..];
    const pixels = take(&rest, [2]Pixels, h[2]);
    const materials = take(&rest, Material, h[3]);
    const cells = take(&rest, [4096]u16, h[4]);
    const lights = take(&rest, p.Light, h[5]);
    const grid = take(&rest, u16, @as(usize, width) * depth * tall);

    var w = worldm.World{ .gpa = gpa, .ctx = ctx, .width = width, .depth = depth, .tall = tall, .foreign = true, .corner = try gpa.alloc(i16, (width + 1) * (depth + 1)) };
    errdefer w.deinit();
    try worldm.daylight(gpa, ctx);
    try check(p.pyr_set_fog(ctx, 0.0015, 127, 40)); // Meeresspiegel: 63 + 64
    for (materials, 1..) |m, i| {
        const mean = average(&pixels[m.faces[0]][0]);
        // Wasser: die Farbe tiefen Wassers statt der des Blocks
        try check(p.pyr_set_material(ctx, @intCast(i), &.{ .color = if (m.kind == 1) .{ 0.012, 0.05, 0.07 } else mean, .emission = m.glow, .kind = m.kind }));
    }
    if (texture != 0) try textures(gpa, ctx, pixels, materials, texture);

    const ids = try gpa.alloc(u32, cells.len + 1);
    defer gpa.free(ids);
    ids[0] = 0;
    for (cells, ids[1..]) |v, *id| try check(p.pyr_create_cell(ctx, &v, id));
    const all = try gpa.alloc(u32, grid.len);
    defer gpa.free(all);
    for (0..depth) |z| for (0..tall) |y| for (0..width) |x| {
        all[x + width * (y + tall * z)] = ids[grid[x + width * (z + depth * y)]];
    };
    try check(p.pyr_set_cells(ctx, &.{ 0, 0, 0 }, &f.size(), all.ptr));
    for (0..depth + 1) |z| for (0..width + 1) |x| {
        var y: usize = tall;
        while (y > 1 and all[@min(x, width - 1) + width * (y - 1 + tall * @min(z, depth - 1))] == 0) y -= 1;
        w.corner[x + (width + 1) * z] = @intCast(y * 16);
    };
    w.block = ids[1];
    for (lights) |l| try w.lights.append(gpa, l);
    try check(p.pyr_set_lights(ctx, w.lights.items.ptr, @intCast(w.lights.items.len)));
    return w;
}

fn take(rest: *[]align(1) const u8, T: type, n: usize) []align(1) const T {
    const b = n * @sizeOf(T);
    defer rest.* = rest.*[b..];
    return @ptrCast(rest.*[0..b]);
}

fn average(v: *align(1) const Pixels) [3]f32 {
    var s: @Vector(3, f32) = @splat(0);
    for (v) |q| {
        const c = @Vector(3, f32){ @floatFromInt(q[0]), @floatFromInt(q[1]), @floatFromInt(q[2]) } / @as(@Vector(3, f32), @splat(255));
        s += c * c;
    }
    return s / @as(@Vector(3, f32), @splat(v.len));
}

fn textures(gpa: Allocator, ctx: *p.Context, pixels: []align(1) const [2]Pixels, materials: []align(1) const Material, n: u32) !void {
    const count = @as(usize, n) * n;
    const grain = try gpa.alloc([3]f32, count); // Neigung in x und y, Helligkeit
    defer gpa.free(grain);
    noise(grain, n);
    const color = try gpa.alloc([4]u8, count);
    defer gpa.free(color);
    const surface = try gpa.alloc([4]u8, count);
    defer gpa.free(surface);
    var images: u32 = 0;
    for (materials, 1..) |m, i| {
        if (m.kind == 1) continue;
        for (0..3) |k| {
            var faces: u32 = 0;
            for (0..3) |j| if (m.faces[j] == m.faces[k]) {
                faces |= @as(u32, 1) << @intCast(j);
            };
            if (@ctz(faces) != k) continue; // schon mit einer früheren Seite
            scale(&pixels[m.faces[k]][0], color, n);
            scale(&pixels[m.faces[k]][1], surface, n);
            if (n > 64) for (color, surface, grain) |*c, *s, g| {
                for (c[0..3]) |*x| x.* = byte(@as(f32, @floatFromInt(x.*)) * (1 + 0.10 * g[2]));
                for (s[0..2], 0..) |*x, a| x.* = byte(@as(f32, @floatFromInt(x.*)) + 10 * g[a]);
                s[2] = byte(@as(f32, @floatFromInt(s[2])) - 8 * g[2]);
            };
            try check(p.pyr_set_texture(ctx, @intCast(i), faces, n, color.ptr, surface.ptr));
            images += 2;
        }
    }
    std.debug.print("{d} Texturen zu {d}x{d}\n", .{ images, n, n });
}
fn byte(x: f32) u8 {
    return @intFromFloat(std.math.clamp(x + 0.5, 0, 255));
}

/// Vergrößert zwischen den Pixelmitten, über den Rand hinweg; kleiner als 64: jeder n-te Pixel
fn scale(from: *align(1) const Pixels, to: [][4]u8, n: u32) void {
    if (n <= 64) {
        const step = 64 / n;
        for (0..n) |y| for (0..n) |x| {
            to[y * n + x] = from[y * step * 64 + x * step];
        };
        return;
    }
    const V = @Vector(4, f32);
    const f = 64 / @as(f32, @floatFromInt(n));
    for (0..n) |y| {
        const v = (@as(f32, @floatFromInt(y)) + 0.5) * f + 63.5;
        const j: usize = @intFromFloat(v);
        const b: V = @splat(edge(v - @floor(v)));
        for (0..n) |x| {
            const u = (@as(f32, @floatFromInt(x)) + 0.5) * f + 63.5;
            const i: usize = @intFromFloat(u);
            const a: V = @splat(edge(u - @floor(u)));
            const one: V = @splat(1);
            const top = pixel(from, i, j) * (one - a) + pixel(from, i + 1, j) * a;
            const low = pixel(from, i, j + 1) * (one - a) + pixel(from, i + 1, j + 1) * a;
            const q: @Vector(4, u8) = @intFromFloat(top * (one - b) + low * b + @as(V, @splat(0.5)));
            to[y * n + x] = q;
        }
    }
}
fn edge(t: f32) f32 {
    return t * t * (3 - 2 * t);
}
fn pixel(from: *align(1) const Pixels, x: usize, y: usize) @Vector(4, f32) {
    return @floatFromInt(@as(@Vector(4, u8), from[(y & 63) * 64 + (x & 63)]));
}

/// Korn unterhalb der 64er-Pixel: Oktaven bis hinunter zum einzelnen Pixel, kachelbar
fn noise(out: [][3]f32, n: u32) void {
    @memset(out, .{ 0, 0, 0 });
    var cells: u32 = 64;
    var strength: f32 = 1;
    while (cells <= n) : (cells *= 2) {
        const f = @as(f32, @floatFromInt(cells)) / @as(f32, @floatFromInt(n));
        for (0..n) |y| {
            const v = @as(f32, @floatFromInt(y)) * f;
            const j: u32 = @intFromFloat(v);
            const b = edge(v - @floor(v));
            for (0..n) |x| {
                const u = @as(f32, @floatFromInt(x)) * f;
                const i: u32 = @intFromFloat(u);
                const a = edge(u - @floor(u));
                const q = [4]f32{ hash(i, j, cells), hash(i + 1, j, cells), hash(i, j + 1, cells), hash(i + 1, j + 1, cells) };
                const g = &out[y * n + x];
                g[0] -= strength * ((q[1] - q[0]) * (1 - b) + (q[3] - q[2]) * b);
                g[1] -= strength * ((q[2] - q[0]) * (1 - a) + (q[3] - q[1]) * a);
                g[2] += strength * ((q[0] * (1 - a) + q[1] * a) * (1 - b) + (q[2] * (1 - a) + q[3] * a) * b);
            }
        }
        strength *= 0.7;
    }
}
fn hash(x: u32, y: u32, n: u32) f32 {
    var h = (x % n) *% 0x9E3779B1 ^ (y % n) *% 0x85EBCA77 ^ n *% 0xC2B2AE3D;
    h = (h ^ h >> 15) *% 0x2C1B3C6D;
    h = (h ^ h >> 12) *% 0x297A2D39;
    return @as(f32, @floatFromInt(h >> 16)) / 32768 - 1;
}
