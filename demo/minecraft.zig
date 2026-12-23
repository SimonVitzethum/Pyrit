//! Blöcke, Texturen und Stoffe aus einem Texturpaket, vorbereitet von bench/minecraft/world.py

const std = @import("std");
const Allocator = std.mem.Allocator;
const p = @import("pyrit");
const worldm = @import("world.zig");
const regions = @import("regions.zig");
const check = worldm.check;
const tall = regions.tall;

const Material = extern struct { faces: [3]u32, kind: u32, glow: f32, clear: [3]f32, ior: f32 };
const Pixels = [64 * 64][4]u8;

pub const Pack = struct {
    images: []align(1) const [2]Pixels,
    materials: []align(1) const Material,
    cells: []align(1) const [4096]u16,
    states: []const regions.State,
    water: []bool,
    looks: []p.Look, // Mittel je Material, [0] ist Luft
    rock: u16,

    pub fn open(gpa: Allocator, dir: []const u8) !Pack {
        const data = try regions.load(gpa, dir, "stoffe.bin"); // bleibt bis zum Ende
        const h: *const [5]u32 = @ptrCast(data.ptr);
        var rest: []align(1) const u8 = data[20..];
        var q: Pack = undefined;
        if (rest.len != @as(usize, h[0]) * 2 * @sizeOf(Pixels) + @as(usize, h[1]) * @sizeOf(Material) + @as(usize, h[2]) * 8192 + @as(usize, h[3]) * @sizeOf(regions.State)) return error.BadFile;
        q.images = take(&rest, [2]Pixels, h[0]);
        q.materials = take(&rest, Material, h[1]);
        q.cells = take(&rest, [4096]u16, h[2]);
        const states = try gpa.alloc(regions.State, h[3]);
        @memcpy(states, take(&rest, regions.State, h[3]));
        q.states = states;
        q.rock = @intCast(h[4]);
        q.water = try gpa.alloc(bool, h[1] + 1);
        q.water[0] = false;
        q.looks = try gpa.alloc(p.Look, h[1] + 1);
        q.looks[0] = .{ .side = @splat(0), .top = @splat(0) };
        for (q.materials, q.water[1..], q.looks[1..]) |m, *w, *l| {
            w.* = m.kind == 1 or m.kind == 3;
            l.* = .{ .side = if (m.kind == 3) m.clear else average(&q.images[m.faces[0]][0]), .top = if (m.kind == 3) m.clear else average(&q.images[m.faces[1]][0]), .kind = m.kind, .emission = m.glow };
        }
        return q;
    }
};

fn take(rest: *[]align(1) const u8, T: type, n: usize) []align(1) const T {
    const b = n * @sizeOf(T);
    defer rest.* = rest.*[b..];
    return @ptrCast(rest.*[0..b]);
}
pub fn average(v: *align(1) const Pixels) [3]f32 {
    var s: @Vector(3, f32) = @splat(0);
    for (v) |q| {
        const c = @Vector(3, f32){ @floatFromInt(q[0]), @floatFromInt(q[1]), @floatFromInt(q[2]) } / @as(@Vector(3, f32), @splat(255));
        s += c * c;
    }
    return s / @as(@Vector(3, f32), @splat(v.len));
}

/// Vergrößert und komprimiert die Texturen einmal; danach liegen sie fertig in `texturen-N.bin`
pub fn textures(gpa: Allocator, ctx: *p.Context, dir: []const u8, pixels: []align(1) const [2]Pixels, materials: []align(1) const Material, n: u32) !void {
    const Work = struct {
        gpa: Allocator,
        pixels: []align(1) const [2]Pixels,
        images: []const u32,
        grain: [][3]f32,
        out: []u8,
        n: u32,
        fn run(w: *const @This(), i: usize) void {
            w.one(i) catch std.debug.panic("Arbeitsspeicher reicht nicht", .{});
        }
        fn one(w: *const @This(), i: usize) !void {
            const count = @as(usize, w.n) * w.n;
            const color = try w.gpa.alloc([4]u8, count);
            defer w.gpa.free(color);
            const surface = try w.gpa.alloc([4]u8, count);
            defer w.gpa.free(surface);
            const from = &w.pixels[w.images[i]];
            scale(&from[0], color, w.n);
            scale(&from[1], surface, w.n);
            if (w.n > 64) for (color, surface, w.grain) |*c, *s, g| {
                for (c[0..3]) |*x| x.* = byte(@as(f32, @floatFromInt(x.*)) * (1 + 0.10 * g[2]));
                for (s[0..2], 0..) |*x, a| x.* = byte(@as(f32, @floatFromInt(x.*)) + 10 * g[a]);
                s[2] = byte(@as(f32, @floatFromInt(s[2])) - 8 * g[2]);
            };
            const bytes = p.pyr_texture_bytes(w.n, 1);
            try check(p.pyr_compress_texture(w.n, color.ptr, surface.ptr, w.out[i * bytes ..].ptr));
        }
    };
    // Welche Bilder braucht es?
    const place = try gpa.alloc(u32, pixels.len);
    defer gpa.free(place);
    @memset(place, std.math.maxInt(u32));
    var images: std.ArrayList(u32) = .empty;
    defer images.deinit(gpa);
    for (materials) |m| if (m.kind == 0) for (m.faces) |f| if (place[f] == std.math.maxInt(u32)) {
        place[f] = @intCast(images.items.len);
        try images.append(gpa, f);
    };
    const bytes = p.pyr_texture_bytes(n, 1);
    if (bytes == 0) return error.Usage;
    var name: [40]u8 = undefined;
    // Kennung: Inhalt und Verfahren
    var key = std.hash.Wyhash.init(3);
    key.update(std.mem.sliceAsBytes(pixels));
    key.update(std.mem.sliceAsBytes(images.items));
    const file = try regions.Cached.open(dir, try std.fmt.bufPrint(&name, "texturen-{d}.bin", .{n}), images.items.len * bytes, key.final());
    defer file.close();
    if (!file.ready) {
        const grain = try gpa.alloc([3]f32, @as(usize, n) * n); // Neigung in x und y, Helligkeit
        defer gpa.free(grain);
        noise(grain, n);
        regions.parallel(images.items.len, 20, &Work{ .gpa = gpa, .pixels = pixels, .images = images.items, .grain = grain, .out = file.data, .n = n }, Work.run);
        file.finish();
    }
    var count: u32 = 0;
    const first = try gpa.alloc([2]u32, images.items.len); // Stoff und Seite, die das Bild schon haben
    defer gpa.free(first);
    @memset(first, .{ 0, 0 });
    for (materials, 1..) |m, i| {
        if (m.kind != 0) continue;
        for (0..3) |k| {
            var faces: u32 = 0;
            for (0..3) |j| if (m.faces[j] == m.faces[k]) {
                faces |= @as(u32, 1) << @intCast(j);
            };
            if (@ctz(faces) != k) continue; // schon mit einer früheren Seite
            const j = place[m.faces[k]];
            if (first[j][0] != 0) {
                try check(p.pyr_share_texture(ctx, @intCast(i), faces, first[j][0], first[j][1]));
                continue;
            }
            try check(p.pyr_set_compressed_texture(ctx, @intCast(i), faces, file.data[j * bytes ..].ptr, bytes));
            first[j] = .{ @intCast(i), @as(u32, 1) << @intCast(k) };
            count += 2;
        }
    }
    std.debug.print("{d} Texturen zu {d}x{d}{s}\n", .{ count, n, n, if (file.ready) " aus dem Zwischenspeicher" else "" });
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
