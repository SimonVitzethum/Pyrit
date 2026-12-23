//! Texturen für Voxelflächen: Mipmaps, BC7-Kompression und CUDA-Texturobjekte.
//! Eine Kachel deckt eine Einheit der Welt.

const std = @import("std");
const Allocator = std.mem.Allocator;
const cuda = @import("cuda.zig");
const gpu = @import("gpu.zig");
const Gpu = gpu.Gpu;

pub const Image = struct { array: cuda.CUmipmappedArray = null, object: u64 = 0, bytes: usize = 0 };
/// Farbe und Oberfläche für Seiten, oben und unten; so liegt es auch auf der GPU
pub const Set = [3][2]u64;

const V4 = @Vector(4, f32);

/// `size`: Zweierpotenz, 4 bis 4096. Legt alle Stufen bis 4x4 an.
pub fn create(gpa: Allocator, g: *Gpu, size: u32, pixels: []const [4]u8, color: bool) !Image {
    var bytes: usize = 0;
    var levels: c_uint = 0;
    var s = size;
    while (s >= 4) : (s /= 2) {
        bytes += @as(usize, s) * s;
        levels += 1;
    }
    try g.room(bytes);
    var out = Image{ .bytes = bytes };
    errdefer destroy(g, &out);
    const shape = cuda.ArrayDescriptor{ .width = size, .height = size, .format = if (color) cuda.format_bc7_srgb else cuda.format_bc7, .channels = 4 };
    const r = g.cu.cuMipmappedArrayCreate(&out.array, &shape, levels);
    if (r == cuda.error_out_of_memory) {
        out.array = null;
        return g.noMemory(bytes);
    }
    try g.check(r);
    // Mittel in linearem Licht; bei Oberflächen je Kanal
    var level = try gpa.alloc(V4, pixels.len);
    defer gpa.free(level);
    for (level, pixels) |*a, b| {
        a.* = @floatFromInt(@as(@Vector(4, u8), b));
        a.* /= @splat(255);
        if (color) a.* *= a.*;
    }
    const blocks = try gpa.alloc([16]u8, @as(usize, size / 4) * (size / 4));
    defer gpa.free(blocks);
    s = size;
    for (0..levels) |k| {
        const n = s / 4;
        for (0..n) |y| for (0..n) |x| {
            var b: [16]V4 = undefined;
            for (&b, 0..) |*q, i| {
                q.* = level[(y * 4 + i / 4) * s + x * 4 + i % 4];
                if (color) q.* = @sqrt(q.*);
            }
            blocks[y * n + x] = encode(&b);
        };
        var to: cuda.CUarray = null;
        try g.check(g.cu.cuMipmappedArrayGetLevel(&to, out.array, @intCast(k)));
        try g.check(g.cu.cuMemcpy2D_v2(&.{ .src_type = 1, .src_host = blocks.ptr, .src_pitch = n * 16, .dst_type = 3, .dst_array = to, .width_bytes = n * 16, .height = n }));
        s /= 2;
        for (0..s) |y| for (0..s) |x| {
            const a = level[2 * y * 2 * s + 2 * x ..];
            const b = level[(2 * y + 1) * 2 * s + 2 * x ..];
            var q = (a[0] + a[1] + b[0] + b[1]) * @as(V4, @splat(0.25));
            if (!color) q[2] = rougher(q[2], .{ a[0], a[1], b[0], b[1] }, q);
            level[y * s + x] = q;
        };
    }
    const from = cuda.ResourceDescriptor{ .array = out.array };
    const how = cuda.TextureDescriptor{ .flags = cuda.texture_normalized | if (color) cuda.texture_srgb else 0, .max_level = @floatFromInt(levels - 1) };
    try g.check(g.cu.cuTexObjectCreate(&out.object, &from, &how, null));
    return out;
}

/// Was an Normalen beim Verkleinern verlorengeht, wird Rauheit: sonst flimmert es in der Ferne.
fn rougher(mean: f32, four: [4]V4, q: V4) f32 {
    var spread: f32 = 0;
    for (four) |p| {
        const x = (p[0] - q[0]) * 2;
        const y = (p[1] - q[1]) * 2;
        spread += x * x + y * y;
    }
    const a = mean * mean;
    return @min(1, @sqrt(@sqrt(a * a + spread * 0.25)));
}

pub fn destroy(g: *Gpu, i: *Image) void {
    if (i.object != 0) _ = g.cu.cuTexObjectDestroy(i.object);
    if (i.array != null) _ = g.cu.cuMipmappedArrayDestroy(i.array);
    i.* = .{};
}

/// BC7, Art 6: eine Farbstrecke mit 16 Stufen über alle vier Kanäle
fn encode(b: *const [16]V4) [16]u8 {
    var mean: V4 = @splat(0);
    for (b) |p| mean += p;
    mean *= @splat(1.0 / 16.0);
    // Hauptachse durch wiederholtes Anwenden der Streuung
    var axis: V4 = .{ 1, 1, 1, 1 };
    for (0..3) |_| {
        var n: V4 = @splat(1e-9);
        for (b) |p| {
            const d = p - mean;
            n += d * @as(V4, @splat(@reduce(.Add, d * axis)));
        }
        axis = n / @as(V4, @splat(@reduce(.Max, @abs(n))));
    }
    axis /= @splat(@sqrt(@reduce(.Add, axis * axis)));
    var lo: f32 = 0;
    var hi: f32 = 0;
    for (b) |p| {
        const t = @reduce(.Add, (p - mean) * axis);
        lo = @min(lo, t);
        hi = @max(hi, t);
    }
    var end: [2]@Vector(4, u8) = undefined; // 7 Bit und ein gemeinsames unteres
    var low: [2]u1 = undefined;
    for (&end, &low, [2]f32{ lo, hi }) |*e, *l, t| {
        const want = std.math.clamp(mean + axis * @as(V4, @splat(t)), @as(V4, @splat(0)), @as(V4, @splat(1))) * @as(V4, @splat(255));
        var best: f32 = std.math.inf(f32);
        for ([2]u1{ 0, 1 }) |bit| {
            const c = std.math.clamp(@round((want - @as(V4, @splat(@as(f32, bit)))) * @as(V4, @splat(0.5))), @as(V4, @splat(0)), @as(V4, @splat(127)));
            const d = c * @as(V4, @splat(2)) + @as(V4, @splat(@as(f32, bit))) - want;
            const miss = @reduce(.Add, d * d);
            if (miss < best) {
                best = miss;
                e.* = @intFromFloat(c);
                l.* = bit;
            }
        }
    }
    var p: [2]V4 = undefined;
    for (&p, end, low) |*q, e, l| q.* = (@as(V4, @floatFromInt(e)) * @as(V4, @splat(2)) + @as(V4, @splat(@as(f32, l)))) / @as(V4, @splat(255));
    const d = p[1] - p[0];
    const dd = @reduce(.Add, d * d);
    var index: [16]u4 = undefined;
    for (&index, b) |*i, q| i.* = if (dd == 0) 0 else @intFromFloat(std.math.clamp(@reduce(.Add, (q - p[0]) * d) / dd, 0, 1) * 15 + 0.5);
    if (index[0] >= 8) { // sein oberstes Bit wird nicht gespeichert
        std.mem.swap(@Vector(4, u8), &end[0], &end[1]);
        std.mem.swap(u1, &low[0], &low[1]);
        for (&index) |*i| i.* = 15 - i.*;
    }
    var out: u128 = 0x40;
    var at: u7 = 7;
    for (0..4) |c| for (end) |e| {
        const v: [4]u8 = e;
        out |= @as(u128, v[c]) << at;
        at += 7;
    };
    for (low) |l| {
        out |= @as(u128, l) << at;
        at += 1;
    }
    for (index, 0..) |i, k| {
        out |= @as(u128, i) << at;
        at +|= if (k == 0) 3 else 4;
    }
    return @bitCast(out);
}

test "BC7: Kopf und Verankerung" {
    var b: [16]V4 = undefined;
    for (&b, 0..) |*p, i| p.* = @splat(1 - @as(f32, @floatFromInt(i)) / 15);
    const v: u128 = @bitCast(encode(&b));
    try std.testing.expectEqual(@as(u128, 0x40), v & 0x7f);
    // fallender Verlauf: die Enden sind getauscht, die Nummern steigen
    try std.testing.expectEqual(@as(u128, 0), v >> 65 & 7);
    try std.testing.expectEqual(@as(u128, 15), v >> 124);
    try std.testing.expect(v >> 7 & 127 == 127 and v >> 14 & 127 == 0);
}
