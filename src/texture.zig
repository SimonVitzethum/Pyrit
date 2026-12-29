//! Texturen für Voxelflächen: Mipmaps, BC7-Kompression und CUDA-Texturobjekte.
//! Eine Kachel deckt eine Einheit der Welt.

const std = @import("std");
const Allocator = std.mem.Allocator;
const cuda = @import("cuda.zig");
const gpu = @import("gpu.zig");
const system = @import("system.zig");
const Gpu = gpu.Gpu;

pub const Image = struct { array: cuda.CUmipmappedArray = null, object: u64 = 0, bytes: usize = 0 };
/// Farbe und Oberfläche für Seiten, oben und unten; so liegt es auch auf der GPU
pub const Set = [3][2]u64;

const V4 = @Vector(4, f32);

/// Komprimierte Textur: Kopf, Stufen der Farbe, Stufen der Oberfläche, jede bis 4x4 hinunter
pub const Head = extern struct { magic: u32 = 0x31547950, size: u32, surface: u32, mean: [3]f32, _: [2]u32 = @splat(0) };

fn chain(size: u32) usize {
    var bytes: usize = 0;
    var s: usize = size;
    while (s >= 4) : (s /= 2) bytes += s * s;
    return bytes;
}
pub fn length(size: u32, surface: bool) usize {
    return @sizeOf(Head) + chain(size) * (1 + @as(usize, @intFromBool(surface)));
}
pub fn validSize(size: u32) bool {
    return size >= 4 and size <= 4096 and std.math.isPowerOfTwo(size);
}

pub fn compress(gpa: Allocator, size: u32, color: []const [4]u8, surface: ?[]const [4]u8, out: []u8) !void {
    var sum: @Vector(3, f64) = @splat(0);
    for (color) |p| {
        const x = @Vector(3, f64){ @floatFromInt(p[0]), @floatFromInt(p[1]), @floatFromInt(p[2]) } / @as(@Vector(3, f64), @splat(255));
        sum += x * x;
    }
    const mean: @Vector(3, f32) = @floatCast(sum / @as(@Vector(3, f64), @splat(@floatFromInt(color.len))));
    const level = try gpa.alloc(V4, color.len);
    defer gpa.free(level);
    @memcpy(out[0..@sizeOf(Head)], std.mem.asBytes(&Head{ .size = size, .surface = @intFromBool(surface != null), .mean = mean }));
    const n = chain(size);
    squeeze(level, size, color, true, out[@sizeOf(Head)..][0..n]);
    if (surface) |x| squeeze(level, size, x, false, out[@sizeOf(Head) + n ..][0..n]);
}

fn squeeze(level: []V4, size: u32, pixels: []const [4]u8, color: bool, out: []u8) void {
    // Mittel in linearem Licht; bei Oberflächen und Höhen je Kanal
    for (level, pixels) |*a, b| {
        a.* = @floatFromInt(@as(@Vector(4, u8), b));
        a.* /= @splat(255);
        if (color) a.* = light(a.*);
    }
    var s: usize = size;
    var to: usize = 0;
    while (s >= 4) {
        const n = s / 4;
        for (0..n) |y| for (0..n) |x| {
            var b: [16]V4 = undefined;
            for (&b, 0..) |*q, i| {
                q.* = level[(y * 4 + i / 4) * s + x * 4 + i % 4];
                if (color) q.* = .{ @sqrt(q[0]), @sqrt(q[1]), @sqrt(q[2]), q[3] };
            }
            out[to..][0..16].* = encode(&b);
            to += 16;
        };
        s /= 2;
        for (0..s) |y| for (0..s) |x| {
            const a = level[2 * y * 2 * s + 2 * x ..];
            const b = level[(2 * y + 1) * 2 * s + 2 * x ..];
            var q = (a[0] + a[1] + b[0] + b[1]) * @as(V4, @splat(0.25));
            if (!color) q[2] = rougher(q[2], .{ a[0], a[1], b[0], b[1] }, q);
            level[y * s + x] = q;
        };
    }
}
fn light(x: V4) V4 {
    return .{ x[0] * x[0], x[1] * x[1], x[2] * x[2], x[3] };
}

/// Farbe und, wenn vorhanden, Oberfläche einer komprimierten Textur
/// Was `load` nebenher braucht
pub const Bench = struct {
    lock: system.Mutex = .{},
    stream: cuda.CUstream = null,
    event: cuda.CUevent = null,
    room: ?[*]u8 = null,
    bytes: usize = 0,

    fn open(q: *Bench, g: *Gpu, bytes: usize) !void {
        if (q.stream == null) try g.check(g.cu.cuStreamCreate(&q.stream, 1));
        if (q.event == null) try g.check(g.cu.cuEventCreate(&q.event, 0));
        if (bytes <= q.bytes) return;
        if (q.room) |x| _ = g.cu.cuMemFreeHost(x);
        q.room = null;
        q.bytes = 0;
        var x: ?*anyopaque = null;
        try g.check(g.cu.cuMemHostAlloc(&x, bytes, 0));
        q.room = @ptrCast(x);
        q.bytes = bytes;
    }
    /// Fragt nach, statt im Treiber zu warten: dort stünde sonst auch der Faden, der die Bilder aufgibt
    fn wait(q: *Bench, g: *Gpu) !void {
        try g.check(g.cu.cuEventRecord(q.event, q.stream));
        while (true) {
            const r = g.cu.cuEventQuery(q.event);
            if (r != cuda.error_not_ready) return g.check(r);
            system.sleep(0.2);
        }
    }
    pub fn close(q: *Bench, g: *Gpu) void {
        if (q.room) |x| _ = g.cu.cuMemFreeHost(x);
        if (q.event != null) _ = g.cu.cuEventDestroy_v2(q.event);
        if (q.stream != null) _ = g.cu.cuStreamDestroy_v2(q.stream);
        q.* = .{};
    }
};
pub const Loaded = struct { images: [2]Image, mean: [3]f32 };
/// `aside`: neben den Bildern her, aus einem anderen Faden. Der einfache Weg wartet auf das laufende Bild und
/// hält so lange den Treiber fest.
pub fn load(g: *Gpu, data: []const u8, aside: bool) !Loaded {
    var h: Head = undefined;
    @memcpy(std.mem.asBytes(&h), data[0..@sizeOf(Head)]);
    const n = chain(h.size);
    var out: [2]Image = .{ .{}, .{} };
    errdefer for (&out) |*i| destroy(g, i);
    const b = if (aside) &g.bench else null;
    if (b) |q| q.lock.lock();
    defer if (b) |q| q.lock.unlock();
    var from = data;
    if (b) |q| {
        try q.open(g, data.len);
        @memcpy(q.room.?[0..data.len], data);
        from = q.room.?[0..data.len];
    }
    {
        errdefer if (b) |q| {
            _ = g.cu.cuStreamSynchronize(q.stream);
        };
        for (out[0 .. 1 + h.surface], 0..) |*i, k| try create(g, i, h.size, from[@sizeOf(Head) + k * n ..][0..n], k == 0, if (b) |q| q.stream else null);
        if (b) |q| try q.wait(g);
    }
    return .{ .images = out, .mean = h.mean };
}
pub fn check(data: []const u8) bool {
    if (data.len < @sizeOf(Head)) return false;
    var h: Head = undefined;
    @memcpy(std.mem.asBytes(&h), data[0..@sizeOf(Head)]);
    return h.magic == (Head{ .size = 0, .surface = 0, .mean = undefined }).magic and validSize(h.size) and h.surface <= 1 and data.len == length(h.size, h.surface == 1);
}

const vault = @import("vault.zig").allocator;
/// Leere Bilder, die schon auf der Karte liegen: ein neues anzulegen hält manchmal den ganzen Treiber auf
pub const Rack = struct {
    lock: @import("system.zig").Mutex = .{},
    list: [2]std.ArrayList(Image) = @splat(.empty), // Farbe, Oberfläche
    size: u32 = 0,

    /// Hält je `count` Bilder von Farbe und Oberfläche bereit
    pub fn fill(q: *Rack, g: *Gpu, size: u32, count: usize) !void {
        if (size != q.size) q.empty(g);
        for (&q.list, 0..) |*l, k| while (true) {
            q.lock.lock();
            q.size = size;
            const full = l.items.len >= count;
            q.lock.unlock();
            if (full) break;
            var x: Image = .{};
            errdefer destroy(g, &x);
            try make(g, &x, size, k == 0);
            q.lock.lock();
            defer q.lock.unlock();
            try l.append(vault, x);
        };
    }
    fn take(q: *Rack, size: u32, color: bool) ?Image {
        q.lock.lock();
        defer q.lock.unlock();
        return if (size == q.size) q.list[@intFromBool(!color)].pop() else null;
    }
    pub fn empty(q: *Rack, g: *Gpu) void {
        q.lock.lock();
        defer q.lock.unlock();
        for (&q.list) |*l| {
            for (l.items) |*x| destroy(g, x);
            l.clearAndFree(vault);
        }
    }
};
fn make(g: *Gpu, out: *Image, size: u32, color: bool) !void {
    const levels: c_uint = @ctz(size) - 1;
    const bytes = chain(size);
    try g.room(bytes);
    out.bytes = bytes;
    const shape = cuda.ArrayDescriptor{ .width = size, .height = size, .format = if (color) cuda.format_bc7_srgb else cuda.format_bc7, .channels = 4 };
    const r = g.cu.cuMipmappedArrayCreate(&out.array, &shape, levels);
    if (r == cuda.error_out_of_memory) {
        out.array = null;
        return g.noMemory(bytes);
    }
    try g.check(r);
    const from = cuda.ResourceDescriptor{ .array = out.array };
    const how = cuda.TextureDescriptor{ .flags = cuda.texture_normalized | if (color) cuda.texture_srgb else 0, .max_level = @floatFromInt(levels - 1) };
    try g.check(g.cu.cuTexObjectCreate(&out.object, &from, &how, null));
}
fn create(g: *Gpu, out: *Image, size: u32, blocks: []const u8, color: bool, stream: cuda.CUstream) !void {
    const levels: c_uint = @ctz(size) - 1;
    if (g.rack.take(size, color)) |x| out.* = x else try make(g, out, size, color);
    var at: usize = 0;
    for (0..levels) |k| {
        const n = @as(usize, size) >> @intCast(k + 2);
        var to: cuda.CUarray = null;
        try g.check(g.cu.cuMipmappedArrayGetLevel(&to, out.array, @intCast(k)));
        const copy = cuda.Copy2D{ .src_type = 1, .src_host = blocks[at..].ptr, .src_pitch = n * 16, .dst_type = 3, .dst_array = to, .width_bytes = n * 16, .height = n };
        try g.check(if (stream != null) g.cu.cuMemcpy2DAsync_v2(&copy, stream) else g.cu.cuMemcpy2D_v2(&copy));
        at += n * n * 16;
    }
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
