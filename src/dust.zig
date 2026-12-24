//! Teilchen: Rauch, Funken, Regen, Splitter. Sie gehören nicht zur Welt aus Dreiecken, sondern
//! werden nach der Kantenglättung über das Bild gelegt; ihr Licht holen sie sich mit Strahlen.
const std = @import("std");
const gpu = @import("gpu.zig");
const texture = @import("texture.zig");
const Gpu = gpu.Gpu;
const gpa = std.heap.c_allocator;

pub const Particle = extern struct {
    position: [3]f32,
    size: f32,
    axis: [3]f32 = @splat(0),
    angle: f32 = 0,
    color: [3]f32 = @splat(1),
    opacity: f32 = 1,
    emission: f32 = 0,
    softness: f32 = 0,
    sprite: u32 = 0,
    id: u32 = 0,
};
comptime {
    std.debug.assert(@sizeOf(Particle) == 64);
}
pub const most = 1 << 18;
pub const most_sprites = 1024;
/// Teilchen je Zeile eines Durchlaufs
pub const row = 512;
const tile = 32;
const memory_entries = 1 << 19;
const list_room = 1 << 22;
const most_balls = 1 << 15;
/// Karte der Schatten: drei Ebenen, Texel 1/8, 1/2 und 2 Einheiten groß, je 16 Bytes; wiederholt sich
const veil_bytes = 3 * 512 * 512 * 16;
const V3 = @Vector(3, f32);

pub const Dust = struct {
    list: gpu.Ptr = 0,
    light: gpu.Ptr = 0,
    seen: gpu.Ptr = 0,
    room: u32 = 0, // Teilchen, für die das reicht
    memory: gpu.Ptr = 0,
    lists: gpu.Ptr = 0,
    tiles: gpu.Ptr = 0,
    tiles_bytes: usize = 0,
    tiles_count: usize = 0,
    front: gpu.Ptr = 0,
    pixels: usize = 0,
    veil: gpu.Ptr = 0,
    index: gpu.Ptr = 0,
    points: gpu.Ptr = 0, // Kugeln für Spiegel und Glas, dahinter ihre eine Instanz
    accel: gpu.Buffer = .{},
    scene: gpu.Buffer = .{},
    balls: std.ArrayList([4]f32) = .empty,
    ball_of: std.ArrayList(u32) = .empty,
    sprites: gpu.Ptr = 0,
    images: [most_sprites]texture.Image = @splat(.{}),
    old: std.ArrayList(texture.Image) = .empty, // ersetzt; ein Bild könnte sie noch lesen
    count: u32 = 0,
    frame: u32 = 0, // das letzte Bild mit Teilchen
    shades: bool = false,
    handle: u64 = 0, // Szene der Kugeln
    glow_count: u32 = 0,
    glows: @FieldType(gpu.Params, "glows") = undefined,
    keys: std.ArrayList([2]u32) = .empty,
    other: std.ArrayList([2]u32) = .empty,
    sorted: std.ArrayList(Particle) = .empty,

    pub fn deinit(d: *Dust, g: *Gpu) void {
        inline for (.{ "list", "light", "seen", "memory", "lists", "tiles", "sprites", "front", "veil", "index", "points" }) |f| g.free(&@field(d, f));
        d.accel.deinit(g);
        d.scene.deinit(g);
        d.balls.deinit(gpa);
        d.ball_of.deinit(gpa);
        for (&d.images) |*i| texture.destroy(g, i);
        for (d.old.items) |*i| texture.destroy(g, i);
        d.old.deinit(gpa);
        d.keys.deinit(gpa);
        d.other.deinit(gpa);
        d.sorted.deinit(gpa);
    }

    pub fn set(d: *Dust, g: *Gpu, eye: [3]f32, pixel: f32, all: []const Particle) !void {
        d.count = 0;
        if (all.len == 0) return;
        if (all.len > most) {
            gpu.setMessage("mehr als {d} Teilchen", .{most});
            return error.Invalid;
        }
        try d.keys.resize(gpa, all.len);
        try d.other.resize(gpa, all.len);
        try d.sorted.resize(gpa, all.len);
        for (all, d.keys.items, 0..) |*p, *k, i| {
            const v: @Vector(3, f32) = @as(@Vector(3, f32), p.position) - @as(@Vector(3, f32), eye);
            const far = @reduce(.Add, v * v);
            const s = far + p.size + @reduce(.Add, @as(@Vector(3, f32), p.axis)) + p.angle + p.color[0] + p.color[1] + p.color[2] + p.emission;
            if (!std.math.isFinite(s) or !(p.size > 0) or !(p.opacity >= 0 and p.opacity <= 1) or !(p.softness >= 0 and p.softness <= 1) or !(p.emission >= 0) or p.sprite >= most_sprites) {
                gpu.setMessage("Teilchen {d}: Größe über 0, Deckkraft und Weichheit in 0..1, Leuchten ab 0, Bild unter {d}", .{ i, most_sprites });
                return error.Invalid;
            }
            k.* = .{ @bitCast(far), @intCast(i) };
        }
        for (0..3) |pass| { // nach Abstand; positive Kommazahlen ordnen sich wie ihre Bits
            var at: [2048]u32 = @splat(0);
            const shift: u5 = @intCast(11 * pass);
            for (d.keys.items) |k| at[k[0] >> shift & 2047] += 1;
            var sum: u32 = 0;
            for (&at) |*a| {
                const n = a.*;
                a.* = sum;
                sum += n;
            }
            for (d.keys.items) |k| {
                const a = &at[k[0] >> shift & 2047];
                d.other.items[a.*] = k;
                a.* += 1;
            }
            std.mem.swap(@TypeOf(d.keys), &d.keys, &d.other);
        }
        for (d.keys.items, d.sorted.items) |k, *p| p.* = all[k[1]];
        const n: u32 = @intCast(all.len);
        if (n > d.room) {
            const room = @min(most, std.math.ceilPowerOfTwoAssert(u32, @max(n, 1024)));
            d.room = 0;
            inline for (.{ .{ "list", 64 }, .{ "light", 48 }, .{ "seen", 64 } }) |x| {
                g.free(&@field(d, x[0]));
                @field(d, x[0]) = try g.alloc(@as(usize, room) * x[1]);
            }
            d.room = room;
        }
        if (d.memory == 0) d.memory = try g.allocZero(memory_entries * 20);
        if (d.lists == 0) d.lists = try g.alloc(list_room * 4);
        if (d.sprites == 0) d.sprites = try g.allocZero(most_sprites * 12);
        try g.write(d.list, std.mem.sliceAsBytes(d.sorted.items));
        d.gather(eye);
        d.shades = for (d.sorted.items) |*x| {
            if (x.size >= smallest and x.opacity > 0) break true;
        } else false;
        try d.mirror(g, eye, pixel);
        d.count = n;
    }
    /// Kugeln für Spiegel und Glas: Regen und Schnee sieht man darin nicht, auch nichts unter zwei Pixeln
    fn mirror(d: *Dust, g: *Gpu, eye: [3]f32, pixel: f32) !void {
        d.balls.clearRetainingCapacity();
        d.ball_of.clearRetainingCapacity();
        d.handle = 0;
        const least = 4 * pixel * pixel;
        for (d.sorted.items, 0..) |*x, i| if (x.size >= smallest) {
            const v: V3 = x.axis;
            const o = @as(V3, x.position) - @as(V3, eye);
            if (x.size * x.size < least * @reduce(.Add, o * o)) continue;
            if (d.balls.items.len == most_balls) break;
            try d.balls.append(gpa, .{ x.position[0], x.position[1], x.position[2], 0.5 * (x.size + @sqrt(@reduce(.Add, v * v))) });
            try d.ball_of.append(gpa, @intCast(i));
        };
        const k = d.balls.items.len;
        if (k == 0) return;
        if (d.points == 0) d.points = try g.alloc(most_balls * 16 + 80);
        if (d.index == 0) d.index = try g.alloc(most_balls * 4);
        try g.write(d.points, std.mem.sliceAsBytes(d.balls.items));
        try g.write(d.index, std.mem.sliceAsBytes(d.ball_of.items));
        d.handle = try g.buildSpheres(&d.accel, &d.scene, d.points, k, d.points + most_balls * 16);
    }

    pub fn setSprite(d: *Dust, g: *Gpu, index: u32, size: u32, image: texture.Image) !void {
        if (d.sprites == 0) d.sprites = try g.allocZero(most_sprites * 12);
        try d.old.ensureUnusedCapacity(gpa, 1);
        try g.write(d.sprites + index * 8, std.mem.asBytes(&image.object));
        try g.write(d.sprites + most_sprites * 8 + index * 4, std.mem.asBytes(&@as(f32, @floatFromInt(size))));
        d.old.appendAssumeCapacity(d.images[index]);
        d.images[index] = image;
    }

    /// Trägt ein, was die Durchläufe brauchen; danach zeigt das Bild die Teilchen von jetzt.
    pub fn prepare(d: *Dust, g: *Gpu, p: *gpu.Params) !void {
        p.dust_count = d.count;
        p.dust_words = (d.count + 31) / 32;
        p.dust_wide = (p.width + tile - 1) / tile;
        const n = @as(usize, p.dust_wide) * ((p.height + tile - 1) / tile);
        // je Kachel: wie weit sie reicht, welche Wörter belegt sind, der Kopf ihrer Liste, dann ein Bit je Teilchen. Die Bits sind
        // zwischen zwei Bildern alle null, ihr Zeilenmaß darf sich ändern; der feste Teil steht davor.
        const front = n * (4 + most / 32 / 32 * 4 + 8);
        const bytes = front + n * p.dust_words * 4;
        if (bytes > d.tiles_bytes or n != d.tiles_count) {
            d.tiles_count = n;
            g.free(&d.tiles);
            d.tiles_bytes = 0;
            d.tiles = try g.allocZero(bytes + bytes / 2);
            d.tiles_bytes = bytes + bytes / 2;
        }
        try g.write(d.lists, std.mem.asBytes(&@as(u32, 0)));
        try g.clear(d.tiles, n * 4);
        p.dust = d.list;
        p.dust_light = d.light;
        p.dust_memory = d.memory;
        p.dust_seen = d.seen;
        p.dust_tiles = d.tiles + front;
        p.dust_lists = d.lists;
        p.dust_room = list_room - 1;
        p.sprites = d.sprites;
        const pixels = @as(usize, p.width) * p.height;
        if (pixels != d.pixels) {
            d.pixels = 0;
            g.free(&d.front);
            d.front = try g.alloc(pixels * 4);
            d.pixels = pixels;
            d.frame = 0;
        }
        // Was dahinter verborgen ist, sagt das Bild davor. Gab es keins mit Teilchen, ist alles weit weg
        if (d.frame +% 1 != p.frame) try g.fill(d.front, 0x4b, pixels * 4);
        d.frame = p.frame;
        p.dust_front = d.front;
        p.glow_count = d.glow_count;
        p.glows = d.glows;
        // am Tag beginnt früher, was niemand mehr sieht
        p.glow_least = @max(0.004, 0.01 * @max(p.sun_color[0], @max(p.sun_color[1], p.sun_color[2])));
        p.veil = 0;
        if (d.shades) {
            if (d.veil == 0) d.veil = try g.alloc(veil_bytes);
            try g.clear(d.veil, veil_bytes);
            p.veil = d.veil;
        }
        p.dust_scene = d.handle;
        p.dust_index = d.index;
    }
    const smallest = 0.05;

    /// Was leuchtet, beleuchtet auch: nahe Teilchen zusammen, höchstens vier Lichter
    fn gather(d: *Dust, eye: [3]f32) void {
        const Sum = struct { power: f32 = 0, at: V3 = @splat(0), color: V3 = @splat(0), square: f32 = 0 };
        var sums: [16]Sum = undefined;
        var n: usize = 0;
        for (d.sorted.items) |*x| {
            const r = x.size / 2;
            const power = x.emission * r * (r + 0.6 * @sqrt(@reduce(.Add, @as(V3, x.axis) * @as(V3, x.axis)))) * (1 - 0.5 * x.softness);
            if (power <= 0) continue;
            const at: V3 = x.position;
            const w: V3 = @splat(power);
            const s = for (sums[0..n]) |*s| {
                const o = s.at / @as(V3, @splat(s.power)) - at;
                if (@reduce(.Add, o * o) < 9) break s;
            } else blk: {
                if (n == sums.len) continue; // die nahen kamen zuerst
                sums[n] = .{};
                n += 1;
                break :blk &sums[n - 1];
            };
            s.power += power;
            s.at += w * at;
            s.color += w * @as(V3, x.color);
            s.square += power * (r * r + 0.05);
        }
        std.mem.sort(Sum, sums[0..n], @as(V3, eye), struct {
            fn value(from: V3, s: Sum) f32 {
                const o = s.at / @as(V3, @splat(s.power)) - from;
                return s.power / (@reduce(.Add, o * o) + 100);
            }
            fn more(from: V3, a: Sum, b: Sum) bool {
                return value(from, a) > value(from, b);
            }
        }.more);
        d.glow_count = @intCast(@min(n, d.glows.len));
        for (sums[0..d.glow_count], d.glows[0..d.glow_count]) |s, *o| o.* = .{ .position = s.at / @as(V3, @splat(s.power)), .radius2 = s.square / s.power, .color = s.color };
    }
};
