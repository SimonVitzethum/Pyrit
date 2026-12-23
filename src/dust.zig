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
    sprites: gpu.Ptr = 0,
    images: [most_sprites]texture.Image = @splat(.{}),
    old: std.ArrayList(texture.Image) = .empty, // ersetzt; ein Bild könnte sie noch lesen
    count: u32 = 0,
    keys: std.ArrayList([2]u32) = .empty,
    other: std.ArrayList([2]u32) = .empty,
    sorted: std.ArrayList(Particle) = .empty,

    pub fn deinit(d: *Dust, g: *Gpu) void {
        inline for (.{ "list", "light", "seen", "memory", "lists", "tiles", "sprites" }) |f| g.free(&@field(d, f));
        for (&d.images) |*i| texture.destroy(g, i);
        for (d.old.items) |*i| texture.destroy(g, i);
        d.old.deinit(gpa);
        d.keys.deinit(gpa);
        d.other.deinit(gpa);
        d.sorted.deinit(gpa);
    }

    pub fn set(d: *Dust, g: *Gpu, eye: [3]f32, all: []const Particle) !void {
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
        if (d.memory == 0) d.memory = try g.allocZero(memory_entries * 16);
        if (d.lists == 0) d.lists = try g.alloc(list_room * 4);
        if (d.sprites == 0) d.sprites = try g.allocZero(most_sprites * 8);
        try g.write(d.list, std.mem.sliceAsBytes(d.sorted.items));
        d.count = n;
    }

    pub fn setSprite(d: *Dust, g: *Gpu, index: u32, image: texture.Image) !void {
        if (d.sprites == 0) d.sprites = try g.allocZero(most_sprites * 8);
        try d.old.ensureUnusedCapacity(gpa, 1);
        try g.write(d.sprites + index * 8, std.mem.asBytes(&image.object));
        d.old.appendAssumeCapacity(d.images[index]);
        d.images[index] = image;
    }

    /// Trägt ein, was die Durchläufe brauchen; danach zeigt das Bild die Teilchen von jetzt.
    pub fn prepare(d: *Dust, g: *Gpu, p: *gpu.Params) !void {
        p.dust_count = d.count;
        p.dust_words = (d.count + 31) / 32;
        p.dust_wide = (p.width + tile - 1) / tile;
        const n = @as(usize, p.dust_wide) * ((p.height + tile - 1) / tile);
        // je Kachel: welche Wörter belegt sind, der Kopf ihrer Liste, dann ein Bit je Teilchen. Die Bits sind
        // zwischen zwei Bildern alle null, ihr Zeilenmaß darf sich ändern; der feste Teil steht davor.
        const front = n * (most / 32 / 32 * 4 + 8);
        const bytes = front + n * p.dust_words * 4;
        if (bytes > d.tiles_bytes or n != d.tiles_count) {
            d.tiles_count = n;
            g.free(&d.tiles);
            d.tiles_bytes = 0;
            d.tiles = try g.allocZero(bytes + bytes / 2);
            d.tiles_bytes = bytes + bytes / 2;
        }
        try g.write(d.lists, std.mem.asBytes(&@as(u32, 0)));
        p.dust = d.list;
        p.dust_light = d.light;
        p.dust_memory = d.memory;
        p.dust_seen = d.seen;
        p.dust_tiles = d.tiles + front;
        p.dust_lists = d.lists;
        p.dust_room = list_room - 1;
        p.sprites = d.sprites;
    }
};
