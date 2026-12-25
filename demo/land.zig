//! Minecraft-Welt als Feld: jeder Block, den man sehen kann, liegt einzeln und dauerhaft auf der
//! GPU. Keine Stufen in der Ferne, und beim Wandern lädt nichts nach.
//!
//! `bake` rechnet einmal aus, was zu sehen ist, und packt es nach feld.bin. Weg bleiben Blöcke,
//! die auf allen Seiten an volle stoßen, und Höhlen, in die kein Licht fällt; wer gräbt, bekommt
//! beides aus den Regionsdateien zurück (`reveal`).

const std = @import("std");
const c = std.c;
const Allocator = std.mem.Allocator;
const p = @import("pyrit");
const regions = @import("regions.zig");
const minecraft = @import("minecraft.zig");
const worldm = @import("world.zig");
const check = worldm.check;
const tall = regions.tall;
const edge = regions.edge;
const print = std.debug.print;

const Head = extern struct { magic: u32 = 0x334c4546, cells: u32, count: u64, index: u64, lights: u64, light_count: u64 };
const Entry = extern struct { at: [3]u16, pad: u16 = 0, offset: u64 };
const Lamp = extern struct { at: [3]u16, cell: u16 };
/// So weit dringt der Blick von außen seitlich in Höhlen
const reach = 24;

/// Was je Art von Zelle zählt; [0] ist Luft
pub const Traits = struct {
    parts: []u8, // 1: Undurchsichtiges, 2: Durchsichtiges
    solid: []bool, // füllt den Block undurchsichtig aus
    lamp: []u16, // Zustand + 1, wenn sie leuchtet
    top: []bool, // zählt als Boden

    pub fn of(gpa: Allocator, pack: *const minecraft.Pack) !Traits {
        const n = pack.cells.len + 1;
        const t = Traits{ .parts = try gpa.alloc(u8, n), .solid = try gpa.alloc(bool, n), .lamp = try gpa.alloc(u16, n), .top = try gpa.alloc(bool, n) };
        t.parts[0] = 0;
        t.solid[0] = false;
        @memset(t.lamp, 0);
        @memset(t.top, false);
        for (pack.cells, t.parts[1..], t.solid[1..]) |*v, *a, *s| {
            a.* = 0;
            s.* = true;
            for (v) |m| {
                if (m != 0) a.* |= if (pack.water[m]) 2 else 1;
                s.* = s.* and m != 0 and !pack.water[m];
            }
        }
        for (pack.states, 0..) |s, i| {
            if (s.light != 0) t.lamp[s.cell] = @intCast(i + 1);
            if (s.cube != 0 or s.liquid != 0) {
                t.top[s.cell] = true;
                t.top[s.full] = true;
            }
        }
        return t;
    }
};

/// Zelle je Block; unter Flüssigem ist Flüssiges voll
fn cellsOf(chunk: *const regions.Chunk, states: []const regions.State, out: *regions.Chunk) void {
    for (chunk, out, 0..) |s, *o, i| {
        const over = i + 256 < chunk.len and states[chunk[i + 256]].liquid != 0;
        o.* = if (over) states[s].full else states[s].cell;
    }
}

const Bake = struct {
    gpa: Allocator,
    area: regions.Area,
    names: regions.Names,
    sources: *const regions.Sources,
    states: []const regions.State,
    t: Traits,
    file: c_int,
    end: std.atomic.Value(u64) = .init(@sizeOf(Head)),
    lock: std.atomic.Mutex = .unlocked,
    index: std.ArrayList(Entry) = .empty,
    lamps: std.ArrayList(Lamp) = .empty,
    failed: std.atomic.Value(u32) = .init(0),

    fn run(b: *Bake, i: usize) void {
        b.region(i % edge, i / edge) catch |e| {
            print("Region {d}: {s}\n", .{ i, @errorName(e) });
            _ = b.failed.fetchAdd(1, .monotonic);
        };
    }
    const rim = 32; // so viel vom Nachbarn: genug für `reach`
    const n = 512 + 2 * rim;
    fn region(b: *Bake, rx: usize, rz: usize) !void {
        const gpa = b.gpa;
        const s = try regions.Scratch.create(gpa);
        defer s.destroy(gpa);
        const chunk = try gpa.create([2]regions.Chunk);
        defer gpa.destroy(chunk);
        var names = b.names;
        const g = try gpa.alloc(u16, n * n * tall); // x + n (y + tall z)
        defer gpa.free(g);
        @memset(g, 0);
        var any = false;
        for (0..36) |cz| for (0..36) |cx| {
            const x = @as(i32, @intCast(rx * 32 + cx)) - 2;
            const z = @as(i32, @intCast(rz * 32 + cz)) - 2;
            if (!(b.area.read(s, b.sources, b.area.x * 32 + x, b.area.z * 32 + z, &names, &chunk[0]) catch false)) continue;
            any = true;
            cellsOf(&chunk[0], b.states, &chunk[1]);
            for (0..tall) |y| for (0..16) |j| @memcpy(g[cx * 16 + n * (y + tall * (cz * 16 + j)) ..][0..16], chunk[1][16 * (j + 16 * y) ..][0..16]);
        };
        if (!any) return;

        // wie weit es zum freien Himmel ist; 255: zu weit
        const far = try gpa.alloc(u8, g.len);
        defer gpa.free(far);
        @memset(far, 255);
        for (0..n) |z| for (0..n) |x| {
            var y: usize = tall;
            while (y != 0 and !b.t.solid[g[x + n * (y - 1 + tall * z)]]) {
                y -= 1;
                far[x + n * (y + tall * z)] = 0;
            }
        };
        var queue: std.ArrayList(u32) = .empty;
        defer queue.deinit(gpa);
        for (far, 0..) |d, at| if (d == 0) {
            for (around(at)) |o| if (o != none and far[o] != 0) {
                try queue.append(gpa, @intCast(at));
                break;
            };
        };
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const at = queue.items[head];
            if (far[at] == reach) break;
            for (around(at)) |o| if (o != none and far[o] == 255 and !b.t.solid[g[o]]) {
                far[o] = far[at] + 1;
                try queue.append(gpa, @intCast(o));
            };
        }

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        var index: std.ArrayList(Entry) = .empty;
        defer index.deinit(gpa);
        var lamps: std.ArrayList(Lamp) = .empty;
        defer lamps.deinit(gpa);
        for (0..32) |sz| for (0..tall / 16) |sy| for (0..32) |sx| {
            var v: p.Section = undefined;
            for (0..16) |z| for (0..16) |y| for (0..16) |x| {
                const at = rim + sx * 16 + x + n * (sy * 16 + y + tall * (rim + sz * 16 + z));
                const k = g[at];
                const o = &v[x + 16 * (y + 16 * z)];
                o.* = 0;
                if (k == 0) continue;
                o.* = p.unseen;
                if (!b.t.solid[k] and far[at] == 255) continue;
                const wet = b.t.parts[k] == 2;
                if (wet) o.* = k | p.inner;
                for (around(at), 0..) |q, side| {
                    if (q == none) {
                        if (side == 3) o.* = k; // Himmel
                        continue;
                    }
                    const m = g[q];
                    if (b.t.solid[m] or far[q] == 255 or (wet and b.t.parts[m] & 2 != 0)) continue;
                    o.* = k;
                    break;
                }
                if (o.* == k and b.t.lamp[k] != 0) try lamps.append(gpa, .{ .at = .{ @intCast(rx * 512 + sx * 16 + x), @intCast(sy * 16 + y), @intCast(rz * 512 + sz * 16 + z) }, .cell = k });
            };
            var room: [p.section_bytes]u8 align(8) = undefined;
            const len = p.pyr_pack_section(b.t.parts.ptr, @intCast(b.t.parts.len - 1), &v, &room);
            if (len == 0) continue;
            try index.append(gpa, .{ .at = .{ @intCast(rx * 32 + sx), @intCast(sy), @intCast(rz * 32 + sz) }, .offset = out.items.len });
            try out.appendSlice(gpa, room[0..len]);
        };
        const base = b.end.fetchAdd(out.items.len, .monotonic);
        for (index.items) |*e| e.offset += base;
        try regions.write(b.file, out.items, base);
        while (!b.lock.tryLock()) std.atomic.spinLoopHint();
        defer b.lock.unlock();
        try b.index.appendSlice(gpa, index.items);
        try b.lamps.appendSlice(gpa, lamps.items);
    }
    const none = std.math.maxInt(usize);
    /// Nachbarn: -x +x -y +y -z +z
    fn around(at: usize) [6]usize {
        const x = at % n;
        const y = at / n % tall;
        const z = at / n / tall;
        return .{ if (x > 0) at - 1 else none, if (x + 1 < n) at + 1 else none, if (y > 0) at - n else none, if (y + 1 < tall) at + n else none, if (z > 0) at - n * tall else none, if (z + 1 < n) at + n * tall else none };
    }
};

pub fn bake(gpa: Allocator, dir: []const u8) !void {
    const pack = try minecraft.Pack.open(gpa, dir);
    var path: [4200]u8 = undefined;
    const b = try gpa.create(Bake);
    b.* = .{ .gpa = gpa, .area = try .open(gpa, dir), .names = try regions.nameList(gpa, dir), .sources = @ptrCast((try regions.load(gpa, dir, "chunks.bin")).ptr), .states = pack.states, .t = try .of(gpa, &pack), .file = c.open(try std.fmt.bufPrintSentinel(&path, "{s}/feld.bin", .{dir}, 0), .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(c_uint, 0o644)) };
    if (b.file < 0) return error.WriteFailed;
    defer _ = c.close(b.file);
    regions.parallel(edge * edge, 14, b, Bake.run); // je Faden etwa 400 MB
    if (b.failed.load(.monotonic) != 0) return error.BakeFailed;
    const end = b.end.load(.monotonic);
    const h = Head{ .cells = @intCast(pack.cells.len), .count = b.index.items.len, .index = end, .lights = end + b.index.items.len * @sizeOf(Entry), .light_count = b.lamps.items.len };
    try regions.write(b.file, std.mem.sliceAsBytes(b.index.items), h.index);
    try regions.write(b.file, std.mem.sliceAsBytes(b.lamps.items), h.lights);
    try regions.write(b.file, std.mem.asBytes(&h), 0);
    print("Feld: {d} Abschnitte, {d:.0} MB, {d} Lichter\n", .{ h.count, @as(f64, @floatFromInt(end)) / 1e6, h.light_count });
}

pub const Land = struct {
    gpa: Allocator,
    ctx: *p.Context,
    pack: minecraft.Pack,
    t: Traits,
    area: regions.Area,
    names: regions.Names,
    sources: *const regions.Sources,
    scratch: *regions.Scratch,
    chunks: std.AutoHashMapUnmanaged([2]i32, *regions.Chunk) = .empty, // Zellen, mit allen Änderungen
    shown: std.AutoHashMapUnmanaged([3]i32, ?[]align(8) u8) = .empty, // Abschnitte, die auch Verborgenes richtig zeigen
    /// Alle Lichter der Welt nach Quadraten von `patch` Blöcken
    lamps: std.AutoHashMapUnmanaged([2]i32, std.ArrayList(p.Light)) = .empty,
    lit: ?[2]i32 = null,
    soil: []bool = &.{}, // je Zelle: darauf läuft man, also kein Laub und kein Wasser
    grounds: std.AutoHashMapUnmanaged([2]i32, *[2][256]i16) = .empty, // je Chunk, siehe `heights`
    gone: []?[*]const u8 = &.{},
    changed: std.AutoArrayHashMapUnmanaged([3]i32, void) = .empty,
    ready_at: ?[3]i32 = null, // hier hat `prepare` nichts mehr zu tun

    const patch = 64;
    /// Lichter gelten bis so viele Quadrate um die Kamera
    const lit_reach = 4;
    /// So groß ist der Ausschnitt um die Kamera, der auch als Dreiecke vorliegt; das Bild ändert er nicht
    pub var window = [3]u32{ 768, tall, 768 };

    pub fn open(gpa: Allocator, ctx: *p.Context, dir: []const u8, texture: u32) !*Land {
        const s = try gpa.create(Land);
        s.* = .{ .gpa = gpa, .ctx = ctx, .pack = try .open(gpa, dir), .t = undefined, .area = try .open(gpa, dir), .names = try regions.nameList(gpa, dir), .sources = @ptrCast((try regions.load(gpa, dir, "chunks.bin")).ptr), .scratch = try .create(gpa) };
        s.t = try .of(gpa, &s.pack);
        try worldm.daylight(gpa, ctx);
        try check(p.pyr_set_fog(ctx, 0.00042, 127, 90)); // Meeresspiegel: 63 + 64
        for (s.pack.materials, 1..) |m, i| {
            // Wasser: die Farbe tiefen Wassers statt der des Blocks
            try check(p.pyr_set_material(ctx, @intCast(i), &.{ .color = if (m.kind == 3) m.clear else if (m.kind == 1) .{ 0.012, 0.05, 0.07 } else minecraft.average(&s.pack.images[m.faces[1]][0]), .emission = m.glow, .kind = m.kind, .ior = m.ior }));
        }
        if (texture != 0) try minecraft.textures(gpa, ctx, dir, s.pack.images, s.pack.materials, texture);
        const ids = try gpa.alloc(u32, s.pack.cells.len);
        defer gpa.free(ids);
        for (s.pack.cells, ids) |v, *id| try check(p.pyr_create_cell(ctx, &v, id));
        try check(p.pyr_open_field(ctx, &.{ s.area.x * 512, 0, s.area.z * 512 }, &.{ edge * 512, tall, edge * 512 }, ids.ptr, @intCast(ids.len)));
        try s.fill(dir);
        s.soil = try gpa.alloc(bool, s.t.parts.len);
        for (s.soil, s.t.top, s.t.parts) |*o, top, parts| o.* = top and parts == 1;
        var it = std.mem.splitScalar(u8, try regions.load(gpa, dir, "zustaende.txt"), '\n');
        for (s.pack.states) |q| {
            const name = it.next() orelse break;
            for ([_][]const u8{ "leaves", "_log", "_stem", "mushroom_block", "bamboo" }) |bad| if (std.mem.indexOf(u8, name, bad) != null) {
                s.soil[q.cell] = false;
                s.soil[q.full] = false;
            };
        }
        return s;
    }

    fn fill(s: *Land, dir: []const u8) !void {
        var path: [4200]u8 = undefined;
        const file = c.open(try std.fmt.bufPrintSentinel(&path, "{s}/feld.bin", .{dir}, 0), .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
        if (file < 0) return error.FileNotFound;
        defer _ = c.close(file);
        const size: usize = @intCast(c.lseek(file, 0, c.SEEK.END));
        const data = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .SHARED, .POPULATE = true }, file, 0);
        // bleibt offen: Pyrit liest die Abschnitte um die Kamera daraus
        const h: *const Head = @ptrCast(data.ptr);
        if (h.magic != (Head{ .cells = 0, .count = 0, .index = 0, .lights = 0, .light_count = 0 }).magic or h.cells != s.pack.cells.len) return error.BadFile;
        const index = std.mem.bytesAsSlice(Entry, data[h.index..][0 .. h.count * @sizeOf(Entry)]);
        var at: [1 << 14][3]u32 = undefined;
        var packs: [at.len]?[*]const u8 = undefined;
        var i: usize = 0;
        while (i < index.len) {
            const n = @min(at.len, index.len - i);
            for (index[i..][0..n], at[0..n], packs[0..n]) |e, *a, *q| {
                a.* = .{ e.at[0], e.at[1], e.at[2] };
                q.* = data.ptr + e.offset;
            }
            try check(p.pyr_set_sections(s.ctx, &at, &packs, @intCast(n), 0));
            i += n;
        }
        for (std.mem.bytesAsSlice(Lamp, data[h.lights..][0 .. h.light_count * @sizeOf(Lamp)])) |l| {
            const q = s.pack.states[s.t.lamp[l.cell] - 1];
            if (q.liquid != 0 and (@as(u32, l.at[0]) * 7 + @as(u32, l.at[2]) * 3) % 7 != 0) continue; // Lavaseen: einige genügen
            const x = @as(i32, l.at[0]) + s.area.x * 512;
            const z = @as(i32, l.at[2]) + s.area.z * 512;
            const e = try s.lamps.getOrPut(s.gpa, .{ @divFloor(x, patch), @divFloor(z, patch) });
            if (!e.found_existing) e.value_ptr.* = .empty;
            try e.value_ptr.append(s.gpa, .{ .position = .{ float(x) + 0.5, float(l.at[1]) + 0.7, float(z) + 0.5 }, .intensity = q.light, .color = q.color });
        }
    }

    /// Mitte des Vorhandenen
    pub fn middle(s: *const Land) [2]f32 {
        return .{ @floatFromInt((s.area.x + edge / 2) * 512), @floatFromInt((s.area.z + edge / 2) * 512) };
    }

    /// Sagt Pyrit, welche Lichter um die Kamera zählen; true, wenn sich daran etwas geändert hat
    pub fn light(s: *Land, x: f32, z: f32) !bool {
        const at = [2]i32{ @intFromFloat(@floor(x / patch)), @intFromFloat(@floor(z / patch)) };
        if (s.lit) |q| if (@abs(q[0] - at[0]) <= 1 and @abs(q[1] - at[1]) <= 1) return false; // etwas Spiel
        const first = s.lit == null;
        s.lit = at;
        var list: std.ArrayList(p.Light) = .empty;
        defer list.deinit(s.gpa);
        for (0..2 * lit_reach) |j| for (0..2 * lit_reach) |i| {
            const q = [2]i32{ at[0] - lit_reach + @as(i32, @intCast(i)), at[1] - lit_reach + @as(i32, @intCast(j)) };
            if (s.lamps.get(q)) |l| try list.appendSlice(s.gpa, l.items);
        };
        if (list.items.len == 0 and !first and s.ctx.world.lights.items.len == 0) return false;
        try check(p.pyr_set_lights(s.ctx, list.items.ptr, @intCast(list.items.len)));
        return true;
    }

    pub fn chunk(s: *Land, at: [2]i32) !*regions.Chunk {
        const e = try s.chunks.getOrPut(s.gpa, at);
        if (e.found_existing) return e.value_ptr.*;
        errdefer _ = s.chunks.remove(at);
        const raw = try s.gpa.create(regions.Chunk);
        defer s.gpa.destroy(raw);
        e.value_ptr.* = try s.gpa.create(regions.Chunk);
        if (s.area.read(s.scratch, s.sources, at[0], at[1], &s.names, raw) catch false) cellsOf(raw, s.pack.states, e.value_ptr.*) else @memset(e.value_ptr.*, 0);
        return e.value_ptr.*;
    }
    pub fn get(s: *Land, at: [3]i32) !u16 {
        if (at[1] < 0 or at[1] >= tall) return 0;
        const q = try s.chunk(.{ at[0] >> 4, at[2] >> 4 });
        return q[@intCast((at[0] & 15) + 16 * ((at[2] & 15) + 16 * at[1]))];
    }
    /// Wie `height`, aber unter Bäumen und schnell
    pub fn ground(s: *Land, at: [2]i32) !f32 {
        const all = try s.heights(at);
        return @floatFromInt(all[0][@intCast((at[0] & 15) + 16 * (at[1] & 15))]);
    }
    /// Je Säule eines Chunks, wie hoch die Erde reicht und wie hoch überhaupt etwas
    fn heights(s: *Land, at: [2]i32) !*const [2][256]i16 {
        const q = [2]i32{ at[0] >> 4, at[1] >> 4 };
        const e = try s.grounds.getOrPut(s.gpa, q);
        if (!e.found_existing) {
            errdefer _ = s.grounds.remove(q);
            const all = try s.chunk(q);
            const h = try s.gpa.create([2][256]i16);
            h.* = @splat(@splat(0));
            var left: u32 = 2 * 256;
            var y: usize = tall;
            while (y != 0 and left != 0) : (y -= 1) {
                const layer = all[256 * (y - 1) ..][0..256];
                if (@reduce(.Or, @as(@Vector(256, u16), layer.*)) == 0) continue; // Luft
                for (h, [2][]const bool{ s.soil, s.t.top }) |*o, counts| for (o, layer) |*top, x| if (top.* == 0 and counts[x]) {
                    top.* = @intCast(y);
                    left -= 1;
                };
            }
            e.value_ptr.* = h;
        }
        return e.value_ptr.*;
    }
    pub fn height(s: *Land, x: f32, z: f32) f32 {
        const at = [2]i32{ @intFromFloat(@floor(x)), @intFromFloat(@floor(z)) };
        const all = s.heights(at) catch return 0;
        return @floatFromInt(all[1][@intCast((at[0] & 15) + 16 * (at[1] & 15))]);
    }

    pub fn ready(s: *const Land, eye: [3]f32) bool {
        const q = s.ready_at orelse return false;
        for (q, eye) |a, e| if (a != @as(i32, @intFromFloat(@floor(e))) >> 4) return false;
        return true;
    }
    /// Je Bild: ein Abschnitt um die Kamera bekommt sein ganzes Inneres, das nächste zuerst. So ist
    /// alles da, wenn jemand gräbt. true: etwas hat sich geändert
    pub fn prepare(s: *Land, eye: [3]f32) !bool {
        const at = [3]i32{ @as(i32, @intFromFloat(@floor(eye[0]))) >> 4, @as(i32, @intFromFloat(@floor(eye[1]))) >> 4, @as(i32, @intFromFloat(@floor(eye[2]))) >> 4 };
        if (s.ready_at) |q| if (std.mem.eql(i32, &q, &at)) return false;
        var best: ?[3]i32 = null;
        var least: i32 = std.math.maxInt(i32);
        const r = 5;
        var z: i32 = -r;
        while (z <= r) : (z += 1) {
            var x: i32 = -r;
            while (x <= r) : (x += 1) {
                var y: i32 = -r;
                while (y <= r) : (y += 1) {
                    const d = x * x + y * y + z * z;
                    const q = [3]i32{ at[0] + x, at[1] + y, at[2] + z };
                    if (d >= least or d > r * r or q[1] < 0 or q[1] >= tall / 16 or s.shown.contains(q)) continue;
                    least = d;
                    best = q;
                }
            }
        }
        if (best) |q| return s.reveal(&.{q}, true);
        s.ready_at = at;
        return false;
    }

    /// Setzt einen Block; zu sehen nach `show` und `pyr_commit`
    pub fn set(s: *Land, at: [3]i32, cell: u16) !void {
        try s.change(at, at, cell, struct {
            fn f(k: u16, _: [3]i32, _: u16) u16 {
                return k;
            }
        }.f);
    }
    /// Ändert alle Blöcke von `lo` bis `hi`: `f` bekommt Stelle und Zelle und gibt die neue
    pub fn change(s: *Land, lo: [3]i32, hi: [3]i32, context: anytype, comptime f: fn (@TypeOf(context), [3]i32, u16) u16) !void {
        const y0 = @max(lo[1], 0);
        const y1 = @min(hi[1], tall - 1);
        if (y0 > y1) return;
        var cz = lo[2] >> 4;
        while (cz <= hi[2] >> 4) : (cz += 1) {
            var cx = lo[0] >> 4;
            while (cx <= hi[0] >> 4) : (cx += 1) {
                const all = try s.chunk(.{ cx, cz });
                if (s.grounds.fetchRemove(.{ cx, cz })) |e| s.gpa.destroy(e.value);
                var y = y0;
                while (y <= y1) : (y += 1) {
                    var z = @max(lo[2], cz * 16);
                    while (z <= @min(hi[2], cz * 16 + 15)) : (z += 1) {
                        var x = @max(lo[0], cx * 16);
                        while (x <= @min(hi[0], cx * 16 + 15)) : (x += 1) {
                            const k = &all[@intCast((x & 15) + 16 * ((z & 15) + 16 * y))];
                            k.* = f(context, .{ x, y, z }, k.*);
                        }
                    }
                }
            }
        }
        // berührt: Abschnitte, in denen etwas davon oder gleich daneben liegt
        var z = lo[2] - 1 >> 4;
        while (z <= hi[2] + 1 >> 4) : (z += 1) {
            var y = @max(0, lo[1] - 1) >> 4;
            while (y <= @min(tall - 1, hi[1] + 1) >> 4) : (y += 1) {
                var x = lo[0] - 1 >> 4;
                while (x <= hi[0] + 1 >> 4) : (x += 1) try s.changed.put(s.gpa, .{ x, y, z }, {});
            }
        }
    }
    /// Übergibt, was `set` und `change` geändert haben
    pub fn show(s: *Land) !void {
        _ = try s.reveal(s.changed.keys(), false);
        s.changed.clearRetainingCapacity();
    }

    const Pack = struct {
        around: [9]*const regions.Chunk = undefined,
        state: enum { outside, same, new, failed } = .outside,
        data: ?[]align(8) u8 = null,
    };
    const Packing = struct {
        s: *const Land,
        at: []const [3]i32,
        out: []Pack,
        fn run(c_: Packing, i: usize) void {
            if (c_.out[i].state == .outside) return;
            c_.s.pack1(c_.at[i], &c_.out[i]) catch {
                c_.out[i].state = .failed;
            };
        }
    };
    /// Übergibt Abschnitte so, wie sie wirklich sind; true, wenn es an einem etwas ändert
    fn reveal(s: *Land, list: []const [3]i32, quiet: bool) !bool {
        const out = try s.gpa.alloc(Pack, list.len);
        defer s.gpa.free(out);
        @memset(out, .{});
        for (list, out) |q, *o| {
            if (s.place3(q) == null) continue;
            for (&o.around, 0..) |*a, i| a.* = try s.chunk(.{ q[0] + @as(i32, @intCast(i % 3)) - 1, q[2] + @as(i32, @intCast(i / 3)) - 1 });
            o.state = .same;
        }
        regions.parallel(list.len, if (list.len < 24) 1 else 10, Packing{ .s = s, .at = list, .out = out }, Packing.run);
        var at: std.ArrayList([3]u32) = .empty;
        defer at.deinit(s.gpa);
        var packs: std.ArrayList(?[*]const u8) = .empty;
        defer packs.deinit(s.gpa);
        var old: std.ArrayList([]align(8) u8) = .empty;
        defer {
            for (old.items) |d| s.gpa.free(d);
            old.deinit(s.gpa);
        }
        for (list, out) |q, o| switch (o.state) {
            .outside => {},
            .failed => return error.OutOfMemory,
            .same => if (!s.shown.contains(q)) try s.shown.put(s.gpa, q, null),
            .new => {
                try at.append(s.gpa, s.place3(q).?);
                try packs.append(s.gpa, if (o.data) |d| d.ptr else null);
                if (try s.shown.fetchPut(s.gpa, q, o.data)) |e| if (e.value) |d| try old.append(s.gpa, d);
            },
        };
        if (at.items.len == 0) return false;
        try check(p.pyr_set_sections(s.ctx, at.items.ptr, packs.items.ptr, @intCast(at.items.len), @intFromBool(quiet)));
        return true;
    }
    fn place3(s: *const Land, q: [3]i32) ?[3]u32 {
        const at = [3]u32{ @bitCast(q[0] -% s.area.x * 32), @bitCast(q[1]), @bitCast(q[2] -% s.area.z * 32) };
        return if (at[0] >= edge * 32 or at[1] >= tall / 16 or at[2] >= edge * 32) null else at;
    }
    /// Packt einen Abschnitt, der hier einen Rand von einem Block hat
    pub fn squeeze(s: *const Land, pad: *const [18 * 18 * 18]u16, room: *align(8) [p.section_bytes]u8) usize {
        var v: p.Section = undefined;
        for (&v, 0..) |*o, i| {
            const a = 1 + (i & 15) + 18 * (1 + (i >> 8) + 18 * (1 + (i >> 4 & 15)));
            const k = pad[a];
            o.* = k;
            if (k == 0) continue;
            const wet = s.t.parts[k] == 2;
            const hidden = for ([6]usize{ a - 1, a + 1, a - 18, a + 18, a - 324, a + 324 }) |b| {
                const m = pad[b];
                if (!s.t.solid[m] and !(wet and s.t.parts[m] & 2 != 0)) break false;
            } else true;
            if (hidden) o.* = if (wet) k | p.inner else p.unseen;
        }
        return p.pyr_pack_section(s.t.parts.ptr, @intCast(s.t.parts.len - 1), &v, room);
    }
    /// Übernimmt Abschnitte, die jemand anders geändert und gepackt hat; `data` geht an `Land` über
    pub fn replace(s: *Land, list: anytype) !void {
        const n = list.len;
        const at = try s.gpa.alloc([3]u32, n);
        defer s.gpa.free(at);
        const packs = try s.gpa.alloc(?[*]const u8, n);
        defer s.gpa.free(packs);
        var old: std.ArrayList([]align(8) u8) = .empty;
        defer {
            for (old.items) |d| s.gpa.free(d);
            old.deinit(s.gpa);
        }
        var k: usize = 0;
        for (list) |d| {
            const all = try s.chunk(.{ d.at[0], d.at[2] });
            @memcpy(all[@as(usize, @intCast(d.at[1])) * 4096 ..][0..4096], d.cells);
            if (s.grounds.fetchRemove(.{ d.at[0], d.at[2] })) |e| s.gpa.destroy(e.value);
            const q = s.place3(d.at) orelse {
                if (d.data) |x| s.gpa.free(x);
                continue;
            };
            at[k] = q;
            packs[k] = if (d.data) |x| x.ptr else null;
            k += 1;
            if (try s.shown.fetchPut(s.gpa, d.at, d.data)) |e| if (e.value) |x| try old.append(s.gpa, x);
        }
        if (k != 0) try check(p.pyr_set_sections(s.ctx, at.ptr, packs.ptr, @intCast(k), 0));
    }
    fn pack1(s: *const Land, q: [3]i32, out: *Pack) !void {
        // mit einem Rand von einem Block
        var pad: [18 * 18 * 18]u16 = @splat(0);
        for (0..18) |j| {
            const y = q[1] * 16 + @as(i32, @intCast(j)) - 1;
            if (y < 0 or y >= tall) continue;
            for (0..18) |k| {
                const row = 256 * @as(usize, @intCast(y)) + 16 * ((k + 15) & 15);
                const side = 3 * ((k + 15) / 16);
                const to = pad[18 * (k + 18 * j) ..][0..18];
                to[0] = out.around[side][row + 15];
                @memcpy(to[1..17], out.around[side + 1][row..][0..16]);
                to[17] = out.around[side + 2][row];
            }
        }
        var room: [p.section_bytes]u8 align(8) = undefined;
        const n = s.squeeze(&pad, &room);
        // meist ist es genau das, was schon da ist
        if (s.ctx.world.field.?.packAt(q)) |d| {
            if (n != 0 and std.mem.eql(u8, d[0..n], room[0..n])) return;
        } else if (n == 0) return;
        if (n != 0) {
            const d = try s.gpa.alignedAlloc(u8, .@"8", n);
            @memcpy(d, room[0..n]);
            out.data = d;
        }
        out.state = .new;
    }

    /// Zum Messen: das Land um eine Stelle nimmt `vanish` weg, `appear` bringt es zurück, das `k`-te Mal `n` Abschnitte
    const plot = 20;
    fn place(s: *const Land, mid: [2]i32, i: usize) [3]u32 {
        const n = 2 * plot;
        const column = i / (tall / 16);
        return .{ @intCast((mid[0] >> 4) - s.area.x * 32 - plot + @as(i32, @intCast(column % n))), @intCast(i % (tall / 16)), @intCast((mid[1] >> 4) - s.area.z * 32 - plot + @as(i32, @intCast(column / n))) };
    }
    pub fn vanish(s: *Land, mid: [2]i32) !void {
        s.gone = try s.gpa.alloc(?[*]const u8, 4 * plot * plot * tall / 16);
        for (s.gone, 0..) |*g, i| {
            const at = s.place(mid, i);
            g.* = if (s.ctx.world.field.?.packAt(.{ @as(i32, @intCast(at[0])) + s.area.x * 32, @intCast(at[1]), @as(i32, @intCast(at[2])) + s.area.z * 32 })) |d| d else null;
            try check(p.pyr_set_sections(s.ctx, &.{at}, &.{null}, 1, 0));
        }
    }
    pub fn appear(s: *Land, mid: [2]i32, k: u32, n: u32) !void {
        var at: [1024][3]u32 = undefined;
        const from = @min(s.gone.len, k * n);
        const until = @min(s.gone.len, from + n);
        for (at[0 .. until - from], from..) |*a, i| a.* = s.place(mid, i);
        try check(p.pyr_set_sections(s.ctx, &at, s.gone[from..until].ptr, @intCast(until - from), 0));
    }
    /// Erster getroffener Voxel: Block, in dem er liegt, und der davor
    pub fn pick(s: *Land, eye: [3]f32, forward: [3]f32, most: f32) !?[2][3]i32 {
        var t: f32 = 0;
        var before: [3]i32 = undefined;
        for (&before, eye) |*b, e| b.* = @intFromFloat(@floor(e));
        while (t < most) : (t += 1.0 / 32.0) {
            var v: [3]i32 = undefined;
            for (&v, eye, forward) |*a, e, f| a.* = @intFromFloat(@floor((e + f * t) * 16));
            const b = [3]i32{ v[0] >> 4, v[1] >> 4, v[2] >> 4 };
            const k = try s.get(b);
            if (k != 0) {
                const m = s.pack.cells[k - 1][@intCast((v[0] & 15) + 16 * ((v[1] & 15) + 16 * (v[2] & 15)))];
                if (m != 0 and !s.pack.water[m]) return .{ b, before };
            }
            before = b;
        }
        return null;
    }
};
fn float(x: anytype) f32 {
    return @floatFromInt(x);
}
