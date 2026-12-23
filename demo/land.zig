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
    grounds: std.AutoHashMapUnmanaged([2]i32, *[256]i16) = .empty, // je Chunk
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
            try check(p.pyr_set_material(ctx, @intCast(i), &.{ .color = if (m.kind == 1) .{ 0.012, 0.05, 0.07 } else minecraft.average(&s.pack.images[m.faces[1]][0]), .emission = m.glow, .kind = m.kind }));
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

    fn chunk(s: *Land, at: [2]i32) !*regions.Chunk {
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
        const q = [2]i32{ at[0] >> 4, at[1] >> 4 };
        const e = try s.grounds.getOrPut(s.gpa, q);
        if (!e.found_existing) {
            errdefer _ = s.grounds.remove(q);
            const all = try s.chunk(q);
            const h = try s.gpa.create([256]i16);
            for (h, 0..) |*o, i| {
                var y: usize = tall;
                while (y != 0 and !s.soil[all[i + 256 * (y - 1)]]) y -= 1;
                o.* = @intCast(y);
            }
            e.value_ptr.* = h;
        }
        return @floatFromInt(e.value_ptr.*[@intCast((at[0] & 15) + 16 * (at[1] & 15))]);
    }
    pub fn height(s: *Land, x: f32, z: f32) f32 {
        var at = [3]i32{ @intFromFloat(@floor(x)), tall - 1, @intFromFloat(@floor(z)) };
        while (at[1] >= 0) : (at[1] -= 1) if (s.t.top[s.get(at) catch return 0]) return @floatFromInt(at[1] + 1);
        return 0;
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
        if (best) |q| return s.reveal(q, true);
        s.ready_at = at;
        return false;
    }

    /// Setzt einen Block; zu sehen nach `show` und `pyr_commit`
    pub fn set(s: *Land, at: [3]i32, cell: u16) !void {
        if (at[1] < 0 or at[1] >= tall) return;
        (try s.chunk(.{ at[0] >> 4, at[2] >> 4 }))[@intCast((at[0] & 15) + 16 * ((at[2] & 15) + 16 * at[1]))] = cell;
        if (s.grounds.fetchRemove(.{ at[0] >> 4, at[2] >> 4 })) |e| s.gpa.destroy(e.value);
        var z: i32 = -1;
        while (z <= 1) : (z += 1) {
            var y: i32 = -1;
            while (y <= 1) : (y += 1) {
                var x: i32 = -1;
                while (x <= 1) : (x += 1) {
                    const q = [3]i32{ (at[0] >> 4) + x, (at[1] >> 4) + y, (at[2] >> 4) + z };
                    // berührt: der Block oder einer daneben liegt darin
                    const touched = for (at, q) |a, b| {
                        if (a + 1 < b * 16 or a - 1 >= b * 16 + 16) break false;
                    } else true;
                    if (touched) try s.changed.put(s.gpa, q, {});
                }
            }
        }
    }
    /// Übergibt, was `set` geändert hat
    pub fn show(s: *Land) !void {
        for (s.changed.keys()) |q| _ = try s.reveal(q, false);
        s.changed.clearRetainingCapacity();
    }
    /// Übergibt einen Abschnitt so, wie er wirklich ist
    fn reveal(s: *Land, q: [3]i32, quiet: bool) !bool {
        const lo = [3]i32{ s.area.x * 32, 0, s.area.z * 32 };
        const at = [3]u32{ @bitCast(q[0] -% lo[0]), @bitCast(q[1]), @bitCast(q[2] -% lo[2]) };
        if (at[0] >= edge * 32 or at[1] >= tall / 16 or at[2] >= edge * 32) return false;
        var v: p.Section = undefined;
        for (&v, 0..) |*o, i| {
            const b = [3]i32{ q[0] * 16 + @as(i32, @intCast(i & 15)), q[1] * 16 + @as(i32, @intCast(i >> 4 & 15)), q[2] * 16 + @as(i32, @intCast(i >> 8)) };
            const k = try s.get(b);
            o.* = k;
            if (k == 0) continue;
            const wet = s.t.parts[k] == 2;
            const hidden = for ([6][3]i32{ .{ -1, 0, 0 }, .{ 1, 0, 0 }, .{ 0, -1, 0 }, .{ 0, 1, 0 }, .{ 0, 0, -1 }, .{ 0, 0, 1 } }) |d| {
                const m = try s.get(.{ b[0] + d[0], b[1] + d[1], b[2] + d[2] });
                if (!s.t.solid[m] and !(wet and s.t.parts[m] & 2 != 0)) break false;
            } else true;
            if (hidden) o.* = if (wet) k | p.inner else p.unseen;
        }
        var room: [p.section_bytes]u8 align(8) = undefined;
        const n = p.pyr_pack_section(s.t.parts.ptr, @intCast(s.t.parts.len - 1), &v, &room);
        // meist ist es genau das, was schon da ist
        if (s.ctx.world.field.?.packAt(q)) |d| {
            if (n != 0 and std.mem.eql(u8, d[0..n], room[0..n])) {
                if (!s.shown.contains(q)) try s.shown.put(s.gpa, q, null);
                return false;
            }
        } else if (n == 0) {
            try s.shown.put(s.gpa, q, null);
            return false;
        }
        const data: ?[]align(8) u8 = if (n == 0) null else try s.gpa.alignedAlloc(u8, .@"8", n);
        if (data) |d| @memcpy(d, room[0..n]);
        const old = try s.shown.fetchPut(s.gpa, q, data);
        try check(p.pyr_set_sections(s.ctx, &.{at}, &.{if (data) |d| d.ptr else null}, 1, @intFromBool(quiet)));
        if (old) |o| if (o.value) |d| s.gpa.free(d);
        return true;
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
