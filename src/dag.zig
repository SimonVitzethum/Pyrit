//! HashDAG: gerichteter azyklischer Graph über Voxel, gleiche Teilbäume liegen
//! nur einmal im Speicher.
//!
//! Knoten:  u64 Belegungsmaske (4x4x4 Kinder), danach ein u32-Verweis je belegtem Kind.
//! Baustein: 4x4x4 Materialien zu 16 Bit (32 Wörter). Eine Zelle ist ein Knoten über
//! Bausteinen, also 16x16x16 Voxel. Verweis 0 = leer.
//!
//! Der Speicher wächst nur hinten an: Änderungen schreiben den Pfad zur Wurzel
//! neu, Altes bleibt gültig, bis `compact` aufräumt. Die GPU braucht nach einer
//! Änderung deshalb nur das neue Ende.

const std = @import("std");
const memory = @import("memory.zig");
const Allocator = std.mem.Allocator;
/// Hier kommt alles voller Nullen, und belegt ist nur, was jemand anfasst
const pages = @import("vault.zig").empty;

pub const Voxels = [4096]u16;
pub const max_material = 4095;
/// Ebenen über der Zelle: 4^5 = 1024 Zellen Kantenlänge
pub const levels = 5;
pub const extent_cells = 1024;

pub inline fn voxelIndex(x: usize, y: usize, z: usize) usize {
    return x + 16 * (y + 16 * z);
}

pub const Dag = struct {
    gpa: Allocator,
    words: std.ArrayList(u32) = .empty,
    /// Reichweite der Verweise: 2^32 Wörter = 16 GB. Davor entscheidet der freie
    /// Arbeitsspeicher, siehe `reserve`.
    max_words: usize = std.math.maxInt(u32),
    /// So viele darf `words` füllen, ohne noch einmal nach dem Arbeitsspeicher zu sehen; Adressen hat es meist für mehr
    granted: usize = 0,
    table: []Slot = &.{},
    /// Die Tabelle davor: ihre Einträge ziehen nach und nach um, ab `moved` stehen sie nur dort
    older: []Slot = &.{},
    moved: usize = 0,
    used: usize = 0,
    root: u32 = 0,
    /// Bis zu diesem Zeichen liest nebenher jemand `words`: zieht der Speicher solange um,
    /// bleibt der alte bis `unread` in `kept` stehen
    reader: ?*const std.atomic.Value(bool) = null,
    kept: std.ArrayList(std.ArrayList(u32)) = .empty,

    const Slot = extern struct { offset: u32, hash: u32 };
    pub const Error = error{ OutOfMemory, Full };

    pub fn init(gpa: Allocator) Error!Dag {
        var d = Dag{ .gpa = gpa };
        try d.words.appendSlice(pages, &.{ 0, 0 }); // Verweis 0 bleibt leer (Maske 0)
        d.table = try pages.alloc(Slot, 1 << 16);
        return d;
    }

    pub fn deinit(d: *Dag) void {
        d.unread();
        d.kept.deinit(d.gpa);
        d.words.deinit(pages);
        pages.free(d.table);
        pages.free(d.older);
        d.* = undefined;
    }

    /// Niemand liest mehr nebenher.
    pub fn unread(d: *Dag) void {
        for (d.kept.items) |*x| x.deinit(pages);
        d.kept.clearRetainingCapacity();
        d.reader = null;
    }

    /// Acht Wörter auf einmal, jede Spur für sich; am Ende eine nach der anderen gemischt
    fn hashOf(data: []const u32) u32 {
        const Lanes = @Vector(8, u32);
        var lanes = Lanes{ 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1, 0xD6E8FEB9, 0xB5297A4D, 0x68E31DA5 };
        var i: usize = 0;
        while (i < data.len) : (i += 8) {
            const w: Lanes = if (i + 8 <= data.len) data[i..][0..8].* else blk: {
                var rest: [8]u32 = @splat(0);
                @memcpy(rest[0 .. data.len - i], data[i..]);
                break :blk rest;
            };
            lanes = (lanes ^ w) *% @as(Lanes, @splat(0xCC9E2D51));
            lanes ^= lanes >> @splat(15);
        }
        var h: u64 = data.len *% 0x9E3779B97F4A7C15;
        for (@as([4]u64, @bitCast(lanes))) |x| {
            h = (h ^ x) *% 0xff51afd7ed558ccd;
            h ^= h >> 32;
        }
        return @truncate(h);
    }
    fn intern(d: *Dag, data: []const u32) Error!u32 {
        const hash = hashOf(data);
        if (d.used * 2 >= d.table.len) try d.grow();
        d.migrate(16);
        const i = d.find(d.table, hash, data);
        if (d.table[i].offset != 0) return d.table[i].offset;
        if (d.older.len != 0) {
            const x = d.older[d.find(d.older, hash, data)];
            if (x.offset != 0) return x.offset;
        }
        const off = d.words.items.len;
        if (off + data.len + 1 > d.granted) try d.reserve(off + data.len + 1);
        d.words.appendSliceAssumeCapacity(data);
        if (data.len & 1 != 0) d.words.appendAssumeCapacity(0); // Masken liegen auf 8 Byte
        d.table[i] = .{ .offset = @intCast(off), .hash = hash };
        d.used += 1;
        return @intCast(off);
    }

    /// Vergrößert den Speicher um ein Viertel, solange dem System genug bleibt.
    fn reserve(d: *Dag, words: usize) Error!void {
        if (words > d.max_words) return error.Full;
        const cap = @min(d.max_words, words + @max(words / 4, 1 << 16));
        if (cap <= d.granted) return;
        const more = (cap - d.granted) * 4;
        if (more >= 16 << 20 and !memory.fits(more)) return error.Full;
        if (cap > d.words.capacity) {
            // Adressen kosten nichts, umziehen schon; nur Windows zählt sie mit
            const room = if (@import("builtin").os.tag == .windows) cap else @min(d.max_words, cap * 4);
            if (d.reader != null and !d.reader.?.load(.acquire)) {
                try d.kept.ensureUnusedCapacity(d.gpa, 1);
                var new = try std.ArrayList(u32).initCapacity(pages, room);
                new.appendSliceAssumeCapacity(d.words.items);
                d.kept.appendAssumeCapacity(d.words);
                d.words = new;
            } else try d.words.ensureTotalCapacityPrecise(pages, room);
        }
        d.granted = cap;
    }

    /// Doppelt so groß, voller Nullen vom System. Umgezogen wird mit den nächsten Einträgen, nicht auf einmal
    fn grow(d: *Dag) Error!void {
        d.migrate(d.older.len);
        const old = d.table;
        if (old.len * 16 >= 16 << 20 and !memory.fits(old.len * 16)) return error.Full;
        d.table = try pages.alloc(Slot, old.len * 2);
        d.older = old;
        d.moved = 0;
    }
    fn migrate(d: *Dag, most: usize) void {
        if (d.older.len == 0) return;
        const until = @min(d.older.len, d.moved + most);
        const mask = d.table.len - 1;
        for (d.older[d.moved..until]) |s| if (s.offset != 0) {
            var i = s.hash & mask;
            while (d.table[i].offset != 0) i = (i + 1) & mask;
            d.table[i] = s;
        };
        d.moved = until;
        if (until != d.older.len) return;
        pages.free(d.older);
        d.older = &.{};
    }
    /// Wo ein solcher Eintrag steht oder hingehört
    fn find(d: *const Dag, table: []const Slot, hash: u32, data: []const u32) usize {
        const mask = table.len - 1;
        var i = hash & mask;
        while (table[i].offset != 0) : (i = (i + 1) & mask) {
            const s = table[i];
            if (s.hash == hash and s.offset + data.len <= d.words.items.len and
                std.mem.eql(u32, d.words.items[s.offset..][0..data.len], data)) break;
        }
        return i;
    }

    /// Knoten mit `tag` != 0 tragen ihn als Wort hinter den Kindern; ein solcher Knoten ist
    /// nur sich selbst gleich. Wer die Maske liest, bemerkt ihn nicht.
    fn node(d: *Dag, children: *const [64]u32, tag: u32) Error!u32 {
        var data: [67]u32 = undefined;
        const mask: u64 = @bitCast(@as(@Vector(64, u32), children.*) != @as(@Vector(64, u32), @splat(0)));
        if (mask == 0) return 0;
        var n: usize = 2;
        var left = mask;
        while (left != 0) : (left &= left - 1) {
            data[n] = children[@ctz(left)];
            n += 1;
        }
        data[0] = @truncate(mask);
        data[1] = @truncate(mask >> 32);
        if (tag != 0) {
            data[n] = tag;
            n += 1;
        }
        return d.intern(data[0..n]);
    }

    fn expand(d: *const Dag, n: u32, children: *[64]u32) void {
        const w = d.words.items;
        const mask = @as(u64, w[n]) | @as(u64, w[n + 1]) << 32;
        children.* = @splat(0);
        var left = mask;
        for (w[n + 2 ..][0..@popCount(mask)]) |c| {
            children[@ctz(left)] = c;
            left &= left - 1;
        }
    }

    fn child(d: *const Dag, n: u32, i: u6) u32 {
        const w = d.words.items;
        const mask = @as(u64, w[n]) | @as(u64, w[n + 1]) << 32;
        const bit = @as(u64, 1) << i;
        return if (mask & bit == 0) 0 else w[n + 2 + @popCount(mask & (bit - 1))];
    }

    pub fn makeCell(d: *Dag, v: *const Voxels) Error!u32 {
        return d.makeTagged(v, 0);
    }

    /// Zeile i (y, dann z) des Würfels k aus 4^3 Voxeln
    inline fn rowOf(k: usize, i: usize) usize {
        return voxelIndex((k & 3) * 4, (k >> 2 & 3) * 4 + (i & 3), (k >> 4) * 4 + (i >> 2));
    }
    pub fn makeTagged(d: *Dag, v: *const Voxels, tag: u32) Error!u32 {
        var children: [64]u32 = undefined;
        for (&children, 0..) |*c, k| {
            var brick: [16]u64 = undefined; // je Zeile vier Voxel auf einmal
            for (&brick, 0..) |*b, i| b.* = @bitCast(v[rowOf(k, i)..][0..4].*);
            const data: [32]u32 = @bitCast(brick);
            c.* = if (@reduce(.Or, @as(@Vector(16, u64), brick)) == 0) 0 else try d.intern(&data);
        }
        return d.node(&children, tag);
    }

    pub fn readCell(d: *const Dag, cell: u32, v: *Voxels) void {
        @memset(v, 0);
        var children: [64]u32 = undefined;
        d.expand(cell, &children);
        for (children, 0..) |c, k| if (c != 0) {
            const brick: *const [64]u16 = @ptrCast(d.words.items[c..].ptr);
            for (0..16) |i| v[rowOf(k, i)..][0..4].* = brick[4 * i ..][0..4].*;
        };
    }

    pub fn getCell(d: *const Dag, x: u32, y: u32, z: u32) u32 {
        return d.nodeAt(x, y, z, 0);
    }

    /// Knoten der Ebene `level`, in dem die Zelle liegt.
    pub fn nodeAt(d: *const Dag, x: u32, y: u32, z: u32, level: u5) u32 {
        return d.descend(d.root, levels, level, x, y, z);
    }

    /// Zelle unter einem Knoten der Ebene `level`, relativ zu dessen Ecke.
    pub fn under(d: *const Dag, n: u32, level: u5, x: u32, y: u32, z: u32) u32 {
        return d.descend(n, level, 0, x, y, z);
    }

    pub fn descend(d: *const Dag, start: u32, from: u5, to: u5, x: u32, y: u32, z: u32) u32 {
        var n = start;
        var s = 2 * from;
        while (s != 2 * to and n != 0) {
            s -= 2;
            n = d.child(n, @intCast((x >> s & 3) | (y >> s & 3) << 2 | (z >> s & 3) << 4));
        }
        return n;
    }

    pub fn getVoxel(d: *const Dag, x: u32, y: u32, z: u32) u16 {
        const cell = d.getCell(x >> 4, y >> 4, z >> 4);
        if (cell == 0) return 0;
        const b = d.child(cell, @intCast((x >> 2 & 3) | (y >> 2 & 3) << 2 | (z >> 2 & 3) << 4));
        if (b == 0) return 0;
        const brick: *const [64]u16 = @ptrCast(d.words.items[b..].ptr);
        return brick[(x & 3) | (y & 3) << 2 | (z & 3) << 4];
    }

    pub const Box = struct { min: [3]u32, size: [3]u32 };

    /// Schreibt einen Quader von Zellen; `cells` in Reihenfolge x, y, z.
    /// null: alles leer
    pub fn setCells(d: *Dag, box: Box, cells: ?[]const u32) Error!void {
        d.root = try d.setIn(d.root, levels, .{ 0, 0, 0 }, box, cells);
    }

    fn setIn(d: *Dag, n: u32, level: u32, org: [3]u32, box: Box, cells: ?[]const u32) Error!u32 {
        if (cells == null and n == 0) return 0;
        if (level == 0) {
            const list = cells orelse return 0;
            const r = [3]usize{ org[0] - box.min[0], org[1] - box.min[1], org[2] - box.min[2] };
            return list[r[0] + box.size[0] * (r[1] + box.size[1] * r[2])];
        }
        const edge = @as(u32, 1) << @intCast(2 * (level - 1));
        var children: [64]u32 = undefined;
        d.expand(n, &children);
        if (level == 1 and cells != null) inside: { // ganz darin: ohne Umweg kopieren
            for (0..3) |a| if (org[a] < box.min[a] or org[a] + 4 > box.min[a] + box.size[a]) break :inside;
            const first = (org[0] - box.min[0]) + @as(usize, box.size[0]) * ((org[1] - box.min[1]) + @as(usize, box.size[1]) * (org[2] - box.min[2]));
            for (0..4) |z| for (0..4) |y|
                @memcpy(children[4 * (y + 4 * z) ..][0..4], cells.?[first + box.size[0] * (y + @as(usize, box.size[1]) * z) ..][0..4]);
            return d.node(&children, 0);
        }
        for (&children, 0..) |*c, i| {
            const k: u32 = @intCast(i);
            const o = [3]u32{ org[0] + (k & 3) * edge, org[1] + (k >> 2 & 3) * edge, org[2] + (k >> 4) * edge };
            var hit = true;
            var whole = cells == null;
            for (0..3) |a| {
                const end = box.min[a] + box.size[a];
                if (o[a] + edge <= box.min[a] or o[a] >= end) hit = false;
                if (o[a] < box.min[a] or o[a] + edge > end) whole = false;
            }
            if (hit) c.* = if (whole) 0 else try d.setIn(c.*, level - 1, o, box, cells);
        }
        return d.node(&children, 0);
    }

    /// Meldet `to` jede Zelle unter Knoten `n`, der `level` Ebenen darüber liegt, leere nicht.
    pub fn each(d: *const Dag, n: u32, level: u32, to: anytype) void {
        if (n == 0) return;
        if (level == 0) return to.add(n);
        const w = d.words.items;
        for (w[n + 2 ..][0 .. @popCount(w[n]) + @popCount(w[n + 1])]) |c| d.each(c, level - 1, to);
    }

    /// Platz bis zu `words` Wörtern, damit beim Wachsen dorthin nichts stockt
    pub fn prepare(d: *Dag, words: usize) void {
        // erst wenn es knapper wird, sonst zieht der Speicher bei jeder Änderung um
        if (words - words / 4 > d.granted) d.reserve(words - words / 5) catch return;
        const nodes = d.used * (words / @max(1, d.words.items.len / 16)) / 16;
        while (nodes * 2 >= d.table.len) d.grow() catch return;
    }

    pub const Update = struct { key: u32, cell: u32 };

    /// Sortierschlüssel einer Zelle: ihr Weg durch den Baum, 6 Bit je Ebene.
    pub fn pathKey(x: u32, y: u32, z: u32) u32 {
        var k: u32 = 0;
        var s: u5 = 2 * levels;
        while (s != 0) {
            s -= 2;
            k = k << 6 | (x >> s & 3) | (y >> s & 3) << 2 | (z >> s & 3) << 4;
        }
        return k;
    }

    pub fn keyCell(key: u32) [3]u32 {
        var p: [3]u32 = @splat(0);
        var s: u5 = 6 * levels;
        while (s != 0) {
            s -= 6;
            for (&p, 0..) |*a, i| a.* = a.* << 2 | (key >> s >> @intCast(2 * i) & 3);
        }
        return p;
    }

    /// Schreibt verstreute Zellen (nach `key` sortiert) in einem Durchgang; jeder
    /// Knoten auf den Wegen entsteht nur einmal neu.
    pub fn setMany(d: *Dag, list: []const Update) Error!void {
        d.root = try d.setSome(d.root, levels, list);
    }

    fn setSome(d: *Dag, n: u32, level: u5, list: []const Update) Error!u32 {
        if (level == 0) return list[list.len - 1].cell;
        var children: [64]u32 = undefined;
        d.expand(n, &children);
        const s: u5 = 6 * (level - 1);
        var i: usize = 0;
        while (i < list.len) {
            const c = list[i].key >> s & 63;
            var e = i + 1;
            while (e < list.len and list[e].key >> s & 63 == c) e += 1;
            children[c] = try d.setSome(children[c], level - 1, list[i..e]);
            i = e;
        }
        return d.node(&children, 0);
    }

    pub const Remap = std.AutoHashMapUnmanaged(u32, u32);

    pub const Keep = struct { cell: u32, tag: u32 = 0 };

    /// Neuer Speicher mit allem, was `copy` hineinbringt; alter Verweis -> neuer Verweis
    pub const Copy = struct {
        new: Dag,
        map: Remap = .empty,
        pub fn deinit(c: *Copy) void {
            c.map.deinit(c.new.gpa);
            c.new.deinit();
        }
    };

    /// Bringt Wurzel und `keep` nach `to`, soweit sie dort fehlen. Zellen mit Kennung müssen in
    /// `keep` stehen. Darf an einer Kopie von `d` neben Änderungen laufen, siehe `reader`.
    pub fn copy(d: *const Dag, to: *Copy, keep: []const Keep) Error!void {
        for (keep) |c| _ = try d.copyInto(&to.new, &to.map, c.cell, 0, c.tag);
        to.new.root = try d.copyInto(&to.new, &to.map, d.root, levels, 0);
    }
    /// Kopiert alles Erreichbare in einen neuen Speicher.
    pub fn compact(d: *Dag, keep: []const Keep) Error!Remap {
        var c = Copy{ .new = try .init(d.gpa) };
        errdefer c.deinit();
        c.new.max_words = d.max_words;
        try d.copy(&c, keep);
        d.deinit();
        d.* = c.new;
        return c.map;
    }

    fn copyInto(d: *const Dag, new: *Dag, map: *Remap, n: u32, level: u32, tag: u32) Error!u32 {
        if (n == 0) return 0;
        if (map.get(n)) |m| return m;
        var children: [64]u32 = undefined;
        d.expand(n, &children);
        for (&children) |*c| if (c.* != 0) {
            c.* = if (level == 0) try new.intern(d.words.items[c.*..][0..32]) else try d.copyInto(new, map, c.*, level - 1, 0);
        };
        const m = try new.node(&children, tag);
        try map.put(d.gpa, n, m);
        return m;
    }
};

test "gleiche Inhalte teilen Speicher, Schreiben und Lesen stimmen" {
    var d = try Dag.init(std.testing.allocator);
    defer d.deinit();
    var prng = std.Random.DefaultPrng.init(1);
    const r = prng.random();
    var v: Voxels = undefined;
    for (&v) |*x| x.* = if (r.int(u8) < 90) r.uintAtMost(u16, max_material) else 0;
    const a = try d.makeCell(&v);
    const n = d.words.items.len;
    try std.testing.expectEqual(a, try d.makeCell(&v));
    try std.testing.expectEqual(n, d.words.items.len);
    var back: Voxels = undefined;
    d.readCell(a, &back);
    try std.testing.expectEqualSlices(u16, &v, &back);

    try d.setCells(.{ .min = .{ 1000, 7, 33 }, .size = .{ 2, 1, 1 } }, &.{ a, a });
    try std.testing.expectEqual(a, d.getCell(1001, 7, 33));
    try std.testing.expectEqual(@as(u32, 0), d.getCell(1002, 7, 33));
    for (0..4096) |i| try std.testing.expectEqual(v[i], d.getVoxel(@intCast(16000 + (i & 15)), @intCast(7 * 16 + (i >> 4 & 15)), @intCast(33 * 16 + (i >> 8))));
}

test "wächst neben einem Leser, ohne ihm den Speicher zu nehmen" {
    var d = try Dag.init(std.testing.allocator);
    defer d.deinit();
    var done = std.atomic.Value(bool).init(false);
    var v: Voxels = @splat(3);
    const a = try d.makeCell(&v);
    const view = d;
    d.reader = &done;
    var prng = std.Random.DefaultPrng.init(2);
    while (d.kept.items.len < 2) {
        for (&v) |*x| x.* = prng.random().uintAtMost(u16, max_material);
        _ = try d.makeCell(&v);
    }
    view.readCell(a, &v);
    for (v) |x| try std.testing.expectEqual(3, x);
    done.store(true, .release);
    d.unread();
    try std.testing.expectEqual(0, d.kept.items.len);
    d.readCell(a, &v);
    for (v) |x| try std.testing.expectEqual(3, x);
}

test "zufällige Änderungen gegen ein flaches Feld, mit Aufräumen" {
    const gpa = std.testing.allocator;
    var d = try Dag.init(gpa);
    defer d.deinit();
    var prng = std.Random.DefaultPrng.init(2);
    const r = prng.random();
    var kinds: [6]u32 = undefined;
    kinds[0] = 0;
    for (kinds[1..], 1..) |*k, i| {
        var v: Voxels = @splat(@intCast(i));
        v[i * 37] = 0;
        k.* = try d.makeCell(&v);
    }
    { // gleicher Inhalt, aber mit Kennung: eine eigene Zelle, auch nach dem Aufräumen
        var v: Voxels = @splat(4);
        v[4 * 37] = 0;
        kinds[5] = try d.makeTagged(&v, 7);
        try std.testing.expect(kinds[4] != kinds[5]);
        try std.testing.expectEqual(kinds[5], try d.makeTagged(&v, 7));
    }
    const n = 24;
    const flat = try gpa.alloc(u32, n * n * n);
    defer gpa.free(flat);
    @memset(flat, 0);
    for (0..200) |step| {
        var box: Dag.Box = undefined;
        for (0..3) |a| {
            box.min[a] = r.uintLessThan(u32, n);
            box.size[a] = 1 + r.uintLessThan(u32, @min(6, n - box.min[a]));
        }
        var buf: [216]u32 = undefined;
        const cells = buf[0 .. box.size[0] * box.size[1] * box.size[2]];
        for (cells) |*c| c.* = kinds[r.uintLessThan(usize, kinds.len)];
        try d.setCells(box, cells);
        var i: usize = 0;
        for (0..box.size[2]) |z| for (0..box.size[1]) |y| for (0..box.size[0]) |x| {
            flat[(box.min[0] + x) + n * ((box.min[1] + y) + n * (box.min[2] + z))] = cells[i];
            i += 1;
        };
        if (step % 50 == 49) {
            const before = d.words.items.len;
            var keep: [5]Dag.Keep = undefined;
            for (&keep, kinds[1..]) |*k, c| k.* = .{ .cell = c, .tag = if (c == kinds[5]) 7 else 0 };
            var map = try d.compact(&keep);
            defer map.deinit(gpa);
            for (kinds[1..]) |*k| k.* = map.get(k.*).?;
            for (flat) |*c| if (c.* != 0) {
                c.* = map.get(c.*).?;
            };
            try std.testing.expect(d.words.items.len < before);
        }
        for (0..n) |z| for (0..n) |y| for (0..n) |x|
            try std.testing.expectEqual(flat[x + n * (y + n * z)], d.getCell(@intCast(x), @intCast(y), @intCast(z)));
    }
    const zeros: [n * n * n]u32 = @splat(0);
    try d.setCells(.{ .min = .{ 0, 0, 0 }, .size = .{ n, n, n } }, &zeros);
    try std.testing.expectEqual(@as(u32, 0), d.root); // leere Welt hat keine Knoten
}

test "verstreute Zellen in einem Durchgang; Obergrenze lässt die Welt unverändert" {
    const gpa = std.testing.allocator;
    var d = try Dag.init(gpa);
    defer d.deinit();
    var prng = std.Random.DefaultPrng.init(4);
    const r = prng.random();
    const v: Voxels = @splat(9);
    const cell = try d.makeCell(&v);
    var list: [500]Dag.Update = undefined;
    for (&list) |*u| {
        const p = [3]u32{ r.uintLessThan(u32, 1024), r.uintLessThan(u32, 1024), r.uintLessThan(u32, 1024) };
        u.* = .{ .key = Dag.pathKey(p[0], p[1], p[2]), .cell = cell };
        try std.testing.expectEqual(p, Dag.keyCell(u.key));
    }
    std.mem.sort(Dag.Update, &list, {}, struct {
        fn less(_: void, a: Dag.Update, b: Dag.Update) bool {
            return a.key < b.key;
        }
    }.less);
    try d.setMany(&list);
    for (list) |u| {
        const p = Dag.keyCell(u.key);
        try std.testing.expectEqual(cell, d.getCell(p[0], p[1], p[2]));
    }
    d.max_words = d.words.items.len;
    d.granted = d.words.items.len;
    const root = d.root;
    try std.testing.expectError(error.Full, d.setCells(.{ .min = .{ 1, 2, 3 }, .size = .{ 1, 1, 1 } }, &.{cell}));
    try std.testing.expectEqual(root, d.root);
}
