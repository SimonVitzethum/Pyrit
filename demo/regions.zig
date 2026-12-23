//! Minecraft-Welten lesen (Regionsdateien ab 1.18, zlib) und grobe Stufen für die Ferne
//! vorberechnen. Koordinaten: Blöcke wie im Spiel, nur y beginnt bei 0 statt -64.
//!
//! Ablauf: `scan` sammelt alle Blockzustände, bench/minecraft/world.py macht daraus Stoffe und
//! Zellen, `bake` legt die Welt in Würfeln von 2, 4, 8 und 16 Blöcken ab, jeder mit seiner Füllung.

const std = @import("std");
const p = @import("pyrit");
const Allocator = std.mem.Allocator;
const c = std.c;
const print = std.debug.print;

pub const tall = 384;
pub const edge = 32; // Regionen je Kante des Ausschnitts: 1024 Chunks
pub const chunks = edge * 32;
pub const top_level = 4;
pub const Chunk = [tall * 256]u16; // x + 16 (z + 16 y)

/// Woher ein Chunk kommt: fehlende werden an der Grenze des Vorhandenen gespiegelt
pub const Source = extern struct { x: i16, z: i16, flip: u16 = 0, known: u16 = 0 };
pub const Sources = [chunks * chunks]Source;

/// Eigenschaften eines Blockzustands, siehe bench/minecraft/world.py
pub const State = extern struct { cell: u16, full: u16, cube: u16, cover: u16, liquid: u16, pad: u16, light: f32, color: [3]f32 };

pub fn parallel(count: usize, most: usize, context: anytype, comptime work: fn (@TypeOf(context), usize) void) void {
    const Shared = struct {
        next: std.atomic.Value(usize) = .init(0),
        n: usize,
        ctx: @TypeOf(context),
        fn run(s: *@This()) void {
            while (true) {
                const i = s.next.fetchAdd(1, .monotonic);
                if (i >= s.n) return;
                work(s.ctx, i);
            }
        }
    };
    var s = Shared{ .n = count, .ctx = context };
    var threads: [20]?std.Thread = @splat(null);
    const n = @min(threads.len, @min(most, @min(count, std.Thread.getCpuCount() catch 1)));
    for (threads[0..n -| 1]) |*t| t.* = std.Thread.spawn(.{}, Shared.run, .{&s}) catch null;
    s.run();
    for (threads) |t| if (t) |x| x.join();
}

pub const Names = struct {
    map: std.StringHashMapUnmanaged(u16) = .empty,
    list: std.ArrayList([]const u8) = .empty,
    grow: ?Allocator = null, // Unbekanntes aufnehmen

    fn find(n: *Names, name: []const u8) !u16 {
        if (n.map.get(name)) |i| return i;
        const a = n.grow orelse return 0;
        const own = try a.dupe(u8, name);
        try n.list.append(a, own);
        try n.map.put(a, own, @intCast(n.list.items.len - 1));
        return @intCast(n.list.items.len - 1);
    }
};

const Cursor = struct {
    b: []const u8,
    p: usize = 0,

    fn bytes(s: *Cursor, n: usize) ![]const u8 {
        if (n > s.b.len - s.p) return error.BadChunk;
        defer s.p += n;
        return s.b[s.p..][0..n];
    }
    fn int(s: *Cursor, T: type) !T {
        return std.mem.readInt(T, (try s.bytes(@sizeOf(T)))[0..@sizeOf(T)], .big);
    }
    fn text(s: *Cursor) ![]const u8 {
        return s.bytes(try s.int(u16));
    }
    fn skip(s: *Cursor, tag: u8) error{BadChunk}!void {
        switch (tag) {
            1 => _ = try s.bytes(1),
            2 => _ = try s.bytes(2),
            3, 5 => _ = try s.bytes(4),
            4, 6 => _ = try s.bytes(8),
            7 => _ = try s.bytes(try s.int(u32)),
            8 => _ = try s.text(),
            9 => {
                const t = try s.int(u8);
                for (0..try s.int(u32)) |_| try s.skip(t);
            },
            10 => while (true) {
                const t = try s.int(u8);
                if (t == 0) break;
                _ = try s.text();
                try s.skip(t);
            },
            11 => _ = try s.bytes(@as(usize, try s.int(u32)) * 4),
            12 => _ = try s.bytes(@as(usize, try s.int(u32)) * 8),
            else => return error.BadChunk,
        }
    }
};

/// Arbeitsspeicher eines Fadens
pub const Scratch = struct {
    raw: [1 << 20]u8 align(8),
    nbt: [1 << 23]u8,
    window: [std.compress.flate.max_window_len]u8,
    head: [1024]u32, // Verzeichnis der zuletzt benutzten Region
    region: ?[2]i32,
    file: c_int,

    pub fn create(gpa: Allocator) !*Scratch {
        const s = try gpa.create(Scratch);
        s.region = null;
        s.file = -1;
        return s;
    }
    pub fn destroy(s: *Scratch, gpa: Allocator) void {
        if (s.file >= 0) _ = c.close(s.file);
        gpa.destroy(s);
    }

    /// Liest einen Chunk als Nummern aus `names`; false: nicht da oder nicht fertig
    pub fn read(s: *Scratch, folder: []const u8, cx: i32, cz: i32, names: *Names, out: *Chunk) !bool {
        const r = [2]i32{ cx >> 5, cz >> 5 };
        if (s.region == null or !std.meta.eql(s.region.?, r)) {
            if (s.file >= 0) _ = c.close(s.file);
            var path: [4200]u8 = undefined;
            s.file = c.open(try std.fmt.bufPrintSentinel(&path, "{s}/r.{d}.{d}.mca", .{ folder, r[0], r[1] }, 0), .{});
            s.region = r;
            const got = if (s.file < 0) 0 else c.pread(s.file, @ptrCast(&s.head), 4096, 0);
            if (got != 4096) @memset(&s.head, 0);
        }
        const o = std.mem.bigToNative(u32, s.head[@intCast((cx & 31) + 32 * (cz & 31))]);
        if (o == 0) return false;
        const length = @min(s.raw.len, @as(usize, o & 255) * 4096);
        const got = c.pread(s.file, &s.raw, length, @as(i64, o >> 8) * 4096);
        if (got < 5) return false;
        const n = std.mem.readInt(u32, s.raw[0..4], .big);
        if (s.raw[4] != 2 or n < 2 or n + 4 > got) return error.BadChunk;
        var in = std.Io.Reader.fixed(s.raw[5..][0 .. n - 1]);
        var z = std.compress.flate.Decompress.init(&in, .zlib, &s.window);
        const len = z.reader.readSliceShort(&s.nbt) catch return error.BadChunk;
        if (len == s.nbt.len) return error.BadChunk;
        return decode(s.nbt[0..len], names, out);
    }
};

fn decode(data: []const u8, names: *Names, out: *Chunk) !bool {
    var s = Cursor{ .b = data };
    if (try s.int(u8) != 10) return error.BadChunk;
    _ = try s.text();
    var sections: ?Cursor = null;
    var full = false;
    while (true) {
        const t = try s.int(u8);
        if (t == 0) break;
        const name = try s.text();
        if (t == 9 and std.mem.eql(u8, name, "sections")) sections = s;
        if (t == 8 and std.mem.eql(u8, name, "Status")) {
            full = std.mem.endsWith(u8, try s.text(), "full");
        } else try s.skip(t);
    }
    if (!full) return false;
    @memset(out, 0); // Zustand 0 ist Luft
    s = sections orelse return false;
    if (try s.int(u8) != 10) return false;
    for (0..try s.int(u32)) |_| {
        var y: i32 = -99;
        var states: ?Cursor = null;
        while (true) {
            const t = try s.int(u8);
            if (t == 0) break;
            const name = try s.text();
            if (t == 1 and std.mem.eql(u8, name, "Y")) {
                y = try s.int(i8);
                continue;
            }
            if (t == 10 and std.mem.eql(u8, name, "block_states")) states = s;
            try s.skip(t);
        }
        if (states) |*q| if (y >= -4 and y < tall / 16 - 4) try section(q, names, out[@as(usize, @intCast(y + 4)) * 4096 ..][0..4096]);
    }
    return true;
}

fn section(s: *Cursor, names: *Names, out: *[4096]u16) !void {
    var palette: [4096]u16 = undefined;
    var count: usize = 0;
    var words: []const u8 = "";
    while (true) {
        const t = try s.int(u8);
        if (t == 0) break;
        const name = try s.text();
        if (t == 12 and std.mem.eql(u8, name, "data")) {
            words = try s.bytes(@as(usize, try s.int(u32)) * 8);
        } else if (t == 9 and std.mem.eql(u8, name, "palette")) {
            if (try s.int(u8) != 10) return error.BadChunk;
            count = try s.int(u32);
            if (count > 4096) return error.BadChunk;
            for (palette[0..count]) |*id| id.* = try names.find(try state(s));
        } else try s.skip(t);
    }
    if (count == 0) return;
    if (words.len == 0) return @memset(out, palette[0]);
    const bits: u6 = @intCast(@max(4, std.math.log2_int_ceil(usize, count)));
    const each = 64 / @as(usize, bits);
    if (words.len * each < 4096 * 8) return error.BadChunk;
    const mask = (@as(u64, 1) << bits) - 1;
    for (out, 0..) |*o, i| {
        const word = std.mem.readInt(u64, words[i / each * 8 ..][0..8], .big);
        o.* = palette[@min(count - 1, @as(usize, @intCast(word >> @intCast(i % each * bits) & mask)))];
    }
}

threadlocal var line: [2048]u8 = undefined;
/// Ein Eintrag der Palette als Text: name|eigenschaft=wert|...
fn state(s: *Cursor) ![]const u8 {
    var name: []const u8 = "";
    var rest: [1024]u8 = undefined;
    var n: usize = 0;
    while (true) {
        const t = try s.int(u8);
        if (t == 0) break;
        const key = try s.text();
        if (t == 8 and std.mem.eql(u8, key, "Name")) {
            name = try s.text();
        } else if (t == 10 and std.mem.eql(u8, key, "Properties")) while (true) {
            const k = try s.int(u8);
            if (k == 0) break;
            const a = try s.text();
            if (k != 8) return error.BadChunk;
            n += (std.fmt.bufPrint(rest[n..], "|{s}={s}", .{ a, try s.text() }) catch return error.BadChunk).len;
        } else try s.skip(t);
    }
    return std.fmt.bufPrint(&line, "{s}{s}", .{ name, rest[0..n] }) catch error.BadChunk;
}

// ------------------------------------------------------------ Dateien

pub fn load(gpa: Allocator, dir: []const u8, name: []const u8) ![]align(8) u8 {
    var path: [4200]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    return std.Io.Dir.cwd().readFileAllocOptions(io, try std.fmt.bufPrint(&path, "{s}/{s}", .{ dir, name }), gpa, .limited(4 << 30), .@"8", null);
}
fn save(dir: []const u8, name: []const u8, data: []const u8) !void {
    var path: [4200]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&path, "{s}/{s}", .{ dir, name }), .data = data });
}

/// Einmal Berechnetes in einer Datei: ganz in den Speicher gelegt, mit Kennung am Ende
pub const Cached = struct {
    all: []align(4096) u8,
    data: []u8,
    ready: bool, // lag schon fertig da
    key: u64,

    pub fn open(dir: []const u8, name: []const u8, bytes: usize, key: u64) !Cached {
        var path: [4200]u8 = undefined;
        const file = c.open(try std.fmt.bufPrintSentinel(&path, "{s}/{s}", .{ dir, name }, 0), .{ .ACCMODE = .RDWR, .CREAT = true }, @as(c.mode_t, 0o644));
        if (file < 0) return error.FileNotFound;
        defer _ = c.close(file);
        const old = c.lseek(file, 0, c.SEEK.END);
        if (old != bytes + 8 and c.ftruncate(file, @intCast(bytes + 8)) != 0) return error.NoSpaceLeft;
        const all = try std.posix.mmap(null, bytes + 8, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, file, 0);
        const there = std.mem.readInt(u64, all[bytes..][0..8], .little);
        if (there != key) @memset(all[bytes..][0..8], 0);
        return .{ .all = all, .data = all[0..bytes], .ready = old == bytes + 8 and there == key, .key = key };
    }
    pub fn finish(q: *const Cached) void {
        std.mem.writeInt(u64, q.all[q.data.len..][0..8], q.key, .little);
    }
    pub fn close(q: *const Cached) void {
        std.posix.munmap(q.all);
    }
};

/// Ausschnitt einer Welt: ab Region (x, z)
pub const Area = struct {
    folder: []const u8,
    x: i32,
    z: i32,

    pub fn open(gpa: Allocator, dir: []const u8) !Area {
        const t = try load(gpa, dir, "welt.txt"); // bleibt bis zum Ende
        var it = std.mem.splitScalar(u8, std.mem.trimEnd(u8, t, "\n"), '\n');
        const folder = it.next() orelse return error.BadFile;
        return .{ .folder = folder, .x = try std.fmt.parseInt(i32, it.next() orelse return error.BadFile, 10), .z = try std.fmt.parseInt(i32, it.next() orelse return error.BadFile, 10) };
    }
    /// Chunk nach Vorschrift von `sources`, gespiegelt wenn nötig
    pub fn read(a: Area, s: *Scratch, sources: *const Sources, cx: i32, cz: i32, names: *Names, out: *Chunk) !bool {
        const i = cx - a.x * 32;
        const j = cz - a.z * 32;
        if (i < 0 or j < 0 or i >= chunks or j >= chunks) return false;
        const q = sources[@intCast(i + chunks * j)];
        if (q.known == 0 or !try s.read(a.folder, q.x, q.z, names, out)) return false;
        if (q.flip & 1 != 0) for (0..tall * 16) |r| std.mem.reverse(u16, out[r * 16 ..][0..16]);
        if (q.flip & 2 != 0) for (0..tall) |y| for (0..8) |z| for (0..16) |x|
            std.mem.swap(u16, &out[x + 16 * (z + 16 * y)], &out[x + 16 * (15 - z + 16 * y)]);
        return true;
    }
};

/// Sammelt alle Blockzustände und legt fest, woher jeder Chunk kommt.
pub fn scan(gpa: Allocator, folder: []const u8, x: i32, z: i32, dir: []const u8) !void {
    const Work = struct {
        gpa: Allocator,
        area: Area,
        there: []bool,
        names: [edge * edge]Names = @splat(.{}),
        bad: std.atomic.Value(u32) = .init(0),
        fn run(w: *@This(), i: usize) void {
            const s = Scratch.create(w.gpa) catch return;
            defer s.destroy(w.gpa);
            const out = w.gpa.create(Chunk) catch return;
            defer w.gpa.destroy(out);
            const n = &w.names[i];
            n.grow = w.gpa;
            _ = n.find("minecraft:air") catch return;
            const rx = i % edge;
            const rz = i / edge;
            for (0..1024) |k| {
                const cx = rx * 32 + k % 32;
                const cz = rz * 32 + k / 32;
                const ok = s.read(w.area.folder, w.area.x * 32 + @as(i32, @intCast(cx)), w.area.z * 32 + @as(i32, @intCast(cz)), n, out) catch blk: {
                    _ = w.bad.fetchAdd(1, .monotonic);
                    break :blk false;
                };
                w.there[cx + chunks * cz] = ok;
            }
        }
    };
    const w = try gpa.create(Work);
    w.* = .{ .gpa = gpa, .area = .{ .folder = folder, .x = x, .z = z }, .there = try gpa.alloc(bool, chunks * chunks) };
    @memset(w.there, false);
    parallel(edge * edge, 16, w, Work.run);
    var all = Names{ .grow = gpa };
    for (&w.names) |*n| for (n.list.items) |s| {
        _ = try all.find(s);
    };
    var text: std.ArrayList(u8) = .empty;
    for (all.list.items) |s| {
        try text.appendSlice(gpa, s);
        try text.append(gpa, '\n');
    }
    try save(dir, "zustaende.txt", text.items);
    const sources = try gpa.create(Sources);
    var real: u32 = 0;
    var copied: u32 = 0;
    for (sources, 0..) |*q, i| {
        const at = [2]i32{ @intCast(i % chunks), @intCast(i / chunks) };
        q.* = .{ .x = 0, .z = 0 };
        var to = at;
        if (w.there[i]) real += 1 else to = mirror(w.there, at, &q.flip) orelse continue;
        copied += @intFromBool(!w.there[i]);
        q.known = 1;
        q.x = @intCast(x * 32 + to[0]);
        q.z = @intCast(z * 32 + to[1]);
    }
    try save(dir, "chunks.bin", std.mem.asBytes(sources));
    var info: [4300]u8 = undefined;
    try save(dir, "welt.txt", try std.fmt.bufPrint(&info, "{s}\n{d}\n{d}\n", .{ folder, x, z }));
    print("{d} von {d} Chunks vorhanden, {d} gespiegelt ergänzt, {d} unlesbar, {d} Blockzustände\n", .{ real, chunks * chunks, copied, w.bad.load(.monotonic), all.list.items.len });
}

/// Spiegelbild an der nächsten Grenze des Vorhandenen, erst entlang der kürzeren Achse zur Mitte
fn mirror(there: []const bool, at: [2]i32, flip: *u16) ?[2]i32 {
    var best: ?[2]i32 = null;
    var near: i32 = 1 << 20;
    for (0..2) |a| {
        const dir: i32 = if (at[a] < chunks / 2) 1 else -1;
        var q = at;
        while (q[a] >= 0 and q[a] < chunks and !there[@intCast(q[0] + chunks * q[1])]) q[a] += dir;
        if (q[a] < 0 or q[a] >= chunks) continue;
        const d = @as(i32, @intCast(@abs(q[a] - at[a])));
        if (d >= near) continue;
        var m = q;
        m[a] = q[a] + dir * (d - 1);
        const good = m[a] >= 0 and m[a] < chunks and there[@intCast(m[0] + chunks * m[1])];
        best = if (good) m else q;
        flip.* = @as(u16, 1) << @intCast(a);
        near = d;
    }
    return best;
}

// ------------------------------------------------------------ grobe Stufen

pub fn nameList(gpa: Allocator, dir: []const u8) !Names {
    const t = try load(gpa, dir, "zustaende.txt"); // bleibt bis zum Ende
    var n = Names{ .grow = gpa };
    var it = std.mem.splitScalar(u8, std.mem.trimEnd(u8, t, "\n"), '\n');
    while (it.next()) |s| _ = try n.find(s);
    n.grow = null;
    return n;
}

pub fn opaque_(water: []const bool, m: u16) bool {
    return m != 0 and !water[m];
}

/// Aus einem Würfel und dem dünnen Belag darauf wird ein eigener Stoff: Seiten vom einen,
/// Oberseite vom anderen. Welche Paare vorkommen, sammelt `bake`; danach stehen sie in der Datei. Für die groben Stufen,
/// in denen der Belag dünner als ein Bildpunkt ist.
pub const Pairs = struct {
    first: u16, // Stoff des ersten Paars
    list: [size][2]u16 = undefined,
    count: u32 = 0,
    table: []std.atomic.Value(u16), // je Belag und Würfel, 0: noch keiner
    looks: []p.Look,
    busy: std.atomic.Mutex = .unlocked,
    const size = 4096;

    pub fn create(gpa: Allocator, first: usize, looks: []p.Look) !*Pairs {
        const q = try gpa.create(Pairs);
        q.* = .{ .first = @intCast(first), .looks = looks, .table = try gpa.alloc(std.atomic.Value(u16), size * size) };
        @memset(q.table, .init(0));
        return q;
    }
    fn add(q: *Pairs, under: u16, cover: u16) u16 {
        if (q.first + q.count >= size) return cover;
        const m: u16 = @intCast(q.first + q.count);
        q.list[q.count] = .{ under, cover };
        q.count += 1;
        q.table[@as(usize, cover) * size + under].store(m, .release);
        return m;
    }
    fn of(q: *Pairs, under: u16, cover: u16) u16 {
        const at = &q.table[@as(usize, cover) * size + under];
        const m = at.load(.acquire);
        if (m != 0) return m;
        while (!q.busy.tryLock()) std.atomic.spinLoopHint();
        defer q.busy.unlock();
        const again = at.load(.acquire);
        if (again != 0) return again;
        if (q.first + q.count < size) {
            q.looks[q.first + q.count] = q.looks[under];
            q.looks[q.first + q.count].top = q.looks[cover].top;
        }
        return q.add(under, cover);
    }
};

/// Ein Würfel je Block: Schnee und Teppich färben den Block darunter von oben; was tief unter der
/// Oberfläche liegt, wird Fels, damit Höhlen keine Flächen erzeugen.
pub fn cubes(chunk: *const Chunk, states: []const State, water: []const bool, rock: u16, pairs: ?*Pairs, out: *Chunk) void {
    var low: usize = tall;
    for (0..256) |i| {
        var y: usize = tall;
        while (y != 0) {
            y -= 1;
            const s = states[chunk[i + 256 * y]];
            out[i + 256 * y] = s.cube;
            if (y + 1 < tall and opaque_(water, s.cube)) {
                const over = states[chunk[i + 256 * (y + 1)]].cover;
                if (over != 0) if (pairs) |k| {
                    out[i + 256 * y] = k.of(s.cube, over);
                };
            }
        }
        y = tall;
        while (y != 0 and !opaque_(water, out[i + 256 * (y - 1)])) y -= 1;
        low = @min(low, y);
    }
    @memset(out[0 .. 256 * (low -| 6)], rock);
}

pub const Header = extern struct { magic: u32 = 0x48525950, levels: u32 = top_level, index: u64, x: i32, z: i32, first: u32, pairs: u32 };
const Kind = enum(u8) { same, small, raw, medium };

pub const Pyramid = struct {
    data: []align(4096) const u8,
    index: [top_level][]align(1) const u64,
    first: u32, // Stoff des ersten Paars, siehe `Pairs`
    pairs: []align(1) const [2]u16,

    fn size(level: usize) [2]usize {
        return .{ @as(usize, chunks) >> @intCast(level), ((@as(usize, tall) >> @intCast(level)) + 15) / 16 };
    }
    pub fn open(dir: []const u8) !Pyramid {
        var path: [4200]u8 = undefined;
        const file = c.open(try std.fmt.bufPrintSentinel(&path, "{s}/fern.bin", .{dir}, 0), .{});
        if (file < 0) return error.FileNotFound;
        defer _ = c.close(file);
        const n = c.lseek(file, 0, c.SEEK.END);
        if (n < @sizeOf(Header)) return error.BadFile;
        const data = try std.posix.mmap(null, @intCast(n), .{ .READ = true }, .{ .TYPE = .SHARED }, file, 0);
        const h: *const Header = @ptrCast(data.ptr);
        if (h.magic != (Header{ .index = 0, .x = 0, .z = 0, .first = 0, .pairs = 0 }).magic or h.levels != top_level) return error.BadFile;
        var t = Pyramid{ .data = data, .index = undefined, .first = h.first, .pairs = undefined };
        var at = h.index;
        for (&t.index, 1..) |*x, k| {
            const s = size(k);
            x.* = @ptrCast(data[at..][0 .. s[0] * s[0] * s[1] * 8]);
            at += x.len * 8;
        }
        t.pairs = @ptrCast(data[at..][0 .. h.pairs * 4]);
        return t;
    }
    /// Material eines Würfels, der wenigstens halb voll ist
    pub fn solid(t: *const Pyramid, level: usize, q: [3]i32) u16 {
        const v = t.cube(level, q);
        return if (v >> 12 >= 8) v & 0xfff else 0;
    }
    /// Ein einzelner Würfel: Material und in den oberen 4 Bit, wie voll er ist
    fn cube(t: *const Pyramid, level: usize, q: [3]i32) u16 {
        const s = size(level);
        for (q, [3]usize{ s[0], s[1], s[0] }) |a, n| if (a < 0 or a >= n * 16) return 0;
        const x: usize = @intCast(q[0]);
        const y: usize = @intCast(q[1]);
        const z: usize = @intCast(q[2]);
        const e = t.index[level - 1][x / 16 + s[0] * (z / 16 + s[0] * (y / 16))];
        const from = e >> 8;
        const i = (x & 15) + 16 * ((y & 15) + 16 * (z & 15));
        switch (@as(Kind, @fromBackingInt(@intCast(e & 255)))) {
            .same => return @intCast(from),
            .small => return std.mem.readInt(u16, t.data[from + 2 * (t.data[from + 32 + i / 2] >> @intCast(i % 2 * 4) & 15) ..][0..2], .little),
            .raw => return std.mem.readInt(u16, t.data[from + 2 * i ..][0..2], .little),
            .medium => return std.mem.readInt(u16, t.data[from + 2 * @as(usize, t.data[from + 512 + i]) ..][0..2], .little),
        }
    }
    /// Abschnitt `sect` (relativ zur Ecke des Ausschnitts); null: überall gleich, siehe `same`
    pub fn get(t: *const Pyramid, level: usize, sect: [3]i32, out: *[4096]u16, same: *u16) bool {
        const s = size(level);
        same.* = 0;
        if (sect[0] < 0 or sect[1] < 0 or sect[2] < 0 or sect[0] >= s[0] or sect[1] >= s[1] or sect[2] >= s[0]) return false;
        const e = t.index[level - 1][@as(usize, @intCast(sect[0])) + s[0] * (@as(usize, @intCast(sect[2])) + s[0] * @as(usize, @intCast(sect[1])))];
        const from = e >> 8;
        switch (@as(Kind, @fromBackingInt(@intCast(e & 255)))) {
            .same => {
                same.* = @intCast(from);
                return false;
            },
            .small => {
                const palette: *align(1) const [16]u16 = @ptrCast(t.data[from..][0..32]);
                for (t.data[from + 32 ..][0..2048], 0..) |b, i| {
                    out[2 * i] = palette[b & 15];
                    out[2 * i + 1] = palette[b >> 4];
                }
            },
            .raw => @memcpy(std.mem.asBytes(out), t.data[from..][0..8192]),
            .medium => {
                const palette: *align(1) const [256]u16 = @ptrCast(t.data[from..][0..512]);
                for (t.data[from + 512 ..][0..4096], out) |b, *o| o.* = palette[b];
            },
        }
        return true;
    }
};

const Bake = struct {
    gpa: Allocator,
    area: Area,
    names: Names,
    sources: *const Sources,
    states: []const State,
    water: []const bool,
    rock: u16,
    looks: []const p.Look,
    pairs: *Pairs,
    file: c_int,
    end: std.atomic.Value(u64) = .init(@sizeOf(Header)),
    index: [top_level][]u64,
    failed: std.atomic.Value(u32) = .init(0),

    fn run(b: *Bake, i: usize) void {
        b.region(i % edge, i / edge) catch {
            _ = b.failed.fetchAdd(1, .monotonic);
        };
    }
    fn region(b: *Bake, rx: usize, rz: usize) !void {
        const s = try Scratch.create(b.gpa);
        defer s.destroy(b.gpa);
        const chunk = try b.gpa.create([2]Chunk);
        defer b.gpa.destroy(chunk);
        var names = b.names; // nur gelesen
        // zwei Chunks breite Scheiben würden genügen, so ist es einfacher
        var grid = try b.gpa.alloc(u16, 512 * 512 * tall);
        defer b.gpa.free(grid);
        @memset(grid, 0);
        for (0..1024) |k| {
            const x = k % 32;
            const z = k / 32;
            const there = b.area.read(s, b.sources, @intCast(@as(i64, b.area.x) * 32 + @as(i64, @intCast(rx * 32 + x))), @intCast(@as(i64, b.area.z) * 32 + @as(i64, @intCast(rz * 32 + z))), &names, &chunk[0]) catch false;
            if (!there) continue;
            cubes(&chunk[0], b.states, b.water, b.rock, b.pairs, &chunk[1]);
            for (0..tall) |y| for (0..16) |j| @memcpy(grid[x * 16 + 512 * (y + tall * (z * 16 + j)) ..][0..16], chunk[1][16 * (j + 16 * y) ..][0..16]);
        }
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(b.gpa);
        var n: usize = 512;
        var h: usize = tall;
        var fill = try b.gpa.alloc(u8, grid.len);
        defer b.gpa.free(fill);
        for (fill, grid) |*f, m| f.* = if (m == 0) 0 else 255;
        for (1..top_level + 1) |level| {
            const half = try b.gpa.alloc(u16, n / 2 * (n / 2) * (h / 2));
            const filled = b.gpa.alloc(u8, half.len) catch |e| {
                b.gpa.free(half);
                return e;
            };
            p.pyr_reduce_cubes(&.{ @intCast(n), @intCast(h), @intCast(n) }, grid.ptr, fill.ptr, b.looks.ptr, half.ptr, filled.ptr);
            b.gpa.free(grid);
            b.gpa.free(fill);
            grid = half;
            fill = filled;
            n /= 2;
            h /= 2;
            const size = Pyramid.size(level);
            const side = n / 16;
            const kept = try b.gpa.alloc(u8, fill.len);
            defer b.gpa.free(kept);
            p.pyr_keep_thin(&.{ @intCast(n), @intCast(h), @intCast(n) }, fill.ptr, kept.ptr);
            for (0..size[1]) |y| for (0..side) |z| for (0..side) |x| {
                var v: [4096]u16 = undefined;
                for (&v, 0..) |*q, i| {
                    const yy = y * 16 + (i >> 4 & 15);
                    q.* = 0;
                    if (yy >= h) continue;
                    const j = x * 16 + (i & 15) + n * (yy + h * (z * 16 + (i >> 8)));
                    const f = (@as(u16, kept[j]) + 8) / 17;
                    if (f != 0) q.* = grid[j] | f << 12;
                }
                b.index[level - 1][rx * side + x + size[0] * (rz * side + z + size[0] * y)] = try pack(b.gpa, &out, &v);
            };
        }
        // Bisher zählen die Verweise ab dem Anfang von `out`
        const base = b.end.fetchAdd(out.items.len, .monotonic);
        for (1..top_level + 1) |level| {
            const side = @as(usize, 32) >> @intCast(level);
            const size = Pyramid.size(level);
            for (0..size[1]) |y| for (0..side) |z| for (0..side) |x| {
                const e = &b.index[level - 1][rx * side + x + size[0] * (rz * side + z + size[0] * y)];
                if (e.* & 255 != 0) e.* += base << 8;
            };
        }
        try write(b.file, out.items, base);
    }
    fn write(file: c_int, data: []const u8, at: u64) !void {
        var done: usize = 0;
        while (done < data.len) {
            const n = c.pwrite(file, data[done..].ptr, data.len - done, @intCast(at + done));
            if (n <= 0) return error.WriteFailed;
            done += @intCast(n);
        }
    }

    fn pack(gpa: Allocator, out: *std.ArrayList(u8), v: *const [4096]u16) !u64 {
        var palette: [256]u16 = @splat(0);
        var count: usize = 0;
        var number: [4096]u8 = undefined;
        for (v, &number, 0..) |m, *o, i| {
            if (i != 0 and m == v[i - 1]) {
                o.* = number[i - 1];
                continue;
            }
            const k = std.mem.indexOfScalar(u16, palette[0..count], m) orelse blk: {
                if (count == palette.len) {
                    const at = out.items.len;
                    try out.appendSlice(gpa, std.mem.asBytes(v));
                    return @as(u64, at) << 8 | @backingInt(Kind.raw);
                }
                palette[count] = m;
                count += 1;
                break :blk count - 1;
            };
            o.* = @intCast(k);
        }
        if (count == 1) return @as(u64, palette[0]) << 8;
        const at = out.items.len;
        if (count > 16) {
            try out.appendSlice(gpa, std.mem.asBytes(&palette));
            try out.appendSlice(gpa, &number);
            return @as(u64, at) << 8 | @backingInt(Kind.medium);
        }
        try out.appendSlice(gpa, std.mem.asBytes(palette[0..16]));
        for (0..2048) |i| try out.append(gpa, number[2 * i] | number[2 * i + 1] << 4);
        return @as(u64, at) << 8 | @backingInt(Kind.small);
    }
};

pub fn bake(gpa: Allocator, dir: []const u8, states: []const State, water: []const bool, rock: u16, looks: []const p.Look) !void {
    const all = try gpa.alloc(p.Look, Pairs.size);
    @memcpy(all[0..looks.len], looks);
    var path: [4200]u8 = undefined;
    const b = try gpa.create(Bake);
    b.* = .{ .gpa = gpa, .area = try .open(gpa, dir), .names = try nameList(gpa, dir), .sources = @ptrCast((try load(gpa, dir, "chunks.bin")).ptr), .states = states, .water = water, .rock = rock, .looks = all, .pairs = try .create(gpa, looks.len, all), .index = undefined, .file = c.open(try std.fmt.bufPrintSentinel(&path, "{s}/fern.bin", .{dir}, 0), .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(c_uint, 0o644)) };
    if (b.file < 0) return error.WriteFailed;
    defer _ = c.close(b.file);
    for (&b.index, 1..) |*x, k| {
        const s = Pyramid.size(k);
        x.* = try gpa.alloc(u64, s[0] * s[0] * s[1]);
        @memset(x.*, 0);
    }
    parallel(edge * edge, 14, b, Bake.run);
    if (b.failed.load(.monotonic) != 0) return error.BakeFailed;
    var at = b.end.load(.monotonic);
    const h = Header{ .index = at, .x = b.area.x, .z = b.area.z, .first = b.pairs.first, .pairs = b.pairs.count };
    for (b.index) |x| {
        try Bake.write(b.file, std.mem.sliceAsBytes(x), at);
        at += x.len * 8;
    }
    try Bake.write(b.file, std.mem.sliceAsBytes(b.pairs.list[0..b.pairs.count]), at);
    try Bake.write(b.file, std.mem.asBytes(&h), 0);
    print("Stufen: {d:.0} MB, {d} Paare aus Würfel und Belag\n", .{ @as(f64, @floatFromInt(at)) / 1e6, b.pairs.count });
}
