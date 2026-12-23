//! Minecraft-Welt mit großer Sichtweite: um die Kamera ein Ausschnitt mit allen Zellen, dahinter
//! Ringe aus immer gröberen Würfeln, alles nachgeladen, während sie wandert. Vorbereitung der
//! Dateien: siehe bench/minecraft/world.py.
//!
//! `plan` liest und rechnet (gern in einem eigenen Faden), `apply` gibt das Ergebnis an Pyrit.

const std = @import("std");
const Allocator = std.mem.Allocator;
const p = @import("pyrit");
const worldm = @import("world.zig");
const regions = @import("regions.zig");
const check = worldm.check;
const tall = regions.tall;

const Material = extern struct { faces: [3]u32, kind: u32, glow: f32 };
const Pixels = [64 * 64][4]u8;

/// Kantenlänge des Ausschnitts mit allen Voxeln
pub var window = [3]u32{ 384, tall, 384 };
fn half0() i32 {
    return @intCast(window[0] / 2);
}
/// Ring k besteht aus Würfeln von 2^k Blöcken, Ring 0 dazu aus vereinfachten Formen von allem,
/// was kein Würfel ist. Wie weit jeder reicht, folgt aus dem Bild, siehe `Stream.view`.
const rings = regions.top_level + 1;
pub var sight: i32 = 8192; // Blöcke in jede Richtung
/// So weit eilt das Laden der Kamera höchstens voraus
const ahead = 96;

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
        if (rest.len != @as(usize, h[0]) * 2 * @sizeOf(Pixels) + @as(usize, h[1]) * 20 + @as(usize, h[2]) * 8192 + @as(usize, h[3]) * @sizeOf(regions.State)) return error.BadFile;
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
            w.* = m.kind == 1;
            l.* = .{ .side = average(&q.images[m.faces[0]][0]), .top = average(&q.images[m.faces[1]][0]), .kind = m.kind, .emission = m.glow };
        }
        return q;
    }
    /// Stoffe für Würfel mit Belag, siehe `regions.Pairs`
    fn extend(q: *Pack, gpa: Allocator, pairs: []align(1) const [2]u16) !void {
        const n = q.materials.len;
        const all = try gpa.alloc(Material, n + pairs.len);
        @memcpy(all[0..n], q.materials);
        q.looks = try gpa.realloc(q.looks, all.len + 1);
        q.water = try gpa.realloc(q.water, all.len + 1);
        for (pairs, all[n..], q.looks[n + 1 ..], q.water[n + 1 ..]) |k, *m, *l, *w| {
            if (k[0] == 0 or k[1] == 0 or k[0] > n or k[1] > n) return error.BadFile;
            m.* = all[k[0] - 1];
            m.faces[1] = all[k[1] - 1].faces[1];
            l.* = q.looks[k[0]];
            l.top = q.looks[k[1]].top;
            w.* = false;
        }
        q.materials = all;
    }
};

/// Etwas in einem Chunk, das kein Würfel ist
const Part = struct { x: u8, z: u8, y: u16, shape: u16 };
/// Eine Form in Stufen: [k] für Bildpunkte von 1 / 2^k Blöcken
const Shape = [finest + 1][]const p.Facet;
const finest = 4;

/// Ein Chunk in Würfeln; gleichförmige Abschnitte ohne eigenen Speicher
const Column = struct {
    same: [tall / 16]u16,
    data: [tall / 16]?*[4096]u16,
    parts: []const Part = &.{},

    fn make(gpa: Allocator, cube: *const regions.Chunk) !*Column {
        const q = try gpa.create(Column);
        q.parts = &.{};
        for (&q.same, &q.data, 0..) |*s, *d, y| {
            const v = cube[y * 4096 ..][0..4096];
            s.* = v[0];
            d.* = null;
            if (std.mem.allEqual(u16, v, v[0])) continue;
            d.* = try gpa.create([4096]u16);
            @memcpy(d.*.?, v);
        }
        return q;
    }
    fn destroy(q: *Column, gpa: Allocator) void {
        for (q.data) |d| if (d) |x| gpa.destroy(x);
        gpa.free(q.parts);
        gpa.destroy(q);
    }
    fn at(q: *const Column, x: usize, y: usize, z: usize) u16 {
        const d = q.data[y / 16] orelse return q.same[y / 16];
        return d[x + 16 * (z + 16 * (y & 15))];
    }
};

const Tile = struct { level: u32, x: i32, z: i32 };
const Square = struct {
    lo: [2]i32,
    hi: [2]i32,
    fn holds(s: Square, q: Square) bool {
        return s.lo[0] <= q.lo[0] and s.lo[1] <= q.lo[1] and s.hi[0] >= q.hi[0] and s.hi[1] >= q.hi[1];
    }
    fn has(s: Square, x: i32, z: i32) bool {
        return x >= s.lo[0] and z >= s.lo[1] and x < s.hi[0] and z < s.hi[1];
    }
};
/// Kantenlänge eines Fernabschnitts in Würfeln; hoch ist er wie die Welt
const wide = 32;
/// Welche Quadrate um eine Stelle welche Stufe zeigen; [0] ist der Ausschnitt, [k + 1] Ring k.
/// Jedes liegt so, dass außen ganze Fernabschnitte anschließen. Der Ausschnitt folgt der Kamera
/// sofort, ein Ring erst, wenn sie ein Stück neben seiner Mitte ist: so bleiben die meisten
/// Schritte klein.
fn squares(reach: *const [rings]i32, old: ?[rings + 1]Square, x: i32, z: i32) [rings + 1]Square {
    var out: [rings + 1]Square = undefined;
    for (&out, 0..) |*s, k| {
        const half = if (k == 0) half0() else reach[k - 1];
        const step = @as(i32, wide) << @intCast(@min(k, rings - 1));
        const b = [2]i32{ (x - half) & ~(step - 1), (z - half) & ~(step - 1) };
        s.* = .{ .lo = b, .hi = .{ b[0] + 2 * half, b[1] + 2 * half } };
        if (k == 0 or old == null) continue;
        const q = old.?[k];
        const play = @max(step, @divFloor(half, 10));
        const near = @abs(q.lo[0] + half - x) <= play and @abs(q.lo[1] + half - z) <= play;
        if (near and q.hi[0] - q.lo[0] == 2 * half and q.holds(out[k - 1])) s.* = q;
    }
    return out;
}

const Far = struct { tile: Tile, block: ?*p.Distant };
/// Offene Seiten eines gezeigten Fernabschnitts und ob dort überhaupt etwas ist
const Shown = struct { open: u8, fine: u8, any: bool, triangles: u32 = 0 }; // `fine`: Stufe der Formen darin

pub const Plan = struct {
    arena: std.heap.ArenaAllocator,
    square: [rings + 1]Square,
    cells: std.ArrayList(struct { at: [3]i32, high: i32, handles: []u32 }) = .empty,
    set: std.ArrayList(Far) = .empty,
    gone: std.ArrayList(Far) = .empty, // zuletzt, damit nie etwas fehlt
    lights: ?[]p.Light = null,
    // Fortschritt von `apply`
    done_set: usize = 0,
    done_cells: usize = 0,
    done_gone: usize = 0,
    moved: bool = false,

    pub fn deinit(q: *Plan) void {
        q.arena.deinit();
    }
};

pub const Stream = struct {
    gpa: Allocator,
    ctx: *p.Context,
    pack: Pack,
    area: regions.Area,
    names: regions.Names,
    sources: *const regions.Sources,
    far: regions.Pyramid,
    ids: []u32,
    shapes: []const Shape, // vereinfachte Zellen, die keine Würfel sind
    shape_of: []const u16, // je Blockzustand; 0: Würfel oder nichts
    reach: [rings]i32 = @splat(0), // halbe Kantenlängen der Ringe
    point: f32 = 1, // Größe eines Bildpunkts in Blöcken je Block Entfernung
    pixels: f32 = 1.4, // größter Würfel im Bild, den wir wollen
    used: f32 = 0, // und den, für den der Platz reicht
    most: f32 = 0, // so viele Dreiecke haben Platz
    total: f32 = 0, // und so viele sind da
    squeeze: f32 = 1, // kleiner, wenn der Speicher doch einmal nicht gereicht hat
    density: f32 = 7.5, // Dreiecke je Würfelsäule, geschätzt, dann gezählt
    scratch: [20]*regions.Scratch,
    free_scratch: std.atomic.Value(u32) = .init((1 << 20) - 1),
    columns: std.AutoHashMapUnmanaged([2]i32, *Column) = .empty,
    lights: std.AutoHashMapUnmanaged([2]i32, []p.Light) = .empty,
    shown: std.AutoHashMapUnmanaged(Tile, Shown) = .empty,
    square: ?[rings + 1]Square = null, // Stand des letzten Plans
    corner: [3]i32 = .{ 0, 0, 0 }, // des Ausschnitts, wie ihn Pyrit gerade hat

    pub fn open(gpa: Allocator, ctx: *p.Context, dir: []const u8, texture: u32) !*Stream {
        const s = try gpa.create(Stream);
        s.* = .{ .gpa = gpa, .ctx = ctx, .pack = try .open(gpa, dir), .area = try .open(gpa, dir), .names = try regions.nameList(gpa, dir), .sources = @ptrCast((try regions.load(gpa, dir, "chunks.bin")).ptr), .far = try .open(dir), .ids = undefined, .shapes = undefined, .shape_of = undefined, .scratch = undefined };
        for (&s.scratch) |*x| x.* = try .create(gpa);
        if (s.far.first != s.pack.looks.len) return error.BadFile; // andere Stoffe als beim Vorbereiten
        try s.pack.extend(gpa, s.far.pairs);
        try worldm.daylight(gpa, ctx);
        try check(p.pyr_set_fog(ctx, 0.00042, 127, 90)); // Meeresspiegel: 63 + 64
        for (s.pack.materials, 1..) |m, i| {
            // Wasser: die Farbe tiefen Wassers statt der des Blocks
            try check(p.pyr_set_material(ctx, @intCast(i), &.{ .color = if (m.kind == 1) .{ 0.012, 0.05, 0.07 } else average(&s.pack.images[m.faces[1]][0]), .emission = m.glow, .kind = m.kind }));
        }
        try s.simplify();
        if (texture != 0) try textures(gpa, ctx, dir, s.pack.images, s.pack.materials, texture);
        try s.measure();
        s.ids = try gpa.alloc(u32, s.pack.cells.len + 1);
        s.ids[0] = 0;
        for (s.pack.cells, s.ids[1..]) |v, *id| try check(p.pyr_create_cell(ctx, &v, id));
        return s;
    }

    /// Mitte des Vorhandenen
    pub fn middle(s: *const Stream) [2]f32 {
        return .{ @floatFromInt((s.area.x + regions.edge / 2) * 512), @floatFromInt((s.area.z + regions.edge / 2) * 512) };
    }

    fn borrow(s: *Stream) u5 {
        while (true) {
            const m = s.free_scratch.load(.monotonic);
            if (m == 0) continue;
            const i = @ctz(m);
            if (s.free_scratch.cmpxchgWeak(m, m & ~(@as(u32, 1) << @intCast(i)), .acquire, .monotonic) == null) return @intCast(i);
        }
    }

    const Job = struct { at: [2]i32, near: bool, column: ?*Column = null, handles: []u32 = &.{}, lights: []p.Light = &.{} };
    const Jobs = struct {
        s: *Stream,
        list: []Job,
        fn run(w: *const Jobs, i: usize) void {
            const j = &w.list[i];
            w.s.column(j) catch |e| std.debug.panic("Chunk {any}: {s}", .{ j.at, @errorName(e) });
        }
    };

    fn column(s: *Stream, j: *Job) !void {
        const k = s.borrow();
        defer _ = s.free_scratch.fetchOr(@as(u32, 1) << k, .release);
        const mem = try s.gpa.create([2]regions.Chunk);
        defer s.gpa.destroy(mem);
        const there = s.area.read(s.scratch[k], s.sources, j.at[0], j.at[1], &s.names, &mem[0]) catch false;
        if (!there) @memset(&mem[0], 0);
        const states = s.pack.states;
        if (!j.near) {
            regions.cubes(&mem[0], states, s.pack.water, s.pack.rock, null, &mem[1]);
            if (!there) @memset(&mem[1], 0);
            var parts: std.ArrayList(Part) = .empty;
            if (there) for (&mem[0], &mem[1], 0..) |state, *to, i| {
                const shape = s.shape_of[state];
                if (shape == 0 and states[state].cover != 0 and to.* == 0) to.* = states[state].cover | p.layer;
                if (shape == 0 or to.* == s.pack.rock) continue;
                to.* = 0;
                try parts.append(s.gpa, .{ .x = @intCast(i & 15), .z = @intCast(i >> 4 & 15), .y = @intCast(i >> 8), .shape = shape });
            };
            j.column = try .make(s.gpa, &mem[1]);
            j.column.?.parts = try parts.toOwnedSlice(s.gpa);
            return;
        }
        j.handles = try s.gpa.alloc(u32, tall * 256);
        var lights: std.ArrayList(p.Light) = .empty;
        for (0..tall) |y| for (0..16) |z| for (0..16) |x| {
            const i = x + 16 * (z + 16 * y);
            const q = states[mem[0][i]];
            const over = y + 1 < tall and states[mem[0][i + 256]].liquid != 0;
            j.handles[x + 16 * (y + tall * z)] = s.ids[if (over) q.full else q.cell];
            if (q.light == 0) continue;
            if (q.liquid != 0 and (y < 96 or i % 7 != 0)) continue; // Lavaseen der Tiefe leuchten nur selbst
            try lights.append(s.gpa, .{ .position = .{ @floatFromInt(j.at[0] * 16 + @as(i32, @intCast(x))), @floatFromInt(y), @floatFromInt(j.at[1] * 16 + @as(i32, @intCast(z))) }, .intensity = q.light, .color = q.color });
            const o = &lights.items[lights.items.len - 1].position;
            for (o, [3]f32{ 0.5, 0.7, 0.5 }) |*a, d| a.* += d;
        };
        j.lights = try lights.toOwnedSlice(s.gpa);
    }

    /// Alles, was sich ändert, wenn die Kamera bei (x, z) ist; null: nichts
    pub fn plan(s: *Stream, x: f32, z: f32) !?Plan {
        s.fit();
        // Feiner als nötig darf stehen bleiben, solange Platz ist
        const spare: u8 = if (s.total < 0.85 * s.most) 1 else 0;
        const now = squares(&s.reach, s.square, @intFromFloat(@floor(x)), @intFromFloat(@floor(z)));
        if (s.square) |q| if (std.meta.eql(q, now)) return null;
        const gpa = s.gpa;
        var out = Plan{ .arena = .init(gpa), .square = now };
        const a = out.arena.allocator();

        // Chunks lesen: neu im Ausschnitt mit Zellen, neu in Ring 0 (und ein Rand) als Würfel
        var jobs: std.ArrayList(Job) = .empty;
        defer jobs.deinit(gpa);
        const rim = Square{ .lo = .{ now[1].lo[0] - 16, now[1].lo[1] - 16 }, .hi = .{ now[1].hi[0] + 16, now[1].hi[1] + 16 } };
        var cz = rim.lo[1] >> 4;
        while (cz < rim.hi[1] >> 4) : (cz += 1) {
            var cx = rim.lo[0] >> 4;
            while (cx < rim.hi[0] >> 4) : (cx += 1) {
                if (!s.columns.contains(.{ cx, cz })) try jobs.append(gpa, .{ .at = .{ cx, cz }, .near = false });
                if (now[0].has(cx * 16, cz * 16) and (s.square == null or !s.square.?[0].has(cx * 16, cz * 16))) try jobs.append(gpa, .{ .at = .{ cx, cz }, .near = true });
            }
        }
        regions.parallel(jobs.items.len, 14, &Jobs{ .s = s, .list = jobs.items }, Jobs.run);
        for (jobs.items) |j| {
            if (j.near) {
                try s.lights.put(gpa, j.at, j.lights);
                // nur bis zum höchsten belegten Abschnitt: darüber ist der neue Ausschnitt schon leer
                defer gpa.free(j.handles);
                var top: usize = 0;
                for (0..16) |z_| {
                    const row = j.handles[16 * tall * z_ ..][0 .. 16 * tall];
                    const last = std.mem.lastIndexOfNone(u32, row, &.{0}) orelse continue;
                    top = @max(top, last / 256 * 16 + 16);
                }
                if (top == 0) continue;
                const h = try a.alloc(u32, 256 * top);
                for (0..16) |z_| @memcpy(h[16 * top * z_ ..][0 .. 16 * top], j.handles[16 * tall * z_ ..][0 .. 16 * top]);
                try out.cells.append(a, .{ .at = .{ j.at[0] * 16, 0, j.at[1] * 16 }, .high = @intCast(top), .handles = h });
            } else try s.columns.put(gpa, j.at, j.column.?);
        }
        var dead: std.ArrayList([2]i32) = .empty;
        defer dead.deinit(gpa);
        var it = s.columns.iterator();
        while (it.next()) |e| if (!rim.has(e.key_ptr[0] * 16, e.key_ptr[1] * 16)) try dead.append(gpa, e.key_ptr.*);
        for (dead.items) |k| s.columns.fetchRemove(k).?.value.destroy(gpa);
        dead.clearRetainingCapacity();
        var lit: std.ArrayList(p.Light) = .empty;
        var li = s.lights.iterator();
        while (li.next()) |e| if (now[0].has(e.key_ptr[0] * 16, e.key_ptr[1] * 16)) try lit.appendSlice(a, e.value_ptr.*) else try dead.append(gpa, e.key_ptr.*);
        for (dead.items) |k| gpa.free(s.lights.fetchRemove(k).?.value);
        out.lights = lit.items;

        // Fernabschnitte: neue und solche mit anderem Nachbarn zuerst, dann die überholten weg
        const Want = struct { tile: Tile, open: u8, fine: u8 };
        var want: std.ArrayList(Want) = .empty;
        defer want.deinit(gpa);
        var keep: std.AutoHashMapUnmanaged(Tile, Shown) = .empty;
        const west = s.area.x * 512;
        const north = s.area.z * 512;
        const world = Square{ .lo = .{ west, north }, .hi = .{ west + regions.edge * 512, north + regions.edge * 512 } };
        for (0..rings) |k| {
            const step = @as(i32, wide) << @intCast(k);
            const q = now[k + 1];
            const inner = now[k];
            var zz = @max(q.lo[1], world.lo[1]);
            while (zz < @min(q.hi[1], world.hi[1])) : (zz += step) {
                var xx = @max(q.lo[0], world.lo[0]);
                while (xx < @min(q.hi[0], world.hi[0])) : (xx += step) {
                    if (inner.has(xx, zz)) continue;
                    var open_: u8 = 0;
                    for ([4][2]i32{ .{ xx - step, zz }, .{ xx + step, zz }, .{ xx, zz - step }, .{ xx, zz + step } }, 0..) |n, side|
                        if (k == 0 and !q.has(n[0], n[1])) {
                            open_ |= @as(u8, 1) << @intCast(side);
                        };
                    const t = Tile{ .level = @intCast(k), .x = @divExact(xx, step), .z = @divExact(zz, step) };
                    // Seiten, die nicht mehr offen sind, haben nur Flächen zu viel, die niemand sieht
                    const fine = if (k == 0) s.fineness(now[0], xx, zz) else 0;
                    if (s.shown.get(t)) |old| if (open_ & ~old.open == 0 and old.fine >= fine and old.fine <= fine + spare) {
                        try keep.put(gpa, t, old);
                        continue;
                    };
                    try want.append(gpa, .{ .tile = t, .open = open_, .fine = fine });
                }
            }
        }
        const Blocks = struct {
            s: *Stream,
            list: []const Want,
            out: []?*p.Distant,
            fn run(w: *const @This(), i: usize) void {
                w.out[i] = w.s.blockOf(w.list[i].tile, w.list[i].open, w.list[i].fine) catch |e| std.debug.panic("Ferne: {s}", .{@errorName(e)});
            }
        };
        const blocks = try gpa.alloc(?*p.Distant, want.items.len);
        defer gpa.free(blocks);
        regions.parallel(want.items.len, 14, &Blocks{ .s = s, .list = want.items, .out = blocks }, Blocks.run);
        for (want.items, blocks) |t, b| {
            const before = if (s.shown.get(t.tile)) |e| e.any else false;
            if (b != null or before) try out.set.append(a, .{ .tile = t.tile, .block = b });
            try keep.put(gpa, t.tile, .{ .open = t.open, .fine = t.fine, .any = b != null, .triangles = if (b) |k| p.pyr_count_distant(k) else 0 });
        }
        var old = s.shown.iterator();
        while (old.next()) |e| if (e.value_ptr.any and !keep.contains(e.key_ptr.*)) try out.gone.append(a, .{ .tile = e.key_ptr.*, .block = null });
        s.shown.deinit(gpa);
        s.shown = keep;
        var total: f32 = 0;
        var all = keep.valueIterator();
        while (all.next()) |e| total += @floatFromInt(e.triangles);
        s.density = total / columnsIn(&s.reach);
        s.total = total;
        s.square = now;
        return out;
    }

    /// Würfel einer ganzen Säule samt Rand, in Flächen zerlegt; null: leer
    fn blockOf(s: *Stream, t: Tile, open_: u8, fine: u8) !?*p.Distant {
        const full = @as(usize, tall) >> @intCast(t.level);
        const n = wide + 2;
        const g = try s.gpa.alloc(u16, n * n * (full + 2));
        defer s.gpa.free(g);
        @memset(g, 0);
        var top: usize = 0; // so hoch steht etwas
        for (0..4) |c| for (0..4) |a| {
            // Abschnitte -1 bis 2; die äußeren nur mit der Schicht am Rand
            const side = [2]?u3{ if (a == 0) 0 else if (a == 3) 1 else null, if (c == 0) 2 else if (c == 3) 3 else null };
            if (t.level == 0 and side[0] != null and side[1] != null) continue;
            if (side[0] orelse side[1]) |q| if (open_ >> q & 1 != 0) continue;
            const x = span(a);
            const z = span(c);
            var y: usize = 0;
            while (16 * y < full) : (y += 1) {
                var v: [4096]u16 = undefined;
                var same: u16 = 0;
                const data = s.sectionOf(t.level, .{ t.x * 2 + @as(i32, @intCast(a)) - 1, @intCast(y), t.z * 2 + @as(i32, @intCast(c)) - 1 }, &v, &same);
                if (!data and same == 0) continue;
                const high = @min(16, full - 16 * y);
                if (side[0] == null and side[1] == null) top = @max(top, 16 * y + high);
                for (z[0]..z[1]) |k| for (0..high) |j| {
                    const to = g[x[0] + 16 * a - 15 + n * (16 * y + j + 1 + (full + 2) * (k + 16 * c - 15)) ..][0 .. x[1] - x[0]];
                    if (data) @memcpy(to, v[x[0] + 16 * (j + 16 * k) ..][0..to.len]) else @memset(to, same);
                };
            }
        };
        if (top == 0) return null;
        // unter der Welt ist Fels, darüber Luft; dichter packen, was nicht so hoch reicht
        for (0..n) |k| {
            if (top != full) for (0..top + 2) |j| std.mem.copyForwards(u16, g[n * (j + (top + 2) * k) ..][0..n], g[n * (j + (full + 2) * k) ..][0..n]);
            @memset(g[n * (top + 2) * k ..][0..n], s.pack.rock);
        }
        var out: ?*p.Distant = null;
        if (t.level != 0) {
            const cubes = g[0 .. n * n * (top + 2)];
            const fill = try s.gpa.alloc(u8, cubes.len);
            defer s.gpa.free(fill);
            for (cubes, fill) |*m, *f| {
                f.* = @intCast((m.* >> 12) * 17);
                m.* &= 0xfff;
            }
            for (0..n) |k| @memset(fill[n * (top + 2) * k ..][0..n], 255); // Fels
            try check(p.pyr_make_distant_smooth(s.ctx, &.{ wide, @intCast(top), wide }, cubes.ptr, fill.ptr, s.pack.looks.ptr, @intCast(s.pack.looks.len), &out));
            return out;
        }
        try check(p.pyr_make_distant(s.ctx, &.{ wide, @intCast(top), wide }, g.ptr, &.{ 14.0 / 16.0, 2.0 / 16.0 }, &out)); // Wasser und Schnee in ihren Zellen
        var facets: std.ArrayList(p.Facet) = .empty;
        defer facets.deinit(s.gpa);
        for (0..2) |c| for (0..2) |a| {
            const q = s.columns.get(.{ t.x * 2 + @as(i32, @intCast(a)), t.z * 2 + @as(i32, @intCast(c)) }) orelse continue;
            for (q.parts) |k| for (s.shapes[k.shape][fine]) |f| {
                const o = [3]f32{ @floatFromInt(a * 16 + k.x), @floatFromInt(k.y), @floatFromInt(c * 16 + k.z) };
                const to = try facets.addOne(s.gpa);
                to.* = f;
                for (&to.position) |*v| for (v, o) |*w, d| {
                    w.* += d;
                };
            };
        };
        try check(p.pyr_add_distant(s.ctx, out.?, facets.items.ptr, @intCast(facets.items.len)));
        return out;
    }

    /// Neues Bild: ein Würfel soll darin höchstens `pixels` Bildpunkte groß sein. Danach stimmt
    /// der nächste `plan`.
    pub fn view(s: *Stream, fov_y: f32, rows: u32, pixels: f32) void {
        s.point = 1 / p.pyr_detail_distance(fov_y, rows, 1, 1);
        s.pixels = pixels;
        s.used = 0;
    }
    /// Wie viele Dreiecke Platz haben: ein Teil bleibt frei, denn beim Nachladen liegen alte und
    /// neue Fernabschnitte kurz nebeneinander. Nicht neben `plan` aufrufen.
    fn measure(s: *Stream) !void {
        var room: [2]u64 = undefined;
        try check(p.pyr_memory(s.ctx, &room[0], &room[1]));
        s.most = s.squeeze * std.math.clamp(s.total + (@as(f32, @floatFromInt(room[0])) - 1.9e9) / 32, 2e6, 110e6);
    }
    /// Legt fest, wie weit die Ringe reichen. Reicht der Platz nicht, werden die Würfel größer.
    fn fit(s: *Stream) void {
        var pixels = s.pixels;
        while (true) : (pixels *= 1.03) {
            const r = s.reaches(pixels);
            if (columnsIn(&r) * s.density > s.most and pixels < 16) continue;
            if (@abs(pixels / @max(s.used, 1e-3) - 1) < 0.08) return;
            s.used = pixels;
            s.reach = r;
            return;
        }
    }
    fn reaches(s: *const Stream, pixels: f32) [rings]i32 {
        var out: [rings]i32 = undefined;
        for (&out, 0..) |*r, k| {
            const step = @as(i32, wide) << @intCast(k);
            // bis die Würfel der nächsten Stufe klein genug sind; die Mitte liegt bis zu zwei
            // ihrer Fernabschnitte neben der Kamera
            const far = @as(f32, @floatFromInt(@as(u32, 2) << @intCast(k))) / (s.point * pixels);
            const least = if (k == 0) half0() + step else out[k - 1];
            r.* = if (k + 1 == rings) sight else @intFromFloat(@min(@as(f32, @floatFromInt(sight)), far + @as(f32, @floatFromInt(2 * step))));
            r.* = (@max(r.*, least) + step - 1) & ~(step - 1);
        }
        return out;
    }
    fn columnsIn(reach: *const [rings]i32) f32 {
        var sum: f32 = 0;
        var inner: f32 = @floatFromInt(half0());
        for (reach, 0..) |r, k| {
            const outer: f32 = @floatFromInt(r);
            sum += 4 * (outer * outer - inner * inner) / @as(f32, @floatFromInt(@as(u32, 1) << @intCast(2 * k)));
            inner = outer;
        }
        return sum;
    }
    /// Stufe der Formen in dem Fernabschnitt mit der Ecke (x, z)
    fn fineness(s: *const Stream, inner: Square, x: i32, z: i32) u8 {
        const mid = [2]i32{ @divFloor(inner.lo[0] + inner.hi[0], 2), @divFloor(inner.lo[1] + inner.hi[1], 2) };
        const d = @max(@abs(x + wide / 2 - mid[0]), @abs(z + wide / 2 - mid[1])) - wide;
        const point = s.point * @as(f32, @floatFromInt(d));
        return @intFromFloat(std.math.clamp(@ceil(-@log2(point)), 0, finest));
    }

    /// Für alles, was den Würfel nicht füllt: wenige Dreiecke in den Farben seiner Voxel
    fn simplify(s: *Stream) !void {
        const gpa = s.gpa;
        const of = try gpa.alloc(u16, s.pack.states.len);
        var list: std.ArrayList(Shape) = .empty;
        try list.append(gpa, @splat(&.{}));
        const known = try gpa.alloc(u16, s.pack.cells.len + 1);
        defer gpa.free(known);
        @memset(known, 0);
        for (s.pack.states, of) |q, *o| {
            o.* = 0;
            if (q.cell == 0 or q.liquid != 0) continue;
            // dünner Belag wird eine Schicht im Raster
            if (q.cover != 0 and height16(&s.pack.cells[q.cell - 1]) <= 2) continue;
            if (known[q.cell] == 0) {
                const cell = &s.pack.cells[q.cell - 1];
                if (q.cube != 0 and !solid(cell, s.pack.water)) continue; // Löchriges bleibt ein Würfel
                known[q.cell] = @intCast(list.items.len);
                const to = try list.addOne(gpa);
                for (to, 0..) |*f, k| {
                    var room: [128]p.Facet = undefined;
                    const n = p.pyr_reduce_cell(cell, s.pack.looks.ptr, 1 / @as(f32, @floatFromInt(@as(u32, 1) << @intCast(k))), &room, room.len);
                    f.* = try gpa.dupe(p.Facet, room[0..n]);
                }
            }
            o.* = known[q.cell];
        }
        s.shape_of = of;
        s.shapes = list.items;
    }
    /// Nicht ganz voll, aber aus einem Stück ohne viele Löcher
    fn solid(v: *align(1) const [4096]u16, water: []const bool) bool {
        var count: usize = 0;
        var sides: usize = 0;
        for (v, 0..) |m, i| {
            if (m == 0 or water[m]) continue;
            count += 1;
            inline for (.{ 1, 16, 256 }, .{ i & 15, i >> 4 & 15, i >> 8 }) |step, k| sides += @intFromBool(k == 15 or v[i + step] == 0);
        }
        return count != 4096 and sides * 4 < count;
    }

    /// So viele der 16 Schichten reichen bis zum höchsten Voxel
    fn height16(v: *align(1) const [4096]u16) usize {
        var y: usize = 16;
        while (y != 0) : (y -= 1) for (0..16) |z| for (0..16) |x| if (v[x + 16 * (y - 1 + 16 * z)] != 0) return y;
        return 0;
    }

    fn span(a: usize) [2]usize {
        return .{ if (a == 0) 15 else 0, if (a == 3) 1 else 16 };
    }

    fn sectionOf(s: *Stream, level: u32, at: [3]i32, v: *[4096]u16, same: *u16) bool {
        if (level != 0) {
            const k: u5 = @intCast(level);
            return s.far.get(level, .{ at[0] - (s.area.x * 32 >> k), at[1], at[2] - (s.area.z * 32 >> k) }, v, same);
        }
        same.* = 0;
        if (at[1] >= tall / 16) return false;
        const q = s.columns.get(.{ at[0], at[2] }) orelse return false;
        const y: usize = @intCast(at[1]);
        const d = q.data[y] orelse {
            same.* = q.same[y];
            return false;
        };
        for (0..16) |z| for (0..16) |j| @memcpy(v[16 * (j + 16 * z) ..][0..16], d[16 * (z + 16 * j) ..][0..16]);
        return true;
    }

    /// Übergibt einen Plan an Pyrit, bis die Uhr `end` zeigt; true: fertig.
    /// Danach fehlt noch `pyr_commit`.
    pub fn apply(s: *Stream, q: *Plan, end: f64) !bool {
        while (q.done_set < q.set.items.len) : (q.done_set += 1) {
            if (clock() > end) return false;
            const x = q.set.items[q.done_set];
            try check(p.pyr_set_distant(s.ctx, x.tile.level, &.{ x.tile.x * wide, 0, x.tile.z * wide }, x.block));
        }
        if (!q.moved) {
            try check(p.pyr_set_window(s.ctx, &.{ q.square[0].lo[0], 0, q.square[0].lo[1] }));
            if (q.lights) |l| try check(p.pyr_set_lights(s.ctx, l.ptr, @intCast(l.len)));
            s.corner = .{ q.square[0].lo[0], 0, q.square[0].lo[1] };
            q.moved = true;
        }
        while (q.done_cells < q.cells.items.len) : (q.done_cells += 1) {
            if (clock() > end) return false;
            const x = q.cells.items[q.done_cells];
            try check(p.pyr_set_cells(s.ctx, &x.at, &.{ 16, x.high, 16 }, x.handles.ptr));
        }
        while (q.done_gone < q.gone.items.len) : (q.done_gone += 1) {
            if (clock() > end) return false;
            const x = q.gone.items[q.done_gone];
            try check(p.pyr_set_distant(s.ctx, x.tile.level, &.{ x.tile.x * wide, 0, x.tile.z * wide }, null));
        }
        return true;
    }

    /// Höhe der Oberfläche auf 2 Blöcke genau, auch die von Wasser; auch neben dem Ladefaden
    pub fn height(s: *const Stream, x: f32, z: f32) f32 {
        const a = @as(i32, @intFromFloat(@floor(x))) - s.area.x * 512 >> 1;
        const b = @as(i32, @intFromFloat(@floor(z))) - s.area.z * 512 >> 1;
        var y: i32 = tall / 2;
        while (y > 0 and s.far.solid(1, .{ a, y - 1, b }) == 0) y -= 1;
        return @floatFromInt(2 * y);
    }

    // ------------------------------------------------------------ im Hintergrund

    pub const Loader = struct {
        s: *Stream,
        thread: ?std.Thread = null,
        done: std.atomic.Value(bool) = .init(false),
        at: [2]f32 = .{ 0, 0 },
        next: ?Plan = null,
        last: ?struct { at: [2]f32, time: f64 } = null, // Ort der Kamera beim letzten Aufruf
        speed: [2]f32 = .{ 0, 0 }, // geglättet, Blöcke je Sekunde
        image: ?struct { fov_y: f32, height: u32, pixels: f32 } = null, // neue Bildgröße
        tight: bool = false, // Speicher war voll
        waiting: bool = false, // übergeben, aber noch nicht alles gebaut

        fn run(l: *Loader) void {
            l.next = l.s.plan(l.at[0], l.at[1]) catch |e| std.debug.panic("Laden: {s}", .{@errorName(e)});
            l.done.store(true, .release);
        }
        /// Folgt der Kamera und arbeitet dafür etwa `ms` Millisekunden; bis alles da ist,
        /// bleibt die alte Szene sichtbar. true: jetzt ist die neue zu sehen
        pub fn follow(l: *Loader, x: f32, z: f32, ms: f64) !bool {
            const start = clock();
            const end = start + ms;
            if (l.last) |q| {
                const dt: f32 = @floatCast(@max(start - q.time, 0.1) / 1000);
                const k = @min(1, dt * 4);
                for (&l.speed, [2]f32{ x, z }, q.at) |*v, a, b| v.* += (std.math.clamp((a - b) / dt, -200, 200) - v.*) * k;
            }
            l.last = .{ .at = .{ x, z }, .time = start };
            // Während der eine Plan gebaut wird, entsteht schon der nächste
            if (l.thread == null and l.next == null) {
                if (l.image) |q| l.s.view(q.fov_y, q.height, q.pixels);
                l.image = null;
                // Bis alles da ist, ist die Kamera weiter: dorthin zielen
                for (&l.at, [2]f32{ x, z }, l.speed) |*a, b, v| a.* = b + std.math.clamp(v * 2, -ahead, ahead);
                if (l.tight) l.s.squeeze *= 0.85;
                l.tight = false;
                try l.s.measure();
                l.done.store(false, .monotonic);
                l.thread = try std.Thread.spawn(.{}, run, .{l});
            }
            if (l.thread != null and l.done.load(.acquire)) l.stop();
            if (!l.waiting) {
                if (l.thread != null or l.next == null) return false;
                const q = &l.next.?;
                if (!try l.s.apply(q, end - 0.3)) return false;
                q.deinit();
                l.next = null;
                l.waiting = true;
            }
            const left = end - clock();
            if (left <= 0) return false;
            var st: p.CommitStats = undefined;
            if (!try l.commit(left, 0, &st)) return false;
            l.waiting = st.waiting != 0;
            return !l.waiting;
        }
        /// false: der Speicher hat nicht gereicht. Dann bleibt es beim alten Bild, und der nächste
        /// Plan nimmt gröbere Würfel.
        fn commit(l: *Loader, ms: f64, first: c_int, st: *p.CommitStats) !bool {
            const e = p.pyr_commit_within(l.s.ctx, @floatCast(ms), first, st);
            if (e == 4 and l.s.squeeze > 0.2) { // PYR_MEMORY
                l.tight = true;
                l.waiting = false;
                return false;
            }
            try check(e);
            return true;
        }
        /// Zeigt eine Änderung sofort, auch mitten im Nachladen
        pub fn show(l: *Loader, ms: f64) !void {
            var st: p.CommitStats = undefined;
            if (!try l.commit(ms, 1, &st)) return;
            l.waiting = l.waiting or st.waiting != 0;
        }
        pub fn stop(l: *Loader) void {
            if (l.thread) |t| t.join();
            l.thread = null;
        }
    };
};

fn clock() f64 {
    return @as(f64, @floatFromInt(std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .awake).toNanoseconds())) / 1e6;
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

/// Vergrößert und komprimiert die Texturen einmal; danach liegen sie fertig in `texturen-N.bin`
fn textures(gpa: Allocator, ctx: *p.Context, dir: []const u8, pixels: []align(1) const [2]Pixels, materials: []align(1) const Material, n: u32) !void {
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
    for (materials) |m| if (m.kind != 1) for (m.faces) |f| if (place[f] == std.math.maxInt(u32)) {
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
        if (m.kind == 1) continue;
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
