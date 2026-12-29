//! Feld: ein Raster aus Zellen, beliebig groß, das ganz auf der GPU liegt. Statt Dreiecken
//! bekommen die RT-Kerne je Abschnitt aus 16^3 Zellen einen Quader; in ihm läuft der Strahl über
//! Bitmasken (field.ptx.S) bis hinunter zum einzelnen Voxel. Nichts hängt von der Kamera ab, also
//! muss auch nichts nachgeladen werden, wenn sie sich bewegt.
//!
//! Abschnitt gepackt (`pack`): je Hälfte (undurchsichtig, durchsichtig) Kopf, Masken der 4^3
//! Bausteine, je Baustein ein Verweis und eine Liste der Zellen, wo sie sich im Baustein
//! unterscheiden. Alles darin zählt ab dem Abschnitt, er lässt sich also an jede Stelle legen.

const std = @import("std");
const Map = @import("map.zig").Map;
const system = @import("system.zig");
const gpu = @import("gpu.zig");
const mesher = @import("mesher.zig");
const Ranges = @import("ranges.zig").Ranges;
const Allocator = std.mem.Allocator;
const Gpu = gpu.Gpu;

pub const Error = gpu.Error || error{ OutOfMemory, Full, Invalid };
pub const Section = [4096]u16;
/// Zusatz zur Nummer einer Zelle, die niemand sehen kann, deren Inhalt aber zählt (etwa im Inneren
/// von Wasser). Bei Undurchsichtigem genügt `unseen`: verborgen, gleich was es ist.
pub const inner = 0x8000;
pub const unseen = 0xffff;
pub const most_kinds = 0x7ffe;
/// Größe einer Kachel in Abschnitten; jede hat eine eigene Beschleunigungsstruktur
pub const wide = [3]u32{ 8, 64, 8 };

pub const Head = extern struct { mask: u64 = 0, bricks: u32 = 0, list: u32 = 0 };
/// Baustein b eines Abschnitts: erst nach Achteln geordnet, denn jedes Achtel ist ein Quader
fn corner(b: usize) [3]usize {
    return .{ (b & 1) + (b >> 3 & 1) * 2, (b >> 1 & 1) + (b >> 4 & 1) * 2, (b >> 2 & 1) + (b >> 5) * 2 };
}
/// So viele Bytes braucht `pack` höchstens
pub const most_bytes = 3 * (@sizeOf(Head) + 64 * 10 + 4096 * 2 + 16) + 65 * 16;

/// Packt einen Abschnitt; `parts` sagt je Art von Zelle, ob sie Undurchsichtiges (1) und
/// Durchsichtiges (2) enthält. Ergebnis: Länge in Bytes, 0 wenn nichts zu sehen ist.
pub fn pack(parts: []const u8, cells: *const Section, out: []align(8) u8) usize {
    const V = @Vector(64, u16);
    const zero: V = @splat(0);
    var heads: [3]Head = @splat(.{}); // Undurchsichtiges, Durchsichtiges, Verborgenes
    var masks: [3][64]u64 = undefined;
    var refs: [3][64]u16 = undefined;
    var lists: [3][4096]u16 = undefined;
    var hidden = [2]u64{ 0, 0 }; // Bausteine ganz aus `unseen`, solche mit etwas davon und deren Masken
    var veils: [64]u64 = undefined;
    var n: usize = 0;
    for (0..64) |b| {
        const from = corner(b);
        const start = 4 * (from[0] + 16 * (from[1] + 16 * from[2]));
        var brick: [16]u64 = undefined; // je vier Zellen am Stück
        for (&brick, 0..) |*o, i| o.* = @bitCast(cells[start + 16 * (i & 3) + 256 * (i >> 2) ..][0..4].*);
        const v: V = @bitCast(brick);
        const veil: u64 = @bitCast(v == @as(V, @splat(unseen)));
        const bit = @as(u64, 1) << @intCast(b);
        if (veil == ~@as(u64, 0)) {
            hidden[0] |= bit;
            continue;
        }
        if (veil != 0) {
            hidden[1] |= bit;
            veils[n] = veil;
            n += 1;
        }
        const k = v & @as(V, @splat(~@as(u16, inner)));
        const kinds: [64]u16 = k;
        const deep: u64 = @bitCast(v >= @as(V, @splat(inner)));
        const solid = @as(u64, @bitCast(k != zero)) & ~veil;
        // Ein Baustein hat nur wenige Arten: je Art einmal nachsehen statt je Zelle
        var part = [3]u64{ 0, 0, solid & deep };
        var several = [3]bool{ false, false, false };
        var left = solid;
        while (left != 0) {
            const kind = kinds[@ctz(left)];
            const all = @as(u64, @bitCast(k == @as(V, @splat(kind)))) & solid;
            left &= ~all;
            const has = [3]u64{ if (parts[kind] & 1 != 0) all & ~deep else 0, if (parts[kind] & 2 != 0) all & ~deep else 0, 0 };
            for (0..2) |side| {
                several[side] = several[side] or has[side] != 0 and part[side] != 0;
                part[side] |= has[side];
            }
            if (all & deep != 0 and all & deep != part[2]) several[2] = true;
        }
        for (part, several, &heads, &masks, &refs, &lists) |mask, many, *h, *m, *r, *list| {
            if (mask == 0) continue;
            m[h.bricks] = mask;
            r[h.bricks] = @intCast(if (many) 0x8000 | h.list else kinds[@ctz(mask)]);
            h.bricks += 1;
            h.mask |= bit;
            if (!many) continue;
            var rest = mask;
            while (rest != 0) : (rest &= rest - 1) {
                list[h.list] = kinds[@ctz(rest)];
                h.list += 1;
            }
        }
    }
    if (heads[0].bricks == 0 and heads[1].bricks == 0) return 0;
    var at: usize = 0;
    for (&heads, &masks, &refs, &lists) |*h, *m, *r, *list| {
        put(out, &at, std.mem.asBytes(h));
        put(out, &at, std.mem.sliceAsBytes(m[0..h.bricks]));
        put(out, &at, std.mem.sliceAsBytes(r[0..h.bricks]));
        put(out, &at, std.mem.sliceAsBytes(list[0..h.list]));
        const end = std.mem.alignForward(usize, at, 8);
        @memset(out[at..end], 0);
        at = end;
    }
    put(out, &at, std.mem.asBytes(&hidden));
    put(out, &at, std.mem.sliceAsBytes(veils[0..n]));
    return at;
}
/// Umkehrung von `pack`
pub fn unpack(data: [*]const u8, cells: *Section) void {
    @memset(cells, 0);
    var at: usize = 0;
    for (0..3) |side| {
        const add: u16 = if (side == 2) inner else 0;
        const h = half(data, &at);
        const masks = std.mem.bytesAsSlice(u64, h.masks);
        const refs = std.mem.bytesAsSlice(u16, h.refs);
        const list = std.mem.bytesAsSlice(u16, h.list);
        var n: usize = 0;
        for (0..64) |b| if (h.head.mask >> @intCast(b) & 1 != 0) {
            var m = masks[n];
            const ref = refs[n];
            n += 1;
            var k: usize = ref & 0x7fff;
            while (m != 0) : (m &= m - 1) {
                cells[place(b, @ctz(m))] = add | if (ref < 0x8000) ref else list[k];
                k += 1;
            }
        };
    }
    const hidden: *align(1) const [66]u64 = @ptrCast(data + at);
    var n: usize = 2;
    for (0..64) |b| {
        const all = hidden[0] >> @intCast(b) & 1 != 0;
        if (!all and hidden[1] >> @intCast(b) & 1 == 0) continue;
        var m: u64 = if (all) std.math.maxInt(u64) else hidden[n];
        n += @intFromBool(!all);
        while (m != 0) : (m &= m - 1) cells[place(b, @ctz(m))] = unseen;
    }
}
fn place(b: usize, i: usize) usize {
    const from = corner(b);
    return from[0] * 4 + (i & 3) + 16 * (from[1] * 4 + (i >> 2 & 3) + 16 * (from[2] * 4 + (i >> 4)));
}
fn put(out: []u8, at: *usize, x: []const u8) void {
    @memcpy(out[at.*..][0..x.len], x);
    at.* += x.len;
}

/// Eine Hälfte eines gepackten Abschnitts
const Half = struct { head: Head, masks: []const u8, refs: []const u8, list: []const u8 };
fn half(data: [*]const u8, at: *usize) Half {
    const h: *align(1) const Head = @ptrCast(data + at.*);
    const p = data + at.* + @sizeOf(Head);
    const n: usize = h.bricks;
    at.* = std.mem.alignForward(usize, at.* + @sizeOf(Head) + n * 10 + @as(usize, h.list) * 2, 8);
    return .{ .head = h.*, .masks = p[0 .. n * 8], .refs = p[n * 8 ..][0 .. n * 2], .list = p[n * 10 ..][0 .. @as(usize, h.list) * 2] };
}
/// Ob in zwei gepackten Abschnitten dasselbe steht
pub fn equal(a: [*]const u8, b: [*]const u8) bool {
    if (a == b) return true;
    var p = [2]usize{ 0, 0 };
    for (0..2) |_| {
        const x = half(a, &p[0]);
        const y = half(b, &p[1]);
        if (!std.meta.eql(x.head, y.head)) return false;
        inline for (.{ "masks", "refs", "list" }) |f| if (!std.mem.eql(u8, @field(x, f), @field(y, f))) return false;
    }
    return true;
}

/// Wie in field.ptx.S
/// Ein Achtel eines Abschnitts: Stelle in der Kachel (3 x 7 Bit) und seine 2^3 Bausteine
const Record = extern struct { at: u32, first: u32, list: u32 };
const Box = [6]f32;
/// Art einer Zelle auf der GPU, je Hälfte: Material (0: im DAG) | Nummer << 12, und ihre Form
pub const Kind = extern struct { what: [2][2]u32 = .{ .{ 0, 0 }, .{ 0, 0 } } };
pub const full = 0xffffffff;
/// Was in einer Zelle besetzt ist: 4^3 Teile, dann je Teil seine 4^3 Voxel; zuletzt, welchen Anteil
/// sie je Achse gesehen verdeckt (je 8 Bit), und wo ihre echten Flächen liegen (`exact`, 0: sie ist aus Voxeln)
pub const Shape = [67]u64;
pub fn shapeOf(v: *const [4096]u16) Shape {
    var out: Shape = @splat(0);
    for (0..64) |k| {
        for (0..64) |i| {
            const at = (k & 3) * 4 + (i & 3) + 16 * ((k >> 2 & 3) * 4 + (i >> 2 & 3) + 16 * ((k >> 4) * 4 + (i >> 4)));
            if (v[at] != 0) out[k + 1] |= @as(u64, 1) << @intCast(i);
        }
        if (out[k + 1] != 0) out[0] |= @as(u64, 1) << @intCast(k);
    }
    for ([3][3]usize{ .{ 1, 16, 256 }, .{ 16, 1, 256 }, .{ 256, 1, 16 } }, 0..) |step, axis| {
        var n: u64 = 0;
        for (0..256) |i| for (0..16) |j| if (v[(i & 15) * step[1] + (i >> 4) * step[2] + j * step[0]] != 0) {
            n += 1;
            break;
        };
        out[65] |= @as(u64, @min(n, 255)) << @intCast(8 * axis);
    }
    return out;
}
/// Echte Flächen einer Form, damit Schräges und Rundes auch im Feld keine Stufen hat. Zuerst
/// dieser Kopf, dann die Dreiecke, dann für jedes 4^3-Teil die Nummern derer, die es berühren.
const Exact = extern struct { mask: u64 = 0, parts: [64]u32 = @splat(0), pad: u64 = 0 };
const Facet = extern struct { at: [3]f32, material: u32, u: [4]f32, v: [4]f32, normal: [4]f32, du: [4]f32, dv: [4]f32 };
/// null, wenn Voxel die Form schon genau treffen, von dieser Hälfte nichts da ist oder es zu viel wäre
pub fn exact(gpa: Allocator, m: *const mesher.Mesh, clear: []const bool, side: bool) Allocator.Error!?[]align(8) u8 {
    if (m.points.items.len != 0) return null;
    const slanted = look: for (m.triangles.items) |t| {
        const flat = for (0..3) |a| {
            if (t[0][a] == t[1][a] and t[0][a] == t[2][a]) break true;
        } else false;
        if (!flat) break true;
        for (t) |q| for (q) |x| {
            if (@abs(x * 16 - @round(x * 16)) > 1e-3) break :look true;
        };
    } else false;
    if (!slanted) return null;
    var facets: std.ArrayList(Facet) = .empty;
    defer facets.deinit(gpa);
    var lists: [64]std.ArrayList(u16) = @splat(.empty);
    defer for (&lists) |*l| l.deinit(gpa);
    var head = Exact{};
    for (m.triangles.items, m.attributes.items, 0..) |t, a, i| {
        if (clear[a.material] != side) continue;
        const V = @Vector(3, f32);
        const p = [3]V{ t[0], t[1], t[2] };
        const u = p[1] - p[0];
        const v = p[2] - p[0];
        const c = V{ u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0] };
        const long = @sqrt(@reduce(.Add, c * c));
        if (!(long > 1e-12)) continue;
        const flat = c / @as(V, @splat(long));
        var n: [3]V = @splat(flat);
        if (m.smooth.items.len != 0) for (&n, m.smooth.items[i]) |*q, x| {
            q.* = mesher.unpackNormal(x);
        };
        if (facets.items.len == std.math.maxInt(u16)) return null;
        for (0..64) |k| {
            const lo = V{ @floatFromInt(k & 3), @floatFromInt(k >> 2 & 3), @floatFromInt(k >> 4) } * @as(V, @splat(0.25)) - @as(V, @splat(2e-3));
            const hi = lo + @as(V, @splat(0.254));
            if (@reduce(.Or, @max(p[0], p[1], p[2]) < lo) or @reduce(.Or, @min(p[0], p[1], p[2]) > hi)) continue;
            const middle = (lo + hi) * @as(V, @splat(0.5)) - p[0];
            if (@abs(@reduce(.Add, middle * flat)) > 0.127 * @reduce(.Add, @abs(flat))) continue;
            try lists[k].append(gpa, @intCast(facets.items.len));
            head.mask |= @as(u64, 1) << @intCast(k);
        }
        try facets.append(gpa, .{ .at = p[0], .material = a.material, .u = four(u), .v = four(v), .normal = four(n[0]), .du = four(n[1] - n[0]), .dv = four(n[2] - n[0]) });
    }
    if (facets.items.len == 0) return null;
    var at = (@sizeOf(Exact) + facets.items.len * @sizeOf(Facet)) / 2;
    for (&lists, &head.parts) |l, *q| {
        if (l.items.len > 4095 or at >= 1 << 20) return null;
        q.* = @intCast(at << 12 | l.items.len);
        at += l.items.len;
    }
    const out = try gpa.alignedAlloc(u8, .@"8", std.mem.alignForward(usize, at * 2, 16));
    @memset(out, 0);
    var to: usize = 0;
    put(out, &to, std.mem.asBytes(&head));
    put(out, &to, std.mem.sliceAsBytes(facets.items));
    for (&lists) |l| put(out, &to, std.mem.sliceAsBytes(l.items));
    return out;
}
fn four(v: @Vector(3, f32)) [4]f32 {
    return .{ v[0], v[1], v[2], 0 };
}
/// Kleinste und größte besetzte Stelle je Achse
fn bounds(mask: u64) [2][3]u32 {
    const x: u4 = @truncate(mask | mask >> 32 | (mask | mask >> 32) >> 16 | ((mask | mask >> 32) | (mask | mask >> 32) >> 16) >> 8 | ((mask | mask >> 32) | (mask | mask >> 32) >> 16 | ((mask | mask >> 32) | (mask | mask >> 32) >> 16) >> 8) >> 4);
    var y: u4 = 0;
    var z: u4 = 0;
    for (0..4) |i| {
        if (mask & @as(u64, 0x000f000f000f000f) << @intCast(4 * i) != 0) y |= @as(u4, 1) << @intCast(i);
        if (mask & @as(u64, 0xffff) << @intCast(16 * i) != 0) z |= @as(u4, 1) << @intCast(i);
    }
    return .{ .{ @ctz(x), @ctz(y), @ctz(z) }, .{ 3 - @clz(x), 3 - @clz(y), 3 - @clz(z) } };
}

const Rows = std.MultiArrayList(struct { record: Record, box: Box, bricks: u32, len: u32 });
pub const Tile = struct {
    rows: [2]Rows = .{ .empty, .empty },
    packs: Map(u32, [*]const u8) = .empty, // je Abschnitt, gehören dem Aufrufer
    dirty: bool = false,
    first: u64 = 0, // `turn`, als sie veraltete
    since: u64 = 0, // danach geht es der Reihe nach; wo etwas verschwindet, zählt das letzte Mal
    hasty: bool = false, // was sich ändert, ist gerade zu sehen
    near: bool = false, // zu sehen sind statt der Quader die Netze des Ausschnitts
    accel: [2]gpu.Accel = .{ .{}, .{} },
    records: [2]Ranges.Range = .{ .{}, .{} },
    slots: Ranges.Range = .{},
    place: [3]i32 = @splat(0), // nur in Ringen: welche Kachel der Welt hier gerade liegt
};

/// Kacheln eines Rasters. In einem Ring sind die Zellen `cell` Einheiten breit und die Stellen zählen
/// ab einem festen Punkt der Welt; seine Kacheln belegen ihren Platz reihum, so wandert er mit der
/// Kamera, ohne dass sich etwas bewegt, das bleibt.
pub const Grid = struct {
    tiles: []Tile = &.{},
    count: [3]u32 = @splat(0), // Kacheln
    wide: [3]u32 = wide, // Abschnitte je Kachel, höchstens 64 und zusammen `most_sections`
    cell: u32 = 1,
    ring: bool = false,
    waits: std.ArrayList(u32) = .empty, // Kacheln mit `dirty`

    pub fn tileOf(g: *const Grid, q: [3]i32) usize {
        var i: usize = 0;
        var k: usize = 1;
        for (q, g.wide, g.count) |a, w, n| {
            i += k * @as(usize, @intCast(@mod(@divFloor(a, @as(i32, @intCast(w))), @as(i32, @intCast(n)))));
            k *= n;
        }
        return i;
    }
    fn keyOf(g: *const Grid, q: [3]i32) u32 {
        const r = g.within(q);
        return r[0] * 2 | r[1] * 2 << 7 | r[2] * 2 << 14;
    }
    fn within(g: *const Grid, q: [3]i32) [3]u32 {
        var r: [3]u32 = undefined;
        for (&r, q, g.wide) |*o, a, w| o.* = @intCast(@mod(a, @as(i32, @intCast(w))));
        return r;
    }
    fn placeOf(g: *const Grid, q: [3]i32) [3]i32 {
        var r: [3]i32 = undefined;
        for (&r, q, g.wide) |*o, a, w| o.* = @divFloor(a, @as(i32, @intCast(w)));
        return r;
    }
    /// Laufende Nummer des Abschnitts in seiner Kachel, aus `keyOf` oder dem Ort eines Eintrags
    fn seat(g: *const Grid, key: u32) usize {
        return (key >> 1 & 63) + g.wide[0] * ((key >> 8 & 63) + g.wide[1] * (key >> 15 & 63));
    }
};
pub const most_sections = 16 * 32 * 16;

pub const Field = struct {
    gpa: Allocator,
    g: *Gpu,
    origin: [3]i32, // erste Zelle, Vielfache von 16
    size: [3]u32, // in Abschnitten
    base: Grid = .{},
    rings: std.ArrayList(Grid) = .empty,
    frame: [3]i32 = @splat(0), // von der Szene zu den Stellen im Raster: die bleiben, wenn das Feld wandert
    shift: [3]i64 = @splat(0), // wo in der Szene der Punkt liegt, ab dem Ringe zählen
    handles: []u32 = &.{}, // Zellen nach ihrer Nummer im Feld
    filler: u32 = 0, // steht im Ausschnitt für Verborgenes
    numbers: std.ArrayList([2]u32) = .empty, // Nummern der Zellen in `World.nodes` und ihre DAG-Knoten
    records: Ranges = .{},
    bricks: Ranges = .{},
    lists: Ranges = .{},
    records_gpu: gpu.Growing = .{ .most = 12 << 27 },
    masks_gpu: gpu.Growing = .{ .most = 8 << 30 },
    refs_gpu: gpu.Growing = .{ .most = 2 << 30 },
    lists_gpu: gpu.Growing = .{ .most = 8 << 30 },
    kinds_gpu: gpu.Ptr = 0,
    shapes_gpu: gpu.Ptr = 0,
    exacts: std.AutoHashMapUnmanaged(u64, gpu.Ptr) = .empty, // Zelle * 2 + Hälfte
    exact_blocks: std.ArrayList(gpu.Ptr) = .empty,
    exact_end: gpu.Ptr = 0,
    exact_left: usize = 0, // Platz am Ende des letzten Blocks
    /// Abgelöst, aber bis zum Umschalten noch zu sehen
    old: Queue(struct { of: Sort, range: Ranges.Range, turn: u64 }) = .{},
    counts: [][5]u32 = &.{}, // Hilfsmittel von `set`: Abschnitte, wo sie in `order` liegen, wie viele davon Inhalt haben, und so viele Quader je Hälfte
    touched: std.ArrayList(u32) = .empty,
    turn: u64 = 0, // zählt die Aufrufe von `set`
    done: u64 = 0, // bis hierher ist alles auch gebaut
    kept: u64 = std.math.maxInt(u64), // ab hier zeigen veraltete Kacheln noch auf Abgelöstes
    hasty: bool = false, // gilt für den nächsten `set`
    old_at: f64 = 0,
    old_records: std.ArrayList(Ranges.Range) = .empty,
    old_accels: std.ArrayList(gpu.Accel) = .empty,
    sections: usize = 0,
    changed: bool = false,

    pub fn deinit(f: *Field) void {
        f.gpa.free(f.counts);
        f.touched.deinit(f.gpa);
        f.freeTiles(f.base.tiles);
        f.base.waits.deinit(f.gpa);
        for (f.rings.items) |*g| {
            f.freeTiles(g.tiles);
            g.waits.deinit(f.gpa);
        }
        f.rings.deinit(f.gpa);
        f.gpa.free(f.handles);
        for (f.old_accels.items) |*a| f.g.freeAccel(a);
        for ([_]*gpu.Growing{ &f.records_gpu, &f.masks_gpu, &f.refs_gpu, &f.lists_gpu }) |b| b.deinit(f.g);
        f.g.free(&f.kinds_gpu);
        f.g.free(&f.shapes_gpu);
        for (f.exact_blocks.items) |*b| f.g.free(b);
        f.exact_blocks.deinit(f.gpa);
        f.exacts.deinit(f.gpa);
        for ([_]*Ranges{ &f.records, &f.bricks, &f.lists }) |r| r.free.deinit(f.gpa);
        f.numbers.deinit(f.gpa);
        f.old.deinit(f.gpa);
        f.old_records.deinit(f.gpa);
        f.old_accels.deinit(f.gpa);
        f.* = undefined;
    }
    fn freeTiles(f: *Field, tiles: []Tile) void {
        for (tiles) |*t| {
            t.packs.deinit(f.gpa);
            for (&t.accel, &t.rows) |*a, *r| {
                f.g.freeAccel(a);
                r.deinit(f.gpa);
            }
        }
        f.gpa.free(tiles);
    }

    /// Legt die echten Flächen einer Zelle auf die GPU, jede nur einmal
    pub fn putExact(f: *Field, cell: u32, m: *const mesher.Mesh, clear: []const bool, side: usize) Error!gpu.Ptr {
        const e = try f.exacts.getOrPut(f.gpa, @as(u64, cell) * 2 + side);
        if (e.found_existing) return e.value_ptr.*;
        e.value_ptr.* = 0;
        errdefer _ = f.exacts.remove(@as(u64, cell) * 2 + side);
        const data = try exact(f.gpa, m, clear, side == 1) orelse return 0;
        defer f.gpa.free(data);
        const block = 1 << 20;
        var to: gpu.Ptr = undefined;
        if (data.len > f.exact_left) {
            try f.exact_blocks.ensureUnusedCapacity(f.gpa, 1);
            const n = @max(block, data.len);
            to = try f.g.alloc(n);
            f.exact_blocks.appendAssumeCapacity(to);
            f.exact_end = to + n;
            f.exact_left = n;
        }
        to = f.exact_end - f.exact_left;
        f.exact_left -= data.len;
        try f.g.write(to, data);
        f.exacts.putAssumeCapacity(@as(u64, cell) * 2 + side, to);
        return to;
    }

    pub fn bytes(f: *const Field) usize {
        var sum: usize = 0;
        for ([_]*const gpu.Growing{ &f.records_gpu, &f.masks_gpu, &f.refs_gpu, &f.lists_gpu }) |b| sum += b.capacity.load(.monotonic);
        return sum;
    }

    /// Ersetzt Abschnitte; `at` in Abschnitten ab dem Anfang des Felds. Was neu ist, liegt danach
    /// schon auf der GPU, zu sehen ist es erst nach `World.commit`.
    pub fn set(f: *Field, g: *Grid, at: []const [3]i32, packs: []const ?[*]const u8) Error!void {
        const gpa = f.gpa;
        var sum = [2]u32{ 0, 0 };
        for (at, packs) |q, x| {
            if (g.ring) {
                const t = &g.tiles[g.tileOf(q)];
                const here = g.placeOf(q);
                if (!std.mem.eql(i32, &t.place, &here)) {
                    if (x != null and t.packs.count() != 0) {
                        gpu.setMessage("Abschnitt {any}: dort liegt noch eine andere Kachel des Rings", .{q});
                        return error.Invalid;
                    }
                    if (x != null) t.place = here;
                }
            }
            var p: usize = 0;
            if (x) |d| for (0..2) |_| {
                const h = half(d, &p);
                sum[0] += h.head.bricks;
                sum[1] += h.head.list;
            };
        }
        const bricks = f.bricks.take(sum[0]);
        const lists = f.lists.take(sum[1]);
        errdefer {
            f.bricks.give(gpa, bricks) catch {};
            f.lists.give(gpa, lists) catch {};
        }
        // Vorher alles besorgen, was fehlschlagen kann
        const room = try gpa.alloc(u8, @as(usize, sum[0]) * 10 + @as(usize, sum[1]) * 2);
        defer gpa.free(room);
        const to = [3][]u8{ room[0 .. @as(usize, sum[0]) * 8], room[@as(usize, sum[0]) * 8 ..][0 .. @as(usize, sum[0]) * 2], room[@as(usize, sum[0]) * 10 ..] };
        try f.masks_gpu.grow(f.g, @as(usize, f.bricks.end) * 8);
        try f.refs_gpu.grow(f.g, @as(usize, f.bricks.end) * 2);
        try f.lists_gpu.grow(f.g, @as(usize, f.lists.end) * 2);
        try f.old.ensure(gpa, 32 * at.len);
        // Angefasst werden nur die Kacheln, um die es geht: `counts` ist sonst überall 0
        if (f.counts.len < g.tiles.len) {
            const more = try gpa.alloc([5]u32, g.tiles.len);
            @memset(more, @splat(0));
            gpa.free(f.counts);
            f.counts = more;
        }
        const counts = f.counts;
        f.touched.clearRetainingCapacity();
        try f.touched.ensureTotalCapacity(gpa, at.len);
        defer for (f.touched.items) |i| {
            counts[i] = @splat(0);
        };
        for (at, packs) |q, x| {
            const i = g.tileOf(q);
            if (counts[i][0] == 0) f.touched.appendAssumeCapacity(@intCast(i));
            counts[i][0] += 1;
            counts[i][2] += @intFromBool(x != null);
            var p: usize = 0;
            if (x) |d| for (counts[i][3..5]) |*c| {
                const mask: @Vector(8, u8) = @bitCast(half(d, &p).head.mask);
                c.* += @popCount(@as(u8, @bitCast(mask != @as(@Vector(8, u8), @splat(0)))));
            };
        }
        try g.waits.ensureUnusedCapacity(gpa, f.touched.items.len);
        // nach Kacheln geordnet: `order[counts[i][1]..][0..counts[i][0]]` gehört zu Kachel i
        var sum_: u32 = 0;
        for (f.touched.items) |i| {
            const t = &g.tiles[i];
            const n = counts[i][0];
            const come = counts[i][2]; // wer nur geht, braucht keinen Platz
            if (come != 0) {
                try t.packs.ensureUnusedCapacity(gpa, come);
                // genau, was kommt: es sind Hunderttausende Abschnitte, und Durchsichtiges hat kaum einer
                for (&t.rows, counts[i][3..5]) |*r, c| if (r.len == 0) {
                    if (r.capacity < c or r.capacity > 2 * c) try r.setCapacity(gpa, c);
                } else try r.ensureUnusedCapacity(gpa, c);
            }
            counts[i][1] = sum_;
            sum_ += n;
        }
        f.turn += 1;
        const order = try gpa.alloc(u32, at.len);
        defer gpa.free(order);
        for (at, 0..) |q, k| {
            const i = g.tileOf(q);
            order[counts[i][1]] = @intCast(k);
            counts[i][1] += 1;
        }
        const before = try gpa.alloc(Before, at.len);
        defer gpa.free(before);
        @memset(before, .later);
        // Das Alte räumt ein einziger Gang je Kachel ab: so kostet eine große Änderung kaum mehr als eine kleine
        for (f.touched.items) |i| {
            const t = &g.tiles[i];
            const n = counts[i][0];
            var gone = std.StaticBitSet(most_sections).empty;
            var had = std.StaticBitSet(most_sections).empty;
            const mine = order[counts[i][1] - n ..][0..n];
            for (mine) |k| {
                const q = at[k];
                // eine andere Kachel des Rings an demselben Platz geht das nichts an
                if (g.ring and !std.mem.eql(i32, &t.place, &g.placeOf(q))) continue;
                if (t.packs.contains(g.keyOf(q))) gone.set(g.seat(g.keyOf(q)));
            }
            if (gone.count() != 0) for (&t.rows) |*rows| {
                var k: usize = 0;
                while (k < rows.len) {
                    const s = g.seat(rows.items(.record)[k].at);
                    if (!gone.isSet(s)) {
                        k += 1;
                        continue;
                    }
                    f.discard(rows, k);
                    had.set(s);
                }
            };
            for (mine) |j| {
                const q = at[j];
                const s = g.seat(g.keyOf(q));
                before[j] = if (had.isSet(s)) .shown else if (gone.isSet(s) or !t.packs.contains(g.keyOf(q))) .empty else .later;
                had.unset(s); // kommt derselbe noch einmal, liegt er schon neu da
                gone.unset(s);
            }
        }

        var b: u32 = 0;
        var l: u32 = 0;
        for (at, packs, before) |q, x, was| {
            const t = &g.tiles[g.tileOf(q)];
            if (g.ring and !std.mem.eql(i32, &t.place, &g.placeOf(q))) continue; // schon längst nicht mehr da
            const key = g.keyOf(q);
            const spot = g.within(q);
            if (!t.dirty) t.first = f.turn;
            if (!t.dirty or x == null and was != .empty) t.since = f.turn;
            if (!t.dirty) g.waits.appendAssumeCapacity(@intCast(g.tileOf(q)));
            t.dirty = true;
            t.hasty = t.hasty or f.hasty and was != .empty;
            var p: usize = 0;
            var there = [2]bool{ was == .shown, false };
            const again = was == .later and t.packs.contains(key);
            if (x) |d| t.packs.putAssumeCapacity(key, d) else _ = t.packs.remove(key);
            for (&t.rows) |*rows| {
                var i: usize = if (again) 0 else rows.len;
                while (i < rows.len) {
                    const r = rows.items(.record)[i];
                    if (r.at & 0x1fbf7e != key) {
                        i += 1;
                        continue;
                    }
                    f.discard(rows, i);
                    there[0] = true;
                }
                const h = half(x orelse continue, &p);
                const n = h.head.bricks;
                if (n == 0) continue;
                there[1] = true;
                @memcpy(to[0][@as(usize, b) * 8 ..][0..h.masks.len], h.masks);
                @memcpy(to[1][@as(usize, b) * 2 ..][0..h.refs.len], h.refs);
                @memcpy(to[2][@as(usize, l) * 2 ..][0..h.list.len], h.list);
                const masks = to[0][@as(usize, b) * 8 ..];
                var done: u32 = 0;
                var rest = h.head.list; // ein Achtel gibt die Liste später zurück
                for (0..8) |o| {
                    const part: u8 = @truncate(h.head.mask >> @intCast(8 * o));
                    if (part == 0) continue;
                    var lo: [3]u32 = @splat(8);
                    var hi: [3]u32 = @splat(0);
                    var k = done;
                    for (0..8) |e| if (part >> @intCast(e) & 1 != 0) {
                        const m = bounds(std.mem.readInt(u64, masks[@as(usize, k) * 8 ..][0..8], .little));
                        k += 1;
                        for (0..3) |a| {
                            const from: u32 = @intCast((e >> @intCast(a) & 1) * 4);
                            lo[a] = @min(lo[a], from + m[0][a]);
                            hi[a] = @max(hi[a], from + m[1][a] + 1);
                        }
                    };
                    var box: Box = undefined;
                    for (0..3) |a| {
                        const base: u32 = spot[a] * 16 + @as(u32, @intCast((o >> @intCast(a) & 1) * 8));
                        box[a] = @floatFromInt(base + lo[a]);
                        box[3 + a] = @floatFromInt(base + hi[a]);
                    }
                    const at_ = key | @as(u32, @intCast((o & 1) | (o >> 1 & 1) << 7 | (o >> 2) << 14)) | @as(u32, part) << 21;
                    rows.appendAssumeCapacity(.{ .record = .{ .at = at_, .first = bricks.start + b + done, .list = lists.start + l }, .box = box, .bricks = k - done, .len = rest });
                    rest = 0;
                    done = k;
                }
                b += n;
                l += h.head.list;
            }
            f.sections = f.sections + @intFromBool(there[1]) - @intFromBool(there[0]);
        }
        f.changed = true;
        try f.g.write(f.masks_gpu.ptr + @as(u64, bricks.start) * 8, to[0]);
        try f.g.write(f.refs_gpu.ptr + @as(u64, bricks.start) * 2, to[1]);
        try f.g.write(f.lists_gpu.ptr + @as(u64, lists.start) * 2, to[2]);
    }

    const Sort = enum { records, bricks, lists };
    const Before = enum { empty, shown, later };
    fn discard(f: *Field, rows: anytype, i: usize) void {
        const r = rows.items(.record)[i];
        f.old.push(.{ .of = .bricks, .range = .{ .start = r.first, .len = rows.items(.bricks)[i] }, .turn = f.turn });
        f.old.push(.{ .of = .lists, .range = .{ .start = r.list, .len = rows.items(.len)[i] }, .turn = f.turn });
        rows.swapRemove(i);
    }
    /// Gepackter Abschnitt an einer Stelle der Welt (in Abschnitten)
    pub fn packAt(f: *const Field, s: [3]i32) ?[*]const u8 {
        var q: [3]i32 = undefined;
        for (&q, s, f.origin, f.size) |*a, b, o, n| {
            a.* = b - @divExact(o, 16);
            if (a.* < 0 or a.* >= n) return null;
        }
        q = f.seatOf(q);
        return f.base.tiles[f.base.tileOf(q)].packs.get(f.base.keyOf(q));
    }
    /// Stelle im Raster zu einer, die ab dem Anfang des Felds zählt
    pub fn seatOf(f: *const Field, q: [3]i32) [3]i32 {
        var out: [3]i32 = undefined;
        for (&out, q, f.origin, f.frame) |*a, b, o, x| a.* = b + @divExact(o + x, 16);
        return out;
    }
    /// Welche Kachel, ab dem Anfang des Felds gezählt, auf diesem Platz liegt
    pub fn tileIn(f: *const Field, i: usize) [3]i32 {
        const n = f.base.count;
        const k = [3]i32{ @intCast(i % n[0]), @intCast(i / n[0] % n[1]), @intCast(i / n[0] / n[1]) };
        var out: [3]i32 = undefined;
        for (&out, k, n, f.base.wide, f.origin, f.frame) |*a, b, m, w, o, x| a.* = @mod(b - @divExact(o + x, @as(i32, @intCast(w)) * 16), @as(i32, @intCast(m)));
        return out;
    }
    /// Das Feld beginnt woanders. Was in ihm bleibt, rührt sich nicht; was es verlässt, muss leer sein
    pub fn slide(f: *Field, to: [3]i32) Error!void {
        for (to, f.origin, f.base.wide, f.size) |a, o, w, n| if (a != o and (@mod(a - o, @as(i32, @intCast(w)) * 16) != 0 or n % w != 0 or @abs(a) > 1 << 22)) {
            gpu.setMessage("das Feld wandert nur um ganze Kacheln", .{});
            return error.Invalid;
        };
        for (f.base.tiles, 0..) |*t, i| if (t.packs.count() != 0) {
            const k = f.tileIn(i);
            for (k, f.origin, to, f.base.wide, f.base.count) |a, o, b, w, n| {
                const at = a + @divExact(o - b, @as(i32, @intCast(w)) * 16);
                if (at >= 0 and at < n) continue;
                gpu.setMessage("Kachel {any} verlässt das Feld und ist nicht leer", .{k});
                return error.Invalid;
            }
        };
        f.origin = to;
    }
    /// Erste Ecke einer Kachel in der Szene
    pub fn tileAt(f: *const Field, g: *const Grid, i: usize) [3]f32 {
        var out: [3]f32 = undefined;
        const k = if (g.ring) g.tiles[i].place else f.tileIn(i);
        for (&out, k, f.origin, f.shift, g.wide) |*o, q, from, off, w| o.* = @floatFromInt(@as(i64, q) * w * 16 * g.cell + if (g.ring) off else from);
        return out;
    }

    /// Baut die Strukturen mehrerer Kacheln neu; die alten bleiben in `old_accels`.
    pub fn build(f: *Field, tiles: []const *Tile) Error!void {
        const gpa = f.gpa;
        try f.old_records.ensureUnusedCapacity(gpa, 2 * tiles.len);
        try f.old_accels.ensureUnusedCapacity(gpa, 2 * tiles.len);
        const counts = try gpa.alloc(u32, 2 * tiles.len);
        defer gpa.free(counts);
        const accels = try gpa.alloc(gpu.Accel, counts.len);
        defer gpa.free(accels);
        var sum: u32 = 0;
        for (tiles, 0..) |t, k| for (&t.rows, 0..) |*r, side| {
            counts[2 * k + side] = @intCast(r.len);
            sum += @intCast(r.len);
        };
        const records = try gpa.alloc(Record, sum);
        defer gpa.free(records);
        const boxes = try gpa.alloc(Box, sum);
        defer gpa.free(boxes);
        var n: usize = 0;
        for (tiles) |t| for (&t.rows) |*r| {
            @memcpy(records[n..][0..r.len], r.items(.record));
            @memcpy(boxes[n..][0..r.len], r.items(.box));
            n += r.len;
        };
        const whole = f.records.take(sum);
        errdefer f.records.give(gpa, whole) catch {};
        try f.records_gpu.grow(f.g, @as(usize, f.records.end) * @sizeOf(Record));
        try f.g.write(f.records_gpu.ptr + @as(u64, whole.start) * @sizeOf(Record), std.mem.sliceAsBytes(records));
        try f.g.upload.reserve(f.g, boxes.len * @sizeOf(Box));
        try f.g.writeSide(f.g.upload.ptr, std.mem.sliceAsBytes(boxes));
        errdefer for (accels) |*a| f.g.freeAccel(a);
        try f.g.buildBoxes(f.g.upload.ptr, counts, accels);
        var at = whole.start;
        for (tiles, 0..) |t, k| {
            for (&t.accel, &t.records, 0..) |*a, *r, side| {
                if (a.handle != 0) f.old_accels.appendAssumeCapacity(a.*);
                f.old_records.appendAssumeCapacity(r.*);
                a.* = accels[2 * k + side];
                r.* = .{ .start = at, .len = counts[2 * k + side] };
                at += counts[2 * k + side];
            }
            t.dirty = false;
            t.hasty = false;
        }
    }

    /// Nichts Altes ist mehr zu sehen.
    pub fn forget(f: *Field) Error!void {
        for (f.old_accels.items) |*a| f.g.freeAccel(a);
        f.old_accels.clearRetainingCapacity();
        defer f.old_records.clearRetainingCapacity(); // auch nach einem Fehler: lieber verlieren als zweimal zurückgeben
        try f.records.giveAll(f.gpa, f.old_records.items);
        // Jedes Zurückgeben geht einmal durch alles Freie: also selten, und dann nicht zu viel zugleich
        const list = &f.old;
        var n: usize = 0;
        var end: usize = @min(list.len, 16384);
        while (n < end) {
            const mid = (n + end) / 2;
            if (list.at(mid).turn < f.kept) n = mid + 1 else end = mid;
        }
        if (n == 0 or n < 4096 and system.now() - f.old_at < 200) return;
        f.old_at = system.now();
        const some = try f.gpa.alloc(Ranges.Range, n);
        defer f.gpa.free(some);
        defer f.old.drop(f.gpa, n);
        // je Sorte alle in einem Gang
        for ([_]*Ranges{ &f.bricks, &f.lists }, [_]Sort{ .bricks, .lists }) |r, of| {
            var k: usize = 0;
            for (0..n) |i| {
                const x = list.at(i);
                if (x.of != of or x.range.len == 0) continue;
                some[k] = x.range;
                k += 1;
            }
            try r.giveAll(f.gpa, some[0..k]);
        }
    }
};

/// Eine Schlange aus gleich großen Blöcken: wächst, ohne je etwas umzukopieren
fn Queue(comptime T: type) type {
    return struct {
        blocks: std.ArrayList(*[size]T) = .empty, // die benutzten vorn, dahinter leere
        first: usize = 0,
        len: usize = 0,

        const Self = @This();
        const size = 4096;

        fn ensure(q: *Self, gpa: Allocator, more: usize) !void {
            const need = (q.first + q.len + more) / size + 1;
            try q.blocks.ensureTotalCapacity(gpa, need);
            while (q.blocks.items.len < need) q.blocks.appendAssumeCapacity(try gpa.create([size]T));
        }
        fn push(q: *Self, x: T) void {
            const i = q.first + q.len;
            q.blocks.items[i / size][i % size] = x;
            q.len += 1;
        }
        fn at(q: *const Self, i: usize) *const T {
            return &q.blocks.items[(q.first + i) / size][(q.first + i) % size];
        }
        fn drop(q: *Self, gpa: Allocator, n: usize) void {
            q.first += n;
            q.len -= n;
            std.mem.rotate(*[size]T, q.blocks.items, q.first / size);
            q.first %= size;
            const used = (q.first + q.len) / size + 1;
            while (q.blocks.items.len > 2 * used + 64) gpa.destroy(q.blocks.pop().?);
        }
        fn deinit(q: *Self, gpa: Allocator) void {
            for (q.blocks.items) |b| gpa.destroy(b);
            q.blocks.deinit(gpa);
        }
    };
}

test "Schlange" {
    const gpa = std.testing.allocator;
    var q = Queue(u32){};
    defer q.deinit(gpa);
    var in: u32 = 0;
    var out: u32 = 0;
    for ([_][2]usize{ .{ 5000, 100 }, .{ 9000, 12000 }, .{ 1, 1901 }, .{ 700_000, 690_000 }, .{ 3, 10_003 } }) |x| {
        try q.ensure(gpa, x[0]);
        for (0..x[0]) |_| {
            q.push(in);
            in += 1;
        }
        for (0..x[1]) |i| try std.testing.expectEqual(out + @as(u32, @intCast(i)), q.at(i).*);
        q.drop(gpa, x[1]);
        out += @intCast(x[1]);
        try std.testing.expectEqual(@as(usize, in - out), q.len);
    }
}

test "gepackter Abschnitt" {
    var cells: Section = undefined;
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    const parts = [_]u8{ 0, 1, 1, 2, 3 };
    for (&cells, 0..) |*c, i| c.* = if (i < 1024) 1 else switch (r.uintLessThan(u8, 9)) {
        0 => unseen,
        1 => 3 | inner,
        else => r.uintLessThan(u16, 5),
    };
    var room: [most_bytes]u8 align(8) = undefined;
    const n = pack(&parts, &cells, &room);
    var at: usize = 0;
    for (0..2) |side| {
        const h = half(&room, &at);
        for (cells, 0..) |c, i| {
            const q = [3]usize{ i & 15, i >> 4 & 15, i >> 8 };
            const want: u16 = if (c < inner and parts[c] >> @intCast(side) & 1 != 0) c else 0;
            const b: u6 = @intCast((q[0] / 4 & 1) | (q[1] / 4 & 1) << 1 | (q[2] / 4 & 1) << 2 | q[0] / 8 << 3 | q[1] / 8 << 4 | q[2] / 8 << 5);
            const k: u6 = @intCast(q[0] % 4 + 4 * (q[1] % 4) + 16 * (q[2] % 4));
            var got: u16 = 0;
            if (h.head.mask >> b & 1 != 0) {
                const nb = @popCount(h.head.mask & (@as(u64, 1) << b) - 1);
                const m = std.mem.bytesAsSlice(u64, h.masks)[nb];
                const ref = std.mem.bytesAsSlice(u16, h.refs)[nb];
                if (m >> k & 1 != 0) got = if (ref < 0x8000) ref else std.mem.bytesAsSlice(u16, h.list)[(ref & 0x7fff) + @popCount(m & (@as(u64, 1) << k) - 1)];
            }
            try std.testing.expectEqual(want, got);
        }
    }
    try std.testing.expectEqual([2][3]u32{ .{ 1, 0, 2 }, .{ 3, 2, 3 } }, bounds(1 << 33 | 1 << (3 + 8 + 48)));
    try std.testing.expect(n > at);
    var back: Section = undefined;
    unpack(&room, &back);
    try std.testing.expectEqualSlices(u16, &cells, &back);
    try std.testing.expectEqual(0, pack(&parts, &@splat(unseen), &room));
}
/// `pack` Zelle für Zelle, zum Vergleich
fn packPlain(parts: []const u8, cells: *const Section, out: []align(8) u8) usize {
    var at: usize = 0;
    var any = false;
    for (0..3) |side| { // zuletzt das Verborgene
        var h = Head{};
        var masks: [64]u64 = undefined;
        var refs: [64]u16 = undefined;
        var list: [4096]u16 = undefined;
        for (0..64) |b| {
            const from = corner(b);
            var mask: u64 = 0;
            const start = h.list;
            var same = true;
            for (0..64) |i| {
                const q = [3]usize{ from[0] * 4 + (i & 3), from[1] * 4 + (i >> 2 & 3), from[2] * 4 + (i >> 4) };
                const v = cells[q[0] + 16 * (q[1] + 16 * q[2])];
                const k = v & ~@as(u16, inner);
                if (k == 0 or v == unseen or (v >= inner) != (side == 2)) continue;
                if (side < 2 and parts[k] >> @intCast(side) & 1 == 0) continue;
                mask |= @as(u64, 1) << @intCast(i);
                list[h.list] = k;
                same = same and k == list[start];
                h.list += 1;
            }
            if (mask == 0) continue;
            masks[h.bricks] = mask;
            refs[h.bricks] = @intCast(if (same) list[start] else 0x8000 | start);
            if (same) h.list = start;
            h.bricks += 1;
            h.mask |= @as(u64, 1) << @intCast(b);
        }
        any = any or (side < 2 and h.bricks != 0);
        put(out, &at, std.mem.asBytes(&h));
        put(out, &at, std.mem.sliceAsBytes(masks[0..h.bricks]));
        put(out, &at, std.mem.sliceAsBytes(refs[0..h.bricks]));
        put(out, &at, std.mem.sliceAsBytes(list[0..h.list]));
        const end = std.mem.alignForward(usize, at, 8);
        @memset(out[at..end], 0);
        at = end;
    }
    if (!any) return 0;
    // Verborgenes: Bausteine, die ganz daraus bestehen, solche mit etwas davon und deren Masken
    var hidden = [2]u64{ 0, 0 };
    var masks: [64]u64 = undefined;
    var n: usize = 0;
    for (0..64) |b| {
        const from = corner(b);
        var mask: u64 = 0;
        for (0..64) |i| {
            if (cells[from[0] * 4 + (i & 3) + 16 * (from[1] * 4 + (i >> 2 & 3) + 16 * (from[2] * 4 + (i >> 4)))] == unseen) mask |= @as(u64, 1) << @intCast(i);
        }
        if (mask == 0) continue;
        const all = mask == std.math.maxInt(u64);
        hidden[@intFromBool(!all)] |= @as(u64, 1) << @intCast(b);
        if (all) continue;
        masks[n] = mask;
        n += 1;
    }
    put(out, &at, std.mem.asBytes(&hidden));
    put(out, &at, std.mem.sliceAsBytes(masks[0..n]));
    return at;
}
test "Packen gleicht dem Vergleich" {
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    var parts: [40]u8 = undefined;
    for (&parts, 0..) |*o, i| o.* = if (i == 0) 0 else r.uintLessThan(u8, 4);
    var a: [most_bytes]u8 align(8) = undefined;
    var b: [most_bytes]u8 align(8) = undefined;
    for (0..600) |round| {
        var cells: Section = undefined;
        const kinds: u16 = if (round & 1 == 0) 3 else 40;
        const rough = round % 5; // von glatten Schichten bis zu reinem Zufall
        for (&cells, 0..) |*c, i| {
            const spot = r.uintLessThan(usize, 6) < rough;
            const k: u16 = if (spot) r.uintLessThan(u16, kinds) else @intCast((i / 256 / 3 + round) % kinds);
            c.* = if (round % 7 != 0 and i / 256 < round % 16) unseen else if (r.uintLessThan(u8, 30) < round % 4) k | inner else k;
        }
        const n = pack(&parts, &cells, &a);
        try std.testing.expectEqual(packPlain(&parts, &cells, &b), n);
        try std.testing.expectEqualSlices(u8, b[0..n], a[0..n]);
    }
}
