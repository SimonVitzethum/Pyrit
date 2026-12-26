//! Oberfläche eines 16^3-Rasters als Rechtecke (greedy), dazu freie Dreiecke.
//! Dasselbe Verfahren gilt für Voxel in einer Zelle und für volle Zellen in
//! einem Abschnitt.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Look = @import("detail.zig").Look;

/// Je Dreieck auf der GPU: Normale (oktaedrisch, 2 x 12 Bit), Material (16 Bit) und Nummer + 1
/// seiner Eckennormalen (0 = eben). Material 0 = am Treffer im HashDAG nachschlagen; statt der
/// Eckennormalen steht dann der Einstieg (`World.nodes`), mit Bit 23 ein Abschnitt, sonst eine Zelle.
pub const Attribute = packed struct(u64) { normal: u24, material: u16, index: u24 = 0 };
pub const Triangle = [3][3]f32;

pub const Mesh = struct {
    triangles: std.ArrayList(Triangle) = .empty,
    attributes: std.ArrayList(Attribute) = .empty,
    smooth: std.ArrayList([3]u32) = .empty, // Eckennormalen, leer oder je Dreieck eine
    /// Statt Dreiecken: Kugeln (Mitte, Radius) oder, mit `segments`, runde Strecken von
    /// Punkt i zu Punkt i + 1. Attribute dann je Kugel oder Strecke.
    points: std.ArrayList([4]f32) = .empty,
    segments: std.ArrayList(u32) = .empty,

    pub fn deinit(m: *Mesh, gpa: Allocator) void {
        inline for (.{ "triangles", "attributes", "smooth", "points", "segments" }) |f| @field(m, f).deinit(gpa);
        m.* = .{};
    }

    pub fn clear(m: *Mesh) void {
        inline for (.{ "triangles", "attributes", "smooth", "points", "segments" }) |f| @field(m, f).clearRetainingCapacity();
    }

    pub fn len(m: *const Mesh) usize {
        return m.attributes.items.len;
    }

    /// Entartete Dreiecke entfallen.
    pub fn add(m: *Mesh, gpa: Allocator, t: Triangle, material: u16) !void {
        var e: [3]f32 = undefined;
        var f: [3]f32 = undefined;
        for (0..3) |i| {
            e[i] = t[1][i] - t[0][i];
            f[i] = t[2][i] - t[0][i];
        }
        const n = [3]f32{ e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0] };
        const s = @abs(n[0]) + @abs(n[1]) + @abs(n[2]);
        if (!(s > 1e-16) or !std.math.isFinite(s)) return;
        try m.triangles.append(gpa, t);
        try m.attributes.append(gpa, .{ .normal = pack12(n), .material = material });
    }
    /// Mit fertigen Eigenschaften; hier darf ein Dreieck entartet sein.
    fn addWith(m: *Mesh, gpa: Allocator, t: Triangle, a: Attribute) !void {
        try m.triangles.append(gpa, t);
        try m.attributes.append(gpa, a);
    }
};

/// Statt einer Normalen: sie ergibt sich am Treffer aus der Form. pack12 liefert nie -2048.
pub const normal_sphere: u24 = 0x800800;
pub const normal_segment: u24 = 0x800801;

/// 2 x snorm16
pub fn packNormal(n: [3]f32) u32 {
    const q = octahedral(n, 32767);
    return @as(u16, @bitCast(@as(i16, @intCast(q[0])))) | @as(u32, @as(u16, @bitCast(@as(i16, @intCast(q[1]))))) << 16;
}
pub fn unpackNormal(x: u32) [3]f32 {
    const u = @as(f32, @floatFromInt(@as(i16, @bitCast(@as(u16, @truncate(x)))))) / 32767;
    const v = @as(f32, @floatFromInt(@as(i16, @bitCast(@as(u16, @truncate(x >> 16)))))) / 32767;
    const w = 1 - @abs(u) - @abs(v);
    const n: @Vector(3, f32) = if (w < 0) .{ std.math.copysign(1 - @abs(v), u), std.math.copysign(1 - @abs(u), v), w } else .{ u, v, w };
    return n / @as(@Vector(3, f32), @splat(@sqrt(@reduce(.Add, n * n))));
}
fn pack12(n: [3]f32) u24 {
    const q = octahedral(n, 2047);
    return @as(u12, @bitCast(@as(i12, @intCast(q[0])))) | @as(u24, @as(u12, @bitCast(@as(i12, @intCast(q[1]))))) << 12;
}
fn octahedral(n: [3]f32, range: f32) [2]i32 {
    const s = 1 / (@abs(n[0]) + @abs(n[1]) + @abs(n[2]));
    var u = n[0] * s;
    var v = n[1] * s;
    if (n[2] < 0) {
        const a = std.math.copysign(1 - @abs(v), u);
        v = std.math.copysign(1 - @abs(u), v);
        u = a;
    }
    return .{ @intFromFloat(@round(u * range)), @intFromFloat(@round(v * range)) };
}

const edge = 16;
/// Raster mit einem Rand von einem Element auf jeder Seite
pub const Grid = [(edge + 2) * (edge + 2) * (edge + 2)]bool;
/// Je Element, welche seiner Seiten ganz deckend sind: Bit 2 * Achse + (1 = obere Seite)
pub const Cover = [(edge + 2) * (edge + 2) * (edge + 2)]u8;
pub const covered = 0x3f;
pub const stride = [3]usize{ 1, edge + 2, (edge + 2) * (edge + 2) };

pub inline fn gridIndex(x: usize, y: usize, z: usize) usize { // 0 = Rand
    return x + (edge + 2) * (y + (edge + 2) * z);
}

/// Je Schicht quer zur Achse `a` 16 Zeilen (c) aus 16 Bit (b): welche Flächen in Richtung `dir` frei liegen
const Layers = [edge][edge]u16;
fn exposed(solid: *const Grid, hides: *const Cover, a: usize, dir: usize) Layers {
    const Row = @Vector(edge, u8);
    const facing: Row = @splat(@as(u8, 2) >> @intCast(dir) << @intCast(2 * a)); // Seite des Nachbarn, die her zeigt
    const none: Row = @splat(0);
    const full: *const [@sizeOf(Grid)]u8 = @ptrCast(solid);
    var out: Layers = undefined;
    for (0..edge) |z| {
        var rows: [edge]u16 = undefined; // je y ein Bit je x
        for (&rows, 0..) |*row, y| {
            const at = gridIndex(1, y + 1, z + 1);
            const next = if (dir == 1) at + stride[a] else at - stride[a];
            const here: Row = full[at..][0..edge].*;
            const beside: Row = hides[next..][0..edge].*;
            row.* = @as(u16, @bitCast(here != none)) & @as(u16, @bitCast(beside & facing == none));
        }
        switch (a) {
            0 => for (transposed(rows), &out) |r, *slice| {
                slice[z] = r;
            },
            1 => for (rows, &out) |r, *slice| {
                slice[z] = r; // hier noch b und c vertauscht
            },
            else => out[z] = rows,
        }
    }
    if (a == 1) for (&out) |*slice| {
        slice.* = transposed(slice.*);
    };
    return out;
}
/// Bit j von Zeile k wird Bit k von Zeile j
fn transposed(rows: [edge]u16) [edge]u16 {
    var x = rows;
    inline for (.{ .{ 8, 0x00ff }, .{ 4, 0x0f0f }, .{ 2, 0x3333 }, .{ 1, 0x5555 } }) |s| {
        var k: usize = 0;
        while (k < edge) : (k = (k | s[0]) + 1 & ~@as(usize, s[0])) {
            const t = (x[k] >> s[0] ^ x[k | s[0]]) & s[1];
            x[k] ^= t << s[0];
            x[k | s[0]] ^= t;
        }
    }
    return x;
}

/// Flächen aller `solid`-Elemente, die der Nachbar nicht verdeckt. Hört auf, sobald `m`
/// mehr als `most` Dreiecke hat.
pub fn surface(m: *Mesh, gpa: Allocator, solid: *const Grid, hides: *const Cover, scale: f32, origin: [3]f32, most: usize) !void {
    for (0..3) |a| {
        const b = (a + 1) % 3;
        const c = (a + 2) % 3;
        for (0..2) |dir| {
            var across: [3]f32 = @splat(0);
            across[a] = if (dir == 1) 1 else -1;
            const normal = pack12(across);
            for (exposed(solid, hides, a, dir), 0..) |slice, i| {
                const any = @reduce(.Or, @as(@Vector(edge, u16), slice));
                var rows: [edge]u32 = @as(@Vector(edge, u16), slice);
                if (any == 0) continue;
                if (m.len() > most) return;
                for (0..edge) |k| while (rows[k] != 0) {
                    const j = @ctz(rows[k]);
                    const w = @ctz(~(rows[k] >> @intCast(j)));
                    const run = (@as(u32, 1) << @intCast(w)) - 1 << @intCast(j);
                    var h: usize = 1;
                    while (k + h < edge and rows[k + h] & run == run) h += 1;
                    for (rows[k..][0..h]) |*r| r.* &= ~run;
                    var q: [4][3]f32 = undefined; // von außen gegen den Uhrzeiger
                    for (&q, 0..) |*p, z| {
                        p[a] = origin[a] + scale * @as(f32, @floatFromInt(i + dir));
                        p[b] = origin[b] + scale * @as(f32, @floatFromInt(j + @as(usize, if (z == 2 or z == 3 - 2 * dir) w else 0)));
                        p[c] = origin[c] + scale * @as(f32, @floatFromInt(k + if (z == 2 or z == 1 + 2 * dir) h else 0));
                    }
                    try m.triangles.appendSlice(gpa, &.{ .{ q[0], q[1], q[2] }, .{ q[0], q[2], q[3] } });
                    try m.attributes.appendNTimes(gpa, .{ .normal = normal, .material = 0 }, 2);
                };
            }
        }
    }
}

/// Flächen eines Rasters aus `size` Materialien (0 = Luft) samt Rand, nach Material
/// zusammengefasst: die des durchsichtigen oder die des übrigen. Durchsichtiges verdeckt nur
/// Durchsichtiges; was `flat` ist, steht im obersten Würfel nur bis zur Höhe `heights[0]`. Materialien mit
/// `slice` sind dünne Schichten am Boden ihres Würfels, `heights[1]` hoch.
pub fn blocks(m: *Mesh, gpa: Allocator, size: [3]u32, grid: []const u16, clear: []const bool, flat: []const bool, water: bool, heights: [2]f32) !void {
    const step = [3]usize{ 1, size[0] + 2, @as(usize, size[0] + 2) * (size[1] + 2) };
    const n = @max(size[0], size[1], size[2]);
    const mask = try gpa.alloc(u16, @as(usize, n) * n);
    defer gpa.free(mask);
    for (0..3) |a| {
        const b = (a + 1) % 3;
        const c = (a + 2) % 3;
        const wide: usize = size[b];
        for (0..2) |dir| for (0..size[a]) |i| {
            var any = false;
            for (0..size[c]) |k| {
                var at = (i + 1) * step[a] + step[b] + (k + 1) * step[c];
                for (mask[k * wide ..][0..wide]) |*q| {
                    const x = grid[at];
                    const y = grid[if (dir == 1) at + step[a] else at - step[a]];
                    at += step[b];
                    q.* = 0;
                    if (x == 0 or clear[x & ~layer] != water) continue;
                    // Schichten verdecken nur, was darunter liegt, und einander
                    const thin = x & layer != 0;
                    const hidden = if (y & layer != 0) (thin and a != 1) or (!thin and a == 1 and dir == 1) else y != 0 and !(thin and a == 1 and dir == 1) and (water or !clear[y]);
                    if (hidden) continue;
                    q.* = x;
                    any = true;
                }
            }
            if (!any) continue;
            for (0..size[c]) |k| {
                var j: usize = 0;
                while (j < wide) {
                    const row = mask[k * wide ..][0..wide];
                    const x = row[j];
                    if (x == 0) {
                        j += 1;
                        continue;
                    }
                    var w: usize = 1;
                    const thin = x & layer != 0;
                    while (j + w < wide and row[j + w] == x and !(thin and b == 1)) w += 1;
                    var h: usize = 1;
                    while (k + h < size[c] and !(thin and c == 1) and std.mem.allEqual(u16, mask[(k + h) * wide + j ..][0..w], x)) h += 1;
                    for (0..h) |r| @memset(mask[(k + r) * wide + j ..][0..w], 0);
                    var q: [4][3]f32 = undefined;
                    for (&q, 0..) |*p, z| {
                        p[a] = @floatFromInt(i + dir);
                        p[b] = @floatFromInt(j + @as(usize, if (z == 2 or z == 3 - 2 * dir) w else 0));
                        p[c] = @floatFromInt(k + if (z == 2 or z == 1 + 2 * dir) h else 0);
                    }
                    if (thin and (a != 1 or dir == 1)) {
                        const floor: f32 = @floatFromInt(if (a == 1) i else if (b == 1) j else k);
                        for (&q) |*p| {
                            if (p[1] > floor) p[1] = floor + heights[1];
                        }
                    }
                    if (flat[x & ~layer] and heights[0] != 1) {
                        // die Zelle über dem oberen Rand der Fläche
                        var up = [3]usize{ 0, 0, 0 };
                        up[a] = i;
                        up[b] = j;
                        up[c] = k;
                        if (a != 1) up[1] += if (b == 1) w - 1 else h - 1;
                        const high: f32 = @floatFromInt(up[1] + 1);
                        const over = grid[up[0] + 1 + step[1] * (up[1] + 2) + step[2] * (up[2] + 1)];
                        if (over == 0) for (&q) |*p| {
                            if (p[1] == high) p[1] += heights[0] - 1;
                        };
                    }
                    try m.add(gpa, .{ q[0], q[1], q[2] }, x & ~layer);
                    try m.add(gpa, .{ q[0], q[2], q[3] }, x & ~layer);
                    j += w;
                }
            }
        };
    }
}

/// Merkmal im Raster von `blocks`: nur eine dünne Schicht am Boden des Würfels
pub const layer: u16 = 0x8000;
/// Material eines Dreiecks, das seine Farbe selbst trägt: `index` ist sie dann, 3 x 8 Bit mit
/// Wurzel wie die Albedo im Bild
pub const own_color: u16 = 0x1000;
/// Merkmal im Material: Dreieck eines freien Netzes, die Normale dreht sich mit der Instanz.
pub const placed: u16 = 0x2000;
/// Merkmal im Material: Dreieck einer Zelle, die im Wind schwankt
pub const sways: u16 = 0x4000;

/// Dasselbe Raster als glatte Fläche (Surface Nets). `fill` sagt je Würfel, wie viel von ihm
/// besetzt ist (255 = ganz): die Fläche liegt dort, wo sie im Mittel wirklich ist, und nicht auf
/// den Kanten der Würfel. Jedes Dreieck bekommt die mittlere Farbe der
/// Würfel ringsum, nur Leuchtendes und Durchsichtiges behält sein Material. An den vier Seiten hängt ein Saum nach innen, der Fugen zu
/// anderen Stufen schließt.
pub fn net(m: *Mesh, gpa: Allocator, size: [3]u32, grid: []const u16, fill: []const u8, looks: []const Look, clear: []const bool, water: bool) !void {
    const step = [3]usize{ 1, size[0] + 2, @as(usize, size[0] + 2) * (size[1] + 2) };
    const cells = [3]usize{ size[0] + 1, size[1] + 1, size[2] + 1 };
    const Corner = struct { at: [3]f32, normal: [3]f32, color: [3]f32, material: u16 };
    const field = try gpa.alloc(u8, grid.len);
    defer gpa.free(field);
    for (field, grid, fill, 0..) |*f, x, c, i| {
        f.* = if (x == 0) 0 else if (clear[x]) (if (water) c else 0) else c;
        // Grund unter Wasser ist für dessen Oberfläche voll
        if (water and x != 0 and !clear[x]) {
            const up = i + step[1];
            if (i / step[1] % (size[1] + 2) <= size[1] and grid[up] != 0 and clear[grid[up]]) f.* = 255;
        }
    }
    const none = std.math.maxInt(u32);
    const number = try gpa.alloc(u32, cells[0] * cells[1] * cells[2]);
    defer gpa.free(number);
    var corners: std.ArrayList(Corner) = .empty;
    defer corners.deinit(gpa);
    const next = [3]usize{ 1, cells[0], cells[0] * cells[1] };
    for (0..cells[2]) |z| for (0..cells[1]) |y| for (0..cells[0]) |x| {
        const at = x + step[1] * y + step[2] * z;
        const to = &number[x + next[1] * y + next[2] * z];
        to.* = none;
        var v: [8]f32 = undefined;
        var inside: u8 = 0;
        for (&v, 0..) |*q, i| {
            const f = field[at + (i & 1) + (i >> 1 & 1) * step[1] + (i >> 2) * step[2]];
            inside |= @as(u8, @intFromBool(f >= 128)) << @intCast(i);
            q.* = @as(f32, @floatFromInt(f)) - 127.5;
        }
        if (inside == 0 or inside == 255) continue;
        var sum: [3]f32 = @splat(0);
        var normal: [3]f32 = @splat(0);
        var count: f32 = 0;
        for (0..3) |a| for (0..8) |i| {
            const o = i | @as(usize, 1) << @intCast(a);
            if (o == i) continue;
            normal[a] += v[i] - v[o];
            if ((v[i] > 0) == (v[o] > 0)) continue;
            for (&sum, 0..) |*s, k| s.* += if (k == a) v[i] / (v[i] - v[o]) else @floatFromInt(i >> @intCast(k) & 1);
            count += 1;
        };
        const l = @sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
        if (l < 1e-3) normal = .{ 0, 1, 0 } else for (&normal) |*n| n.* /= l;
        // so viel der gestuften Fläche zeigt nach oben
        const top = @max(normal[1], 0) / (@abs(normal[0]) + @abs(normal[1]) + @abs(normal[2]));
        var color: [3]f32 = @splat(0);
        var weight: f32 = 0;
        var material: u16 = 0;
        for (0..8) |i| if (inside >> @intCast(i) & 1 != 0) {
            const x_ = grid[at + (i & 1) + (i >> 1 & 1) * step[1] + (i >> 2) * step[2]];
            if (x_ == 0 or clear[x_] != water) continue;
            const c = &looks[x_];
            if (c.emission > 0) material = x_;
            if (water or c.emission > 0) continue;
            // was oben liegt, sieht man eher
            const w: f32 = if (i & 2 != 0 or inside >> @intCast(i | 2) & 1 == 0) 1 else 0.15;
            for (&color, c.side, c.top) |*r, s, t| r.* += w * (s + (t - s) * top);
            weight += w;
            if (material == 0) material = own_color;
        };
        if (material == 0) material = if (water) 0 else own_color;
        if (weight > 0) for (&color) |*r| {
            r.* /= weight;
        };
        to.* = @intCast(corners.items.len);
        try corners.append(gpa, .{ .at = .{ @as(f32, @floatFromInt(x)) - 0.5 + sum[0] / count, @as(f32, @floatFromInt(y)) - 0.5 + sum[1] / count, @as(f32, @floatFromInt(z)) - 0.5 + sum[2] / count }, .normal = normal, .color = color, .material = material });
    };
    for (1..size[2] + 1) |z| for (1..size[1] + 1) |y| for (1..size[0] + 1) |x| {
        const p = [3]usize{ x, y, z };
        const at = x + step[1] * y + step[2] * z;
        for (0..3) |a| {
            const from = field[at] >= 128;
            const o = at + step[a];
            if (from == (field[o] >= 128)) continue;
            const own = grid[if (from) at else o];
            if (own == 0 or clear[own] != water) continue;
            const b = (a + 1) % 3;
            const c = (a + 2) % 3;
            const base = x + next[1] * y + next[2] * z;
            const ring = [4]u32{ number[base - next[b] - next[c]], number[base - next[c]], number[base], number[base - next[b]] };
            var q: [4]Corner = undefined;
            for (&q, ring) |*r, i| r.* = corners.items[i];
            var attribute = Attribute{ .normal = 0, .material = own };
            var n: [3]f32 = @splat(0);
            var color: [3]f32 = @splat(0);
            var mixed: f32 = 0;
            for (q) |r| {
                for (&n, r.normal) |*s, k| s.* += k;
                if (r.material == own_color) {
                    for (&color, r.color) |*s, k| s.* += k;
                    mixed += 1;
                }
            }
            if (@abs(n[0]) + @abs(n[1]) + @abs(n[2]) < 1e-3) n = .{ 0, 1, 0 };
            attribute.normal = pack12(n);
            if (!water and looks[own].emission == 0 and mixed > 0) {
                attribute.material = own_color;
                attribute.index = packColor(.{ color[0] / mixed, color[1] / mixed, color[2] / mixed });
            }
            const d = [2]f32{ far2(q[0].at, q[2].at), far2(q[1].at, q[3].at) };
            const t: [2]Triangle = if (d[0] <= d[1]) .{ .{ q[0].at, q[1].at, q[2].at }, .{ q[0].at, q[2].at, q[3].at } } else .{ .{ q[1].at, q[2].at, q[3].at }, .{ q[1].at, q[3].at, q[0].at } };
            for (t) |k| try m.addWith(gpa, k, attribute);
            for ([4]struct { usize, usize, u2, u2 }{ .{ b, 1, 3, 0 }, .{ b, size[b], 1, 2 }, .{ c, 1, 0, 1 }, .{ c, size[c], 2, 3 } }) |s| {
                if (s[0] == 1 or p[s[0]] != s[1]) continue;
                const e = [2]Corner{ q[s[2]], q[s[3]] };
                var low: [2][3]f32 = undefined;
                for (&low, e) |*r, k| for (r, k.at, k.normal) |*to, w, g| {
                    to.* = w - g;
                };
                try m.addWith(gpa, .{ e[0].at, e[1].at, low[1] }, attribute);
                try m.addWith(gpa, .{ e[0].at, low[1], low[0] }, attribute);
            }
        }
    };
}
pub fn packColor(c: [3]f32) u24 {
    var out: u24 = 0;
    for (c, 0..) |k, i| out |= @as(u24, @intFromFloat(@sqrt(std.math.clamp(k, 0, 1)) * 255 + 0.5)) << @intCast(8 * i);
    return out;
}
fn far2(a: [3]f32, b: [3]f32) f32 {
    var s: f32 = 0;
    for (a, b) |x, y| s += (x - y) * (x - y);
    return s;
}

test "Oberfläche: Flächeninhalt stimmt mit gezählten Außenflächen überein" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    for ([_]u8{ 20, 128, 240 }) |density| {
        var g: Grid = @splat(false);
        for (1..edge + 1) |z| for (1..edge + 1) |y| for (1..edge + 1) |x| {
            g[gridIndex(x, y, z)] = prng.random().int(u8) < density;
        };
        var want: usize = 0;
        for (g, 0..) |s, i| if (s) {
            for (stride) |st| want += @as(usize, @intFromBool(!g[i + st])) + @intFromBool(!g[i - st]);
        };
        var m = Mesh{};
        defer m.deinit(gpa);
        var hides: Cover = undefined;
        for (&hides, g) |*h, s| h.* = if (s) covered else 0;
        try surface(&m, gpa, &g, &hides, 1, .{ 0, 0, 0 }, std.math.maxInt(usize));
        var area: f64 = 0;
        for (m.triangles.items) |t| {
            var d: [2][3]f32 = undefined;
            for (0..3) |i| {
                d[0][i] = t[1][i] - t[0][i];
                d[1][i] = t[2][i] - t[0][i];
            }
            const x = d[0][1] * d[1][2] - d[0][2] * d[1][1];
            const y = d[0][2] * d[1][0] - d[0][0] * d[1][2];
            const z = d[0][0] * d[1][1] - d[0][1] * d[1][0];
            area += 0.5 * @sqrt(x * x + y * y + z * z);
        }
        try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(want)), area, 1e-3);
        try std.testing.expect(m.len() <= want * 2);
    }
}

test "Raster: dünne Schicht und abgesenkte Oberfläche" {
    const gpa = std.testing.allocator;
    var grid: [27]u16 = @splat(0); // ein Würfel samt Rand
    const middle = 1 + 3 * (1 + 3 * 1);
    const clear = [_]bool{ false, false, true };
    var m = Mesh{};
    defer m.deinit(gpa);
    const top = struct {
        fn of(q: *const Mesh) f32 {
            var y: f32 = 0;
            for (q.triangles.items) |t| for (t) |p| {
                y = @max(y, p[1]);
            };
            return y;
        }
    }.of;
    // Schicht auf Fels: Oberseite und vier Seiten, der Boden ist verdeckt
    grid[middle] = 1 | layer;
    grid[middle - 3] = 1;
    try blocks(&m, gpa, .{ 1, 1, 1 }, &grid, &clear, &clear, false, .{ 1, 0.125 });
    try std.testing.expectEqual(10, m.len());
    try std.testing.expectEqual(0.125, top(&m));
    for (m.attributes.items) |a| try std.testing.expectEqual(1, a.material);
    // Wasser unter Luft steht tiefer, unter Wasser bis oben
    grid[middle] = 2;
    m.clear();
    try blocks(&m, gpa, .{ 1, 1, 1 }, &grid, &clear, &clear, true, .{ 0.875, 1 });
    try std.testing.expectEqual(0.875, top(&m));
    grid[middle + 3] = 2;
    m.clear();
    try blocks(&m, gpa, .{ 1, 1, 1 }, &grid, &clear, &clear, true, .{ 0.875, 1 });
    try std.testing.expectEqual(1, top(&m));
}
