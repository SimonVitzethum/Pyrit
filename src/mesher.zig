//! Oberfläche eines 16^3-Rasters als Rechtecke (greedy), dazu freie Dreiecke.
//! Dasselbe Verfahren gilt für Voxel in einer Zelle und für volle Zellen in
//! einem Abschnitt.

const std = @import("std");
const Allocator = std.mem.Allocator;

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
};

/// Statt einer Normalen: sie ergibt sich am Treffer aus der Form. pack12 liefert nie -2048.
pub const normal_sphere: u24 = 0x800800;
pub const normal_segment: u24 = 0x800801;

/// 2 x snorm16
pub fn packNormal(n: [3]f32) u32 {
    const q = octahedral(n, 32767);
    return @as(u16, @bitCast(@as(i16, @intCast(q[0])))) | @as(u32, @as(u16, @bitCast(@as(i16, @intCast(q[1]))))) << 16;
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

/// Flächen aller `solid`-Elemente, die der Nachbar nicht verdeckt. Hört auf, sobald `m`
/// mehr als `most` Dreiecke hat.
pub fn surface(m: *Mesh, gpa: Allocator, solid: *const Grid, hides: *const Cover, scale: f32, origin: [3]f32, most: usize) !void {
    for (0..3) |a| {
        const b = (a + 1) % 3;
        const c = (a + 2) % 3;
        for (0..2) |dir| for (0..edge) |i| {
            const facing = @as(u8, 2) >> @intCast(dir) << @intCast(2 * a); // Seite des Nachbarn, die her zeigt
            var rows: [edge]u32 = @splat(0); // je Zeile eine Bitmaske sichtbarer Flächen
            var any: u32 = 0;
            for (&rows, 0..) |*row, k| {
                for (0..edge) |j| {
                    const at = (i + 1) * stride[a] + (j + 1) * stride[b] + (k + 1) * stride[c];
                    const next = if (dir == 1) at + stride[a] else at - stride[a];
                    if (solid[at] and hides[next] & facing == 0) row.* |= @as(u32, 1) << @intCast(j);
                }
                any |= row.*;
            }
            if (any == 0) continue;
            if (m.len() > most) return;
            for (0..edge) |k| while (rows[k] != 0) {
                const j = @ctz(rows[k]);
                const w = @ctz(~(rows[k] >> @intCast(j)));
                const run = (@as(u32, 1) << @intCast(w)) - 1 << @intCast(j);
                var h: usize = 1;
                while (k + h < edge and rows[k + h] & run == run) h += 1;
                for (rows[k..][0..h]) |*r| r.* &= ~run;
                var q: [4][3]f32 = undefined;
                for (&q, 0..) |*p, z| {
                    p[a] = origin[a] + scale * @as(f32, @floatFromInt(i + dir));
                    p[b] = origin[b] + scale * @as(f32, @floatFromInt(j + @as(usize, if (z == 1 or z == 2) w else 0)));
                    p[c] = origin[c] + scale * @as(f32, @floatFromInt(k + if (z >= 2) h else 0));
                }
                try m.add(gpa, .{ q[0], q[1], q[2] }, 0);
                try m.add(gpa, .{ q[0], q[2], q[3] }, 0);
            };
        };
    }
}

/// Flächen eines Rasters aus `size` Materialien (0 = Luft) samt Rand, nach Material
/// zusammengefasst: die des durchsichtigen oder die des übrigen. Durchsichtiges verdeckt nur
/// Durchsichtiges.
pub fn blocks(m: *Mesh, gpa: Allocator, size: [3]u32, grid: []const u16, clear: []const bool, water: bool) !void {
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
                    if (x == 0 or clear[x] != water) continue;
                    if (y != 0 and (water or !clear[y])) continue;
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
                    while (j + w < wide and row[j + w] == x) w += 1;
                    var h: usize = 1;
                    while (k + h < size[c] and std.mem.allEqual(u16, mask[(k + h) * wide + j ..][0..w], x)) h += 1;
                    for (0..h) |r| @memset(mask[(k + r) * wide + j ..][0..w], 0);
                    var q: [4][3]f32 = undefined;
                    for (&q, 0..) |*p, z| {
                        p[a] = @floatFromInt(i + dir);
                        p[b] = @floatFromInt(j + @as(usize, if (z == 1 or z == 2) w else 0));
                        p[c] = @floatFromInt(k + if (z >= 2) h else 0);
                    }
                    try m.add(gpa, .{ q[0], q[1], q[2] }, x);
                    try m.add(gpa, .{ q[0], q[2], q[3] }, x);
                    j += w;
                }
            }
        };
    }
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
