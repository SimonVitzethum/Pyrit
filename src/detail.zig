//! Weniger Geometrie für Entferntes: wie groß etwas im Bild ist, Würfel zusammenfassen, kleine
//! Formen vereinfachen. Rechnet nur auf der CPU und ohne Kontext, gern in vielen Fäden.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Mittleres Aussehen eines Materials
pub const Look = extern struct {
    side: [3]f32,
    top: [3]f32,
    kind: u32 = 0,
    emission: f32 = 0,

    pub fn clear(l: Look) bool {
        return l.kind == 1 or l.kind == 3;
    }
};
/// Einzelnes Dreieck mit eigener Farbe; `material` != 0 gilt statt ihrer
pub const Facet = extern struct { position: [3][3]f32, color: [3]f32, material: u32 = 0 };

/// Entfernung, in der `size` Einheiten im Bild `pixels` Bildpunkte hoch sind
pub fn distance(fov_y: f32, height: u32, size: f32, pixels: f32) f32 {
    return size * @as(f32, @floatFromInt(height)) / (2 * @tan(fov_y / 2) * pixels);
}

/// Je 2x2x2 Würfel zu einem: das Material, das von oben am meisten zu sehen ist, und wie voll
pub fn reduceCubes(size: [3]u32, cubes: []const u16, fill: []const u8, looks: [*]const Look, out: []u16, out_fill: []u8) void {
    const n = [3]usize{ size[0], size[1], size[2] };
    const half = [3]usize{ n[0] / 2, n[1] / 2, n[2] / 2 };
    for (0..half[2]) |z| for (0..half[1]) |y| for (0..half[0]) |x| {
        var best: u16 = 0;
        var solid: u32 = 0;
        var all: u32 = 0;
        for ([2]usize{ 1, 0 }) |up| {
            const at = 2 * x + n[0] * (2 * y + up + n[1] * 2 * z);
            const i = [4]usize{ at, at + 1, at + n[0] * n[1], at + n[0] * n[1] + 1 };
            var votes: u32 = 0;
            const free = best == 0;
            for (i) |a| {
                const m = cubes[a];
                if (m == 0) continue;
                all += fill[a];
                if (!looks[m].clear()) solid += fill[a];
                if (!free) continue;
                var k: u32 = 0;
                for (i) |o| k += if (m == cubes[o]) fill[o] else 0;
                if (k > votes) {
                    best = m;
                    votes = k;
                }
            }
        }
        const i = x + half[0] * (y + half[1] * z);
        out[i] = best;
        out_fill[i] = @intCast(((if (best != 0 and looks[best].clear()) all else solid) + 4) / 8);
    };
}

/// Dünnes, das für sich steht, fiele unter die Hälfte und verschwände aus der glatten Fläche,
/// obwohl es breiter ist als ein halber Bildpunkt: solche Würfel etwas voller machen
pub fn keepThin(size: [3]u32, fill: []const u8, out: []u8) void {
    const n = [3]usize{ size[0], size[1], size[2] };
    for (out, fill, 0..) |*o, f, i| {
        o.* = f;
        if (f < 50 or f >= 150) continue;
        for ([3]usize{ 1, n[0], n[0] * n[1] }, [3]usize{ i % n[0], i / n[0] % n[1], i / (n[0] * n[1]) }, n) |step, k, m| {
            if (k == 0 or k + 1 == m) continue;
            if (fill[i - step] < f / 2 and fill[i + step] < f / 2) o.* = 150;
        }
    }
}

const edge = 16;
const Quad = struct { corner: [4][3]f32, color: [3]f32, material: u32, area: f32 };

/// Eine Zelle in höchstens `out.len` Dreiecken, wenn ein Bildpunkt dort `pixel` Einheiten groß ist.
/// Was Volumen hat, wird in gröberen Feldern gerechnet; von losen kleinen Teilen bleibt eine
/// Auswahl mit zusammen gleicher Fläche, etwa zwei Dreiecke je Bildpunkt.
pub fn reduceCell(gpa: Allocator, voxels: *align(1) const [4096]u16, looks: [*]const Look, pixel: f32, out: []Facet) Allocator.Error!usize {
    var there: [4096]bool = undefined;
    var lo: [3]usize = @splat(edge);
    var hi: [3]usize = @splat(0);
    var count: usize = 0;
    for (voxels, &there, 0..) |m, *t, i| {
        t.* = m != 0 and !looks[m].clear();
        if (!t.*) continue;
        count += 1;
        for (&lo, &hi, [3]usize{ i % edge, i / edge % edge, i / (edge * edge) }) |*l, *h, k| {
            l.* = @min(l.*, k);
            h.* = @max(h.*, k + 1);
        }
    }
    if (count == 0 or out.len < 12) return 0;
    const wanted: usize = @intFromFloat(@min(@as(f32, @floatFromInt(out.len / 2)), 1 / (pixel * pixel)));
    var list: std.ArrayList(Quad) = .empty;
    defer list.deinit(gpa);
    const room = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
    var loose = count * 4 < room;
    var coarse: usize = 1;
    if (!loose) while (coarse < 8 and @as(f32, @floatFromInt(2 * coarse)) <= pixel * edge) {
        coarse *= 2;
    };
    const real = coverage(&there, edge);
    const most_sides = @max(wanted, 6);
    var finest: usize = edge; // ab hier ginge etwas zu oder verloren
    while (!loose) {
        list.clearRetainingCapacity();
        if (coarse == edge) {
            if (count * 10 > room * 7) break; // ein Kasten
            loose = true;
            break;
        }
        const now = try quads(gpa, voxels, &there, looks, coarse, false, &list);
        // Gröber nur, solange von jeder Seite etwa gleich viel verdeckt ist
        var same = true;
        for (now, real) |x, y| same = same and @abs(x - y) <= 0.15 * y;
        if (!same) {
            finest = coarse;
            coarse /= 2;
        } else if (list.items.len <= most_sides) {
            break;
        } else if (2 * coarse >= finest and finest != edge) {
            loose = true; // ein Gitter oder ein Strauch
        } else coarse *= 2;
    }
    if (loose) {
        list.clearRetainingCapacity();
        _ = try quads(gpa, voxels, &there, looks, 1, true, &list);
    }
    if (list.items.len == 0) { // ein Kasten
        var whole = Mean{};
        var upper = Mean{};
        for (voxels, there) |m, t| if (t) {
            whole.add(looks[m].side, m, looks);
            upper.add(looks[m].top, m, looks);
        };
        for (0..3) |a| for (0..2) |dir| {
            const mean = if (a == 1 and dir == 1) &upper else &whole;
            const b = (a + 1) % 3;
            const c = (a + 2) % 3;
            var q: [4][3]f32 = undefined;
            for (&q, 0..) |*t, z| {
                t[a] = @floatFromInt(if (dir == 1) hi[a] else lo[a]);
                t[b] = @floatFromInt(if (z == 1 or z == 2) hi[b] else lo[b]);
                t[c] = @floatFromInt(if (z >= 2) hi[c] else lo[c]);
                for (t) |*x| x.* /= edge;
            }
            try list.append(gpa, .{ .corner = q, .color = mean.color(), .material = mean.material, .area = 0 });
        };
    }
    const most = @max(wanted, 2);
    if (loose and list.items.len > most) {
        // jedes zu einem Punkt der aufsummierten Fläche
        var total: f32 = 0;
        for (list.items) |q| total += q.area;
        const each = total / @as(f32, @floatFromInt(most));
        var sum: f32 = 0;
        var kept: usize = 0;
        for (list.items) |q| {
            sum += q.area;
            const next = total * (@as(f32, @floatFromInt(kept)) + 0.5) / @as(f32, @floatFromInt(most));
            if (kept == most or sum < next) continue;
            const s = @sqrt(each / q.area);
            var r = q;
            for (0..3) |a| {
                const middle = (q.corner[0][a] + q.corner[2][a]) / 2;
                const wide = @min(1, @abs(q.corner[2][a] - q.corner[0][a]) * s) / 2;
                const mid = std.math.clamp(middle, wide, 1 - wide);
                for (&r.corner, q.corner) |*t, o| t[a] = if (o[a] > middle) mid + wide else if (o[a] < middle) mid - wide else o[a];
            }
            list.items[kept] = r;
            kept += 1;
        }
        list.shrinkRetainingCapacity(kept);
    }
    for (list.items, 0..) |q, i| {
        out[2 * i] = .{ .position = .{ q.corner[0], q.corner[1], q.corner[2] }, .color = q.color, .material = q.material };
        out[2 * i + 1] = .{ .position = .{ q.corner[0], q.corner[2], q.corner[3] }, .color = q.color, .material = q.material };
    }
    return 2 * list.items.len;
}

const Mean = struct {
    sum: [3]f32 = @splat(0),
    n: f32 = 0,
    material: u32 = 0, // eines, das leuchtet

    fn add(q: *Mean, c: [3]f32, m: u16, looks: [*]const Look) void {
        if (looks[m].emission > 0) q.material = m;
        for (&q.sum, c) |*a, b| a.* += b;
        q.n += 1;
    }
    fn color(q: *const Mean) [3]f32 {
        return .{ q.sum[0] / @max(q.n, 1), q.sum[1] / @max(q.n, 1), q.sum[2] / @max(q.n, 1) };
    }
};

/// Außenflächen als Rechtecke, je Richtung und Schicht, in Feldern von `coarse` Voxeln. Ein Feld
/// zählt, wenn es zu einem Viertel voll ist. `half`: von zwei gegenüberliegenden Seiten nur eine;
/// sie ist von beiden zu sehen und deckt dasselbe.
fn quads(gpa: Allocator, voxels: *align(1) const [4096]u16, there: *const [4096]bool, looks: [*]const Look, coarse: usize, half: bool, out: *std.ArrayList(Quad)) ![3]f32 {
    const n = edge / coarse;
    const inside = coarse * coarse * coarse;
    const unit = [3]usize{ 1, edge, edge * edge };
    var solid: [4096]bool = @splat(false);
    for (0..n) |z| for (0..n) |y| for (0..n) |x| {
        var k: usize = 0;
        for (0..inside) |q| k += @intFromBool(there[x * coarse + q % coarse + edge * (y * coarse + q / coarse % coarse) + edge * edge * (z * coarse + q / coarse / coarse)]);
        solid[x + n * (y + n * z)] = k * 4 >= inside;
    };
    const step = [3]usize{ 1, n, n * n };
    const cover = coverage(&solid, n);
    for (0..3) |a| {
        const b = (a + 1) % 3;
        const c = (a + 2) % 3;
        for (@intFromBool(half)..2) |dir| for (0..n) |i| {
            var free: [edge * edge]bool = @splat(false);
            for (0..n) |k| for (0..n) |j| {
                const at = i * step[a] + j * step[b] + k * step[c];
                if (!solid[at]) continue;
                free[j + n * k] = if (dir == 1) i + 1 == n or !solid[at + step[a]] else i == 0 or !solid[at - step[a]];
            };
            for (0..n) |k| for (0..n) |j| {
                if (!free[j + n * k]) continue;
                var w: usize = 1;
                while (j + w < n and free[j + w + n * k]) w += 1;
                var h: usize = 1;
                while (k + h < n and std.mem.allEqual(bool, free[j + n * (k + h) ..][0..w], true)) h += 1;
                // oder zuerst in die andere Richtung, wenn das mehr auf einmal deckt
                var tall: usize = 1;
                while (k + tall < n and free[j + n * (k + tall)]) tall += 1;
                var broad: usize = 1;
                grow: while (j + broad < n) : (broad += 1) {
                    for (0..tall) |y| if (!free[j + broad + n * (k + y)]) break :grow;
                }
                if (tall * broad > w * h) {
                    w = broad;
                    h = tall;
                }
                var mean = Mean{};
                for (0..h) |y| for (0..w) |x| {
                    free[j + x + n * (k + y)] = false;
                    for (0..inside) |q| {
                        const u = (i * coarse + q % coarse) * unit[a] + ((j + x) * coarse + q / coarse % coarse) * unit[b] + ((k + y) * coarse + q / coarse / coarse) * unit[c];
                        const m = voxels[u];
                        if (there[u]) mean.add(if (a == 1 and dir == 1) looks[m].top else looks[m].side, m, looks);
                    }
                };
                const s = 1 / @as(f32, @floatFromInt(n));
                var q: [4][3]f32 = undefined;
                for (&q, 0..) |*t, z| {
                    t[a] = s * @as(f32, @floatFromInt(i + dir));
                    t[b] = s * @as(f32, @floatFromInt(j + @as(usize, if (z == 1 or z == 2) w else 0)));
                    t[c] = s * @as(f32, @floatFromInt(k + if (z >= 2) h else 0));
                }
                try out.append(gpa, .{ .corner = q, .color = mean.color(), .material = mean.material, .area = s * s * @as(f32, @floatFromInt(w * h)) });
            };
        };
    }
    return cover;
}
/// Welchen Teil der Zelle Volles von jeder der drei Achsen aus verdeckt
fn coverage(solid: *const [4096]bool, n: usize) [3]f32 {
    var out: [3]f32 = undefined;
    const step = [3]usize{ 1, n, n * n };
    for (&out, 0..) |*o, a| {
        var k: usize = 0;
        for (0..n * n) |i| {
            const from = i % n * step[(a + 1) % 3] + i / n * step[(a + 2) % 3];
            for (0..n) |j| if (solid[from + j * step[a]]) {
                k += 1;
                break;
            };
        }
        o.* = @as(f32, @floatFromInt(k)) / @as(f32, @floatFromInt(n * n));
    }
    return out;
}

test "Zelle: ein Block bleibt ein Block, Loses behält seine Fläche" {
    const gpa = std.testing.allocator;
    const looks = [_]Look{ .{ .side = @splat(0), .top = @splat(0) }, .{ .side = .{ 0.5, 0.2, 0.1 }, .top = .{ 0.1, 0.6, 0.1 } } };
    var out: [200]Facet = undefined;
    const full: [4096]u16 = @splat(1);
    try std.testing.expectEqual(12, try reduceCell(gpa, &full, &looks, 0.5, &out));
    var loose: [4096]u16 = @splat(0);
    for (0..edge) |y| for (0..edge) |x| {
        if ((x + y) % 2 == 0) loose[x + edge * y + edge * edge * x] = 1;
    };
    const n = try reduceCell(gpa, &loose, &looks, 0.5, &out);
    try std.testing.expectEqual(8, n);
    var area: f32 = 0;
    for (out[0..n]) |f| {
        var e: [2][3]f32 = undefined;
        for (0..3) |i| {
            e[0][i] = f.position[1][i] - f.position[0][i];
            e[1][i] = f.position[2][i] - f.position[0][i];
        }
        const c = [3]f32{ e[0][1] * e[1][2] - e[0][2] * e[1][1], e[0][2] * e[1][0] - e[0][0] * e[1][2], e[0][0] * e[1][1] - e[0][1] * e[1][0] };
        area += @sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) / 2;
        for (f.position) |q| for (q) |x| try std.testing.expect(x >= 0 and x <= 1);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), area, 0.35);
}

test "Zelle: ein Gitter geht nicht zu" {
    const looks = [_]Look{ .{ .side = @splat(0), .top = @splat(0) }, .{ .side = @splat(1), .top = @splat(1) } };
    var v: [4096]u16 = @splat(0);
    for (0..edge) |y| for (0..edge) |x| {
        if (x % 4 < 2 or y % 8 == 0) v[x + edge * y] = 1;
    };
    var out: [200]Facet = undefined;
    for ([_]f32{ 1.0 / 16.0, 0.125, 0.25 }) |pixel| {
        const n = try reduceCell(std.testing.allocator, &v, &looks, pixel, &out);
        var seen: usize = 0; // von vorn
        for (0..64) |y| for (0..64) |x| {
            const o = [2]f32{ (@as(f32, @floatFromInt(x)) + 0.5) / 64, (@as(f32, @floatFromInt(y)) + 0.5) / 64 };
            for (out[0..n]) |f| {
                var side: [3]f32 = undefined;
                for (&side, 0..) |*d, i| {
                    const p = f.position[i];
                    const q = f.position[(i + 1) % 3];
                    d.* = (q[0] - p[0]) * (o[1] - p[1]) - (q[1] - p[1]) * (o[0] - p[0]);
                }
                if (@min(side[0], side[1], side[2]) < 0 and @max(side[0], side[1], side[2]) > 0) continue;
                if (@max(@abs(side[0]), @abs(side[1]), @abs(side[2])) == 0) continue;
                seen += 1;
                break;
            }
        };
        const area = @as(f32, @floatFromInt(seen)) / 4096;
        try std.testing.expect(area > 0.35 and area < 0.65); // wirklich 0.56
    }
}

test "Würfel zusammenfassen: Füllung ist das Mittel, Dünnes bleibt" {
    const looks = [_]Look{ .{ .side = @splat(0), .top = @splat(0) }, .{ .side = @splat(1), .top = @splat(1) }, .{ .side = @splat(1), .top = @splat(1), .kind = 1 } };
    var cubes: [512]u16 = @splat(0);
    for (0..8) |y| cubes[4 + 8 * (y + 8 * 4)] = 1; // Mast
    for (0..8) |z| for (0..2) |x| {
        cubes[x + 8 * 8 * z] = 2;
    };
    var fill: [512]u8 = undefined;
    for (&fill, cubes) |*f, m| f.* = if (m != 0) 255 else 0;
    var out: [64]u16 = undefined;
    var small: [64]u8 = undefined;
    reduceCubes(.{ 8, 8, 8 }, &cubes, &fill, &looks, &out, &small);
    try std.testing.expectEqual(1, out[2 + 4 * (1 + 4 * 2)]);
    try std.testing.expectEqual(64, small[2 + 4 * (1 + 4 * 2)]);
    try std.testing.expectEqual(2, out[0]);
    try std.testing.expectEqual(128, small[0]);
    var kept: [64]u8 = undefined;
    keepThin(.{ 4, 4, 4 }, &small, &kept);
    try std.testing.expectEqual(150, kept[2 + 4 * (1 + 4 * 2)]);
}
