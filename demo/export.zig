//! Schreibt die Demowelt als Vierecke für den Vergleich mit three.js (bench/three):
//! je Feld von 32x32 Zellen eine Datei, erst feste, dann Wasserflächen.
//! Je Ecke 16 Byte: Ort (3 x u16 in Voxeln), frei (u16), Normale (4 x i8), Farbe (4 x u8).

const std = @import("std");
const world = @import("world.zig");
const Vertex = extern struct { at: [3]u16, pad: u16 = 0, normal: [4]i8, color: [4]u8 };

pub fn write(gpa: std.mem.Allocator, grid: []const u32, cells: []const [4096]u16, nx: usize, ny: usize, nz: usize, region: i32, dir: []const u8) !world.World {
    const io = std.Io.Threaded.global_single_threaded.io();
    const n: usize = if (region == 0) nx else @intCast(region);
    const lo: [2]usize = if (region == 0) .{ 0, 0 } else .{ @as(usize, @intCast(world.middle[0])) - n / 2, @as(usize, @intCast(world.middle[1])) - n / 2 };
    var total: usize = 0;
    const count_only = std.mem.eql(u8, dir, "-"); // nur zählen
    var list: [2]std.ArrayList(Vertex) = .{ .empty, .empty };
    defer for (&list) |*l| l.deinit(gpa);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(gpa);
    try index.appendSlice(gpa, "[");
    const full = try gpa.alloc(bool, cells.len);
    defer gpa.free(full);
    for (full, cells) |*f, *c| f.* = for (c) |v| {
        if (v == 0 or world.isWater(v)) break false;
    } else true;
    var cz = lo[1];
    while (cz < lo[1] + n) : (cz += 32) {
        var cx = lo[0];
        while (cx < lo[0] + n) : (cx += 32) {
            for (&list) |*l| l.clearRetainingCapacity();
            for (cz..@min(cz + 32, nz)) |z| for (0..ny) |y| for (cx..@min(cx + 32, nx)) |x| {
                const id = grid[x + nx * (y + ny * z)];
                if (id == 0) continue;
                for (0..6) |f| {
                    const a = f / 2;
                    var q = [3]i32{ @intCast(x), @intCast(y), @intCast(z) };
                    q[a] += if (f & 1 == 0) -1 else 1;
                    const inside = q[0] >= 0 and q[1] >= 0 and q[2] >= 0 and q[0] < nx and q[1] < ny and q[2] < nz;
                    const other: u32 = if (inside) grid[@intCast(q[0] + @as(i32, @intCast(nx)) * (q[1] + @as(i32, @intCast(ny)) * q[2]))] else 0;
                    if (full[id] and full[other]) continue;
                    try face(gpa, &list, &cells[id], &cells[other], f, .{ x * 16, y * 16, z * 16 });
                }
            };
            const quads = [2]usize{ list[0].items.len / 4, list[1].items.len / 4 };
            if (quads[0] + quads[1] == 0) continue;
            total += quads[0] + quads[1];
            var name: [512]u8 = undefined;
            const path = try std.fmt.bufPrint(&name, "{s}/{d}_{d}.bin", .{ dir, cx, cz });
            try list[0].appendSlice(gpa, list[1].items);
            if (!count_only) try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = std.mem.sliceAsBytes(list[0].items) });
            var line: [128]u8 = undefined;
            try index.appendSlice(gpa, try std.fmt.bufPrint(&line, "{s}[\"{d}_{d}.bin\",{d},{d}]", .{ if (index.items.len > 1) "," else "", cx, cz, quads[0], quads[1] }));
        }
    }
    try index.appendSlice(gpa, "]");
    var name: [512]u8 = undefined;
    if (!count_only) try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "{s}/index.json", .{dir}), .data = index.items });
    std.debug.print("{d} Dreiecke nach {s}\n", .{ total * 2, dir });
    std.process.exit(0);
}

fn face(gpa: std.mem.Allocator, list: *[2]std.ArrayList(Vertex), cell: *const [4096]u16, next: *const [4096]u16, f: usize, origin: [3]usize) !void {
    const a = f / 2; // Achse der Fläche, u und v spannen sie auf
    const u = (a + 1) % 3;
    const v = (a + 2) % 3;
    const step = [3]usize{ 1, 16, 256 };
    const plus = f & 1 == 1;
    for (0..16) |s| {
        var mask: [256]u16 = @splat(0);
        const edge = if (plus) s == 15 else s == 0;
        for (0..16) |j| for (0..16) |i| {
            const base = i * step[u] + j * step[v];
            const m = cell[base + s * step[a]];
            if (m == 0) continue;
            const o = if (edge) next[base + (15 - s) * step[a]] else cell[base + (if (plus) s + 1 else s - 1) * step[a]];
            if (o == 0 or world.isWater(o) and !world.isWater(m)) mask[i + 16 * j] = m;
        };
        for (0..16) |j| {
            var i: usize = 0;
            while (i < 16) {
                const m = mask[i + 16 * j];
                if (m == 0) {
                    i += 1;
                    continue;
                }
                // zusammenfassen, solange der Stoff gleich ist; der Farbton darf wechseln (außer im Bildvergleich)
                var w: usize = 1;
                while (i + w < 16 and same(mask[i + w + 16 * j], m)) w += 1;
                var h: usize = 1;
                grow: while (j + h < 16) : (h += 1) {
                    for (mask[i + 16 * (j + h) ..][0..w]) |o| if (!same(o, m)) break :grow;
                }
                for (0..h) |y| @memset(mask[i + 16 * (j + y) ..][0..w], 0);
                const c = world.colorOf(m);
                var vert = Vertex{ .at = undefined, .normal = @splat(0), .color = .{ byte(c[0]), byte(c[1]), byte(c[2]), 255 } };
                vert.normal[a] = if (plus) 127 else -127;
                const corners = [4][2]usize{ .{ 0, 0 }, .{ w, 0 }, .{ w, h }, .{ 0, h } };
                for (0..4) |k| {
                    const corner = corners[if (plus) k else 3 - k];
                    vert.at[a] = @intCast(origin[a] + s + @intFromBool(plus));
                    vert.at[u] = @intCast(origin[u] + i + corner[0]);
                    vert.at[v] = @intCast(origin[v] + j + corner[1]);
                    try list[@intFromBool(world.isWater(m))].append(gpa, vert);
                }
                i += w;
            }
        }
    }
}
fn same(a: u16, b: u16) bool {
    return if (world.plain) a == b else a != 0 and a >> 2 == b >> 2;
}
fn byte(x: f32) u8 { // Wurzel, damit dunkle Töne genau bleiben
    return @intFromFloat(@sqrt(std.math.clamp(x, 0, 1)) * 255);
}
