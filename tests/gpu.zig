//! Prüfungen auf der GPU: Bild gegen CPU-Strahlen, Änderungen, Aufräumen,
//! gedrehte Netze, Echtzeitbild gegen Referenz.
const std = @import("std");
const p = @import("pyrit");
const print = std.debug.print;

const w = 320;
const h = 200;
const size = [3]u32{ 80, 48, 72 };
var ctx: *p.Context = undefined;
var failed = false;

fn ok(r: c_int) void {
    if (r != 0) std.debug.panic("Fehler {d}: {s}", .{ r, p.pyr_error() });
}
fn report(name: []const u8, good: bool, comptime fmt: []const u8, args: anytype) void {
    print("{s} {s}: " ++ fmt ++ "\n", .{ if (good) "ok    " else "FEHLER", name } ++ args);
    if (!good) failed = true;
}

const V3 = @Vector(3, f32);
fn norm(a: V3) V3 {
    return a / @as(V3, @splat(@sqrt(@reduce(.Add, a * a))));
}
fn cross(a: V3, b: V3) V3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
fn look(eye: V3, at: V3) p.Camera {
    return .{ .eye = eye, .forward = at - eye, .up = .{ 0, 1, 0 }, .fov_y = 1.1 };
}

/// Materialklasse je Pixel: Leuchtstoffe in Rot, Grün, Blau; 0 = Himmel
fn classify(i: usize) u32 {
    const x = [3]u8{ img[i][2], img[i][1], img[i][0] };
    const top = @max(x[0], @max(x[1], x[2]));
    if (top < 100) return 0;
    return @intCast(1 + std.mem.indexOfScalar(u8, &x, top).?);
}

var img: [w * h][4]u8 = undefined;

/// Anteil der Pixel, an denen GPU und CPU verschiedene Materialien sehen
fn mismatch(cam: p.Camera) f64 {
    const s = p.Settings{ .flags = 6, .glow = 0 };
    ok(p.pyr_render(ctx, &cam, &s, null));
    ok(p.pyr_read_image(ctx, @ptrCast(&img), @sizeOf(@TypeOf(img))));
    const f = norm(cam.forward);
    const u = norm(cross(f, cam.up));
    const v = cross(u, f);
    const t = @tan(cam.fov_y / 2);
    var wrong: usize = 0;
    for (0..h) |y| for (0..w) |x| {
        const a = ((@as(f32, @floatFromInt(x)) + 0.5) / w * 2 - 1) * t * w / h;
        const b = (1 - (@as(f32, @floatFromInt(y)) + 0.5) / h * 2) * t;
        const d: [3]f32 = f + u * @as(V3, @splat(a)) + v * @as(V3, @splat(b));
        var hit: p.Hit = undefined;
        var found: c_int = 0;
        ok(p.pyr_raycast(ctx, &cam.eye, &d, 1e4, &hit, &found));
        const want = if (found != 0) (hit.material - 1) % 3 + 1 else 0;
        wrong += @intFromBool(classify(y * w + x) != want);
    };
    return @as(f64, @floatFromInt(wrong)) / (w * h);
}

pub fn main() !void {
    if (std.c.getenv("NUR")) |_| { // schneller Durchlauf für die Arbeit an Glas und Teilchen
        if (std.mem.eql(u8, std.mem.span(std.c.getenv("NUR").?), "feld")) return fieldShapes();
        if (std.mem.eql(u8, std.mem.span(std.c.getenv("NUR").?), "wandern")) return fieldWanders();
        if (std.mem.eql(u8, std.mem.span(std.c.getenv("NUR").?), "ueber")) return overlapping();
        if (std.mem.eql(u8, std.mem.span(std.c.getenv("NUR").?), "ausschnitt")) {
            var c: ?*p.Context = null;
            ok(p.pyr_create(&.{ .cells = land, .width = w, .height = h }, &c));
            ctx = c.?;
            try window();
            p.pyr_destroy(ctx);
            if (failed) std.process.exit(1);
            return;
        }
        if (std.mem.eql(u8, std.mem.span(std.c.getenv("NUR").?), "raeumen")) return tidying();
        if (std.mem.eql(u8, std.mem.span(std.c.getenv("NUR").?), "wind")) return wind();
        if (std.mem.eql(u8, std.mem.span(std.c.getenv("NUR").?), "effekte")) return effects();
        for ([_]*const fn () anyerror!void{ glass, particles, aura, caustic }) |f| {
            var one: ?*p.Context = null;
            ok(p.pyr_create(&.{ .cells = .{ 64, 32, 64 }, .width = w, .height = h }, &one));
            ctx = one.?;
            try f();
            p.pyr_destroy(ctx);
        }
        if (failed) std.process.exit(1);
        return;
    }
    var none: ?*p.Context = null;
    if (p.pyr_create(&.{ .cells = .{ 0, 1, 1 }, .width = 1, .height = 1 }, &none) != 2) std.debug.panic("{s}", .{p.pyr_error()});
    var c: ?*p.Context = null;
    ok(p.pyr_create(&.{ .cells = size, .width = 64, .height = 64 }, &c));
    ctx = c.?;
    ok(p.pyr_resize(ctx, w, h));
    try voxels();
    p.pyr_destroy(ctx);

    ok(p.pyr_create(&.{ .cells = .{ 32, 32, 32 }, .width = w, .height = h }, &c));
    ctx = c.?;
    textures();
    p.pyr_destroy(ctx);

    try field();
    try fieldShapes();
    try fieldWanders();
    try beside();
    try wind();
    try effects();
    try travel();
    try tidying();

    ok(p.pyr_create(&.{ .cells = land, .width = w, .height = h }, &c));
    ctx = c.?;
    try window();
    p.pyr_destroy(ctx);

    ok(p.pyr_create(&.{ .cells = .{ 64, 32, 64 }, .width = w, .height = h }, &c));
    ctx = c.?;
    try shapes();
    try rounds();
    try meshes();
    try moving();
    try reference();
    p.pyr_destroy(ctx);
    try overlapping();

    ok(p.pyr_create(&.{ .cells = .{ 64, 32, 64 }, .width = w, .height = h }, &c));
    ctx = c.?;
    try glass();
    p.pyr_destroy(ctx);

    ok(p.pyr_create(&.{ .cells = .{ 64, 32, 64 }, .width = w, .height = h }, &c));
    ctx = c.?;
    try particles();
    p.pyr_destroy(ctx);

    ok(p.pyr_create(&.{ .cells = .{ 64, 32, 64 }, .width = w, .height = h }, &c));
    ctx = c.?;
    try aura();
    p.pyr_destroy(ctx);

    ok(p.pyr_create(&.{ .cells = .{ 64, 32, 64 }, .width = w, .height = h }, &c));
    ctx = c.?;
    try caustic();
    p.pyr_destroy(ctx);
    if (failed) std.process.exit(1);
}

const land = [3]u32{ 96, 48, 80 };
/// Material eines Blocks der endlosen Testwelt, 0 = Luft
fn block(x: i32, y: i32, z: i32) u16 {
    const f = 0.13;
    const top = 6 * @sin(@as(f32, @floatFromInt(x)) * f) + 6 * @cos(@as(f32, @floatFromInt(z)) * f * 1.3);
    var k = @as(u32, @bitCast(x)) *% 0x9E3779B1 ^ @as(u32, @bitCast(y)) *% 0x85EBCA77 ^ @as(u32, @bitCast(z)) *% 0xC2B2AE3D;
    k = (k ^ k >> 15) *% 0x2C1B3C6D;
    k ^= k >> 12;
    if (@as(f32, @floatFromInt(y)) > top + @as(f32, if (k & 31 == 0) 3 else 0)) return 0;
    return @intCast(1 + (k >> 8) % 6);
}
/// Füllt einen Quader des Ausschnitts mit der Testwelt
fn fill(kinds: *const [7]u32, from: [3]i32, until: [3]i32) !void {
    var list: std.ArrayList(u32) = .empty;
    defer list.deinit(std.heap.c_allocator);
    var n: [3]i32 = undefined;
    for (&n, from, until) |*a, b, c| {
        a.* = c - b;
        if (a.* <= 0) return;
    }
    var z = from[2];
    while (z < until[2]) : (z += 1) {
        var y = from[1];
        while (y < until[1]) : (y += 1) {
            var x = from[0];
            while (x < until[0]) : (x += 1) try list.append(std.heap.c_allocator, kinds[block(x, y, z)]);
        }
    }
    ok(p.pyr_set_cells(ctx, &from, &n, list.items.ptr));
}
fn classes(cam: p.Camera, out: *[w * h]u8) void {
    ok(p.pyr_render(ctx, &cam, &.{ .flags = 6, .glow = 0 }, null));
    ok(p.pyr_read_image(ctx, @ptrCast(&img), @sizeOf(@TypeOf(img))));
    for (out, 0..) |*x, i| x.* = @intCast(classify(i));
}

/// Ändern, Netze bauen und wegwerfen, während die GPU zeichnet: jedes Bild zeigt genau den Stand bei
/// seinem Beginn, wie wenn vorher gewartet wird
fn beside() !void {
    const gpa = std.heap.c_allocator;
    const frames = 60;
    const pictures = try gpa.create([2][frames][w * h]u8);
    defer gpa.destroy(pictures);
    for (pictures, 0..) |*out, mode| {
        var c: ?*p.Context = null;
        ok(p.pyr_create(&.{ .cells = .{ 32, 32, 32 }, .width = w, .height = h }, &c));
        ctx = c.?;
        defer p.pyr_destroy(ctx);
        ok(p.pyr_set_sun(ctx, &.{ 0, 1, 0 }, &.{ 0, 0, 0 }));
        ok(p.pyr_set_environment(ctx, 64, &@as([64 * 64][4]f32, @splat(@splat(0)))));
        var kinds: [7]u32 = @splat(0);
        for (1..7) |i| {
            ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = .{ @floatFromInt(@intFromBool(i % 3 == 1)), @floatFromInt(@intFromBool(i % 3 == 2)), @floatFromInt(@intFromBool(i % 3 == 0)) }, .emission = 20 }));
            var v: [4096]u16 = undefined;
            for (&v, 0..) |*m, q| m.* = if (i < 4 or (q * 7 + q / 16 * 3) % 11 < 4) @intCast(i) else 0;
            ok(p.pyr_create_cell(ctx, &v, &kinds[i]));
        }
        ok(p.pyr_commit(ctx, null));
        var prng = std.Random.DefaultPrng.init(9);
        const r = prng.random();
        var mesh: ?u32 = null;
        var id: u32 = 0;
        for (out, 0..) |*picture, i| {
            const a = @as(f32, @floatFromInt(i)) * 0.1;
            const cam = look(.{ 16 + 26 * @cos(a), 20, 16 + 26 * @sin(a) }, .{ 16, 14, 16 });
            ok(p.pyr_begin_render(ctx, &cam, &.{ .flags = 6, .glow = 0 }));
            if (mode == 0) ok(p.pyr_finish_render(ctx, null));
            for (0..12) |_| {
                var cells: [64]u32 = undefined;
                for (&cells) |*x| x.* = if (r.boolean()) 0 else kinds[1 + r.uintLessThan(usize, 6)];
                ok(p.pyr_set_cells(ctx, &.{ r.intRangeLessThan(i32, 0, 28), r.intRangeLessThan(i32, 0, 28), r.intRangeLessThan(i32, 0, 28) }, &.{ 4, 4, 4 }, &cells));
            }
            if (mesh) |m| {
                ok(p.pyr_remove_instance(ctx, id));
                ok(p.pyr_commit(ctx, null));
                ok(p.pyr_set_movers(ctx, null, 0));
                ok(p.pyr_destroy_mesh(ctx, m));
            }
            var facets: [200]p.Facet = undefined;
            for (&facets) |*f| {
                const at = V3{ r.float(f32) * 32, r.float(f32) * 32, r.float(f32) * 32 };
                for (&f.position) |*q| q.* = at + V3{ r.float(f32) * 3, r.float(f32) * 3, r.float(f32) * 3 };
                f.color = @splat(0);
                f.material = 1 + r.uintLessThan(u32, 3);
            }
            mesh = 0;
            ok(p.pyr_create_facet_mesh(ctx, &facets, facets.len, &mesh.?));
            const t = [12]f32{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 };
            ok(p.pyr_add_instance(ctx, mesh.?, &t, &id));
            ok(p.pyr_commit(ctx, null));
            ok(p.pyr_set_movers(ctx, &.{.{ .mesh = mesh.?, .id = 3, .transform = .{ 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0 } }}, 1));
            if (mode == 1) ok(p.pyr_finish_render(ctx, null));
            // das Bild ist fertig, auch wenn schon Neues läuft
            ok(p.pyr_read_image(ctx, @ptrCast(&img), @sizeOf(@TypeOf(img))));
            for (picture, 0..) |*x, k| x.* = @intCast(classify(k));
        }
    }
    var wrong: usize = 0;
    var changed: usize = 0;
    for (0..frames) |i| for (pictures[0][i], pictures[1][i], pictures[0][i -| 1]) |a, b, c| {
        wrong += @intFromBool(a != b);
        changed += @intFromBool(a != c);
    };
    report("Ändern neben dem Zeichnen wie nacheinander", wrong == 0 and changed > w * h, "{d} Pixel anders", .{wrong});
}

/// Dieselbe Landschaft als Netz, als Feld und als Feld mit Dreiecken davor: die Bilder müssen gleich
/// sein, nach einer großen Änderung auch sofort und wieder, wenn alles nachgezogen ist
fn field() !void {
    const gpa = std.heap.c_allocator;
    const cells = [3]i32{ 64, 48, 64 };
    const pictures = try gpa.create([4][w * h]u8);
    defer gpa.destroy(pictures);
    var off: [3][4]f64 = @splat(@splat(0));
    var there: f64 = 0;
    for (0..3) |mode| {
        const as_field = @min(mode, 1);
        var kept = std.heap.ArenaAllocator.init(gpa); // Pyrit liest die Abschnitte später noch
        defer kept.deinit();
        var c: ?*p.Context = null;
        ok(p.pyr_create(&.{ .cells = if (mode == 1) .{ 16, 16, 16 } else @bitCast(cells), .width = w, .height = h }, &c));
        ctx = c.?;
        defer p.pyr_destroy(ctx);
        ok(p.pyr_set_sun(ctx, &.{ 0, 1, 0 }, &.{ 0, 0, 0 }));
        const night: [64 * 64][4]f32 = @splat(@splat(0));
        ok(p.pyr_set_environment(ctx, 64, &night));
        for (1..7) |i| ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = .{ @floatFromInt(@intFromBool(i % 3 == 1)), @floatFromInt(@intFromBool(i % 3 == 2)), @floatFromInt(@intFromBool(i % 3 == 0)) }, .emission = 20 }));
        ok(p.pyr_set_material(ctx, 7, &.{ .color = .{ 0.1, 0.1, 0.1 }, .kind = 1 }));
        // 1 bis 6 voll, 7 voll und bunt, 8 löchrig, 9 Platte, 10 Wasser, 11 Platte unter Wasser
        var kinds: [12]u32 = @splat(0);
        var parts: [12]u8 = @splat(1);
        for (kinds[1..], 1..) |*k, i| {
            var v: [4096]u16 = undefined;
            for (&v, 0..) |*m, q| {
                const x = q & 15;
                const y = q >> 4 & 15;
                const z = q >> 8;
                m.* = switch (i) {
                    7 => @intCast(1 + (x / 4 + y / 4 + z / 4) % 6),
                    8 => if ((x * 7 + y * 3 + z * 5) % 11 < 3) @intCast(1 + (x + z) % 6) else 0,
                    9 => if (y < 5) 2 else 0,
                    10 => 7,
                    11 => if (y < 5) 3 else 7,
                    else => @intCast(i),
                };
            }
            ok(p.pyr_create_cell(ctx, &v, k));
        }
        parts[10] = 2;
        parts[11] = 3;
        if (as_field == 0) ok(p.pyr_set_window(ctx, &.{ 0, -16, 0 }));
        if (as_field == 1) { // was die Nummern heißen, erfährt das Feld erst danach
            ok(p.pyr_open_field(ctx, &.{ 0, -16, 0 }, &@bitCast(cells), &@as([11]u32, @splat(0)), 11));
            for (kinds[1..], 1..) |k, i| ok(p.pyr_set_field_cell(ctx, @intCast(i), k));
        }
        for (0..2) |change| {
            const grid = try gpa.alloc(u32, 64 * 48 * 64);
            defer gpa.free(grid);
            const at = struct {
                fn f(x: usize, y: usize, z: usize, dug: bool) u16 {
                    const b = block(@intCast(x), @as(i32, @intCast(y)) - 16, @intCast(z));
                    if (dug and x > 20 and x < 40 and y > 10 and z > 24 and z < 44) return if (x == 30) 8 else 0;
                    if (b == 0) return if (y < 14) (if ((x + z) % 9 == 0) 11 else 10) else 0;
                    return if (b == 1 and (x ^ z) & 3 == 0) 7 else if (b == 2) 8 else if (b == 3 and y > 12) 9 else b;
                }
            }.f;
            for (grid, 0..) |*g, i| g.* = kinds[at(i % 64, i / 64 % 48, i / 64 / 48, change == 1)];
            if (as_field == 0) ok(p.pyr_set_cells(ctx, &.{ 0, -16, 0 }, &cells, grid.ptr)) else {
                for (0..4 * 3 * 4) |q| {
                    const s = [3]u32{ @intCast(q % 4), @intCast(q / 4 % 3), @intCast(q / 12) };
                    var v: p.Section = undefined;
                    for (&v, 0..) |*m, i| m.* = at(s[0] * 16 + (i & 15), s[1] * 16 + (i >> 4 & 15), s[2] * 16 + (i >> 8), change == 1);
                    const room = try kept.allocator().alignedAlloc(u8, .@"8", p.section_bytes);
                    const n = p.pyr_pack_section(&parts, 11, &v, room.ptr);
                    ok(p.pyr_set_sections(ctx, &.{s}, &.{if (n == 0) null else room.ptr}, 1, 0));
                }
            }
            ok(p.pyr_commit(ctx, null));
            const mid = V3{ 32, 0, 32 };
            for (0..mode + 1) |again| {
                if (again == 2) break;
                if (again == 1 and mode == 2) {
                    var done: c_int = 0;
                    while (done == 0) ok(p.pyr_follow(ctx, &@as([3]f32, mid), 20, &done));
                }
                for ([2]p.Camera{ look(mid + V3{ -28, 16, -24 }, mid), look(mid + V3{ 3, 9, 14 }, mid + V3{ 0, -3, 0 }) }, 0..) |cam, k| {
                    var now: [w * h]u8 = undefined;
                    classes(cam, &now);
                    const q = &pictures[change * 2 + k];
                    if (as_field == 0) {
                        q.* = now;
                        continue;
                    }
                    var wrong: usize = 0;
                    var some: usize = 0;
                    for (now, q) |a, b| {
                        wrong += @intFromBool(a != b);
                        some += @intFromBool(b != 0);
                    }
                    off[mode][2 * change + again] = @max(off[mode][2 * change + again], @as(f64, @floatFromInt(wrong)) / (w * h));
                    there = @as(f64, @floatFromInt(some)) / (w * h);
                }
            }
        }
        if (as_field == 1) ok(if (ctx.world.field.?.old.len == 0) 0 else 1);
    }
    report("Feld wie Netz", off[1][0] < 0.003 and there > 0.3, "höchstens {d:.3} % der Pixel verschieden, {d:.0} % belegt", .{ off[1][0] * 100, there * 100 });
    report("Feld nach Änderung", off[1][2] < 0.003, "höchstens {d:.3} % der Pixel verschieden", .{off[1][2] * 100});
    report("Feld mit Dreiecken davor", off[2][1] < 0.003 and off[2][2] < 0.003 and off[2][3] < 0.003, "höchstens {d:.3} %, gleich nach großer Änderung {d:.3} %, später {d:.3} %", .{ off[2][1] * 100, off[2][2] * 100, off[2][3] * 100 });
}

fn clock() f64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(f64, @floatFromInt(t.sec)) * 1e3 + @as(f64, @floatFromInt(t.nsec)) / 1e6;
}
/// Das Feld wandert mit der Kamera, und der Nullpunkt rückt nach: im Bild darf davon nichts zu sehen sein
fn fieldWanders() !void {
    const gpa = std.heap.c_allocator;
    const n = w * h * 3;
    const got = try gpa.alloc(f32, 9 * n);
    defer gpa.free(got);
    const wide = 32; // Abschnitte je Seite
    var took: f64 = 0;
    for (0..3) |mode| { // 2: noch einmal wie 0, so viel ändert allein der Zufall
        var kept = std.heap.ArenaAllocator.init(gpa);
        defer kept.deinit();
        var c: ?*p.Context = null;
        ok(p.pyr_create(&.{ .cells = .{ 128, 32, 128 }, .width = w, .height = h }, &c));
        ctx = c.?;
        defer p.pyr_destroy(ctx);
        ok(p.pyr_set_sun(ctx, &.{ 0.4, 0.8, 0.3 }, &.{ 3, 3, 3 }));
        ok(p.pyr_set_environment(ctx, 64, &@as([64 * 64][4]f32, @splat(@splat(0.5)))));
        var kinds: [3]u32 = undefined;
        for (1..4) |i| {
            ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = .{ 0.9 / @as(f32, @floatFromInt(i)), 0.6, 0.2 * @as(f32, @floatFromInt(i)) }, .kind = if (i == 3) 1 else 0 }));
        }
        for (&kinds, 1..) |*k, i| {
            ok(p.pyr_create_cell(ctx, &@as([4096]u16, @splat(@intCast(i))), k));
        }
        ok(p.pyr_open_field(ctx, &.{ -256, 0, -256 }, &.{ wide * 16, 32, wide * 16 }, &kinds, 3));
        const parts: [4]u8 = .{ 1, 1, 1, 2 };
        // Abschnitt der Welt (x, z) an seine Stelle im Feld; `from`: wo es beginnt
        const put = struct {
            fn f(room: std.mem.Allocator, list: []const u8, x: i32, z: i32, from: i32) !void {
                var v: p.Section = @splat(0);
                for (&v, 0..) |*m, q| {
                    const a: i32 = x * 16 + @as(i32, @intCast(q & 15));
                    const b: i32 = z * 16 + @as(i32, @intCast(q >> 8));
                    const y: i32 = @intCast(q >> 4 & 15);
                    const top = 6 + @as(i32, @intFromFloat(5 * @sin(@as(f32, @floatFromInt(a)) * 0.17) * @cos(@as(f32, @floatFromInt(b)) * 0.13)));
                    m.* = if (y <= top) 1 + @as(u16, @intCast((a ^ b) >> 2 & 1)) else if (y < 5) 3 else 0;
                }
                const to = try room.alignedAlloc(u8, .@"8", p.section_bytes);
                _ = p.pyr_pack_section(list.ptr, 4, &v, to.ptr);
                ok(p.pyr_set_sections(ctx, &.{.{ @intCast(x - from), 0, @intCast(z + 16) }}, &.{to.ptr}, 1, 0));
            }
        }.f;
        for (0..wide * wide) |i| try put(kept.allocator(), &parts, @as(i32, @intCast(i % wide)) - 16, @as(i32, @intCast(i / wide)) - 16, -16);
        ok(p.pyr_commit(ctx, null));
        var zero = [2]f32{ 0, 0 };
        for (0..46) |i| {
            if (mode != 1 and i == 20) { // dieselbe Unruhe, nur ohne zu wandern
                for (0..8 * wide) |k| try put(kept.allocator(), &parts, 8 + @as(i32, @intCast(k % 8)), @as(i32, @intCast(k / 8)) - 16, -16);
                ok(p.pyr_commit(ctx, null));
            }
            if (mode == 1 and i == 20) {
                // hinten fallen 8 Reihen weg, vorn kommen 8 dazu
                for (0..8 * wide) |k| ok(p.pyr_set_sections(ctx, &.{.{ @intCast(k % 8), 0, @intCast(k / 8) }}, &.{null}, 1, 0));
                ok(p.pyr_slide_field(ctx, &.{ -128, 0, -256 }));
                for (0..8 * wide) |k| try put(kept.allocator(), &parts, 16 + @as(i32, @intCast(k % 8)), @as(i32, @intCast(k / 8)) - 16, -8);
                ok(p.pyr_commit(ctx, null));
            }
            if (mode == 1 and i == 30) {
                const start = clock();
                ok(p.pyr_move_origin(ctx, &.{ 1024, 0, -3072 }));
                took = clock() - start;
                zero = .{ 1024, -3072 };
            }
            if (mode == 1 and i == 40) {
                ok(p.pyr_move_origin(ctx, &.{ -2048, 0, 1024 }));
                zero = .{ -1024, -2048 };
            }
            const x = 20 + 0.2 * @as(f32, @floatFromInt(i));
            const cam = look(.{ x - zero[0], 20, 3 - zero[1] }, .{ x + 3 - zero[0], 9, 8 - zero[1] });
            var done: c_int = 0;
            while (done == 0) ok(p.pyr_follow(ctx, &cam.eye, 20, &done));
            ok(p.pyr_render(ctx, &cam, &.{ .glow = 0, .time = 3 }, null));
            const shot: usize = switch (i) {
                29 => 0,
                30 => 1,
                41 => 2,
                else => continue,
            };
            ok(p.pyr_read_light(ctx, 0, got[(3 * mode + shot) * n ..].ptr, n));
        }
    }
    var off: [6]f64 = @splat(0);
    for (&off, 0..) |*o, shot| {
        var sum: f64 = 0;
        for (got[shot % 3 * n ..][0..n], got[(3 + shot) * n ..][0..n]) |a, b| {
            o.* += @abs(a - b);
            sum += a;
        }
        o.* /= sum;
    }
    // Mit dem Nullpunkt runden Koordinaten anders: auf Wänden kippt dann hier und da eine Zelle des Lichtcaches
    const fine = off[0] < 1.15 * off[3] + 0.002 and @max(off[1], off[2]) < 0.02;
    report("Feld wandert, Nullpunkt rückt", fine, "{d:.2}, {d:.2}, {d:.2} % verschieden, ohne {d:.2}, {d:.2}, {d:.2} %, {d:.1} ms", .{ 100 * off[0], 100 * off[1], 100 * off[2], 100 * off[3], 100 * off[4], 100 * off[5], took });
}

/// Schräges und Rundes im Feld: dasselbe Bild wie aus Dreiecken, ohne Stufen
fn fieldShapes() !void {
    const gpa = std.heap.c_allocator;
    const pictures = try gpa.create([2][w * h][4]u8);
    defer gpa.destroy(pictures);
    for (pictures, 0..) |*out, mode| {
        var c: ?*p.Context = null;
        ok(p.pyr_create(&.{ .cells = .{ 64, 32, 64 }, .width = w, .height = h }, &c));
        ctx = c.?;
        defer p.pyr_destroy(ctx);
        ok(p.pyr_set_sun(ctx, &.{ 0.4, 0.8, 0.3 }, &.{ 3, 3, 3 }));
        ok(p.pyr_set_environment(ctx, 64, &@as([64 * 64][4]f32, @splat(@splat(0.5)))));
        ok(p.pyr_set_material(ctx, 1, &.{ .color = .{ 0.7, 0.7, 0.7 } }));
        ok(p.pyr_set_material(ctx, 2, &.{ .color = .{ 0.9, 0.2, 0.1 } }));
        var kinds: [3]u32 = undefined;
        ok(p.pyr_create_cell(ctx, &@as([4096]u16, @splat(1)), &kinds[0]));
        var soup: std.ArrayList([3]f32) = .empty;
        defer soup.deinit(gpa);
        var normal: std.ArrayList([3]f32) = .empty;
        defer normal.deinit(gpa);
        try sphere(&normal, null);
        try sphere(&soup, &.{ 0.45, 0, 0, 0.5, 0, 0.45, 0, 0.5, 0, 0, 0.45, 0.5 });
        const mats: [1600]u16 = @splat(2);
        ok(p.pyr_create_shape(ctx, soup.items.ptr, @intCast(soup.items.len), null, normal.items.ptr, @intCast(soup.items.len / 3), &mats, null, &kinds[1]));
        // eine Rampe von Kante zu Kante: Nachbarn müssen ohne Naht anschließen
        const ramp = [8][3]f32{ .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 1, 0.93, 1 }, .{ 0, 0.93, 1 }, .{ 0, 0, 1 }, .{ 1, 0, 1 }, .{ 0, 0, 0 }, .{ 1, 0, 0 } };
        const order = [_]u32{ 0, 2, 1, 0, 3, 2, 3, 4, 5, 3, 5, 2, 0, 4, 3, 1, 2, 5 };
        ok(p.pyr_create_shape(ctx, &ramp, 8, &order, null, 6, mats[0..6], null, &kinds[2]));
        var grid: [64 * 32 * 64]u32 = @splat(0);
        for (0..64) |z| for (0..64) |x| {
            grid[x + 64 * 32 * z] = kinds[0];
            grid[x + 64 * (1 + 32 * z)] = if (z % 8 == 5) kinds[2] else if (x % 3 == 1 and z % 4 == 1) kinds[1] else 0;
        };
        if (mode == 0) ok(p.pyr_set_cells(ctx, &.{ 0, 0, 0 }, &.{ 64, 32, 64 }, &grid)) else {
            ok(p.pyr_open_field(ctx, &.{ 0, 0, 0 }, &.{ 64, 32, 64 }, &kinds, 3));
            const parts: [4]u8 = .{ 0, 1, 1, 1 };
            var section: p.Section = undefined;
            var room: [p.section_bytes]u8 align(8) = undefined;
            for (0..16) |i| {
                for (&section, 0..) |*m, q| {
                    const g = grid[i % 4 * 16 + (q & 15) + 64 * ((q >> 4 & 15) + 32 * (i / 4 * 16 + (q >> 8)))];
                    m.* = if (g == 0) 0 else for (kinds, 1..) |k, n| {
                        if (k == g) break @intCast(n);
                    } else unreachable;
                }
                const n = p.pyr_pack_section(&parts, 4, &section, &room);
                ok(p.pyr_set_sections(ctx, &.{.{ @intCast(i % 4), 0, @intCast(i / 4) }}, &.{if (n == 0) null else &room}, 1, 0));
            }
        }
        ok(p.pyr_commit(ctx, null));
        const cam = look(.{ 20, 4.5, 12 }, .{ 24, 1, 24 });
        for (0..24) |_| ok(p.pyr_render(ctx, &cam, &.{ .flags = 0, .glow = 0 }, null));
        ok(p.pyr_read_image(ctx, @ptrCast(&img), @sizeOf(@TypeOf(img))));
        @memcpy(std.mem.asBytes(out), std.mem.asBytes(&img)[0..@sizeOf(@TypeOf(out.*))]);
    }
    var off: usize = 0;
    var sum: usize = 0;
    for (&pictures[0], &pictures[1]) |a, b| {
        var d: usize = 0;
        for (a[0..3], b[0..3]) |x, y| d = @max(d, @abs(@as(i32, x) - y));
        sum += d;
        off += @intFromBool(d > 24);
    }
    if (std.c.getenv("BILDER")) |_| {
        const file = std.c.fopen("/tmp/claude-1000/feldform.rgba", "w") orelse return;
        defer _ = std.c.fclose(file);
        _ = std.c.fwrite(@ptrCast(pictures), 1, @sizeOf(@TypeOf(pictures.*)), file);
    }
    report("Schräges und Rundes im Feld wie als Dreiecke", off * 200 < w * h and sum < 3 * w * h, "{d} von {d} Pixeln anders, im Mittel {d:.2}", .{ off, w * h, @as(f32, @floatFromInt(sum)) / (w * h) });
}

/// Flug über ein Feld, die Dreiecke wandern mit und immer wieder ändert sich etwas, alles neben dem
/// Zeichnen: jedes Bild muss aussehen wie das Feld allein
fn travel() !void {
    const gpa = std.heap.c_allocator;
    const long = 24; // Abschnitte
    const frames = 200;
    const pictures = try gpa.create([2][frames][w * h]u8);
    defer gpa.destroy(pictures);
    for (pictures, 0..) |*out, mode| {
        var kept = std.heap.ArenaAllocator.init(gpa);
        defer kept.deinit();
        var c: ?*p.Context = null;
        ok(p.pyr_create(&.{ .cells = if (mode == 0) .{ 16, 16, 16 } else .{ 128, 48, 64 }, .width = w, .height = h }, &c));
        ctx = c.?;
        defer p.pyr_destroy(ctx);
        ok(p.pyr_set_sun(ctx, &.{ 0, 1, 0 }, &.{ 0, 0, 0 }));
        ok(p.pyr_set_environment(ctx, 64, &@as([64 * 64][4]f32, @splat(@splat(0)))));
        var kinds: [9]u32 = @splat(0);
        for (kinds[1..], 1..) |*k, i| {
            if (i < 7) ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = .{ @floatFromInt(@intFromBool(i % 3 == 1)), @floatFromInt(@intFromBool(i % 3 == 2)), @floatFromInt(@intFromBool(i % 3 == 0)) }, .emission = 20 }));
            var v: [4096]u16 = undefined;
            for (&v, 0..) |*m, q| m.* = switch (i) {
                7 => @intCast(1 + ((q & 15) / 4 + (q >> 8) / 4) % 6),
                8 => if ((q >> 4 & 15) < 5 or (q & 15) / 3 == (q >> 8) / 3) 2 else 0,
                else => @intCast(i),
            };
            ok(p.pyr_create_cell(ctx, &v, k));
        }
        const parts: [9]u8 = @splat(1);
        ok(p.pyr_open_field(ctx, &.{ 0, -16, 0 }, &.{ long * 16, 48, 64 }, kinds[1..], 8));
        const sections = try gpa.alloc(p.Section, long * 12);
        defer gpa.free(sections);
        const put = struct {
            fn f(room: std.mem.Allocator, all: []p.Section, i: usize) !void {
                const s = [3]u32{ @intCast(i / 12), @intCast(i % 3), @intCast(i / 3 % 4) };
                const to = try room.alignedAlloc(u8, .@"8", p.section_bytes);
                const n = p.pyr_pack_section(&parts, 8, &all[i], to.ptr);
                ok(p.pyr_set_sections(ctx, &.{s}, &.{if (n == 0) null else to.ptr}, 1, 0));
            }
        }.f;
        for (sections, 0..) |*v, i| {
            for (v, 0..) |*m, q| {
                const x: i32 = @intCast(i / 12 * 16 + (q & 15));
                const z: i32 = @intCast(i / 3 % 4 * 16 + (q >> 8));
                const y = @as(i32, @intCast(i % 3 * 16 + (q >> 4 & 15))) - 16;
                const b = block(x, y, z);
                m.* = if (b != 0 and block(x, y + 1, z) == 0) 5 + b % 4 else b;
            }
            try put(kept.allocator(), sections, i);
        }
        ok(p.pyr_commit(ctx, null));
        var prng = std.Random.DefaultPrng.init(4);
        const r = prng.random();
        for (out, 0..) |*picture, i| {
            const x = 40 + @as(f32, @floatFromInt(i)) * 1.5;
            const cam = look(.{ x, 16, 32 }, .{ x + 20, 0, 32 + 14 * @sin(x * 0.05) });
            ok(p.pyr_begin_render(ctx, &cam, &.{ .flags = 6, .glow = 0 }));
            if (i % 3 == 0) {
                const at = @as(usize, @intFromFloat(x + 14 + r.float(f32) * 20)) / 16 * 12 + r.uintLessThan(usize, 12);
                for (&sections[at], 0..) |*m, q| if ((q ^ q >> 4) & 15 < 5) {
                    m.* = if (i % 2 == 0 or m.* == 0) 0 else 7;
                };
                try put(kept.allocator(), sections, at);
                ok(p.pyr_commit(ctx, null));
            }
            if (mode == 1) ok(p.pyr_follow(ctx, &cam.eye, 0.4, null));
            ok(p.pyr_finish_render(ctx, null));
            ok(p.pyr_read_image(ctx, @ptrCast(&img), @sizeOf(@TypeOf(img))));
            for (picture, 0..) |*q, k| q.* = @intCast(classify(k));
        }
    }
    var worst: usize = 0;
    for (0..frames) |i| {
        var wrong: usize = 0;
        for (pictures[0][i], pictures[1][i]) |a, b| wrong += @intFromBool(a != b);
        worst = @max(worst, wrong);
    }
    report("Flug mit Änderungen neben dem Zeichnen", worst < w * h * 3 / 1000, "höchstens {d:.3} % der Pixel verschieden", .{@as(f64, @floatFromInt(worst)) * 100 / (w * h)});
}

/// Wandernder Ausschnitt und Fernabschnitte
/// Der Baum der Zellen wird aufgeräumt, während das Bild ihn noch liest: tief unten ändert sich dauernd alles,
/// zu sehen ist davon nichts.
fn tidying() !void {
    const gpa = std.heap.c_allocator;
    const tall = 16; // Abschnitte
    var kept = std.heap.ArenaAllocator.init(gpa);
    defer kept.deinit();
    var c: ?*p.Context = null;
    ok(p.pyr_create(&.{ .cells = .{ 128, tall * 16, 128 }, .width = w, .height = h }, &c));
    ctx = c.?;
    defer p.pyr_destroy(ctx);
    ok(p.pyr_set_sun(ctx, &.{ 0, 1, 0 }, &.{ 0, 0, 0 }));
    ok(p.pyr_set_environment(ctx, 64, &@as([64 * 64][4]f32, @splat(@splat(0)))));
    var kinds: [9]u32 = @splat(0);
    for (kinds[1..], 1..) |*k, i| {
        if (i < 7) ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = .{ @floatFromInt(@intFromBool(i % 3 == 1)), @floatFromInt(@intFromBool(i % 3 == 2)), @floatFromInt(@intFromBool(i % 3 == 0)) }, .emission = 1 }));
        var v: [4096]u16 = undefined;
        for (&v, 0..) |*m, q| m.* = switch (i) {
            7 => @intCast(1 + ((q & 15) / 4 + (q >> 8) / 4) % 6),
            8 => if ((q >> 4 & 15) < 5 or (q & 15) / 3 == (q >> 8) / 3) @intCast(1 + (q & 15) % 6) else 0,
            else => @intCast(i),
        };
        ok(p.pyr_create_cell(ctx, &v, k));
    }
    const parts: [9]u8 = @splat(1);
    ok(p.pyr_open_field(ctx, &.{ 0, 0, 0 }, &.{ 128, tall * 16, 128 }, kinds[1..], 8));
    var prng = std.Random.DefaultPrng.init(9);
    const r = prng.random();
    const put = struct {
        fn f(room: std.mem.Allocator, random: std.Random, s: [3]u32) !void {
            var v: p.Section = undefined;
            for (&v, 0..) |*m, q| m.* = if (s[1] < tall - 1) random.intRangeAtMost(u16, 1, 7) else if (q >> 4 & 15 > 8) 0 else if (q >> 4 & 15 == 8) (if ((q ^ q >> 8) & 3 == 0) 8 else 0) else 7;
            const to = try room.alignedAlloc(u8, .@"8", p.section_bytes);
            const n = p.pyr_pack_section(&parts, 8, &v, to.ptr);
            ok(p.pyr_set_sections(ctx, &.{s}, &.{if (n == 0) null else to.ptr}, 1, 0));
        }
    }.f;
    for (0..8) |x| for (0..tall) |y| for (0..8) |z| try put(kept.allocator(), r, .{ @intCast(x), @intCast(y), @intCast(z) });
    ok(p.pyr_commit(ctx, null));
    const cam = look(.{ 64, tall * 16 + 6, 20 }, .{ 64, tall * 16 - 8, 60 });
    const first = try gpa.create([w * h]u8);
    defer gpa.destroy(first);
    var worst: usize = 0;
    for (0..500) |i| {
        ok(p.pyr_begin_render(ctx, &cam, &.{ .flags = 6, .glow = 0 }));
        if (i > 20) {
            ok(p.pyr_commit(ctx, null));
            for (0..60) |_| try put(kept.allocator(), r, .{ r.uintLessThan(u32, 8), r.uintLessThan(u32, tall - 2), r.uintLessThan(u32, 8) });
        }
        ok(p.pyr_follow(ctx, &cam.eye, 0.4, null));
        ok(p.pyr_finish_render(ctx, null));
        ok(p.pyr_read_image(ctx, @ptrCast(&img), @sizeOf(@TypeOf(img))));
        var wrong: usize = 0;
        for (first, 0..) |*q, k| {
            const now: u8 = @intCast(classify(k));
            if (i == 20) q.* = now else wrong += @intFromBool(q.* != now);
        }
        if (i > 20) worst = @max(worst, wrong);
    }
    report("Aufräumen neben dem Zeichnen", worst < w * h / 1000, "höchstens {d:.3} % der Pixel verschieden", .{@as(f64, @floatFromInt(worst)) * 100 / (w * h)});
}
fn window() !void {
    ok(p.pyr_set_sun(ctx, &.{ 0, 1, 0 }, &.{ 0, 0, 0 }));
    const night: [64 * 64][4]f32 = @splat(@splat(0));
    ok(p.pyr_set_environment(ctx, 64, &night));
    for (1..7) |i| ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = .{ @floatFromInt(@intFromBool(i % 3 == 1)), @floatFromInt(@intFromBool(i % 3 == 2)), @floatFromInt(@intFromBool(i % 3 == 0)) }, .emission = 20 }));
    var kinds: [7]u32 = @splat(0);
    for (kinds[1..], 1..) |*k, i| {
        const v: [4096]u16 = @splat(@intCast(i));
        ok(p.pyr_create_cell(ctx, &v, k));
    }
    // erst ganz füllen, dann in Schritten wandern, auch über die Naht des Rings
    var at = [3]i32{ 0, -16, 0 };
    ok(p.pyr_set_window(ctx, &at));
    try fill(&kinds, at, .{ at[0] + land[0], at[1] + land[1], at[2] + land[2] });
    ok(p.pyr_commit(ctx, null));
    var worst: f64 = 0;
    var early: u32 = 0; // Pixel, die sich vor dem Umschalten ändern
    var slices: u32 = 0;
    var sweeps: u32 = 0;
    for ([_][3]i32{ .{ -32, -16, 0 }, .{ -48, -16, 0 }, .{ -48, -32, 32 }, .{ -2064, -32, -1040 }, .{ -2032, -16, -1072 }, .{ -2032, -16, -1024 } }) |to| {
        const old = V3{ @floatFromInt(at[0] + 48), 0, @floatFromInt(at[2] + 40) };
        const cam = look(old + V3{ 0, 14, 0 }, old + V3{ 30, 0, 20 });
        var was: [w * h]u8 = undefined;
        classes(cam, &was);
        ok(p.pyr_set_window(ctx, &to));
        var lo = to;
        var hi: [3]i32 = undefined;
        for (&hi, to, land) |*a, b, n| a.* = b + @as(i32, @intCast(n));
        for (0..3) |a| { // je Achse die neue Scheibe
            const n: i32 = @intCast(land[a]);
            var from = lo;
            var until = hi;
            if (to[a] >= at[a] + n or to[a] + n <= at[a]) {} else if (to[a] > at[a]) {
                from[a] = at[a] + n;
                hi[a] = from[a];
            } else {
                until[a] = at[a];
                lo[a] = until[a];
            }
            try fill(&kinds, from, until);
        }
        at = to;
        // in Scheiben, mit Aufräumen nebenher; bis zum Schluss bleibt die alte Szene
        ctx.world.dag_limit = ctx.world.dag.words.items.len;
        while (true) {
            var st: p.CommitStats = undefined;
            ok(p.pyr_commit_within(ctx, 0.3, 0, &st));
            slices += 1;
            if (st.waiting == 0) break;
            sweeps += @intFromBool(ctx.world.sweeper != null);
            var is: [w * h]u8 = undefined;
            classes(cam, &is);
            for (was, is) |a, b| early += @intFromBool(a != b);
        }
        const mid = V3{ @floatFromInt(to[0] + 48), 0, @floatFromInt(to[2] + 40) };
        worst = @max(worst, mismatch(look(mid + V3{ 0, 14, 0 }, mid + V3{ 30, 0, 20 })));
        for (0..500) |i| {
            const q = [3]i32{ to[0] + @as(i32, @intCast(i * 7 % land[0])), to[1] + @as(i32, @intCast(i * 5 % land[1])), to[2] + @as(i32, @intCast(i * 11 % land[2])) };
            var m: u32 = 0;
            ok(p.pyr_get_voxel(ctx, q[0] * 16 + 3, q[1] * 16 + 9, q[2] * 16 + 14, &m));
            if (m != block(q[0], q[1], q[2])) worst = 1;
        }
    }
    report("Ausschnitt wandert", worst < 0.002, "höchstens {d:.3} % der Pixel falsch", .{worst * 100});

    report("Übernehmen in Scheiben", early == 0 and slices > 6 and sweeps > 0, "{d} Scheiben, {d} mit Aufräumen, {d} Pixel zu früh", .{ slices, sweeps, early });

    // dieselbe Landschaft als Fernabschnitte, in Stufe 0 und doppelt so groß in Stufe 1
    const mid = V3{ @floatFromInt(at[0] + 48), 0, @floatFromInt(at[2] + 40) };
    const eye = mid + V3{ 0, 14, 0 };
    const to = mid + V3{ 30, 0, 20 };
    var want: [w * h]u8 = undefined;
    classes(look(eye, to), &want);
    ok(p.pyr_set_window(ctx, &.{ 4096, 0, 4096 }));
    for (0..2) |l| {
        const level: u5 = @intCast(l);
        for (0..5) |c| for (0..3) |b| for (0..6) |a| {
            const s = [3]i32{ (at[0] >> 4) + @as(i32, @intCast(a)), (at[1] >> 4) + @as(i32, @intCast(b)), (at[2] >> 4) + @as(i32, @intCast(c)) };
            var grid: [18 * 18 * 18]u16 = undefined;
            for (&grid, 0..) |*g, i| {
                const q = [3]i32{ s[0] * 16 - 1 + @as(i32, @intCast(i % 18)), s[1] * 16 - 1 + @as(i32, @intCast(i / 18 % 18)), s[2] * 16 - 1 + @as(i32, @intCast(i / 324)) };
                const inner = for (q, at, land) |x, o, n| {
                    if (x < o or x >= o + @as(i32, @intCast(n))) break false;
                } else true;
                g.* = if (inner) block(q[0], q[1], q[2]) else 0;
            }
            var far: ?*p.Distant = null;
            ok(p.pyr_make_distant(ctx, &.{ 16, 16, 16 }, &grid, &.{ 1, 1 }, &far));
            ok(p.pyr_set_distant(ctx, level, &.{ s[0] * 16, s[1] * 16, s[2] * 16 }, far));
        };
        ok(p.pyr_commit(ctx, null));
        const k: V3 = @splat(@floatFromInt(@as(u32, 1) << level));
        var got: [w * h]u8 = undefined;
        classes(look(eye * k, to * k), &got);
        var wrong: u32 = 0;
        for (want, got) |x, y| wrong += @intFromBool(x != y);
        report("Fernabschnitte", wrong < 130, "Stufe {d}: {d} von {d} Pixeln falsch", .{ l, wrong, w * h });
        for (0..5) |c| for (0..3) |b| for (0..6) |a|
            ok(p.pyr_set_distant(ctx, level, &.{ (at[0] & ~@as(i32, 15)) + @as(i32, @intCast(16 * a)), (at[1] & ~@as(i32, 15)) + @as(i32, @intCast(16 * b)), (at[2] & ~@as(i32, 15)) + @as(i32, @intCast(16 * c)) }, null));
    }
    var st: p.CommitStats = undefined;
    ok(p.pyr_commit(ctx, &st));
    report("Ferne geleert", st.instances == 0 and st.triangles == 0 and st.gpu_bytes == 0, "{d} Instanzen, {d} Dreiecke, {d} Bytes", .{ st.instances, st.triangles, st.gpu_bytes });
}

fn voxels() !void {
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    for (1..256) |i| {
        var color: [3]f32 = @splat(0);
        color[(i - 1) % 3] = 1;
        ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = color, .emission = 2 }));
    }
    ok(p.pyr_set_sun(ctx, &.{ 0, 1, 0 }, &.{ 0, 0, 0 }));
    const night: [64 * 64][4]f32 = @splat(@splat(0));
    ok(p.pyr_set_environment(ctx, 64, &night));
    ok(p.pyr_commit(ctx, null));
    const center = V3{ 40, 24, 36 };
    report("leere Welt", mismatch(look(.{ -20, 30, -20 }, center)) == 0, "", .{});

    var kinds: [12]u32 = undefined;
    kinds[0] = 0;
    for (kinds[1..], 1..) |*k, i| {
        var v: [4096]u16 = undefined;
        for (&v, 0..) |*x, j| {
            const a = [3]f32{ @floatFromInt(j & 15), @floatFromInt(j >> 4 & 15), @floatFromInt(j >> 8) };
            const d = (a[0] - 7.5) * (a[0] - 7.5) + (a[1] - 7.5) * (a[1] - 7.5) + (a[2] - 7.5) * (a[2] - 7.5);
            const m: u16 = @intCast(1 + (j / 5 + i) % 7);
            x.* = if (i < 5 or d < @as(f32, @floatFromInt(i * i))) m else 0;
        }
        ok(p.pyr_create_cell(ctx, &v, k));
    }
    // Hügel aus vollen und teilweisen Zellen
    const cells = try std.heap.c_allocator.alloc(u32, size[0] * size[1] * size[2]);
    defer std.heap.c_allocator.free(cells);
    for (cells, 0..) |*x, i| {
        const a: f32 = @floatFromInt(i % size[0]);
        const b: f32 = @floatFromInt(i / size[0] % size[1]);
        const d: f32 = @floatFromInt(i / (size[0] * size[1]));
        const top = 14 + 6 * @sin(a / 9) * @cos(d / 7);
        x.* = if (b < top) kinds[1 + r.uintLessThan(usize, 4)] else if (b < top + 3 and r.int(u8) < 60) kinds[5 + r.uintLessThan(usize, 7)] else 0;
    }
    ok(p.pyr_set_cells(ctx, &.{ 0, 0, 0 }, &.{ size[0], size[1], size[2] }, cells.ptr));
    var st: p.CommitStats = undefined;
    ok(p.pyr_commit(ctx, &st));
    var worst: f64 = 0;
    for ([_]V3{ .{ -9, 40, -12 }, .{ 40, 26, 36 }, .{ 95, 33, 80 }, .{ 20.3, 47, 60.1 } }) |e| worst = @max(worst, mismatch(look(e, .{ 41, 15, 35 })));
    report("Voxelwelt gegen CPU-Strahlen", worst < 0.004, "{d:.3} % abweichend, {d} Dreiecke, {d} Instanzen, {d:.1} ms", .{ worst * 100, st.triangles, st.instances, st.ms });

    // Änderungen aller Art; ab der Hälfte räumt jeder Commit den DAG auf
    worst = 0;
    var list: std.ArrayList(p.Voxel) = .empty;
    defer list.deinit(std.heap.c_allocator);
    var ms: f32 = 0;
    var peak: u64 = 0;
    var end: u64 = 0;
    for (0..40) |round| {
        if (round >= 20) ctx.world.dag_limit = 0;
        list.clearRetainingCapacity();
        const q = [3]i32{ r.intRangeLessThan(i32, 60, 80 * 16 - 60), r.intRangeLessThan(i32, 100, 380), r.intRangeLessThan(i32, 60, 72 * 16 - 60) };
        const m: u32 = if (round % 3 == 0) 0 else 1 + r.uintLessThan(u32, 255);
        const rad: i32 = 5 + @as(i32, @intCast(round % 5)) * 11;
        var z: i32 = -rad;
        while (z <= rad) : (z += 1) {
            var y: i32 = -rad;
            while (y <= rad) : (y += 1) {
                var x: i32 = -rad;
                while (x <= rad) : (x += 1) if (x * x + y * y + z * z <= rad * rad) try list.append(std.heap.c_allocator, .{ .x = q[0] + x, .y = q[1] + y, .z = q[2] + z, .material = m });
            }
        }
        ok(p.pyr_set_voxels(ctx, list.items.ptr, list.items.len));
        const at = [3]i32{ r.intRangeLessThan(i32, 0, 77), r.intRangeLessThan(i32, 5, 30), r.intRangeLessThan(i32, 0, 70) };
        var box: [3 * 2 * 2]u32 = undefined;
        for (&box) |*b| b.* = kinds[r.uintLessThan(usize, kinds.len)];
        ok(p.pyr_set_cells(ctx, &at, &.{ 3, 2, 2 }, &box));
        ok(p.pyr_commit(ctx, &st));
        ms = @max(ms, st.ms);
        const eye = V3{ @floatFromInt(@divFloor(q[0], 16) + 9), 40, @floatFromInt(@divFloor(q[2], 16) - 8) };
        worst = @max(worst, mismatch(look(eye, .{ @floatFromInt(@divFloor(q[0], 16)), @floatFromInt(@divFloor(q[1], 16)), @floatFromInt(@divFloor(q[2], 16)) })));
    }
    report("80 Änderungen gegen CPU-Strahlen", worst < 0.006, "höchstens {d:.3} % abweichend, Commit höchstens {d:.1} ms", .{ worst * 100, ms });
    // viele Änderungen desselben Orts hinterlassen Abfall, der wieder verschwinden muss
    ctx.world.dag_limit = 1 << 30;
    for (0..400) |i| ok(p.pyr_set_voxels(ctx, &.{.{ .x = 640, .y = 200, .z = @intCast(500 + i % 64), .material = @intCast(1 + i % 250) }}, 1));
    ok(p.pyr_commit(ctx, &st));
    peak = st.dag_bytes;
    ctx.world.dag_limit = 0;
    ok(p.pyr_commit(ctx, &st));
    end = st.dag_bytes;
    report("Aufräumen", end < peak, "DAG {d} -> {d} KB", .{ peak >> 10, end >> 10 });

    // Speichermangel an jeder möglichen Stelle: klarer Fehler, kein kaputter Zustand
    var failures: u32 = 0;
    var good = true;
    worst = 0;
    const cam = look(.{ 5, 45, 5 }, center);
    for (0..60) |i| {
        const b = [3]i32{ @intCast(10 + i % 7 * 8), 12, @intCast(20 + i % 5 * 9) };
        var box: [6 * 6 * 6]u32 = undefined;
        for (&box) |*x| x.* = kinds[r.uintLessThan(usize, kinds.len)];
        ok(p.pyr_set_cells(ctx, &b, &.{ 6, 6, 6 }, &box));
        if (i % 2 == 0) ctx.world.instances_gpu.capacity = 1; // Neubelegung erzwingen
        if (i % 3 == 0) ctx.world.dag_gpu.capacity = 1;
        ctx.g.fail_in = @intCast(i % 9);
        const e = p.pyr_commit(ctx, null);
        ctx.g.fail_in = null;
        if (e != 0) {
            failures += 1;
            good = good and e == 4 and p.pyr_render(ctx, &cam, null, null) == 2;
            ok(p.pyr_commit(ctx, null));
        }
        worst = @max(worst, mismatch(cam));
    }
    report("Speichermangel übersteht der Zustand", good and failures > 5 and worst < 0.004, "{d} von 60 Commits abgebrochen, danach höchstens {d:.3} % abweichend", .{ failures, worst * 100 });
    // ungespeicherte Änderungen dürfen das Bild nicht stören
    ok(p.pyr_set_cells(ctx, &.{ 0, 0, 0 }, &.{ 6, 6, 6 }, &(@as([216]u32, @splat(kinds[1])))));
    ok(p.pyr_set_voxels(ctx, &.{.{ .x = 1, .y = 1, .z = 1, .material = 0 }}, 1));
    _ = p.pyr_render(ctx, &cam, null, null);

    // alles löschen: nichts darf übrig bleiben
    @memset(cells, 0);
    ok(p.pyr_set_cells(ctx, &.{ 0, 0, 0 }, &.{ size[0], size[1], size[2] }, cells.ptr));
    ok(p.pyr_commit(ctx, &st));
    report("Welt geleert", mismatch(look(.{ -20, 30, -20 }, center)) == 0 and st.instances == 0 and st.triangles == 0 and st.gpu_bytes == 0, "{d} Instanzen, {d} Dreiecke, {d} Bytes", .{ st.instances, st.triangles, st.gpu_bytes });
    report("Grenzen", p.pyr_set_voxels(ctx, &.{.{ .x = -1, .y = 0, .z = 0, .material = 1 }}, 1) == 2 and p.pyr_remove_instance(ctx, 5) == 2, "\"{s}\"", .{p.pyr_error()});
}

/// Ein leuchtender Block, je Seite in vier Felder geteilt: liegt jedes Feld, wo es soll?
fn textures() void {
    ok(p.pyr_set_sun(ctx, &.{ 0, 1, 0 }, &.{ 0, 0, 0 }));
    ok(p.pyr_set_material(ctx, 1, &.{ .color = .{ 1, 1, 1 }, .emission = 2 }));
    // Klasse je Feld (oben links, oben rechts, unten links, unten rechts) für Seiten, oben, unten
    const want = [3][4]u32{ .{ 1, 2, 3, 1 }, .{ 2, 3, 3, 1 }, .{ 3, 1, 2, 2 } };
    const n = 64;
    var pixels: [n * n][4]u8 = undefined;
    for (want, 0..) |fields, k| {
        for (&pixels, 0..) |*q, i| {
            q.* = .{ 0, 0, 0, 255 };
            q[fields[i % n / (n / 2) + 2 * (i / n / (n / 2))] - 1] = 255;
        }
        ok(p.pyr_set_texture(ctx, 1, @as(u32, 1) << @intCast(k), n, &pixels, null));
    }
    std.debug.assert(p.pyr_set_texture(ctx, 1, 8, n, &pixels, null) == 2);
    std.debug.assert(p.pyr_set_texture(ctx, 1, 1, 48, &pixels, null) == 2);
    var cell: u32 = 0;
    const v: [4096]u16 = @splat(1);
    ok(p.pyr_create_cell(ctx, &v, &cell));
    ok(p.pyr_set_cells(ctx, &.{ 16, 16, 16 }, &.{ 1, 1, 1 }, &.{cell}));
    ok(p.pyr_commit(ctx, null));
    var seen: usize = 0;
    var wrong: usize = 0;
    for ([_]V3{ .{ 1.6, 1.4, 1.2 }, .{ -1.5, -1.3, -1.1 }, .{ -1.2, 1.5, 1.4 }, .{ 1.3, -1.6, -1.4 } }) |from| {
        const cam = look(V3{ 16.5, 16.5, 16.5 } + from, .{ 16.5, 16.5, 16.5 });
        for (0..4) |_| ok(p.pyr_render(ctx, &cam, &.{ .flags = 6, .glow = 0 }, null));
        ok(p.pyr_read_image(ctx, @ptrCast(&img), @sizeOf(@TypeOf(img))));
        const f = norm(cam.forward);
        const right = norm(cross(f, cam.up));
        const up = cross(right, f);
        const t = @tan(cam.fov_y / 2);
        for (0..h) |y| for (0..w) |x| {
            const a = ((@as(f32, @floatFromInt(x)) + 0.5) / w * 2 - 1) * t * w / h;
            const b = (1 - (@as(f32, @floatFromInt(y)) + 0.5) / h * 2) * t;
            const d: V3 = f + right * @as(V3, @splat(a)) + up * @as(V3, @splat(b));
            const e: V3 = cam.eye;
            const near: [3]f32 = (@select(f32, d > @as(V3, @splat(0)), @as(V3, @splat(16)), @as(V3, @splat(17))) - e) / d;
            const axis = std.mem.indexOfMax(f32, &near);
            const at: [3]f32 = e + d * @as(V3, @splat(near[axis])) - @as(V3, @splat(16));
            const face: usize = if (axis != 1) 0 else if (d[1] < 0) 1 else 2;
            const tu = if (axis == 0) at[2] else at[0];
            const tv = if (axis == 1) at[2] else 1 - at[1];
            // Ränder und Mittellinien auslassen: dort mischen sich die Farben
            if (@abs(@abs(tu - 0.5) - 0.25) > 0.18 or @abs(@abs(tv - 0.5) - 0.25) > 0.18) continue;
            seen += 1;
            wrong += @intFromBool(classify(y * w + x) != want[face][@as(usize, @intFromBool(tu > 0.5)) + 2 * @as(usize, @intFromBool(tv > 0.5))]);
        };
    }
    report("Texturen auf allen sechs Seiten", wrong == 0 and seen > 10000, "{d} von {d} Pixeln falsch", .{ wrong, seen });
}

fn dot(a: V3, b: V3) f32 {
    return @reduce(.Add, a * b);
}

fn sphere(list: *std.ArrayList([3]f32), t: ?*const [12]f32) !void {
    const nu = 40;
    const nv = 20;
    for (0..nv) |j| for (0..nu) |i| {
        var q: [4][3]f32 = undefined;
        for (&q, [4][2]usize{ .{ 0, 0 }, .{ 1, 0 }, .{ 1, 1 }, .{ 0, 1 } }) |*o, k| {
            const a = @as(f32, @floatFromInt(i + k[0])) / nu * std.math.tau;
            const b = @as(f32, @floatFromInt(j + k[1])) / nv * std.math.pi;
            const s = [3]f32{ @sin(b) * @cos(a), @cos(b), @sin(b) * @sin(a) };
            o.* = s;
            if (t) |m| for (0..3) |c| {
                o[c] = m[c * 4] * s[0] + m[c * 4 + 1] * s[1] + m[c * 4 + 2] * s[2] + m[c * 4 + 3];
            };
        }
        for ([6]usize{ 0, 1, 2, 0, 2, 3 }) |k| try list.append(std.heap.c_allocator, q[k]);
    };
}

/// Formzellen müssen aussehen wie freie Netze am selben Ort, auch nach Änderungen
/// und Aufräumen.
fn shapes() !void {
    const gpa = std.heap.c_allocator;
    for (1..256) |i| ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = .{ 0.6, 0.1 * @as(f32, @floatFromInt(i % 8)), 0.2 } }));
    var soup: std.ArrayList([3]f32) = .empty;
    defer soup.deinit(gpa);
    var normal: std.ArrayList([3]f32) = .empty;
    defer normal.deinit(gpa);
    try sphere(&normal, null);
    var kinds: [3]u32 = undefined;
    var again: [2]u32 = undefined;
    var mesh: [2]u32 = undefined;
    // zwei Kugeln, die auf 16^3 Voxel vergröbert gleich sind
    for (0..4) |i| {
        const s: f32 = if (i % 2 == 0) 0.45 else 0.451;
        const mats: [1600]u16 = @splat(3);
        soup.clearRetainingCapacity();
        try sphere(&soup, &.{ s, 0, 0, 0.5, 0, s, 0, 0.5, 0, 0, s, 0.5 });
        const n: u32 = @intCast(soup.items.len);
        ok(p.pyr_create_shape(ctx, soup.items.ptr, n, null, normal.items.ptr, n / 3, &mats, null, if (i < 2) &kinds[i] else &again[i - 2]));
        if (i < 2) ok(p.pyr_create_mesh(ctx, soup.items.ptr, n, null, normal.items.ptr, n / 3, &mats, &mesh[i]));
    }
    var good = kinds[0] != kinds[1] and kinds[0] == again[0] and kinds[1] == again[1];
    soup.items[0][0] = 2;
    good = good and p.pyr_create_shape(ctx, soup.items.ptr, 3, null, null, 1, &.{3}, null, &again[0]) == 2;
    const v: [4096]u16 = @splat(5);
    ok(p.pyr_create_cell(ctx, &v, &kinds[2]));

    const n = 12;
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    var cells: [n * n * n]u32 = undefined;
    for (&cells) |*x| x.* = if (r.int(u8) < 60) kinds[r.uintLessThan(usize, 3)] else 0;
    const at = [3]i32{ 20, 10, 20 };
    var st: p.CommitStats = undefined;
    // eine Lampe ohne Abpraller: rauschfrei, hängt an Normalen und Schatten
    ok(p.pyr_set_lights(ctx, &.{.{ .position = .{ 18, 21, 17 }, .intensity = 50, .color = .{ 1, 1, 1 } }}, 1));
    const s = p.Settings{ .bounces = 0, .flags = 4 };
    const cam = look(.{ 17, 25, 15 }, .{ 26, 16, 26 });
    const a = try gpa.alloc(f32, w * h * 3);
    defer gpa.free(a);
    const b = try gpa.alloc(f32, w * h * 3);
    defer gpa.free(b);
    var wrong: usize = 0;
    var seen: usize = 0;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    for (0..4) |round| {
        if (round != 0) for (0..60) |_| {
            cells[r.uintLessThan(usize, cells.len)] = kinds[r.uintLessThan(usize, 3)];
        };
        ctx.world.dag_limit = if (round == 2) 0 else 1 << 30;
        ok(p.pyr_set_cells(ctx, &at, &.{ n, n, n }, &cells));
        ok(p.pyr_commit(ctx, &st));
        ok(p.pyr_render_reference(ctx, &cam, &s, 1));
        ok(p.pyr_read_light(ctx, 1, b.ptr, b.len));
        // dasselbe mit freien Netzen
        var plain = cells;
        for (&plain, 0..) |*x, i| for (kinds[0..2], mesh) |k, m| if (x.* == k) {
            x.* = 0;
            var t = [12]f32{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 };
            for (0..3, [3]usize{ i % n, i / n % n, i / (n * n) }) |c, q| t[c * 4 + 3] = @floatFromInt(at[c] + @as(i32, @intCast(q)));
            ok(p.pyr_add_instance(ctx, m, &t, try ids.addOne(gpa)));
            break;
        };
        ok(p.pyr_set_cells(ctx, &at, &.{ n, n, n }, &plain));
        ok(p.pyr_commit(ctx, null));
        ok(p.pyr_render_reference(ctx, &cam, &s, 1));
        ok(p.pyr_read_light(ctx, 1, a.ptr, a.len));
        for (0..w * h) |i| {
            wrong += @intFromBool(@abs(a[i * 3] - b[i * 3]) > 0.01 * (a[i * 3] + b[i * 3]));
            seen += @intFromBool(a[i * 3] > 0);
        }
        for (ids.items) |i| ok(p.pyr_remove_instance(ctx, i));
        ids.clearRetainingCapacity();
    }
    // Voxelsicht: Strahl trifft die Kugel, ein gesetzter Voxel macht die Zelle zu Voxeln
    ok(p.pyr_set_cells(ctx, &at, &.{ 1, 1, 1 }, kinds[0..1]));
    var hit: p.Hit = undefined;
    var found: c_int = 0;
    ok(p.pyr_raycast(ctx, &.{ 20.5, 10.5, 5 }, &.{ 0, 0, 1 }, 100, &hit, &found));
    good = good and found == 1 and hit.material == 3 and @abs(hit.t - 15.05) < 0.07;
    ok(p.pyr_set_voxels(ctx, &.{.{ .x = 320, .y = 160, .z = 320, .material = 5 }}, 1));
    ok(p.pyr_commit(ctx, &st));
    var m: u32 = 0;
    ok(p.pyr_get_voxel(ctx, 328, 168, 320, &m));
    good = good and m == 3;
    const empty: [n * n * n]u32 = @splat(0);
    ok(p.pyr_set_cells(ctx, &at, &.{ n, n, n }, &empty));
    for (mesh) |x| ok(p.pyr_destroy_mesh(ctx, x));
    ok(p.pyr_set_lights(ctx, &.{}, 0));
    ok(p.pyr_commit(ctx, &st));
    ok(p.pyr_commit(ctx, &st));
    report("Formzellen wie freie Netze", good and wrong < seen / 300 and seen > w * h / 4 and st.instances == 0 and st.triangles == 0, "{d} von {d} Objektpixeln weichen ab", .{ wrong, seen });
}

/// Bild nach genug Bildern, dass zwei davon sich nicht mehr im Rauschen unterscheiden
fn settled(cam: *const p.Camera) void {
    for (0..64) |i| ok(p.pyr_render(ctx, cam, &.{ .flags = if (i == 0) 6 else 4, .glow = 0 }, null));
}

/// Hülle zweier Kugeln als feines Netz mit Eckennormalen
fn capsule(tri: *std.ArrayList([3]f32), normal: *std.ArrayList([3]f32), a: [4]f32, b: [4]f32) !void {
    const nu = 160;
    const nv = 60; // je Kugelkappe
    var axis = V3{ b[0] - a[0], b[1] - a[1], b[2] - a[2] };
    const l = @sqrt(@reduce(.Add, axis * axis));
    axis = if (l == 0) .{ 0, 1, 0 } else norm(axis);
    const side = norm(cross(axis, if (@abs(axis[1]) < 0.9) .{ 0, 1, 0 } else .{ 1, 0, 0 }));
    const up = cross(axis, side);
    const turn = if (l == 0) std.math.pi / 2.0 else std.math.acos((a[3] - b[3]) / l);
    for (0..2 * nv + 1) |j| for (0..nu) |i| {
        var q: [4][3]f32 = undefined;
        var n: [4][3]f32 = undefined;
        for (&q, &n, [4][2]usize{ .{ 0, 0 }, .{ 1, 0 }, .{ 1, 1 }, .{ 0, 1 } }) |*o, *m, k| {
            const x = @as(f32, @floatFromInt(i + k[0])) / nu * std.math.tau;
            const row: f32 = @floatFromInt(j + k[1]);
            const end = if (row <= nv) b else a;
            const y = if (row <= nv) turn * row / nv else turn + (std.math.pi - turn) * (row - nv - 1) / nv;
            const d = axis * @as(V3, @splat(@cos(y))) + side * @as(V3, @splat(@sin(y) * @cos(x))) + up * @as(V3, @splat(@sin(y) * @sin(x)));
            m.* = d;
            o.* = V3{ end[0], end[1], end[2] } + d * @as(V3, @splat(end[3]));
        }
        for ([6]usize{ 0, 1, 2, 0, 2, 3 }) |k| {
            try tri.append(std.heap.c_allocator, q[k]);
            try normal.append(std.heap.c_allocator, n[k]);
        }
    };
}

/// Kugeln und runde Strecken gegen fein zerlegte Netze: als Zelle und als schiefe Instanz
fn rounds() !void {
    const gpa = std.heap.c_allocator;
    for (1..256) |i| ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = .{ 0.6, 0.6, 0.6 } }));
    ok(p.pyr_set_lights(ctx, &.{.{ .position = .{ 18, 21, 17 }, .intensity = 50, .color = .{ 1, 1, 1 } }}, 1));
    const s = p.Settings{ .bounces = 0, .flags = 4 };
    const cam = look(.{ 20.4, 11.8, 18.6 }, .{ 21.4, 10.4, 21 });
    const balls = [_][4]f32{ .{ 0.3, 0.3, 0.3, 0.25 }, .{ 0.7, 0.6, 0.6, 0.2 } };
    const wire = [_][4]f32{ .{ 0.2, 0.7, 0.2, 0.12 }, .{ 0.8, 0.6, 0.7, 0.04 }, .{ 0.8, 0.2, 0.8, 0.15 } };
    const t = [12]f32{ 1.5, 0.6, 0.0, 21.5, -0.4, 1.0, 0.25, 9.5, 0.15, 0.0, -1.5, 23 };
    const mats: [100000]u16 = @splat(1);
    const a = try gpa.alloc(f32, w * h * 3);
    defer gpa.free(a);
    const b = try gpa.alloc(f32, w * h * 3);
    defer gpa.free(b);
    var wrong: usize = 0;
    var seen: usize = 0;
    var bytes: [2]u64 = undefined;
    var st: p.CommitStats = undefined;
    for (0..2) |kind| {
        var soup: std.ArrayList([3]f32) = .empty;
        defer soup.deinit(gpa);
        var normal: std.ArrayList([3]f32) = .empty;
        defer normal.deinit(gpa);
        if (kind == 0) {
            for (balls) |q| try capsule(&soup, &normal, q, q);
        } else for (wire[0..2], wire[1..]) |q, r| try capsule(&soup, &normal, q, r);
        const count: u32 = @intCast(soup.items.len / 3);
        for (0..2) |round| {
            var cell: u32 = 0;
            var mesh: u32 = 0;
            var id: u32 = 0;
            if (round == 0) {
                ok(p.pyr_create_shape(ctx, soup.items.ptr, count * 3, null, normal.items.ptr, count, &mats, null, &cell));
                ok(p.pyr_create_mesh(ctx, soup.items.ptr, count * 3, null, normal.items.ptr, count, &mats, &mesh));
            } else {
                const q: []const [4]f32 = if (kind == 0) &balls else &wire;
                const first: ?[*]const u32 = if (kind == 0) null else &.{ 0, 1 };
                ok(p.pyr_create_round_shape(ctx, q.ptr, @intCast(q.len), first, 2, &mats, &cell));
                ok(p.pyr_create_round_mesh(ctx, q.ptr, @intCast(q.len), first, 2, &mats, &mesh));
            }
            ok(p.pyr_set_cells(ctx, &.{ 20, 10, 20 }, &.{ 2, 1, 1 }, &.{ cell, cell }));
            ok(p.pyr_add_instance(ctx, mesh, &t, &id));
            ok(p.pyr_commit(ctx, &st));
            bytes[round] = st.gpu_bytes;
            ok(p.pyr_render_reference(ctx, &cam, &s, 1));
            const to = if (round == 0) a else b;
            ok(p.pyr_read_light(ctx, 1, to.ptr, to.len));
            ok(p.pyr_remove_instance(ctx, id));
            ok(p.pyr_destroy_mesh(ctx, mesh));
            ok(p.pyr_set_cells(ctx, &.{ 20, 10, 20 }, &.{ 2, 1, 1 }, &.{ 0, 0 }));
            ok(p.pyr_commit(ctx, &st));
        }
        for (0..w * h) |i| {
            wrong += @intFromBool(@abs(a[i * 3] - b[i * 3]) > 0.02 * (a[i * 3] + b[i * 3]) + 0.002);
            seen += @intFromBool(a[i * 3] > 0);
        }
    }
    var none: u32 = 0;
    const refused = p.pyr_create_round_mesh(ctx, &wire, 3, &.{2}, 1, &mats, &none) == 2 and p.pyr_create_round_mesh(ctx, &.{.{ 0, 0, 0, 0 }}, 1, null, 1, &mats, &none) == 2;
    ok(p.pyr_set_lights(ctx, &.{}, 0));
    ok(p.pyr_commit(ctx, &st));
    ok(p.pyr_commit(ctx, &st));
    report("Kugeln und runde Strecken wie feine Netze", refused and wrong < seen / 100 and seen > 3000 and st.instances == 0 and st.triangles == 0, "{d} von {d} Objektpixeln weichen ab, {d} statt {d} KB", .{ wrong, seen, bytes[1] >> 10, bytes[0] >> 10 });
}

fn meshes() !void {
    for (1..256) |i| ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = .{ 0.6, 0.6, 0.6 } }));
    // schief, gestreckt, gespiegelt
    const t = [12]f32{ 3.0, 1.2, 0.0, 30, -0.8, 1.0, 0.5, 16, 0.3, 0.0, -4.0, 30 };
    var soup: std.ArrayList([3]f32) = .empty;
    defer soup.deinit(std.heap.c_allocator);
    const mats: [2000]u16 = @splat(1);
    const cam = look(.{ 24, 22, 14 }, .{ 30, 16, 30 });
    var a: [w * h][4]u8 = undefined;
    var id: u32 = 0;
    var mesh: u32 = 0;
    try sphere(&soup, &t);
    ok(p.pyr_create_mesh(ctx, soup.items.ptr, @intCast(soup.items.len), null, null, @intCast(soup.items.len / 3), &mats, &mesh));
    ok(p.pyr_add_instance(ctx, mesh, &.{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 }, &id));
    ok(p.pyr_commit(ctx, null));
    settled(&cam);
    ok(p.pyr_read_image(ctx, @ptrCast(&a), @sizeOf(@TypeOf(a))));
    const busy = p.pyr_destroy_mesh(ctx, mesh);
    ok(p.pyr_remove_instance(ctx, id));
    ok(p.pyr_destroy_mesh(ctx, mesh));
    soup.clearRetainingCapacity();
    try sphere(&soup, null);
    ok(p.pyr_create_mesh(ctx, soup.items.ptr, @intCast(soup.items.len), null, null, @intCast(soup.items.len / 3), &mats, &mesh));
    ok(p.pyr_add_instance(ctx, mesh, &.{ 1, 0, 0, 5, 0, 1, 0, 5, 0, 0, 1, 5 }, &id));
    ok(p.pyr_commit(ctx, null));
    ok(p.pyr_move_instance(ctx, id, &t));
    ok(p.pyr_commit(ctx, null));
    settled(&cam);
    ok(p.pyr_read_image(ctx, @ptrCast(&img), @sizeOf(@TypeOf(img))));
    var wrong: usize = 0;
    var differs: usize = 0;
    for (a, img) |x, y| {
        wrong += @intFromBool(@abs(@as(i32, x[1]) - y[1]) > 4);
        differs += @intFromBool(@abs(@as(i32, x[1]) - a[0][1]) > 4);
    }
    report("schiefe Instanz wie vorverformtes Netz", wrong < w * h / 300 and differs > w * h / 50 and busy == 2, "{d} von {d} Objektpixeln weichen ab", .{ wrong, differs });
}

/// Was sich dreht, wandert und die Haltung wechselt, muss aussehen wie dasselbe im Stillstand
fn moving() !void {
    var soup: std.ArrayList([3]f32) = .empty;
    defer soup.deinit(std.heap.c_allocator);
    try sphere(&soup, null);
    var poses: [2]u32 = undefined;
    const facets = try std.heap.c_allocator.alloc(p.Facet, soup.items.len / 3);
    defer std.heap.c_allocator.free(facets);
    for (&poses, 0..) |*m, k| {
        for (facets, 0..) |*f, i| {
            f.* = .{ .position = soup.items[3 * i ..][0..3].*, .color = if (i / 8 % 2 == 0) .{ 0.7, 0.1, 0.1 } else .{ 0.1, 0.2, 0.7 }, .material = 0 };
            for (&f.position) |*v| v[0] *= 1 + 0.05 * @as(f32, @floatFromInt(k)); // zweite Haltung: breiter
        }
        ok(p.pyr_create_facet_mesh(ctx, facets.ptr, @intCast(facets.len), m));
    }
    const cam = look(.{ 24, 22, 14 }, .{ 30, 16, 30 });
    var still: [w * h][4]u8 = undefined;
    for ([_]bool{ false, true }) |moves| for (0..64) |i| {
        const back = if (moves) @as(f32, @floatFromInt(63 - i)) else 0;
        const angle = 0.02 * back;
        const s = 5 * @sin(angle);
        const c = 5 * @cos(angle);
        const list = [2]p.Mover{
            .{ .mesh = poses[if (moves) (63 - i) / 3 % 2 else 0], .id = 7, .transform = .{ c, 0, s, 30 - 0.07 * back, 0, 5, 0, 16, -s, 0, c, 30 } },
            .{ .mesh = poses[1], .id = 0, .transform = .{ 1, 0, 0, 24, 0, 1, 0, 18, 0, 0, 1, 30 } },
        };
        // auch in anderer Reihenfolge ist es dasselbe
        ok(p.pyr_set_movers(ctx, if (i % 2 == 0) &list else &.{ list[1], list[0] }, 2));
        ok(p.pyr_render(ctx, &cam, &.{ .flags = if (i == 0) 6 else 4, .glow = 0 }, null));
        if (i == 63) ok(p.pyr_read_image(ctx, @ptrCast(if (moves) &img else &still), @sizeOf(@TypeOf(img))));
    };
    const busy = p.pyr_destroy_mesh(ctx, poses[0]);
    ok(p.pyr_set_movers(ctx, null, 0));
    ok(p.pyr_destroy_mesh(ctx, poses[0]));
    ok(p.pyr_destroy_mesh(ctx, poses[1]));
    var wrong: usize = 0;
    var seen: usize = 0;
    for (still, img) |x, y| {
        wrong += @intFromBool(@abs(@as(i32, x[0]) - y[0]) > 24 or @abs(@as(i32, x[2]) - y[2]) > 24);
        seen += @intFromBool(@abs(@as(i32, x[0]) - x[2]) > 24);
    }
    report("Bewegtes so scharf wie Stehendes", wrong < seen / 25 and seen > w * h / 50 and busy == 2, "{d} von {d} Objektpunkten anders", .{ wrong, seen });
}

/// Pflanzen im Wind: sie biegen sich, behalten dabei ihre Farben, sind unterwegs so scharf wie in Ruhe und stehen
/// ohne Wind wieder genau da, wo sie waren
fn wind() !void {
    var c: ?*p.Context = null;
    ok(p.pyr_create(&.{ .cells = .{ 32, 32, 32 }, .width = w, .height = h }, &c));
    const before = ctx;
    ctx = c.?;
    defer {
        p.pyr_destroy(ctx);
        ctx = before;
    }
    for ([_][3]f32{ .{ 0.6, 0.6, 0.6 }, .{ 0.8, 0.05, 0.05 }, .{ 0.05, 0.05, 0.8 } }, 1..) |color, i| ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = color }));
    var v: [4096]u16 = @splat(1);
    var ground: u32 = 0;
    ok(p.pyr_create_cell(ctx, &v, &ground));
    var kinds: [3]u32 = undefined; // unterer und oberer Teil einer hohen Pflanze, Laub
    for (&kinds, 0..) |*k, n| {
        for (&v, 0..) |*m, i| {
            const x = i & 15;
            const y = i >> 4 & 15;
            const z = i >> 8;
            const there = if (n == 2) (x / 4 + y / 4 + z / 4) % 2 == 0 else (x == z or x == 15 - z) and x > 2 and x < 13;
            m.* = if (!there) 0 else if ((y / 4) % 2 == 0) 2 else 3;
            if (n == 1 and y == 15) m.* = 0; // sonst wären beide Hälften dieselbe Zelle
        }
        ok(p.pyr_create_cell(ctx, &v, k));
    }
    ok(p.pyr_set_sway(ctx, kinds[0], 0, 0.15));
    ok(p.pyr_set_sway(ctx, kinds[1], 0.15, 0.3));
    ok(p.pyr_set_sway(ctx, kinds[2], 0.1, 0.1));
    const refused = p.pyr_set_sway(ctx, ground, 0.1, 0.1);
    const cells = try std.heap.c_allocator.alloc(u32, 32 * 32 * 32);
    defer std.heap.c_allocator.free(cells);
    @memset(cells, 0);
    for (0..32) |z| for (0..32) |x| {
        cells[x + 32 * 32 * z] = ground;
        if (x % 3 == 0 and z % 2 == 0) {
            cells[x + 32 * (1 + 32 * z)] = kinds[0];
            cells[x + 32 * (2 + 32 * z)] = kinds[1];
        }
        if (z > 20 and x % 5 == 1) cells[x + 32 * (4 + 32 * z)] = kinds[2];
    };
    ok(p.pyr_set_cells(ctx, &.{ 0, 0, 0 }, &.{ 32, 32, 32 }, cells.ptr));
    ok(p.pyr_commit(ctx, null));
    const cam = look(.{ 16, 4.5, 10 }, .{ 15.5, 2.5, 18 });
    const time = 7.3;
    const Look = struct {
        strength: f32,
        moves: bool,
    };
    var pictures: [4][w * h][4]u8 = undefined;
    for ([4]Look{ .{ .strength = 0, .moves = false }, .{ .strength = 1, .moves = false }, .{ .strength = 1, .moves = true }, .{ .strength = 0, .moves = false } }, &pictures) |q, *out| {
        for (0..96) |i| {
            ok(p.pyr_set_wind(ctx, &.{ 1, 0.4 }, q.strength, if (q.moves) time - @as(f64, @floatFromInt(95 - i)) / 120 else time));
            ok(p.pyr_render(ctx, &cam, &.{ .flags = if (i == 0) 2 else 0, .glow = 0 }, null));
        }
        ok(p.pyr_read_image(ctx, @ptrCast(out), @sizeOf(@TypeOf(out.*))));
        if (std.c.getenv("BILDER")) |dir| {
            var name: [256]u8 = undefined;
            const n = @divExact(@intFromPtr(out) - @intFromPtr(&pictures), @sizeOf(@TypeOf(out.*)));
            const f = std.c.fopen(try std.fmt.bufPrintSentinel(&name, "{s}/wind{d}.ppm", .{ std.mem.span(dir), n }, 0), "wb").?;
            defer _ = std.c.fclose(f);
            _ = std.c.fwrite("P6 320 200 255\n", 1, 15, f);
            for (out) |x| _ = std.c.fwrite(&[3]u8{ x[2], x[1], x[0] }, 1, 3, f);
        }
    }
    const Count = struct {
        fn differ(a: *const [w * h][4]u8, b: *const [w * h][4]u8) usize {
            var n: usize = 0;
            for (a, b) |x, y| n += @intFromBool(@abs(@as(i32, x[0]) - y[0]) > 24 or @abs(@as(i32, x[2]) - y[2]) > 24);
            return n;
        }
        fn red(a: *const [w * h][4]u8) i32 {
            var n: i32 = 0;
            for (a) |x| n += @intFromBool(@as(i32, x[2]) - x[0] > 40);
            return n;
        }
    };
    const bent = Count.differ(&pictures[0], &pictures[1]);
    const blurred = Count.differ(&pictures[1], &pictures[2]);
    const back = Count.differ(&pictures[0], &pictures[3]);
    const reds = [2]i32{ Count.red(&pictures[0]), Count.red(&pictures[1]) };
    report("im Wind", bent > w * h / 20 and blurred < bent / 3 and back < 20 and @abs(reds[0] - reds[1]) < @divTrunc(reds[0], 6) and refused == 2, "{d} Pixel gebogen, unterwegs {d} anders als in Ruhe, danach {d}; rot {d} und {d}", .{ bent, blurred, back, reds[0], reds[1] });
}

/// Eigenheiten von Materialien und alles, was vom Himmel kommt: jedes ändert, was es soll, und lässt nichts zurück
fn effects() !void {
    const gpa = std.heap.c_allocator;
    const wide = 960;
    const high = 540;
    const Picture = [wide * high][4]u8;
    var c: ?*p.Context = null;
    ok(p.pyr_create(&.{ .cells = .{ 64, 32, 64 }, .width = wide, .height = high }, &c));
    const before = ctx;
    ctx = c.?;
    defer {
        p.pyr_destroy(ctx);
        ctx = before;
    }
    // 1 Boden mit Textur, 2 bis 5 vier Würfel, 6 Leuchtendes, 7 Halme, 8 Wasser
    for ([_]p.Material{
        .{ .color = .{ 0.4, 0.35, 0.3 } },   .{ .color = .{ 0.8, 0.45, 0.08 } },              .{ .color = .{ 0.4, 0.25, 0.6 } }, .{ .color = .{ 0.1, 0.1, 0.12 } },
        .{ .color = .{ 0.15, 0.45, 0.05 } }, .{ .color = .{ 1, 0.6, 0.2 }, .emission = 0.6 }, .{ .color = .{ 0.1, 0.5, 0.1 } },  .{ .color = .{ 0.02, 0.12, 0.14 }, .kind = 1 },
    }, 1..) |m, i| ok(p.pyr_set_material(ctx, @intCast(i), &m));
    var color: [64 * 64][4]u8 = undefined;
    var surface: [64 * 64][4]u8 = undefined;
    for (&color, &surface, 0..) |*a, *b, i| {
        const seam = i % 16 == 0 or i / 64 % 16 == 0;
        a.* = if (seam) .{ 70, 66, 60, 150 } else .{ 150, 140, 125, 255 };
        b.* = .{ 128, 128, 230, 10 };
    }
    ok(p.pyr_set_texture(ctx, 1, 7, 64, @ptrCast(&color), @ptrCast(&surface)));
    const sky = try gpa.alloc([4]f32, 256 * 256);
    defer gpa.free(sky);
    @memset(sky, .{ 0.25, 0.4, 0.7, 1 });
    ok(p.pyr_set_environment(ctx, 256, sky.ptr));
    ok(p.pyr_set_sun(ctx, &.{ 0.35, 0.6, -0.7 }, &.{ 6, 5.6, 5 }));
    var cells: [9]u32 = undefined;
    for (cells[1..], 1..) |*id, k| {
        var v: [4096]u16 = @splat(@intCast(k));
        for (&v, 0..) |*m, i| {
            const x = i & 15;
            const y = i >> 4 & 15;
            const z = i >> 8;
            if (k == 5 and (z != 8 or x == 0) or k == 7 and !(x == z or x == 15 - z)) m.* = 0;
            if (k == 6 and (x < 5 or x > 10 or z < 5 or z > 10 or y > 9)) m.* = 0;
        }
        ok(p.pyr_create_cell(ctx, &v, id));
    }
    ok(p.pyr_set_current(ctx, cells[7], 0.2, 0.2));
    ok(p.pyr_set_cells(ctx, &.{ 0, 0, 0 }, &.{ 64, 1, 64 }, &@as([64 * 64]u32, @splat(cells[1]))));
    const spots = [_][3]i32{ .{ 24, 1, 30 }, .{ 27, 1, 30 }, .{ 30, 1, 30 }, .{ 33, 1, 30 }, .{ 36, 1, 30 }, .{ 39, 1, 30 } };
    for (spots, 2..) |at, k| ok(p.pyr_set_cells(ctx, &at, &.{ 1, if (k == 7) 3 else 1, 1 }, &@as([3]u32, @splat(cells[k]))));
    ok(p.pyr_set_lights(ctx, &.{.{ .position = .{ 36.5, 2, 30.5 }, .intensity = 6, .color = .{ 1, 0.6, 0.2 }, .flicker = 1 }}, 1));
    ok(p.pyr_commit(ctx, null));

    const eye = V3{ 32, 3.4, 37.5 };
    const cam = look(eye, .{ 32, 1.6, 30 });
    const Shot = struct {
        fn take(view: *const p.Camera, name: []const u8, from: f64, step: f64) !*Picture {
            const out = try gpa.create(Picture);
            for (0..64) |i| {
                const now = from + step * @as(f64, @floatFromInt(i));
                ok(p.pyr_set_wind(ctx, &.{ 1, 0.4 }, 0, now));
                ok(p.pyr_render(ctx, view, &.{ .flags = if (i == 0) 2 else 0, .glow = 0, .adapt = 0, .time = @floatCast(now) }, null));
            }
            ok(p.pyr_read_image(ctx, @ptrCast(out), @sizeOf(Picture)));
            if (std.c.getenv("BILDER")) |dir| {
                var path: [256]u8 = undefined;
                const f = std.c.fopen(try std.fmt.bufPrintSentinel(&path, "{s}/{s}.ppm", .{ std.mem.span(dir), name }, 0), "wb").?;
                defer _ = std.c.fclose(f);
                _ = std.c.fwrite("P6 960 540 255\n", 1, 15, f);
                for (out) |x| _ = std.c.fwrite(&[3]u8{ x[2], x[1], x[0] }, 1, 3, f);
            }
            return out;
        }
        /// mittlere Farbe (rot, grün, blau) um einen Punkt der Welt
        fn mean(view: *const p.Camera, a: *const Picture, at: V3, radius: usize) [3]f32 {
            const f = norm(view.forward);
            const right = norm(cross(f, view.up));
            const up = cross(right, f);
            const d = at - @as(V3, view.eye);
            const k = high / 2.0 / (@tan(view.fov_y / 2) * dot(d, f));
            const x: usize = @intFromFloat(wide / 2.0 + dot(d, right) * k);
            const y: usize = @intFromFloat(high / 2.0 - dot(d, up) * k);
            var sum: [3]f32 = @splat(0);
            for (y - radius..y + radius + 1) |j| for (x - radius..x + radius + 1) |i| {
                for (&sum, [3]u8{ a[j * wide + i][2], a[j * wide + i][1], a[j * wide + i][0] }) |*q, v| q.* += @floatFromInt(v);
            };
            for (&sum) |*q| q.* /= @floatFromInt((2 * radius + 1) * (2 * radius + 1));
            return sum;
        }
        fn bright(a: *const Picture) f32 {
            var n: f64 = 0;
            for (a) |x| n += @floatFromInt(@as(u32, x[0]) + x[1] + x[2]);
            return @floatCast(n / (3 * wide * high));
        }
        fn differ(a: *const Picture, b: *const Picture) usize {
            var n: usize = 0;
            for (a, b) |x, y| n += @intFromBool(@abs(@as(i32, x[0]) - y[0]) > 24 or @abs(@as(i32, x[2]) - y[2]) > 24);
            return n;
        }
    };
    const plain = try Shot.take(&cam, "schlicht", 10, 0);
    defer gpa.destroy(plain);
    // die Strömung wirkt ohne Wind, und unterwegs ist nichts verwischt
    {
        const later = try Shot.take(&cam, "stroemung", 13, 0);
        defer gpa.destroy(later);
        const moving_ = try Shot.take(&cam, "stroemung2", 13 - 63.0 / 120.0, 1.0 / 120.0);
        defer gpa.destroy(moving_);
        const bent = Shot.differ(plain, later);
        const blurred = Shot.differ(later, moving_);
        report("Strömung", bent > 400 and blurred < bent / 3, "{d} Pixel gebogen, unterwegs {d} anders", .{ bent, blurred });
    }
    ok(p.pyr_set_trait(ctx, 2, &.{ .through = 0.7, .depth = 0.35, .stain = .{ 1.2, 1, 0.6 } }));
    ok(p.pyr_set_trait(ctx, 3, &.{ .film = 1 }));
    ok(p.pyr_set_trait(ctx, 4, &.{ .shimmer = 1 }));
    ok(p.pyr_set_trait(ctx, 5, &.{ .through = 0.6, .depth = 0.9, .loose = 1, .stain = .{ 1.25, 1.3, 0.5 } }));
    ok(p.pyr_set_trait(ctx, 6, &.{ .flicker = 1 }));
    const special = try Shot.take(&cam, "eigenheiten", 10, 0);
    defer gpa.destroy(special);
    var lift: [4]f32 = undefined;
    for (&lift, 0..) |*q, k| {
        const at = V3{ @floatFromInt(spots[k][0]), 1, 30 } + V3{ 0.5, 0.6, 1 };
        const a = Shot.mean(&cam, plain, at, 12);
        const b = Shot.mean(&cam, special, at, 12);
        q.* = @max(@abs(b[0] - a[0]), @abs(b[1] - a[1]), @abs(b[2] - a[2]));
        if (k == 0 or k == 3) q.* = b[1] - a[1];
    }
    report("Durchscheinendes, Film, Schimmer", lift[0] > 8 and lift[1] > 8 and lift[2] > 8 and lift[3] > 15, "Masse {d:.1}, Film {d:.1}, Schimmer {d:.1}, Blatt {d:.1} anders", .{ lift[0], lift[1], lift[2], lift[3] });
    { // Flackern: die Helligkeit schwankt, das Bild steht
        ok(p.pyr_set_sun(ctx, &.{ 0.35, 0.6, -0.7 }, &.{ 0, 0, 0 }));
        defer ok(p.pyr_set_sun(ctx, &.{ 0.35, 0.6, -0.7 }, &.{ 6, 5.6, 5 }));
        const still = try Shot.take(&cam, "flackern", 10, 0);
        defer gpa.destroy(still);
        var least: f32 = 255;
        var most: f32 = 0;
        var rest: f32 = 0;
        for (0..10) |i| {
            const a = try Shot.take(&cam, "flackern", 10 + 0.13 * @as(f64, @floatFromInt(i)), 0);
            defer gpa.destroy(a);
            const near = Shot.mean(&cam, a, .{ 36.5, 1, 32.2 }, 14)[0];
            least = @min(least, near);
            most = @max(most, near);
            const far = Shot.mean(&cam, a, .{ 26, 1, 34 }, 14)[0];
            rest = @max(rest, @abs(far - Shot.mean(&cam, still, .{ 26, 1, 34 }, 14)[0]));
        }
        report("Feuer flackert", most - least > 3 and rest < 2, "am Licht {d:.1} bis {d:.1}, fern davon {d:.1}", .{ least, most, rest });
    }
    { // Blitz: hell, danach wie vorher
        ok(p.pyr_set_flash(ctx, &.{ -60, 90, 80 }, &.{ 20, 22, 28 }));
        const lit = try Shot.take(&cam, "blitz", 10, 0);
        defer gpa.destroy(lit);
        ok(p.pyr_set_flash(ctx, &.{ 0, 0, 0 }, &.{ 0, 0, 0 }));
        const after = try Shot.take(&cam, "blitz2", 10, 0);
        defer gpa.destroy(after);
        report("Blitz", Shot.bright(lit) > Shot.bright(special) * 1.15 and Shot.differ(special, after) < 1500, "Helligkeit {d:.1} statt {d:.1}, danach {d} Pixel anders", .{ Shot.bright(lit), Shot.bright(special), Shot.differ(special, after) });
    }
    for (&color) |*q| q.* = .{ 60, 110, 30, 255 };
    ok(p.pyr_set_texture(ctx, 5, 7, 64, @ptrCast(&color), @ptrCast(&surface)));
    const green = try Shot.take(&cam, "laub", 10, 0);
    defer gpa.destroy(green);
    { // Schnee liegt oben auf
        ok(p.pyr_set_snow(ctx, 1));
        const white = try Shot.take(&cam, "schnee", 10, 0);
        defer gpa.destroy(white);
        ok(p.pyr_set_snow(ctx, 0));
        const a = Shot.mean(&cam, special, .{ 26, 1, 34 }, 14);
        const b = Shot.mean(&cam, white, .{ 26, 1, 34 }, 14);
        report("Schnee", b[2] > a[2] + 25, "Boden {d:.0} statt {d:.0}", .{ b[2], a[2] });
        // loses Laub trägt ihn auch an der Seite
        const leaf = V3{ @floatFromInt(spots[3][0]), 1, 30 } + V3{ 0.5, 0.6, 1 };
        const bare = Shot.mean(&cam, green, leaf, 12);
        const snowy = Shot.mean(&cam, white, leaf, 12);
        report("Schnee an Laub", snowy[2] > bare[2] + 8, "Blau {d:.0} statt {d:.0}", .{ snowy[2], bare[2] });
    }
    { // Wolken verdecken Himmel und Sonne
        ok(p.pyr_set_clouds(ctx, &.{ .low = 120, .high = 200, .size = 150, .cover = 1.5, .drift = .{ 0, 0 }, .change = 0, .shadow = 1 }));
        const dull = try Shot.take(&cam, "wolken", 10, 0);
        defer gpa.destroy(dull);
        ok(p.pyr_set_clouds(ctx, null));
        const after = try Shot.take(&cam, "wolken2", 10, 0);
        defer gpa.destroy(after);
        const a = Shot.mean(&cam, green, .{ 26, 1, 34 }, 14);
        const b = Shot.mean(&cam, dull, .{ 26, 1, 34 }, 14);
        report("Wolken", b[0] < a[0] - 20 and Shot.differ(green, after) < 1500, "Boden {d:.0} statt {d:.0}, danach {d} Pixel anders", .{ b[0], a[0], Shot.differ(green, after) });
    }
    { // Schaum: am Fuß der Würfel, nicht auf offenem Wasser
        for (0..24) |z| ok(p.pyr_set_cells(ctx, &.{ 20, 1, @intCast(20 + z) }, &.{ 24, 1, 1 }, &@as([24]u32, @splat(if (z == 10) cells[1] else cells[8]))));
        ok(p.pyr_set_cells(ctx, &.{ 20, 2, 30 }, &.{ 24, 1, 1 }, &@as([24]u32, @splat(cells[1]))));
        ok(p.pyr_commit(ctx, null));
        const calm = try Shot.take(&cam, "wasser", 10, 0);
        defer gpa.destroy(calm);
        ok(p.pyr_set_foam(ctx, 1, &.{.{ .position = .{ 32, 2, 34 }, .age = 0.2, .strength = 1 }}, 1));
        const foam = try Shot.take(&cam, "schaum", 10, 0);
        defer gpa.destroy(foam);
        ok(p.pyr_set_foam(ctx, 0, null, 0));
        const shore = Shot.mean(&cam, foam, .{ 26, 2, 31.15 }, 3)[0] - Shot.mean(&cam, calm, .{ 26, 2, 31.15 }, 3)[0];
        const open = Shot.mean(&cam, foam, .{ 26, 2, 34.6 }, 8)[0] - Shot.mean(&cam, calm, .{ 26, 2, 34.6 }, 8)[0];
        report("Schaum", shore > 10 and @abs(open) < 4, "am Ufer {d:.0} heller, draußen {d:.1}", .{ shore, open });
    }
    { // aus dem Wasser gesehen: über dem Auge der Himmel, weiter außen spiegelt die Fläche den Grund
        ok(p.pyr_set_cells(ctx, &.{ 0, 1, 36 }, &.{ 64, 6, 28 }, &@as([64 * 6 * 28]u32, @splat(cells[8]))));
        ok(p.pyr_commit(ctx, null));
        const from = V3{ 32, 5, 50 };
        const up = look(from, .{ 32, 7, 49.4 });
        const out = look(from, .{ 32, 7, 45 });
        const above = try Shot.take(&up, "fenster", 10, 0);
        defer gpa.destroy(above);
        const mirror = try Shot.take(&out, "spiegel", 10, 0);
        defer gpa.destroy(mirror);
        const a = Shot.mean(&up, above, .{ 32, 7, 49.4 }, 12);
        const b = Shot.mean(&out, mirror, .{ 32, 7, 45 }, 12);
        report("Auge unter Wasser", a[2] > 1.5 * b[2] and a[2] > a[0], "oben {d:.0} {d:.0} {d:.0}, flach {d:.0} {d:.0} {d:.0}", .{ a[0], a[1], a[2], b[0], b[1], b[2] });
    }
}

/// Dieselbe Fahrt einmal Bild für Bild und einmal mit überlappenden Bildern: Bewegtes, Teilchen, die kommen
/// und gehen, Schein und Belichtung. Gelesen wird nur das letzte, sonst wartete doch jedes auf das vorige
fn overlapping() !void {
    const gpa = std.heap.c_allocator;
    const wide = 1280;
    const high = 720;
    const pictures = try gpa.alloc([wide * high][4]u8, 4);
    defer gpa.free(pictures);
    const many = try gpa.alloc(p.Particle, 5000);
    defer gpa.free(many);
    var soup: std.ArrayList([3]f32) = .empty;
    defer soup.deinit(gpa);
    try sphere(&soup, null);
    const kinds = try gpa.alloc(u16, soup.items.len / 3);
    defer gpa.free(kinds);
    @memset(kinds, 2);
    var worst: [3]usize = @splat(0);
    for ([_]u32{ 23, 32, 47 }) |frames| {
        for (pictures, 0..) |*picture, run| { // zweimal Bild für Bild: so viel streut es ohnehin; zweimal überlappend
            var one: ?*p.Context = null;
            ok(p.pyr_create(&.{ .cells = .{ 64, 32, 64 }, .width = wide, .height = high }, &one));
            ctx = one.?;
            defer p.pyr_destroy(ctx);
            ok(p.pyr_set_material(ctx, 1, &.{ .color = .{ 0.7, 0.6, 0.5 } }));
            ok(p.pyr_set_material(ctx, 2, &.{ .color = .{ 0.2, 0.4, 0.8 } }));
            var cell: u32 = 0;
            ok(p.pyr_create_cell(ctx, &@as([4096]u16, @splat(1)), &cell));
            ok(p.pyr_set_cells(ctx, &.{ 0, 2, 0 }, &.{ 64, 1, 64 }, &@as([64 * 64]u32, @splat(cell))));
            for (0..12) |i| ok(p.pyr_set_cells(ctx, &.{ @intCast(12 + i * 3), 3, @intCast(24 + i * 7 % 11) }, &.{ 1, 6, 1 }, &@as([6]u32, @splat(cell))));
            ok(p.pyr_commit(ctx, null));
            var mesh: u32 = 0;
            ok(p.pyr_create_mesh(ctx, soup.items.ptr, @intCast(soup.items.len), null, null, @intCast(soup.items.len / 3), kinds.ptr, &mesh));
            if (run == 3) { // hier schreibt das nächste Bild sicher schon, wenn dieses noch liest
                const g = &ctx.g;
                try g.push();
                defer g.pop();
                g.linger = .{ .ptr = try g.alloc(64 << 20), .bytes = 64 << 20 };
            }
            defer if (ctx.g.linger.ptr != 0) {
                ctx.g.push() catch unreachable;
                defer ctx.g.pop();
                ctx.g.sync() catch unreachable;
                ctx.g.free(&ctx.g.linger.ptr);
            };
            var prng = std.Random.DefaultPrng.init(4);
            const r = prng.random();
            for (many, 1..) |*q, i| q.* = .{ .position = .{ 16 + 32 * r.float(f32), 4 + 10 * r.float(f32), 18 + 24 * r.float(f32) }, .size = 0.03 + r.float(f32) * 0.2, .softness = r.float(f32), .emission = if (i % 9 == 0) 3 else 0, .id = @intCast(i) };
            var seen: u64 = 0;
            for (0..frames) |i| {
                const t = @as(f32, @floatFromInt(i)) / 47;
                const mover = p.Mover{ .mesh = mesh, .id = 5, .transform = .{ 2, 0, 0, 24 + 14 * t, 0, 2, 0, 6, 0, 0, 2, 22 } };
                ok(p.pyr_set_movers(ctx, &.{mover}, 1));
                for (many) |*q| q.position[1] += 0.02;
                const flying: usize = if (i % 16 < 4) 0 else many.len - i * 60;
                ok(p.pyr_set_particles(ctx, many.ptr, @intCast(flying)));
                if (i % 5 == 0) ok(p.pyr_set_particles(ctx, many.ptr, @intCast(flying))); // auch zweimal je Bild
                const cam = look(.{ 20 + 24 * t, 9 + 2 * t, 8 }, .{ 32, 6, 30 });
                ok(p.pyr_begin_render(ctx, &cam, &.{ .adapt = 0.4, .flags = if (run >= 2 and i % 13 != 7) p.overlap else 0 }));
                ok(p.pyr_finish_render(ctx, null));
                if (i + 2 == frames) seen = p.pyr_image_pointer(ctx);
            }
            // das vorletzte: neben ihm hat noch eins gezeichnet
            try ctx.g.push();
            defer ctx.g.pop();
            try ctx.g.readPicture(std.mem.sliceAsBytes(picture), seen);
        }
        for (&worst, [3]usize{ 1, 2, 3 }) |*x, k| {
            var wrong: usize = 0;
            for (pictures[0], pictures[k]) |a, b| {
                var most: u32 = 0;
                for (a, b) |c, d| most = @max(most, @abs(@as(i32, c) - d));
                wrong += @intFromBool(most > 12);
            }
            x.* = @max(x.*, wrong);
        }
    }
    report("überlappende Bilder wie einzelne", @max(worst[1], worst[2]) <= worst[0] + 40, "{d} Pixel weichen ab, mit aufgehaltenem Rest {d}, zwischen zwei gleichen Fahrten {d}", .{ worst[1], worst[2], worst[0] });
}

/// Hülle eines Quaders, von außen gegen den Uhrzeiger
fn cuboid(from: [3]f32, until: [3]f32) [36][3]f32 {
    var out: [36][3]f32 = undefined;
    var n: usize = 0;
    for (0..3) |a| for (0..2) |side| for ([6][2]u1{ .{ 0, 0 }, .{ 1, 0 }, .{ 1, 1 }, .{ 0, 0 }, .{ 1, 1 }, .{ 0, 1 } }, 0..) |c, i| {
        var q: [3]f32 = undefined;
        q[a] = if (side == 1) until[a] else from[a];
        q[(a + 1) % 3] = if (c[0] == 1) until[(a + 1) % 3] else from[(a + 1) % 3];
        q[(a + 2) % 3] = if (c[1] == 1) until[(a + 2) % 3] else from[(a + 2) % 3];
        out[if (side == 1) n else n - i + ([6]usize{ 0, 2, 1, 3, 5, 4 })[i]] = q;
        n += 1;
    };
    return out;
}

/// Glas: ohne Brechung unsichtbar, eine Scheibe versetzt das Bild wie das Brechungsgesetz sagt, Blöcke Seite an
/// Seite sind ein Körper, und das Licht dahinter ist gefärbt
fn glass() !void {
    for (1..4) |i| ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = .{ @floatFromInt(@intFromBool(i % 3 == 1)), @floatFromInt(@intFromBool(i % 3 == 2)), @floatFromInt(@intFromBool(i % 3 == 0)) }, .emission = 4 }));
    ok(p.pyr_set_material(ctx, 8, &.{ .color = .{ 0.6, 0.6, 0.6 } }));
    ok(p.pyr_set_material(ctx, 5, &.{ .color = .{ 1, 1, 1 }, .kind = 3, .ior = 1 }));
    ok(p.pyr_set_material(ctx, 6, &.{ .color = .{ 1, 1, 1 }, .kind = 3 }));
    ok(p.pyr_set_material(ctx, 7, &.{ .color = .{ 0.9, 0.2, 0.2 }, .kind = 3, .ior = 1 }));
    ok(p.pyr_set_material(ctx, 9, &.{ .color = .{ 0, 0, 0 }, .kind = 1 }));
    ok(p.pyr_set_material(ctx, 10, &.{ .color = .{ 1, 1, 1 }, .kind = 3, .ior = 1.33 }));
    // bunte Wand aus Würfeln bei z = 30, davor der Körper
    var cells: [3]u32 = undefined;
    for (&cells, 1..) |*c, i| ok(p.pyr_create_cell(ctx, &@as([4096]u16, @splat(@intCast(i))), c));
    var wall: [24 * 20]u32 = undefined;
    for (&wall, 0..) |*c, i| c.* = cells[(i % 24 + i / 24 * 2 + i / 24 / 3) % 3];
    ok(p.pyr_set_cells(ctx, &.{ 20, 4, 30 }, &.{ 24, 20, 1 }, &wall));
    const cam = look(.{ 32.3, 14.2, 19.1 }, .{ 31.2, 13.4, 30 });
    var plain: [w * h]u8 = undefined;
    var with: [w * h]u8 = undefined;
    ok(p.pyr_commit(ctx, null));
    classes(cam, &plain);

    var soup: std.ArrayList([3]f32) = .empty;
    defer soup.deinit(std.heap.c_allocator);
    const eye = [12]f32{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 };
    const mats: [1600]u16 = @splat(5);
    var id: [2]u32 = undefined;
    var mesh: [2]u32 = undefined;
    try sphere(&soup, &.{ 2, 0, 0, 32, 0, 2, 0, 14, 0, 0, 2, 25 });
    ok(p.pyr_create_mesh(ctx, soup.items.ptr, @intCast(soup.items.len), null, null, @intCast(soup.items.len / 3), &mats, &mesh[0]));
    ok(p.pyr_add_instance(ctx, mesh[0], &eye, &id[0]));
    ok(p.pyr_commit(ctx, null));
    classes(cam, &with);
    var unseen: usize = 0;
    for (plain, with) |a, b| unseen += @intFromBool(a != b);
    ok(p.pyr_remove_instance(ctx, id[0]));
    ok(p.pyr_destroy_mesh(ctx, mesh[0]));

    // Scheibe von z = 24 bis 26: das Bild dahinter ist um den Weg im Glas versetzt
    const pane = cuboid(.{ 4, 1, 24 }, .{ 60, 31, 26 });
    ok(p.pyr_create_mesh(ctx, &pane, 36, null, null, 12, &(@as([12]u16, @splat(6))), &mesh[0]));
    ok(p.pyr_add_instance(ctx, mesh[0], &eye, &id[0]));
    ok(p.pyr_commit(ctx, null));
    classes(cam, &with);
    ok(p.pyr_remove_instance(ctx, id[0]));
    ok(p.pyr_commit(ctx, null));
    var bent: usize = 0;
    var moved: usize = 0;
    const f = norm(cam.forward);
    const u = norm(cross(f, cam.up));
    const v = cross(u, f);
    const t = @tan(cam.fov_y / 2);
    for (0..h) |y| for (0..w) |x| {
        const a = ((@as(f32, @floatFromInt(x)) + 0.5) / w * 2 - 1) * t * w / h;
        const b = (1 - (@as(f32, @floatFromInt(y)) + 0.5) / h * 2) * t;
        const d = norm(f + u * @as(V3, @splat(a)) + v * @as(V3, @splat(b)));
        const inside = V3{ d[0] / 1.5, d[1] / 1.5, @sqrt(1 - (d[0] * d[0] + d[1] * d[1]) / 2.25) };
        const from: [3]f32 = cam.eye + d * @as(V3, @splat((24 - cam.eye[2]) / d[2])) + inside * @as(V3, @splat(2 / inside[2]));
        var hit: p.Hit = undefined;
        var found: c_int = 0;
        ok(p.pyr_raycast(ctx, &from, &@as([3]f32, d), 1e4, &hit, &found));
        if (found == 0) continue; // Himmel und Spiegelung mischen sich
        bent += @intFromBool(with[y * w + x] != (hit.material - 1) % 3 + 1);
        moved += @intFromBool(plain[y * w + x] != with[y * w + x]);
    };
    ok(p.pyr_destroy_mesh(ctx, mesh[0]));

    // zwei Quader Seite an Seite und einer an ihrer Stelle, schräg gesehen
    const near = look(.{ 27.2, 17.1, 20.4 }, .{ 32.2, 13.6, 27 });
    var one: [w * h]u8 = undefined;
    for ([_]usize{ 1, 2 }) |n| {
        for (0..n) |k| {
            const from = 30 + 4 / @as(f32, @floatFromInt(n)) * @as(f32, @floatFromInt(k));
            const b = cuboid(.{ from, 12, 25 }, .{ from + 4 / @as(f32, @floatFromInt(n)), 15, 28 });
            ok(p.pyr_create_mesh(ctx, &b, 36, null, null, 12, &(@as([12]u16, @splat(6))), &mesh[k]));
            ok(p.pyr_add_instance(ctx, mesh[k], &eye, &id[k]));
        }
        ok(p.pyr_commit(ctx, null));
        classes(near, if (n == 1) &one else &with);
        for (0..n) |k| {
            ok(p.pyr_remove_instance(ctx, id[k]));
            ok(p.pyr_destroy_mesh(ctx, mesh[k]));
        }
    }
    var seams: usize = 0;
    for (one, with) |a, b| seams += @intFromBool(a != b);

    // grauer Boden in der Sonne, darüber eine rote Scheibe ohne Brechung: je Einheit bleiben 0,9 / 0,2 / 0,2
    ok(p.pyr_set_cells(ctx, &.{ 20, 4, 30 }, &.{ 24, 20, 1 }, &@as([24 * 20]u32, @splat(0))));
    var ground: u32 = 0;
    ok(p.pyr_create_cell(ctx, &@as([4096]u16, @splat(8)), &ground));
    ok(p.pyr_set_cells(ctx, &.{ 20, 4, 20 }, &.{ 24, 1, 24 }, &@as([24 * 24]u32, @splat(ground))));
    const over = cuboid(.{ 24, 8, 24 }, .{ 40, 9, 40 });
    ok(p.pyr_create_mesh(ctx, &over, 36, null, null, 12, &(@as([12]u16, @splat(7))), &mesh[0]));
    const down = look(.{ 32, 7, 31.9 }, .{ 32, 5, 32 });
    // dasselbe Bild muss entstehen, wenn statt der Scheibe die Sonne gefärbt ist
    var lit: [2][4]u8 = undefined;
    for (&lit, 0..) |*o, k| {
        ok(p.pyr_set_sun(ctx, &.{ 0.05, 1, 0 }, if (k == 1) &.{ 10, 10, 10 } else &.{ 9, 2, 2 }));
        if (k == 1) ok(p.pyr_add_instance(ctx, mesh[0], &eye, &id[0]));
        ok(p.pyr_commit(ctx, null));
        for (0..32) |i| ok(p.pyr_render(ctx, &down, &.{ .bounces = 0, .flags = if (i == 0) 6 else 4, .glow = 0, .exposure = 0.2 }, null));
        ok(p.pyr_read_image(ctx, @ptrCast(&img), @sizeOf(@TypeOf(img))));
        o.* = img[h / 2 * w + w / 2];
    }
    var tint: u32 = 0;
    for (lit[0], lit[1]) |a, b| tint = @max(tint, @abs(@as(i32, a) - b));
    ok(p.pyr_remove_instance(ctx, id[0]));
    ok(p.pyr_destroy_mesh(ctx, mesh[0]));
    ok(p.pyr_set_cells(ctx, &.{ 20, 4, 20 }, &.{ 24, 1, 24 }, &@as([24 * 24]u32, @splat(0))));
    ok(p.pyr_commit(ctx, null));
    report("Glas bricht, stößt nahtlos an und färbt", unseen < w * h / 200 and bent < w * h / 100 and moved > w * h / 50 and seams < w * h / 200 and tint < 4 and lit[0][2] > lit[0][1] + 40, "ohne Brechung {d}, versetzt {d} (Versatz {d}), Naht {d} Pixel falsch, Farbe {any} statt {any}", .{ unseen, bent, moved, seams, lit[1], lit[0] });

    // unter Wasser: Glas, das so bricht wie Wasser, ist dort unsichtbar, anderes nicht; und ein Kasten Luft gibt es nicht
    var water: u32 = 0;
    ok(p.pyr_create_cell(ctx, &@as([4096]u16, @splat(9)), &water));
    var pattern: [24 * 24]u32 = undefined;
    for (&pattern, 0..) |*c, i| c.* = cells[(i % 24 + i / 24 * 2 + i / 24 / 3) % 3];
    ok(p.pyr_set_cells(ctx, &.{ 20, 4, 20 }, &.{ 24, 1, 24 }, &pattern));
    ok(p.pyr_set_cells(ctx, &.{ 20, 5, 20 }, &.{ 24, 3, 24 }, &@as([24 * 24 * 3]u32, @splat(water))));
    const dive = look(.{ 32, 13, 28 }, .{ 32, 6, 32 });
    ok(p.pyr_commit(ctx, null));
    classes(dive, &plain);
    var differs: [2]usize = @splat(0);
    for (&differs, [2]u16{ 10, 6 }) |*n, m| {
        soup.clearRetainingCapacity();
        try sphere(&soup, &.{ 1.2, 0, 0, 32, 0, 1.2, 0, 6.5, 0, 0, 1.2, 32 });
        ok(p.pyr_create_mesh(ctx, soup.items.ptr, @intCast(soup.items.len), null, null, @intCast(soup.items.len / 3), &(@as([1600]u16, @splat(m))), &mesh[0]));
        ok(p.pyr_add_instance(ctx, mesh[0], &eye, &id[0]));
        ok(p.pyr_commit(ctx, null));
        classes(dive, &with);
        for (plain, with) |x, y| n.* += @intFromBool(x != y);
        ok(p.pyr_remove_instance(ctx, id[0]));
        ok(p.pyr_destroy_mesh(ctx, mesh[0]));
    }
    report("Glas unter Wasser", differs[0] < w * h / 500 and differs[1] > w * h / 200, "wie Wasser {d}, wie Glas {d} Pixel anders", .{ differs[0], differs[1] });
}

/// Eine Glaskugel bündelt die Sonne auf dem Boden so, wie Photonen auf der CPU es sagen
fn caustic() !void {
    const gpa = std.heap.c_allocator;
    ok(p.pyr_set_material(ctx, 1, &.{ .color = .{ 0.2, 0.2, 0.2 } }));
    ok(p.pyr_set_material(ctx, 2, &.{ .color = .{ 1, 1, 1 }, .kind = 3 }));
    ok(p.pyr_set_environment(ctx, 64, @ptrCast(&@as([64 * 64][4]f32, @splat(.{ 0, 0, 0, 1 })))));
    var ground: u32 = 0;
    ok(p.pyr_create_cell(ctx, &@as([4096]u16, @splat(1)), &ground));
    ok(p.pyr_set_cells(ctx, &.{ 20, 4, 20 }, &.{ 24, 1, 24 }, &@as([24 * 24]u32, @splat(ground))));
    const sun = norm(.{ 0.4, 1, 0.2 });
    const middle = V3{ 32, 6.6, 32 };
    const cam = look(.{ 28, 7.2, 27 }, .{ 31.4, 5, 31.7 });
    const n = 128;
    const at = struct {
        fn f(i: usize, j: usize) [3]f32 {
            const a = @as(f32, @floatFromInt(i % (2 * n))) / n * std.math.pi;
            const b = @as(f32, @floatFromInt(j)) / n * std.math.pi;
            const r: f32 = if (j == 0 or j == n) 0 else @sin(b);
            return .{ r * @cos(a), @cos(b), r * @sin(a) };
        }
    }.f;
    var corners: std.ArrayList([3]f32) = .empty;
    defer corners.deinit(gpa);
    for (0..n) |j| for (0..2 * n) |i| for ([6][2]usize{ .{ 0, 0 }, .{ 1, 0 }, .{ 1, 1 }, .{ 0, 0 }, .{ 1, 1 }, .{ 0, 1 } }) |k| try corners.append(gpa, at(i + k[0], j + k[1]));
    const mats = try gpa.alloc(u16, corners.items.len / 3);
    defer gpa.free(mats);
    @memset(mats, 2);
    var mesh: u32 = 0;
    var id: u32 = 0;
    // so hell ist der Boden im Bild bei so viel Sonne
    const steps = 46;
    var tone: [steps]f32 = undefined;
    const shot = struct {
        fn f(c: p.Camera, light: V3, frames: usize) void {
            ok(p.pyr_set_sun(ctx, &.{ 0.4, 1, 0.2 }, &@as([3]f32, light)));
            ok(p.pyr_commit(ctx, null));
            for (0..frames) |i| ok(p.pyr_render(ctx, &c, &.{ .flags = if (i == 0) 2 else 0, .glow = 0 }, null));
            ok(p.pyr_read_image(ctx, @ptrCast(&img), @sizeOf(@TypeOf(img))));
        }
    }.f;
    for (&tone, 0..) |*o, i| {
        shot(cam, @splat(0.5 * std.math.pow(f32, 1.25, @as(f32, @floatFromInt(i)) - 28)), 3);
        o.* = @floatFromInt(img[h / 2 * w + w / 2][1]);
    }
    ok(p.pyr_create_mesh(ctx, corners.items.ptr, @intCast(corners.items.len), null, corners.items.ptr, @intCast(mats.len), mats.ptr, &mesh));
    ok(p.pyr_add_instance(ctx, mesh, &.{ 1, 0, 0, middle[0], 0, 1, 0, middle[1], 0, 0, 1, middle[2] }, &id));
    shot(cam, @splat(0.5), 80);
    // Photonen: gleichmäßig über den Querschnitt, bis auf den Boden
    const cells = 200;
    const texel = 0.02;
    const map = try gpa.alloc(f32, cells * cells);
    defer gpa.free(map);
    @memset(map, 0);
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    const u = norm(cross(sun, .{ 0, 0, 1 }));
    const v = cross(sun, u);
    const photons = 6_000_000;
    const corner = V3{ 31.36 - 2, 5, 31.68 - 2 };
    for (0..photons) |_| {
        const a = r.float(f32) * 2 - 1;
        const b = r.float(f32) * 2 - 1;
        if (a * a + b * b >= 1) continue;
        const k = 0.0047 * @sqrt(r.float(f32));
        const e = r.float(f32) * std.math.tau;
        const d = -norm(sun + u * @as(V3, @splat(k * @cos(e))) + v * @as(V3, @splat(k * @sin(e))));
        const q1 = u * @as(V3, @splat(a)) + v * @as(V3, @splat(b)) - d * @as(V3, @splat(@sqrt(1 - a * a - b * b)));
        const c1 = -dot(d, q1);
        const t1 = @sqrt(1 - (1 - c1 * c1) / 2.25);
        const in = d * @as(V3, @splat(1.0 / 1.5)) + q1 * @as(V3, @splat(c1 / 1.5 - t1));
        const q2 = q1 + in * @as(V3, @splat(-2 * dot(q1, in)));
        const c2 = dot(in, q2);
        const t2 = @sqrt(@max(0, 1 - (1 - c2 * c2) * 2.25));
        const out = in * @as(V3, @splat(1.5)) + q2 * @as(V3, @splat(t2 - 1.5 * c2));
        if (out[1] > -0.01) continue;
        const f1 = 0.04 + 0.96 * std.math.pow(f32, 1 - c1, 5);
        const f2 = 0.04 + 0.96 * std.math.pow(f32, 1 - t2, 5);
        const p2 = middle + q2;
        const ground_ = (p2 + out * @as(V3, @splat((p2[1] - 5) / -out[1])) - corner) / @as(V3, @splat(texel));
        if (ground_[0] < 0 or ground_[2] < 0 or ground_[0] >= cells or ground_[2] >= cells) continue;
        map[@as(usize, @intFromFloat(ground_[2])) * cells + @as(usize, @intFromFloat(ground_[0]))] += (1 - f1) * (1 - f2);
    }
    // je Photon 4 / photons Fläche quer zur Sonne; auf dem Boden ist sie um den Kosinus größer
    for (map) |*x| x.* *= 4.0 / @as(f32, photons) / sun[1] / (texel * texel);
    const f = norm(cam.forward);
    const right = norm(cross(f, cam.up));
    const up = cross(right, f);
    const t = @tan(cam.fov_y / 2);
    var sums: [3]f64 = @splat(0); // Bild, CPU, Unterschied
    var most: [2]f32 = @splat(0);
    var pixels: usize = 0;
    for (0..h) |y| for (0..w) |x| {
        const a = ((@as(f32, @floatFromInt(x)) + 0.5) / w * 2 - 1) * t * w / h;
        const b = (1 - (@as(f32, @floatFromInt(y)) + 0.5) / h * 2) * t;
        const d = norm(f + right * @as(V3, @splat(a)) + up * @as(V3, @splat(b)));
        if (d[1] > -0.05) continue;
        const o = @as(V3, cam.eye) - middle;
        const m = dot(o, d);
        if (m * m - dot(o, o) + 1.05 > 0) continue; // die Kugel davor
        const g = @as(V3, cam.eye) + d * @as(V3, @splat((cam.eye[1] - 5) / -d[1]));
        const s = (g - corner) / @as(V3, @splat(texel));
        const z = (g - V3{ 31.36, 5, 31.68 }) * V3{ 1, 0, 1 };
        if (dot(z, z) > 0.8 * 0.8) continue; // im Schatten der Kugel, wo kein Licht daneben vorbeikommt
        var want: f32 = 0;
        for (0..3) |j| for (0..3) |i| {
            want += map[(@as(usize, @intFromFloat(s[2])) + j - 1) * cells + @as(usize, @intFromFloat(s[0])) + i - 1] / 9;
        };
        const value: f32 = @floatFromInt(img[y * w + x][1]);
        var i: usize = 1;
        while (i + 1 < steps and tone[i] < value) i += 1;
        const share = std.math.clamp((value - tone[i - 1]) / @max(tone[i] - tone[i - 1], 1e-3), 0, 1);
        const got = std.math.pow(f32, 1.25, @as(f32, @floatFromInt(i - 1)) + share - 28);
        sums[0] += got;
        sums[1] += want;
        sums[2] += @abs(got - want);
        most = .{ @max(most[0], got), @max(most[1], want) };
        pixels += 1;
    };
    report("Glaskugel bündelt die Sonne wie Photonen auf der CPU", pixels > 400 and @abs(sums[0] / sums[1] - 1) < 0.1 and sums[2] / sums[1] < 0.2, "{d} Pixel, Licht {d:.3} statt {d:.3}, Unterschied {d:.1} %, hellster {d:.1} statt {d:.1}", .{ pixels, sums[0] / @as(f64, @floatFromInt(pixels)), sums[1] / @as(f64, @floatFromInt(pixels)), 100 * sums[2] / sums[1], most[0], most[1] });
}

/// Teilchen: richtig groß am richtigen Ort, nahe vor fernen, hinter Wänden verdeckt, im Licht wie die Welt;
/// ohne sie ist das Bild das alte
fn particles() !void {
    for (1..4) |i| ok(p.pyr_set_material(ctx, @intCast(i), &.{ .color = .{ @floatFromInt(@intFromBool(i % 3 == 1)), @floatFromInt(@intFromBool(i % 3 == 2)), @floatFromInt(@intFromBool(i % 3 == 0)) }, .emission = 4 }));
    var blue: u32 = 0;
    ok(p.pyr_create_cell(ctx, &@as([4096]u16, @splat(3)), &blue));
    ok(p.pyr_set_cells(ctx, &.{ 10, 2, 30 }, &.{ 44, 28, 1 }, &@as([44 * 28]u32, @splat(blue)))); // blaue Wand
    ok(p.pyr_commit(ctx, null));
    const cam = look(.{ 32, 16, 20 }, .{ 32, 16, 30 });
    const red = [3]f32{ 1, 0, 0 };
    const green = [3]f32{ 0, 1, 0 };
    var before: [w * h]u8 = undefined;
    var with: [w * h]u8 = undefined;
    classes(cam, &before);
    var count: [4]usize = @splat(0);
    const list = [_]p.Particle{
        .{ .position = .{ 32, 16, 28 }, .size = 2, .color = red, .emission = 4 }, // von der grünen halb verdeckt
        .{ .position = .{ 32, 16, 24 }, .size = 0.5, .color = green, .emission = 4 },
        .{ .position = .{ 36, 16, 33 }, .size = 1, .color = red, .emission = 4 }, // hinter der Wand
        .{ .position = .{ 28.5, 16, 28 }, .size = 0.5, .axis = .{ 0, 3, 0 }, .color = green, .emission = 4 },
        .{ .position = .{ 32, 16, 10 }, .size = 1, .color = red, .emission = 4 }, // hinter der Kamera
    };
    ok(p.pyr_set_particles(ctx, &list, list.len));
    classes(cam, &with);
    for (with) |x| count[x] += 1;
    // Pixel je Einheit im Abstand 1
    const scale = @as(f32, h) / 2 / @tan(cam.fov_y / 2);
    const disc = struct {
        fn f(r: f32) f32 {
            return std.math.pi * r * r;
        }
    }.f;
    const small = disc(0.25 * scale / 4);
    const want = [2]f32{ disc(scale / 8) - small, small + disc(0.25 * scale / 8) + 0.5 * scale / 8 * 3 * scale / 8 };
    const got = [2]f32{ @floatFromInt(count[1]), @floatFromInt(count[2]) };
    const middle = with[h / 2 * w + w / 2];
    // ein Bild als Teilchen: links rot, rechts durchsichtig
    var picture: [16][4]u8 = undefined;
    for (&picture, 0..) |*q, i| q.* = .{ 255, 0, 0, if (i % 4 < 2) 255 else 0 };
    ok(p.pyr_set_sprite(ctx, 5, 4, &picture));
    ok(p.pyr_set_particles(ctx, &.{.{ .position = .{ 32, 16, 28 }, .size = 4, .emission = 4, .sprite = 5 }}, 1));
    classes(cam, &with);
    const left = with[h / 2 * w + w / 2 - 20];
    const right = with[h / 2 * w + w / 2 + 20];
    // sehr viele, überall
    const many = try std.heap.c_allocator.alloc(p.Particle, 200_000);
    defer std.heap.c_allocator.free(many);
    var prng = std.Random.DefaultPrng.init(1);
    const r = prng.random();
    for (many, 1..) |*q, i| q.* = .{ .position = .{ 20 + 24 * r.float(f32), 6 + 20 * r.float(f32), 21 + 30 * r.float(f32) }, .size = 0.02 + r.float(f32) * 0.3, .softness = r.float(f32), .opacity = r.float(f32), .id = @intCast(i) };
    for (0..3) |_| {
        ok(p.pyr_set_particles(ctx, many.ptr, @intCast(many.len)));
        ok(p.pyr_render(ctx, &cam, null, null));
    }
    ok(p.pyr_set_particles(ctx, null, 0));
    classes(cam, &with);
    var wrong: usize = 0;
    for (before, with) |a, b| wrong += @intFromBool(a != b);
    const refused = p.pyr_set_particles(ctx, &.{.{ .position = .{ 0, 0, 0 }, .size = 0 }}, 1);
    report("Teilchen", @abs(got[0] / want[0] - 1) < 0.03 and @abs(got[1] / want[1] - 1) < 0.03 and middle == 2 and left == 1 and right == 3 and wrong == 0 and refused == 2, "{d:.0} und {d:.0} Pixel statt {d:.0} und {d:.0}, Mitte {d}, Bild {d}/{d}, danach {d} anders", .{ got[0], got[1], want[0], want[1], middle, left, right, wrong });
}

/// Was Teilchen mit ihrer Umgebung tun: Schatten werfen, sie anleuchten, in Spiegeln und hinter Glas zu sehen sein
fn aura() !void {
    ok(p.pyr_set_material(ctx, 1, &.{ .color = .{ 0.6, 0.6, 0.6 } }));
    ok(p.pyr_set_material(ctx, 2, &.{ .color = .{ 0.9, 0.9, 0.9 }, .kind = 2 }));
    ok(p.pyr_set_material(ctx, 3, &.{ .color = .{ 1, 1, 1 }, .kind = 3 }));
    var cells: [2]u32 = undefined;
    for (&cells, 1..) |*c, i| ok(p.pyr_create_cell(ctx, &@as([4096]u16, @splat(@intCast(i))), c));
    var floor: [32 * 32]u32 = undefined;
    for (&floor, 0..) |*c, i| c.* = cells[@intFromBool(i % 32 >= 16)]; // links grau, rechts Spiegel
    ok(p.pyr_set_cells(ctx, &.{ 16, 4, 16 }, &.{ 32, 1, 32 }, &floor));
    const pane = cuboid(.{ 28, 20, 24 }, .{ 36, 28, 26 });
    var mesh: u32 = 0;
    var id: u32 = 0;
    ok(p.pyr_create_mesh(ctx, &pane, 36, null, null, 12, &(@as([12]u16, @splat(3))), &mesh));
    ok(p.pyr_add_instance(ctx, mesh, &.{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 }, &id));
    const down = look(.{ 24, 7, 31.9 }, .{ 24, 5, 32 });
    const over = look(.{ 40, 8, 28 }, .{ 40, 5, 32 });
    const through = look(.{ 32, 24, 20 }, .{ 32, 24, 30 });
    const black = p.Particle{ .position = .{ 24.75, 20, 32 }, .size = 3, .color = .{ 0, 0, 0 }, .softness = 0.05 };
    var beside_ = black;
    beside_.position[0] += 5;
    const ember = p.Particle{ .position = .{ 26, 7, 32 }, .size = 1, .color = .{ 1, 0, 0 }, .emission = 40 };
    var mirrored = ember;
    mirrored.position = .{ 40, 8, 36 };
    var behind = ember;
    behind.position = .{ 32, 24, 29 };
    const nothing = p.Particle{ .position = .{ 60, 30, 60 }, .size = 0.1 };
    const cases = [_]struct { cam: p.Camera, sun: f32, what: p.Particle }{
        .{ .cam = down, .sun = 10, .what = nothing }, .{ .cam = down, .sun = 10, .what = black },     .{ .cam = down, .sun = 10, .what = beside_ },
        .{ .cam = down, .sun = 0, .what = nothing },  .{ .cam = down, .sun = 0, .what = ember },      .{ .cam = over, .sun = 0, .what = nothing },
        .{ .cam = over, .sun = 0, .what = mirrored }, .{ .cam = through, .sun = 0, .what = nothing }, .{ .cam = through, .sun = 0, .what = behind },
    };
    var got: [cases.len][3]i32 = undefined;
    for (cases, &got) |c, *o| {
        ok(p.pyr_set_sun(ctx, &.{ 0.05, 1, 0 }, &@as([3]f32, @splat(c.sun))));
        ok(p.pyr_commit(ctx, null));
        for (0..32) |i| {
            ok(p.pyr_set_particles(ctx, &.{c.what}, 1));
            ok(p.pyr_render(ctx, &c.cam, &.{ .flags = if (i == 0) 6 else 4, .glow = 0, .exposure = 0.2 }, null));
        }
        ok(p.pyr_read_image(ctx, @ptrCast(&img), @sizeOf(@TypeOf(img))));
        for (o, 0..) |*x, k| x.* = img[h / 2 * w + w / 2][k];
    }
    const near = struct {
        fn f(a: [3]i32, b: [3]i32) bool {
            return @abs(a[0] - b[0]) < 4 and @abs(a[1] - b[1]) < 4 and @abs(a[2] - b[2]) < 4;
        }
    }.f;
    const shade = got[1][1] < got[0][1] - 60 and near(got[0], got[2]);
    const glow = got[4][2] > got[3][2] + 25 and got[4][1] < got[3][1] + 8; // Bild: blau, grün, rot
    const mirror = got[6][2] > got[6][1] + 60 and got[5][2] < got[5][1] + 20;
    const clear = got[8][2] > got[8][1] + 60 and got[7][2] < got[7][1] + 20;
    report("Teilchen: Schatten, Schein, Spiegel, Glas", shade and glow and mirror and clear, "{any}", .{got});
}

fn reference() !void {
    var cell: u32 = 0;
    const v: [4096]u16 = @splat(2);
    ok(p.pyr_create_cell(ctx, &v, &cell));
    var floor: [64 * 64]u32 = @splat(cell);
    ok(p.pyr_set_cells(ctx, &.{ 0, 8, 0 }, &.{ 64, 1, 64 }, &floor));
    var wall: [20 * 12]u32 = @splat(cell);
    ok(p.pyr_set_cells(ctx, &.{ 20, 9, 40 }, &.{ 20, 12, 1 }, &wall));
    ok(p.pyr_set_lights(ctx, &.{ .{ .position = .{ 27, 12, 36 }, .intensity = 9, .color = .{ 1, 0.6, 0.3 } }, .{ .position = .{ 35, 11, 33 }, .intensity = 9, .color = .{ 0.3, 0.6, 1 } } }, 2));
    ok(p.pyr_commit(ctx, null));
    const cam = look(.{ 24, 18, 14 }, .{ 30, 13, 36 });
    ok(p.pyr_render_reference(ctx, &cam, &.{ .bounces = 12 }, 600));
    const n = w * h * 3;
    const alloc = std.heap.c_allocator;
    const a = try alloc.alloc(f32, n);
    defer alloc.free(a);
    const b = try alloc.alloc(f32, n);
    defer alloc.free(b);
    ok(p.pyr_read_light(ctx, 1, a.ptr, n));
    // eine kurze Sicht zeigt nur noch den Himmel, eine lange ändert nichts
    var rough: [4]f64 = undefined; // das Rauschen nimmt von Mal zu Mal ab: die lange Sicht liegt zwischen zwei endlosen
    for ([_]f32{ 0, 1000, 0, 1 }, &rough) |reach, *o| {
        const s = p.Settings{ .flags = 2, .reach = reach };
        for (0..8) |_| ok(p.pyr_render(ctx, &cam, &s, null));
        ok(p.pyr_read_light(ctx, 0, b.ptr, n));
        o.* = 0;
        for (b[3..n], b[0 .. n - 3]) |x, y| o.* += @abs(x - y);
    }
    report("Sichtweite der Kamera", rough[1] < 1.02 * rough[0] and rough[1] > 0.98 * rough[2] and rough[3] < 0.2 * rough[2], "{d:.0} {d:.0} {d:.0} {d:.0}", .{ rough[0], rough[1], rough[2], rough[3] });
    for ([_]u32{ 0, 1 }) |flags| {
        const s = p.Settings{ .flags = flags };
        for (0..80) |_| ok(p.pyr_render(ctx, &cam, &s, null));
        ok(p.pyr_read_light(ctx, 0, b.ptr, n));
        var sa: f64 = 0;
        var sb: f64 = 0;
        var e: f64 = 0;
        for (a, b) |x, y| {
            sa += x;
            sb += y;
            e += (x - y) * (x - y);
        }
        const bias = sb / sa - 1;
        const rmse = @sqrt(e / n) / (sa / n);
        report(if (flags == 0) "Echtzeit gegen Referenz (ReSTIR)" else "Echtzeit gegen Referenz (ohne)", @abs(bias) < 0.03 and rmse < 0.25, "Mittel {d:.2} %, RMSE {d:.1} %", .{ bias * 100, rmse * 100 });
    }
}
