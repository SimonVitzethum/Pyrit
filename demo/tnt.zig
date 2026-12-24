//! TNT wie im Spiel: ein Würfel daraus brennt durch, bis nichts mehr da ist. Jede Explosion schickt
//! 1352 Strahlen aus, die an den Blöcken Kraft verlieren; getroffenes TNT zündet 10 bis 29 Takte später
//! und wird bis dahin von den anderen herumgeworfen. Ein eigener Faden rechnet 20 Takte je Sekunde
//! voraus; die Bilder dazwischen übernehmen, was sich geändert hat, in gleichen Teilen.
const std = @import("std");
const p = @import("pyrit");
const landm = @import("land.zig");
const minecraft = @import("minecraft.zig");
const regions = @import("regions.zig");
const worldm = @import("world.zig");
const dustm = @import("dust.zig");
const check = worldm.check;
const Allocator = std.mem.Allocator;
const V3 = worldm.V3;
const tall = regions.tall;

const threads = 8;
/// Platz um den Würfel, in dem Blöcke zu Schaden kommen
const margin = 96;
const tick_s = 0.05;
/// So viele fliegende zeigt ein Bild höchstens; darüber fehlen zuerst die in der Ferne
const most_bodies = 8_000;
const whole_near = 24; // Blöcke, ab denen es weniger werden

const Primed = struct { at: V3, before: V3, v: V3, fuse: i32, id: u32 };
const Body = struct { a: V3, b: V3, id: u32, white: bool, swell: f32, rank: f32 };
const Done = struct { at: [3]i32, cells: *[4096]u16, data: ?[]align(8) u8 };

const Tick = struct {
    done: std.ArrayList(Done) = .empty,
    bodies: std.ArrayList(Body) = .empty,
    booms: std.ArrayList(V3) = .empty,
    broken: std.ArrayList([2]V3) = .empty, // zerstörter Block, Mitte seiner Explosion
    boom_count: usize = 0,
    ms: f64 = 0,
};

pub const Tnt = struct {
    gpa: Allocator,
    ctx: *p.Context,
    land: *landm.Land,
    lo: [3]i32,
    n: [3]usize,
    cells: []u16, // x + n0 (z + n2 y)
    hit: []u8, // in diesem Takt zerstört
    boomed: []u8, // hier ging in diesem Takt schon eine los
    bricks: []u16, // Blöcke je 8³
    push: [][4]f32, // je 4³: Summe der Mitten und Zahl der Explosionen
    pushed: std.ArrayList(usize) = .empty, // wo das nicht null ist
    kicks: []V3,
    loss: []f32, // Kraft, die ein Strahl je Schritt an dieser Zelle verliert
    kind: u16,
    primed: std.ArrayList(Primed) = .empty,
    named: u32 = 0,
    r: std.Random.DefaultPrng = .init(5),
    meshes: [2]u32,
    now: Tick = .{},
    next: Tick = .{},
    sent: usize = 0,
    worker: ?std.Thread = null,
    failed: ?anyerror = null,
    lit: bool = false,
    over: bool = false,
    part: f32 = 0, // des Takts, der gerade gezeigt wird
    movers: std.ArrayList(p.Mover) = .empty,
    left: usize,
    ticks: u32 = 0,
    slowest: f64 = 0,
    finished: std.atomic.Value(bool) = .init(true),
    most: usize = 0,
    eye: V3 = @splat(0),
    crowd: std.ArrayList(Body) = .empty,

    /// Stellt einen Würfel mit `edge` Blöcken Kante auf; `at`: Mitte seiner Unterseite
    pub fn open(gpa: Allocator, ctx: *p.Context, dir: []const u8, land: *landm.Land, at: [3]i32, edge: u32) !*Tnt {
        const pack = &land.pack;
        const loss = try gpa.alloc(f32, land.t.parts.len);
        @memset(loss, 0);
        var kind: u16 = 0;
        const names = try regions.load(gpa, dir, "zustaende.txt");
        defer gpa.free(names);
        var it = std.mem.splitScalar(u8, names, '\n');
        for (pack.states) |q| {
            const name = it.next() orelse break;
            const hard = if (q.liquid != 0) 100 else resistance(name);
            for ([_]u16{ q.cube, q.full, q.cell }) |k| if (k != 0) {
                loss[k] = (hard + 0.3) * 0.3;
            };
            if (std.mem.startsWith(u8, name, "minecraft:tnt|unstable=false")) kind = q.cell;
        }
        if (kind == 0) return error.NoTnt;
        const e: i32 = @intCast(edge);
        const from = [3]i32{ at[0] - @divFloor(e, 2), @min(at[1], tall - e), at[2] - @divFloor(e, 2) };
        try land.change(from, .{ from[0] + e - 1, from[1] + e - 1, from[2] + e - 1 }, kind, struct {
            fn f(k: u16, _: [3]i32, _: u16) u16 {
                return k;
            }
        }.f);
        try land.show();
        const lo = [3]i32{ (from[0] - margin) & ~@as(i32, 15), 0, (from[2] - margin) & ~@as(i32, 15) };
        const wide: usize = @intCast((e + 2 * margin + 31) & ~@as(i32, 15));
        const n = [3]usize{ wide, tall, wide };
        const all = wide * wide * tall;
        const s = try gpa.create(Tnt);
        s.* = .{ .gpa = gpa, .ctx = ctx, .land = land, .lo = lo, .n = n, .cells = try gpa.alloc(u16, all), .hit = try gpa.alloc(u8, all), .boomed = try gpa.alloc(u8, all), .bricks = try gpa.alloc(u16, all / 512), .push = try gpa.alloc([4]f32, all / 64), .kicks = try gpa.alloc(V3, all / 64), .loss = loss, .kind = kind, .meshes = try bodies(gpa, ctx, pack, kind), .left = @as(usize, edge) * edge * edge };
        @memset(s.hit, 0);
        @memset(s.push, @splat(0));
        @memset(s.boomed, 0);
        @memset(s.bricks, 0);
        for (0..wide / 16) |cz| for (0..wide / 16) |cx| {
            const c = try land.chunk(.{ (lo[0] >> 4) + @as(i32, @intCast(cx)), (lo[2] >> 4) + @as(i32, @intCast(cz)) });
            for (0..tall) |y| for (0..16) |z| for (0..16) |x| {
                const k = c[x + 16 * (z + 16 * y)];
                const g = [3]usize{ cx * 16 + x, y, cz * 16 + z };
                s.cells[s.index(g)] = k;
                s.bricks[s.brick(g)] += @intFromBool(k != 0);
            };
        };
        // von oben in der Mitte gezündet
        try s.prime(.{ @intCast(from[0] + @divFloor(e, 2) - lo[0]), @intCast(from[1] + e - 1), @intCast(from[2] + @divFloor(e, 2) - lo[2]) }, 20);
        return s;
    }

    pub fn deinit(s: *Tnt) void {
        const waiting = s.worker != null;
        s.wait() catch {};
        const gpa = s.gpa;
        for (s.now.done.items[s.sent..]) |d| s.drop(d);
        if (waiting) for (s.next.done.items) |d| s.drop(d);
        for ([_]*Tick{ &s.now, &s.next }) |t| {
            t.done.deinit(gpa);
            t.bodies.deinit(gpa);
            t.booms.deinit(gpa);
            t.broken.deinit(gpa);
        }
        gpa.free(s.cells);
        gpa.free(s.hit);
        gpa.free(s.boomed);
        gpa.free(s.bricks);
        gpa.free(s.push);
        gpa.free(s.kicks);
        s.pushed.deinit(gpa);
        gpa.free(s.loss);
        s.primed.deinit(gpa);
        s.movers.deinit(gpa);
        s.crowd.deinit(gpa);
        gpa.destroy(s);
    }
    fn drop(s: *Tnt, d: Done) void {
        s.gpa.destroy(d.cells);
        if (d.data) |x| s.gpa.free(x);
    }

    fn index(s: *const Tnt, g: [3]usize) usize {
        return g[0] + s.n[0] * (g[2] + s.n[2] * g[1]);
    }
    fn brick(s: *const Tnt, g: [3]usize) usize {
        return g[0] / 8 + s.n[0] / 8 * (g[2] / 8 + s.n[2] / 8 * (g[1] / 8));
    }
    /// Stelle im Ausschnitt, wenn sie darin liegt
    fn cellAt(s: *const Tnt, q: V3) ?[3]usize {
        var g: [3]usize = undefined;
        const floor: V3 = @floor(q);
        const low: [3]f32 = floor;
        for (&g, low, s.n) |*o, x, n| {
            if (!(x >= 0 and x < @as(f32, @floatFromInt(n)))) return null;
            o.* = @intFromFloat(x);
        }
        return g;
    }
    /// Gibt es in diesem Achtel um `c`, so weit Strahlen reichen, noch etwas?
    fn any(s: *const Tnt, c: V3, up: [3]bool) bool {
        var lo: [3]usize = undefined;
        var hi: [3]usize = undefined;
        const mid: [3]f32 = c;
        for (&lo, &hi, mid, up, s.n) |*a, *b, x, u, n| {
            a.* = @as(usize, @intFromFloat(@max(0, if (u) x else x - 7))) / 8;
            b.* = @as(usize, @intFromFloat(@min(@as(f32, @floatFromInt(n - 1)), if (u) x + 7 else x))) / 8;
        }
        for (lo[1]..hi[1] + 1) |y| for (lo[2]..hi[2] + 1) |z| for (lo[0]..hi[0] + 1) |x| if (s.bricks[x + s.n[0] / 8 * (z + s.n[2] / 8 * y)] != 0) return true;
        return false;
    }
    fn solid(s: *const Tnt, q: V3) bool {
        const g = s.cellAt(q) orelse return false;
        const k = s.cells[s.index(g)];
        return k != 0 and s.land.t.solid[k];
    }

    fn prime(s: *Tnt, g: [3]usize, fuse: i32) !void {
        const r = s.r.random();
        const a = r.float(f32) * std.math.tau;
        const at = V3{ @as(f32, @floatFromInt(g[0])) + 0.5, @floatFromInt(g[1]), @as(f32, @floatFromInt(g[2])) + 0.5 };
        s.named = s.named % 0xfffffe + 1;
        try s.primed.append(s.gpa, .{ .at = at, .before = at, .v = .{ -@sin(a) * 0.02, 0.2, -@cos(a) * 0.02 }, .fuse = fuse, .id = s.named });
        const i = s.index(g);
        if (s.cells[i] != 0) s.bricks[s.brick(g)] -= 1;
        s.cells[i] = 0;
    }

    // ------------------------------------------------------------ ein Takt

    fn run(s: *Tnt) void {
        s.advance() catch |e| {
            s.failed = e;
        };
    }
    const Move = struct {
        s: *Tnt,
        fn run(q: Move, k: usize) void {
            const s = q.s;
            const list = s.primed.items;
            for (list[k * part_size .. @min(list.len, (k + 1) * part_size)]) |*x| {
                x.before = x.at;
                var at: [3]f32 = x.at;
                var v: [3]f32 = x.v;
                v[1] -= 0.04;
                for (0..3) |a| { // Achse für Achse, bis etwas im Weg ist
                    var probe = at;
                    probe[1] += 0.49;
                    probe[a] += v[a] + @as(f32, if (v[a] > 0) 0.49 else -0.49);
                    if (!s.solid(probe)) {
                        at[a] += v[a];
                    } else if (a == 1) {
                        if (v[1] < 0) at[1] = @floor(probe[1]) + 1;
                        v = .{ v[0] * 0.7, v[1] * -0.5, v[2] * 0.7 };
                    } else v[a] = 0;
                }
                x.at = at;
                x.v = v;
                x.v *= @splat(0.98);
                x.fuse -= 1;
            }
        }
    };
    const part_size = 2048;

    const Rays = struct {
        s: *Tnt,
        list: []const V3,
        stride: usize, // gehen sehr viele zugleich los, genügen von jeder weniger Strahlen
        seed: u64,
        out: *[threads]std.ArrayList([2]u32), // Zelle, Explosion
        next: *std.atomic.Value(usize),
        failed: *std.atomic.Value(bool),
        fn run(q: Rays, me: usize) void {
            while (true) {
                const i = q.next.fetchAdd(1, .monotonic);
                if (i >= q.list.len) return;
                q.one(me, i) catch q.failed.store(true, .monotonic);
            }
        }
        fn one(q: Rays, me: usize, i: usize) !void {
            const s = q.s;
            const c = q.list[i];
            // Achtel, in denen schon alles weg ist, brauchen keine Strahlen
            var full: [8]bool = undefined;
            var near = false;
            for (&full, 0..) |*o, k| {
                o.* = s.any(c, .{ k & 1 != 0, k & 2 != 0, k & 4 != 0 });
                near = near or o.*;
            }
            if (!near) return;
            var prng = std.Random.DefaultPrng.init(q.seed +% i);
            const r = prng.random();
            var j0 = r.uintLessThan(usize, q.stride);
            while (j0 < directions.len) : (j0 += q.stride) {
                const d = directions[j0];
                if (!full[@as(usize, @intFromBool(d[0] > 0)) + 2 * @as(usize, @intFromBool(d[1] > 0)) + 4 * @as(usize, @intFromBool(d[2] > 0))]) continue;
                var power = 4 * (0.7 + 0.6 * r.float(f32));
                var at = c;
                while (power > 0) : (power -= 0.225) {
                    const g = s.cellAt(at) orelse break;
                    const j = s.index(g);
                    const k = s.cells[j];
                    if (k != 0) {
                        power -= s.loss[k];
                        if (power > 0 and @atomicLoad(u8, &s.hit[j], .monotonic) == 0 and @atomicRmw(u8, &s.hit[j], .Xchg, 1, .monotonic) == 0) try q.out[me].append(s.gpa, .{ @intCast(j), @intCast(i) });
                    }
                    at += d;
                }
            }
        }
    };
    /// Die Randpunkte eines Gitters aus 16³, je 0,3 Blöcke lang
    const directions: [1352]V3 = blk: {
        @setEvalBranchQuota(100_000);
        var out: [1352]V3 = undefined;
        var n: usize = 0;
        for (0..16) |x| for (0..16) |y| for (0..16) |z| {
            if (x != 0 and x != 15 and y != 0 and y != 15 and z != 0 and z != 15) continue;
            const v = V3{ x, y, z } / @as(V3, @splat(7.5)) - @as(V3, @splat(1));
            out[n] = v * @as(V3, @splat(0.3 / @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])));
            n += 1;
        };
        break :blk out;
    };

    /// Der Stoß aller Explosionen auf die Mitte jeder Zelle von 4³
    fn kick(s: *Tnt) void {
        const m = [3]usize{ s.n[0] / 4, s.n[1] / 4, s.n[2] / 4 };
        for (s.pushed.items) |i| {
            const w = s.push[i];
            const mid = V3{ w[0], w[1], w[2] } / @as(V3, @splat(w[3]));
            const g = [3]usize{ i % m[0], i / m[0] / m[2], i / m[0] % m[2] };
            for (g[1] -| 2..@min(m[1], g[1] + 3)) |y| for (g[2] -| 2..@min(m[2], g[2] + 3)) |z| for (g[0] -| 2..@min(m[0], g[0] + 3)) |x| {
                const o = V3{ @floatFromInt(4 * x + 2), @floatFromInt(4 * y + 2), @floatFromInt(4 * z + 2) } - mid;
                const far = @sqrt(@reduce(.Add, o * o));
                if (far > 8 or far < 0.1) continue;
                const k = (1 - far / 8) / far * @min(w[3], 8) * 0.35;
                const to = &s.kicks[x + m[0] * (z + m[2] * y)];
                to.* += o * @as(V3, @splat(k));
            };
        }
    }
    const Shove = struct {
        s: *Tnt,
        fn run(q: Shove, k: usize) void {
            const s = q.s;
            const list = s.primed.items;
            for (list[k * part_size .. @min(list.len, (k + 1) * part_size)]) |*x| {
                const g = s.cellAt(x.at) orelse continue;
                const sum = s.kicks[g[0] / 4 + s.n[0] / 4 * (g[2] / 4 + s.n[2] / 4 * (g[1] / 4))];
                if (@reduce(.Add, sum * sum) == 0) continue;
                // gleich nebeneinander fliegen zwei nicht gleich
                const h = x.id *% 0x9E3779B1;
                const own = V3{ @floatFromInt(h >> 24), @floatFromInt(h >> 16 & 255), @floatFromInt(h >> 8 & 255) } / @as(V3, @splat(255)) + @as(V3, @splat(0.5));
                x.v += sum * own;
                const l = @sqrt(@reduce(.Add, x.v * x.v));
                if (l > 2.2) x.v *= @splat(2.2 / l);
            }
        }
    };

    const Packing = struct {
        s: *Tnt,
        out: []Done,
        failed: *std.atomic.Value(bool),
        fn run(q: Packing, i: usize) void {
            q.one(&q.out[i]) catch q.failed.store(true, .monotonic);
        }
        fn one(q: Packing, d: *Done) !void {
            const s = q.s;
            const at = [3]i32{ d.at[0] * 16 - s.lo[0], d.at[1] * 16, d.at[2] * 16 - s.lo[2] };
            var pad: [18 * 18 * 18]u16 = @splat(0);
            for (0..18) |j| for (0..18) |k| for (0..18) |i| {
                const g = [3]i32{ at[0] + @as(i32, @intCast(i)) - 1, at[1] + @as(i32, @intCast(j)) - 1, at[2] + @as(i32, @intCast(k)) - 1 };
                // was draußen liegt, ändert sich nicht: `land` weiß es, hier genügt fester Boden
                pad[i + 18 * (k + 18 * j)] = if (g[1] < 0 or g[1] >= tall) 0 else if (g[0] < 0 or g[2] < 0 or g[0] >= s.n[0] or g[2] >= s.n[2]) 0 else s.cells[s.index(.{ @intCast(g[0]), @intCast(g[1]), @intCast(g[2]) })];
            };
            d.cells = try s.gpa.create([4096]u16);
            d.data = null;
            errdefer s.gpa.destroy(d.cells);
            for (0..16) |y| for (0..16) |z| @memcpy(d.cells[16 * (z + 16 * y) ..][0..16], pad[1 + 18 * (z + 1 + 18 * (y + 1)) ..][0..16]);
            var room: [p.section_bytes]u8 align(8) = undefined;
            const n = s.land.squeeze(&pad, &room);
            if (n == 0) return;
            const x = try s.gpa.alignedAlloc(u8, .@"8", n);
            @memcpy(x, room[0..n]);
            d.data = x;
        }
    };

    fn advance(s: *Tnt) !void {
        const start = now();
        const t = &s.next;
        const r = s.r.random();
        t.bodies.clearRetainingCapacity();
        t.booms.clearRetainingCapacity();
        t.broken.clearRetainingCapacity();
        t.done.clearRetainingCapacity();
        regions.parallel((s.primed.items.len + part_size - 1) / part_size, threads, Move{ .s = s }, Move.run);
        for (s.pushed.items) |k| s.push[k] = @splat(0);
        s.pushed.clearRetainingCapacity();
        @memset(s.kicks, @splat(0));
        // was jetzt losgeht; mehrere in denselben 2³ Blöcken reißen dasselbe Loch
        var where: std.ArrayList(V3) = .empty;
        defer where.deinit(s.gpa);
        var i: usize = 0;
        t.boom_count = 0;
        while (i < s.primed.items.len) {
            const x = s.primed.items[i];
            if (x.fuse > 0) {
                i += 1;
                continue;
            }
            _ = s.primed.swapRemove(i);
            t.boom_count += 1;
            const at = x.at + V3{ 0, 0.06, 0 };
            const g = s.cellAt(at) orelse continue;
            const coarse = g[0] / 4 + s.n[0] / 4 * (g[2] / 4 + s.n[2] / 4 * (g[1] / 4));
            const m = &s.push[coarse];
            if (m[3] == 0) try s.pushed.append(s.gpa, coarse);
            m.* = .{ m[0] + at[0], m[1] + at[1], m[2] + at[2], m[3] + 1 };
            const b = &s.boomed[s.index(.{ g[0] & ~@as(usize, 1), g[1] & ~@as(usize, 1), g[2] & ~@as(usize, 1) })];
            if (b.* != 0) continue;
            b.* = 1;
            try where.append(s.gpa, at);
        }
        for (where.items) |at| {
            const g = s.cellAt(at).?;
            s.boomed[s.index(.{ g[0] & ~@as(usize, 1), g[1] & ~@as(usize, 1), g[2] & ~@as(usize, 1) })] = 0;
        }
        s.left -|= t.boom_count;

        var hits: [threads]std.ArrayList([2]u32) = @splat(.empty);
        defer for (&hits) |*h| h.deinit(s.gpa);
        var next: std.atomic.Value(usize) = .init(0);
        var failed: std.atomic.Value(bool) = .init(false);
        regions.parallel(threads, threads, Rays{ .s = s, .list = where.items, .stride = std.math.clamp(where.items.len / 4000, 1, 5), .seed = r.int(u64), .out = &hits, .next = &next, .failed = &failed }, Rays.run);
        if (failed.load(.monotonic)) return error.OutOfMemory;
        s.kick();
        regions.parallel((s.primed.items.len + part_size - 1) / part_size, threads, Shove{ .s = s }, Shove.run);

        var dirty: std.AutoArrayHashMapUnmanaged([3]i32, void) = .empty;
        defer dirty.deinit(s.gpa);
        const corner = V3{ @floatFromInt(s.lo[0]), 0, @floatFromInt(s.lo[2]) };
        var broken: usize = 0;
        for (&hits) |*h| for (h.items) |x| {
            const j: usize = x[0];
            s.hit[j] = 0;
            const g = [3]usize{ j % s.n[0], j / s.n[0] / s.n[2], j / s.n[0] % s.n[2] };
            if (s.cells[j] == s.kind) try s.prime(g, 10 + r.intRangeLessThan(i32, 0, 20)) else {
                s.cells[j] = 0;
                s.bricks[s.brick(g)] -= 1;
                broken += 1;
                const pair = [2]V3{ corner + V3{ @floatFromInt(g[0]), @floatFromInt(g[1]), @floatFromInt(g[2]) }, corner + where.items[x[1]] };
                if (t.broken.items.len < 4096) try t.broken.append(s.gpa, pair) else if (r.uintLessThan(usize, broken) < 4096) t.broken.items[r.uintLessThan(usize, 4096)] = pair;
            }
            var a = [3]i32{ @intCast(g[0]), @intCast(g[1]), @intCast(g[2]) };
            const sec = [3]i32{ (a[0] + s.lo[0]) >> 4, a[1] >> 4, (a[2] + s.lo[2]) >> 4 };
            try dirty.put(s.gpa, sec, {});
            for (&a, 0..) |*v, axis| { // der Nachbar zeigt jetzt vielleicht eine Seite, die niemand sah
                const w = v.* & 15;
                if (w != 0 and w != 15) continue;
                var q = sec;
                q[axis] += if (w == 0) -1 else 1;
                if (q[1] < 0 or q[1] >= tall / 16 or q[0] * 16 < s.lo[0] or q[2] * 16 < s.lo[2] or q[0] * 16 >= s.lo[0] + @as(i32, @intCast(s.n[0])) or q[2] * 16 >= s.lo[2] + @as(i32, @intCast(s.n[2]))) continue;
                try dirty.put(s.gpa, q, {});
            }
        };
        const done = try t.done.addManyAsSlice(s.gpa, dirty.count());
        for (done, dirty.keys()) |*d, q| d.at = q;
        // Nachbarn zusammen: je Bild ändert sich dann nur eine Gegend
        std.mem.sort(Done, done, {}, struct {
            fn key(d: Done) [2]i32 {
                return .{ @divFloor(d.at[0], 8), @divFloor(d.at[2], 8) };
            }
            fn less(_: void, a: Done, b: Done) bool {
                const u = key(a);
                const v = key(b);
                return if (u[0] != v[0]) u[0] < v[0] else u[1] < v[1];
            }
        }.less);
        regions.parallel(done.len, threads, Packing{ .s = s, .out = done, .failed = &failed }, Packing.run);
        if (failed.load(.monotonic)) return error.OutOfMemory;

        for (where.items) |at| try t.booms.append(s.gpa, at + corner);
        // zu sehen ist nur, wer nicht ringsum verbaut ist
        s.crowd.clearRetainingCapacity();
        for (s.primed.items) |x| {
            if (s.cellAt(x.at)) |g| if (g[0] > 0 and g[0] + 1 < s.n[0] and g[1] > 0 and g[1] + 1 < s.n[1] and g[2] > 0 and g[2] + 1 < s.n[2]) {
                const j = s.index(g);
                const layer = s.n[0] * s.n[2];
                if (s.cells[j - 1] != 0 and s.cells[j + 1] != 0 and s.cells[j - s.n[0]] != 0 and s.cells[j + s.n[0]] != 0 and s.cells[j - layer] != 0 and s.cells[j + layer] != 0) continue;
            };
            const last: f32 = @floatFromInt(10 - x.fuse);
            const g = std.math.clamp(last / 10, 0, 1);
            const d = x.at + corner - s.eye;
            // eine feste Zahl je Körper: von Takt zu Takt bleiben so dieselben
            const own = (@as(f32, @floatFromInt(x.id *% 0x9E3779B1 >> 8)) + 1) / (1 << 24);
            try s.crowd.append(s.gpa, .{ .rank = own * @max(1, @reduce(.Add, d * d) / (whole_near * whole_near)), .a = x.before + corner, .b = x.at + corner, .id = x.id, .white = @mod(@divFloor(x.fuse, 5), 2) == 0, .swell = 1 + g * g * g * g * 0.3 });
        }
        try s.choose(&t.bodies);
        s.most = @max(s.most, s.primed.items.len);
        t.ms = now() - start;
        s.slowest = @max(s.slowest, t.ms);
    }

    /// Die `most_bodies` mit dem kleinsten Rang, bis auf eine Stufe von 1 %
    fn choose(s: *Tnt, out: *std.ArrayList(Body)) !void {
        const step_of = struct {
            fn f(rank: f32) usize {
                return @intFromFloat(std.math.clamp((@log2(rank) + 24) * 64, 0, 4095));
            }
        }.f;
        var limit: usize = 4096;
        if (s.crowd.items.len > most_bodies) {
            var many: [4096]u32 = @splat(0);
            for (s.crowd.items) |b| many[step_of(b.rank)] += 1;
            var sum: usize = 0;
            limit = for (many, 0..) |n, i| {
                sum += n;
                if (sum > most_bodies) break i;
            } else 4096;
        }
        for (s.crowd.items) |b| if (step_of(b.rank) < limit) try out.append(s.gpa, b);
    }

    pub fn wait(s: *Tnt) !void {
        if (s.worker) |t| t.join();
        s.worker = null;
        if (s.failed) |e| return e;
    }

    /// Je Bild. `strict`: kein Takt darf ausfallen, auch wenn er länger dauert als seine Zeit
    pub fn step(s: *Tnt, dust: *dustm.Swarm, eye: V3, dt: f32, strict: bool) !void {
        if (s.over) return;
        if (s.worker == null or s.ready()) s.eye = eye;
        if (!s.lit) {
            s.lit = true;
            s.part = 1;
            s.worker = try std.Thread.spawn(.{}, run, .{s});
        }
        s.part += dt / tick_s;
        if (s.part >= 1) {
            // der alte Takt muss ganz übernommen sein, bevor der nächste gilt
            try s.take(s.now.done.items.len - s.sent);
            if (strict or s.ready()) {
                try s.wait();
                std.mem.swap(Tick, &s.now, &s.next);
                s.sent = 0;
                s.part = if (s.part >= 2) 0 else s.part - 1;
                s.ticks += 1;
                try dust.booms(s.now.booms.items, s.now.broken.items);
                if (s.primed.items.len == 0 and s.now.done.items.len == 0 and s.ticks > 25) {
                    s.over = true;
                    return check(p.pyr_set_movers(s.ctx, null, 0));
                }
                s.finished.store(false, .monotonic);
                s.worker = try std.Thread.spawn(.{}, runAndTell, .{s});
            } else s.part = 1;
        }
        const goal = @min(1, s.part * 1.15 + 0.1);
        const until: usize = @intFromFloat(@ceil(@as(f32, @floatFromInt(s.now.done.items.len)) * goal));
        if (until > s.sent) try s.take(until - s.sent);
        try s.show();
    }
    fn ready(s: *Tnt) bool {
        return s.finished.load(.acquire);
    }
    fn runAndTell(s: *Tnt) void {
        s.run();
        s.finished.store(true, .release);
    }

    fn take(s: *Tnt, n: usize) !void {
        if (n == 0) return;
        try s.land.replace(s.now.done.items[s.sent..][0..n]);
        for (s.now.done.items[s.sent..][0..n]) |*d| s.gpa.destroy(d.cells);
        s.sent += n;
        if (s.sent == s.now.done.items.len) {
            s.now.done.clearRetainingCapacity();
            s.sent = 0;
        }
        try check(p.pyr_commit(s.ctx, null));
    }

    fn show(s: *Tnt) !void {
        const f = @min(s.part, 1);
        s.movers.clearRetainingCapacity();
        for (s.now.bodies.items) |b| {
            const q = b.a + (b.b - b.a) * @as(V3, @splat(f));
            const g = b.swell;
            try s.movers.append(s.gpa, .{ .mesh = s.meshes[@intFromBool(b.white)], .id = b.id, .transform = .{ g, 0, 0, q[0] - 0.5 * g, 0, g, 0, q[1], 0, 0, g, q[2] - 0.5 * g } });
        }
        try check(p.pyr_set_movers(s.ctx, s.movers.items.ptr, @intCast(s.movers.items.len)));
    }
};

fn now() f64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(f64, @floatFromInt(t.sec)) * 1e3 + @as(f64, @floatFromInt(t.nsec)) * 1e-6;
}

fn resistance(name: []const u8) f32 {
    const table = [_]struct { []const u8, f32 }{
        .{ "bedrock", 3.6e6 },  .{ "obsidian", 1200 },   .{ "ancient_debris", 1200 }, .{ "end_stone", 9 },
        .{ "deepslate", 6 },    .{ "sandstone", 0.8 },   .{ "netherrack", 0.4 },      .{ "leaves", 0.2 },
        .{ "tnt", 0 },          .{ "redstone_wire", 0 }, .{ "torch", 0 },             .{ "ore", 3 },
        .{ "stone", 6 },        .{ "brick", 6 },         .{ "granite", 6 },           .{ "diorite", 6 },
        .{ "andesite", 6 },     .{ "tuff", 6 },          .{ "calcite", 0.75 },        .{ "concrete", 1.8 },
        .{ "terracotta", 4.2 }, .{ "planks", 3 },        .{ "_log", 2 },              .{ "_wood", 2 },
        .{ "_block", 0.6 },     .{ "short_grass", 0 },   .{ "tall_grass", 0 },        .{ "flower", 0 },
        .{ "glass", 0.3 },      .{ "chest", 2.5 },
    };
    for (table) |x| if (std.mem.indexOf(u8, name, x[0]) != null) return x[1];
    return 0.5;
}

/// Der Block als freies Netz aus Pixeln, und derselbe beim Aufblitzen
fn bodies(gpa: Allocator, ctx: *p.Context, pack: *const minecraft.Pack, cell: u16) ![2]u32 {
    var m: u16 = 0;
    for (pack.cells[cell - 1]) |v| m = @max(m, v);
    const material = pack.materials[m - 1];
    var out: [2]u32 = undefined;
    for (&out, [2]f32{ 0, 0.65 }) |*mesh, white| {
        var list: std.ArrayList(p.Facet) = .empty;
        defer list.deinit(gpa);
        // Seiten, oben, unten: Ursprung links oben im Bild, nach rechts, nach unten
        const sides = [6]struct { u32, V3, V3, V3 }{
            .{ 0, .{ 0, 1, 1 }, .{ 1, 0, 0 }, .{ 0, -1, 0 } },
            .{ 0, .{ 1, 1, 0 }, .{ -1, 0, 0 }, .{ 0, -1, 0 } },
            .{ 0, .{ 1, 1, 1 }, .{ 0, 0, -1 }, .{ 0, -1, 0 } },
            .{ 0, .{ 0, 1, 0 }, .{ 0, 0, 1 }, .{ 0, -1, 0 } },
            .{ 1, .{ 0, 1, 0 }, .{ 1, 0, 0 }, .{ 0, 0, 1 } },
            .{ 2, .{ 0, 0, 1 }, .{ 1, 0, 0 }, .{ 0, 0, -1 } },
        };
        for (sides) |side| {
            const image = &pack.images[material.faces[side[0]]][0];
            for (0..16) |y| {
                var x: usize = 0;
                while (x < 16) {
                    const c = pixel(image, x, y);
                    var end = x + 1;
                    while (end < 16) : (end += 1) {
                        const d = pixel(image, end, y) - c;
                        if (@reduce(.Add, d * d) > 1e-4) break;
                    }
                    const a = side[1] + (side[2] * scalar(x) + side[3] * scalar(y)) / scalar(16);
                    const b = a + side[2] * scalar(end - x) / scalar(16);
                    const down = side[3] / scalar(16);
                    const color: [3]f32 = c + (scalar(1) - c) * @as(V3, @splat(white));
                    try list.append(gpa, .{ .position = .{ a, a + down, b + down }, .color = color });
                    try list.append(gpa, .{ .position = .{ a, b + down, b }, .color = color });
                    x = end;
                }
            }
        }
        try check(p.pyr_create_facet_mesh(ctx, list.items.ptr, @intCast(list.items.len), mesh));
    }
    return out;
}
fn scalar(x: usize) V3 {
    return @splat(@floatFromInt(x));
}
/// Mittel über 4 x 4 der 64 x 64 Bildpunkte, linear
fn pixel(image: anytype, x: usize, y: usize) V3 {
    var s: V3 = @splat(0);
    for (0..4) |j| for (0..4) |i| {
        const q = image[(y * 4 + j) * 64 + x * 4 + i];
        inline for (0..3) |k| s[k] += std.math.pow(f32, @as(f32, @floatFromInt(q[k])) / 255, 2.2) / 16;
    };
    return s;
}
