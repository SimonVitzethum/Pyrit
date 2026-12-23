// Licht hinter gewölbtem Glas. Ein Schattenstrahl zur Sonne findet es nicht: es kommt gebrochen und
// gebündelt von der Seite. Darum bekommt jeder Glaskörper in der Nähe eine Karte quer zur Sonne,
// sechs Radien breit: ein Gitter aus Strahlen geht von der Sonne durch ihn, jede Masche verteilt
// ihr Licht auf die Fläche, auf der ihre Ecken gelandet sind. Das rauscht nicht, und weil die Karte
// nicht vom Blick abhängt, genügt ein Durchgang je Bild, reihum; nach 64 mit wechselnden
// Punkten der Sonnenscheibe steht sie. Quader mit parallelen Seiten brauchen keine: durch sie geht
// das Licht geradeaus, das rechnet der Pixel selbst.

const std = @import("std");
const gpu = @import("gpu.zig");
const Gpu = gpu.Gpu;
const V3 = @Vector(3, f32);

pub const lattice = 384; // wie in pyrit.ptx.S
pub const edge = 512;
const most = 16;
const passes = 64;

/// Zusammenhängendes Stück eines Netzes
pub const Body = struct { center: [3]f32, radius: f32 };
/// Dasselbe in der Welt
pub const Lens = struct {
    center: [3]f32,
    radius: f32,
    key: u64,

    pub fn of(b: Body, t: *const [12]f32, key: u64) Lens {
        var l = Lens{ .center = undefined, .radius = 0, .key = key };
        for (&l.center, 0..) |*c, i| c.* = t[4 * i] * b.center[0] + t[4 * i + 1] * b.center[1] + t[4 * i + 2] * b.center[2] + t[4 * i + 3];
        // größte Streckung, nach oben abgeschätzt durch die Zeilen und Spalten von M^T M
        var g: f32 = 0;
        for (0..3) |i| {
            var row: f32 = 0;
            for (0..3) |j| {
                var s: f32 = 0;
                for (0..3) |k| s += t[4 * k + i] * t[4 * k + j];
                row += @abs(s);
            }
            g = @max(g, row);
        }
        l.radius = b.radius * @sqrt(g);
        return l;
    }
};

/// Zerlegt ein gläsernes Netz in Körper und behält, was Licht bündelt oder ablenkt
pub fn bodies(gpa: std.mem.Allocator, triangles: []const [3][3]f32) error{OutOfMemory}![]const Body {
    var ids: std.AutoHashMapUnmanaged([3]u32, u32) = .empty;
    defer ids.deinit(gpa);
    var parent: std.ArrayList(u32) = .empty;
    defer parent.deinit(gpa);
    const find = struct {
        fn f(p: []u32, start: u32) u32 {
            var i = start;
            while (p[i] != i) {
                p[i] = p[p[i]];
                i = p[i];
            }
            return i;
        }
    }.f;
    const owner = try gpa.alloc(u32, triangles.len);
    defer gpa.free(owner);
    for (triangles, owner) |t, *o| {
        var c: [3]u32 = undefined;
        for (t, &c) |v, *q| {
            const e = try ids.getOrPut(gpa, @bitCast(@as([3]f32, @as(V3, v) + @as(V3, @splat(0))))); // -0 wird 0
            if (!e.found_existing) {
                e.value_ptr.* = @intCast(parent.items.len);
                try parent.append(gpa, @intCast(parent.items.len));
            }
            q.* = e.value_ptr.*;
        }
        for (c[1..]) |x| parent.items[find(parent.items, x)] = find(parent.items, c[0]);
        o.* = c[0];
    }
    const Part = struct { low: V3 = @splat(std.math.inf(f32)), high: V3 = @splat(-std.math.inf(f32)), far: f32 = 0, sides: [3]V3 = undefined, count: u32 = 0, bends: bool = false };
    var parts: std.AutoArrayHashMapUnmanaged(u32, Part) = .empty;
    defer parts.deinit(gpa);
    for (triangles, owner) |t, *o| {
        o.* = find(parent.items, o.*);
        const e = try parts.getOrPut(gpa, o.*);
        if (!e.found_existing) e.value_ptr.* = .{};
        const p = e.value_ptr;
        for (t) |v| {
            p.low = @min(p.low, @as(V3, v));
            p.high = @max(p.high, @as(V3, v));
        }
        const a = @as(V3, t[1]) - @as(V3, t[0]);
        const b = @as(V3, t[2]) - @as(V3, t[0]);
        var n = V3{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
        n /= @splat(@max(@sqrt(@reduce(.Add, n * n)), 1e-30));
        for (p.sides[0..p.count]) |s| {
            if (@abs(@reduce(.Add, s * n)) > 0.9999) break;
        } else if (p.count == 3) {
            p.bends = true; // mehr Seiten, als ein Quader hat
        } else {
            for (p.sides[0..p.count]) |s| if (@abs(@reduce(.Add, s * n)) > 1e-3) {
                p.bends = true;
            };
            p.sides[p.count] = n;
            p.count += 1;
        }
    }
    for (triangles, owner) |t, o| {
        const p = parts.getPtr(o).?;
        const m = (p.low + p.high) * @as(V3, @splat(0.5));
        for (t) |v| {
            const d = @as(V3, v) - m;
            p.far = @max(p.far, @reduce(.Add, d * d));
        }
    }
    var out: std.ArrayList(Body) = .empty;
    errdefer out.deinit(gpa);
    for (parts.values()) |p| if (p.bends) try out.append(gpa, .{ .center = (p.low + p.high) * @as(V3, @splat(0.5)), .radius = @sqrt(p.far) });
    return out.toOwnedSlice(gpa);
}

/// Liegt so auch auf der GPU: Kopf, dann die Körper mit Karte
const Slot = extern struct { center: [3]f32 = @splat(0), radius: f32 = 0, weight: f32 = 0, pad: [3]u32 = @splat(0) };
const Head = extern struct {
    count: u32 = 0,
    slot: u32 = 0,
    pad0: [2]u32 = @splat(0),
    maps: gpu.Ptr = 0,
    sums: gpu.Ptr = 0,
    rays: gpu.Ptr = 0,
    share: f32 = 1, // so viel zählt der neue Durchgang
    pad1: u32 = 0,
    sun: [2]f32 = @splat(0), // Punkt auf der Sonnenscheibe
    shift: [2]f32 = @splat(0), // Ort in der Masche
    slots: [most]Slot = @splat(.{}),
};
comptime {
    std.debug.assert(@sizeOf(Slot) == 32 and @offsetOf(Head, "maps") == 16 and @offsetOf(Head, "share") == 40 and @offsetOf(Head, "sun") == 48 and @offsetOf(Head, "slots") == 64);
}

pub const Caustics = struct {
    head: gpu.Ptr = 0,
    maps: gpu.Ptr = 0,
    sums: gpu.Ptr = 0,
    rays: gpu.Ptr = 0,
    keys: [most]?u64 = @splat(null),
    done: [most]u32 = @splat(0), // Durchgänge
    slots: [most]Slot = @splat(.{}),
    sun: [3]f32 = @splat(0),
    turn: u32 = 0,

    pub fn deinit(c: *Caustics, g: *Gpu) void {
        for ([_]*gpu.Ptr{ &c.head, &c.maps, &c.sums, &c.rays }) |p| g.free(p);
    }

    /// Vergibt die Karten an die größten Körper im Bild. Ergebnis: eine davon ist an der Reihe
    pub fn prepare(c: *Caustics, g: *Gpu, p: *gpu.Params, lenses: []const Lens, changed: bool) !bool {
        p.lens = 0;
        if (lenses.len == 0) {
            c.keys = @splat(null);
            return false;
        }
        // die besten nach Größe im Bild; wer schon eine Karte hat, behält sie eher
        const Pick = struct { value: f32, weight: f32, lens: Lens };
        var picks: [most]Pick = undefined;
        var n: usize = 0;
        for (lenses) |l| {
            const d = @as(V3, l.center) - @as(V3, p.eye[0..3].*);
            const size = l.radius / @max(@sqrt(@reduce(.Add, d * d)) - l.radius, l.radius * 0.5) / p.eye[3]; // Radius in Pixeln
            const weight = std.math.clamp((size - 6) / 6, 0, 1);
            if (weight == 0) continue;
            const known = for (c.keys) |k| {
                if (k == l.key) break true;
            } else false;
            const x = Pick{ .value = if (known) size * 1.3 else size, .weight = weight, .lens = l };
            var i = n;
            if (n == most) {
                if (picks[n - 1].value >= x.value) continue;
                i = n - 1;
            } else n += 1;
            while (i > 0 and picks[i - 1].value < x.value) : (i -= 1) picks[i] = picks[i - 1];
            picks[i] = x;
        }
        if (c.maps == 0) {
            if (n == 0) return false;
            errdefer c.deinit(g);
            c.head = try g.alloc(@sizeOf(Head));
            c.sums = try g.alloc(edge * edge * 16);
            c.rays = try g.alloc(lattice * lattice * 32);
            c.maps = try g.alloc(most * edge * edge * 8);
        }
        const turned = !std.mem.eql(f32, &c.sun, p.sun[0..3]);
        c.sun = p.sun[0..3].*;
        for (&c.done) |*d| {
            if (changed) d.* = @min(d.*, 4);
            if (turned) d.* = @min(d.*, 1);
        }
        // wer nicht mehr dabei ist, macht Platz
        for (&c.keys, &c.slots) |*k, *s| {
            s.weight = 0;
            for (picks[0..n]) |x| {
                if (k.* == x.lens.key) break;
            } else k.* = null;
        }
        for (picks[0..n]) |x| {
            const i = for (c.keys, 0..) |k, i| {
                if (k == x.lens.key) break i;
            } else for (c.keys, 0..) |k, i| {
                if (k == null) break i;
            } else unreachable;
            const s = &c.slots[i];
            if (c.keys[i] == null or !std.mem.eql(f32, &s.center, &x.lens.center) or s.radius != x.lens.radius) c.done[i] = 0;
            c.keys[i] = x.lens.key;
            s.* = .{ .center = x.lens.center, .radius = x.lens.radius, .weight = x.weight };
        }
        // an der Reihe ist, wer am wenigsten hat
        var next: usize = 0;
        var least: u32 = passes;
        for (0..most) |k| {
            const i = (k + c.turn) % most;
            if (c.keys[i] != null and c.done[i] < least) {
                least = c.done[i];
                next = i;
            }
        }
        c.turn +%= 1;
        var head = Head{ .slot = @intCast(next), .maps = c.maps, .sums = c.sums, .rays = c.rays, .slots = c.slots };
        for (&head.slots, c.keys, c.done, 0..) |*s, k, d, i| {
            if (k == null or (d == 0 and i != next)) s.weight = 0 else head.count = @intCast(i + 1); // noch ohne Karte
        }
        if (head.count == 0) return false;
        p.lens = c.head;
        const work = least < passes;
        if (work) {
            const i = c.done[next] + 1;
            const t: f32 = @floatFromInt(i);
            const r = p.sun_radius * @sqrt(@mod(t * 0.7548777, 1));
            const a = 2 * std.math.pi * @mod(t * 0.5698403, 1);
            head.sun = .{ r * @cos(a), r * @sin(a) };
            head.shift = .{ @mod(t * 0.8191725, 1) - 0.5, @mod(t * 0.6710436, 1) - 0.5 };
            head.share = 1 / t;
            c.done[next] = i;
            try g.clear(c.sums, edge * edge * 16);
        }
        try g.write(c.head, std.mem.asBytes(&head));
        return work;
    }
};
