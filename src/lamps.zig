//! Welche Lampen in welche Zelle des Lichtgitters reichen. Eine neue Liste unterscheidet sich meist nur
//! in wenigen Lampen von der alten: jede behält ihren Platz, und neu gefüllt werden nur die Zellen, die
//! eine neue oder eine verschwundene erreicht.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Crew = @import("crew.zig").Crew;

pub const Light = extern struct { position: [3]f32, intensity: f32, color: [3]f32, flicker: f32 = 0 };
pub const reach = 14.0;
/// Reichen mehr Lampen in eine Zelle, zählen die ersten der Liste
pub const Cell = extern struct { count: u32 = 0, index: [31]u32 = @splat(0) };

/// Das Gitter wiederholt sich: Zelle `c` (je 16 Einheiten) liegt an `c mod n`, `n` sind Zweierpotenzen.
/// Gefüllt ist nur, was ab `low` in `size` Zellen liegt.
pub const Window = struct { low: [3]i32, size: [3]u32, n: [3]u32 };

/// Was `fill` von einer Lampe braucht, beieinander
const Link = struct {
    next: u32, // nächste Lampe derselben Zelle, `gone`: der Platz ist leer
    prev: u32, // die davor, `none`: sie ist die erste
    rank: u32, // Stelle in der Liste, `none`: noch keine
    place: u32, // und in der vorigen
    position: [3]f32,
};
const none = std.math.maxInt(u32);
const Key = struct { bits: [8]u32, twin: u32 }; // `twin` unterscheidet gleiche Lampen

pub const Lamps = struct {
    gpa: Allocator,
    crew: ?*Crew = null, // füllt mit, wenn viele Zellen neu sind
    window: Window = .{ .low = @splat(0), .size = @splat(0), .n = @splat(0) },
    /// Je Platz. Leere Plätze nennt keine Zelle
    lights: std.ArrayList(Light) = .empty,
    links: std.ArrayList(Link) = .empty,
    twin: std.ArrayList(u32) = .empty,
    order: std.ArrayList(u32) = .empty, // die Plätze in der Reihenfolge der letzten Liste
    order_next: std.ArrayList(u32) = .empty,
    free: std.ArrayList(u32) = .empty,
    slots: std.AutoHashMapUnmanaged(Key, u32) = .empty,
    grid: []Cell = &.{},
    head: []u32 = &.{}, // je Zelle ihre erste Lampe
    marks: []bool = &.{},
    /// Was sich geändert hat, seit der Aufrufer es zuletzt geleert hat
    cells: std.ArrayList(u32) = .empty,
    changed: std.ArrayList(u32) = .empty,
    whole: bool = true, // auch alles nicht Genannte ist neu (und leer)
    fresh: std.ArrayList(u32) = .empty,

    pub fn deinit(l: *Lamps) void {
        inline for (.{ "lights", "links", "twin", "order", "order_next", "free", "slots", "cells", "changed", "fresh" }) |f| @field(l, f).deinit(l.gpa);
        l.gpa.free(l.grid);
        l.gpa.free(l.head);
        l.gpa.free(l.marks);
        l.* = undefined;
    }

    /// Alles Gemerkte ist auf der Karte
    pub fn sent(l: *Lamps) void {
        for (l.cells.items) |c| l.marks[c] = false;
        l.cells.clearRetainingCapacity();
        l.changed.clearRetainingCapacity();
        l.whole = false;
    }

    /// Nach einem Fehler fängt der nächste Aufruf von vorn an.
    pub fn set(l: *Lamps, list: []const Light, window: Window) Allocator.Error!void {
        errdefer l.window.n = @splat(0);
        try l.shift(window);
        l.window = window;
        const gpa = l.gpa;
        // Was bleibt, bekommt seine neue Stelle; bis dahin gilt jede Lampe als verschwunden. Meist folgt auf eine
        // alte wieder die nächste alte, gesucht wird nur, wo die Listen auseinandergehen.
        const before = l.links.items.len;
        for (l.links.items) |*x| x.rank = none;
        l.fresh.clearRetainingCapacity();
        const order = &l.order_next;
        order.clearRetainingCapacity();
        try order.ensureTotalCapacity(gpa, list.len);
        var old: usize = 0;
        for (list, 0..) |x, i| {
            const k = k: {
                if (old < l.order.items.len) {
                    const k = l.order.items[old];
                    if (l.links.items[k].rank == none and l.links.items[k].next != gone and std.meta.eql(l.lights.items[k], x)) break :k k;
                }
                break :k l.find(x) orelse {
                    try l.fresh.append(gpa, @intCast(i));
                    order.appendAssumeCapacity(none);
                    continue;
                };
            };
            const link = &l.links.items[k];
            old = link.place + 1;
            link.rank = @intCast(i);
            order.appendAssumeCapacity(k);
        }
        for (l.links.items[0..before], 0..) |x, k| if (x.rank == none and x.next != gone) try l.remove(@intCast(k));
        for (l.fresh.items) |i| order.items[i] = try l.add(list[i], i);
        for (order.items, 0..) |k, i| l.links.items[k].place = @intCast(i);
        std.mem.swap(std.ArrayList(u32), &l.order, order);
        const some = struct {
            fn some(q: *Lamps, from: usize, to: usize) void {
                for (q.cells.items[from..to]) |c| q.fill(c);
            }
        }.some;
        if (l.crew) |x| x.run(l, some, l.cells.items.len, 32) else some(l, 0, l.cells.items.len);
    }

    const gone = none - 1; // steht in `next` leerer Plätze

    fn keyOf(x: Light, twin: u32) Key {
        return .{ .bits = @as(*const [8]u32, @ptrCast(&x)).*, .twin = twin };
    }
    /// Der Platz einer solchen Lampe, die noch keine Stelle hat
    fn find(l: *const Lamps, x: Light) ?u32 {
        var twin: u32 = 0;
        while (l.slots.get(keyOf(x, twin))) |k| : (twin += 1) if (l.links.items[k].rank == none) return k;
        return null;
    }

    fn sectionOf(p: [3]f32) [3]i32 {
        var c: [3]i32 = undefined;
        for (&c, p) |*a, b| a.* = @intFromFloat(std.math.clamp(@floor(b / 16), -1e8, 1e8));
        return c;
    }
    fn spot(l: *const Lamps, c: [3]i32) u32 {
        const n = l.window.n;
        var q: [3]u32 = undefined;
        for (&q, c, n) |*a, b, m| a.* = @as(u32, @bitCast(b)) & (m - 1);
        return q[0] + n[0] * (q[2] + n[2] * q[1]);
    }
    fn near(c: [3]i32, p: [3]f32) bool {
        var d2: f32 = 0;
        for (c, p) |a, b| {
            const low: f32 = @floatFromInt(a * 16);
            const d = @max(0, @max(low - b, b - low - 16));
            d2 += d * d;
        }
        return d2 < reach * reach;
    }

    /// Das Fenster rückt: Was in beiden Lagen dieselben Zellen erreicht, bleibt, wo es ist. Lampen am Rand gehen hier
    /// aus dem alten und kommen danach wie neue ins neue.
    fn shift(l: *Lamps, w: Window) Allocator.Error!void {
        const old = l.window;
        if (l.grid.len == 0 or !std.meta.eql(old.n, w.n)) return l.reset(w);
        if (std.meta.eql(old, w)) return;
        var leaving: usize = 0;
        for (l.links.items) |x| leaving += @intFromBool(x.next != gone and atEdge(x.position, old, w));
        if (leaving * 2 > l.links.items.len - l.free.items.len) return l.reset(w);
        for (0..l.links.items.len) |k| {
            const x = l.links.items[k];
            if (x.next != gone and atEdge(x.position, old, w)) try l.remove(@intCast(k));
        }
    }
    fn atEdge(p: [3]f32, old: Window, new: Window) bool {
        const s = sectionOf(p);
        for (0..3) |a| if (old.low[a] != new.low[a] or old.size[a] != new.size[a]) {
            for ([2]Window{ old, new }) |q| if (s[a] - 1 < q.low[a] or s[a] + 1 >= q.low[a] + @as(i32, @intCast(q.size[a]))) return true;
        };
        return false;
    }
    fn reset(l: *Lamps, w: Window) Allocator.Error!void {
        const cells = @as(usize, w.n[0]) * w.n[1] * w.n[2];
        if (l.grid.len != cells) {
            const grid = try l.gpa.alloc(Cell, cells);
            errdefer l.gpa.free(grid);
            const head = try l.gpa.alloc(u32, cells);
            errdefer l.gpa.free(head);
            const marks = try l.gpa.alloc(bool, cells);
            l.gpa.free(l.grid);
            l.gpa.free(l.head);
            l.gpa.free(l.marks);
            l.grid = grid;
            l.head = head;
            l.marks = marks;
        }
        @memset(l.grid, .{});
        @memset(l.head, none);
        @memset(l.marks, false);
        inline for (.{ "lights", "links", "twin", "order", "free", "cells", "changed" }) |f| @field(l, f).clearRetainingCapacity();
        l.slots.clearRetainingCapacity();
        l.whole = true;
    }

    fn add(l: *Lamps, x: Light, rank: u32) Allocator.Error!u32 {
        const gpa = l.gpa;
        try l.changed.ensureUnusedCapacity(gpa, 1);
        try l.slots.ensureUnusedCapacity(gpa, 1);
        const k = l.free.pop() orelse k: {
            inline for (.{ "lights", "links", "twin" }) |f| try @field(l, f).ensureUnusedCapacity(gpa, 1);
            inline for (.{ "lights", "links", "twin" }) |f| _ = @field(l, f).addOneAssumeCapacity();
            break :k @as(u32, @intCast(l.lights.items.len - 1));
        };
        var twin: u32 = 0;
        while (l.slots.contains(keyOf(x, twin))) twin += 1;
        l.slots.putAssumeCapacity(keyOf(x, twin), k);
        const c = l.spot(sectionOf(x.position));
        l.lights.items[k] = x;
        l.twin.items[k] = twin;
        if (l.head[c] != none) l.links.items[l.head[c]].prev = k;
        l.links.items[k] = .{ .next = l.head[c], .prev = none, .rank = rank, .place = rank, .position = x.position };
        l.head[c] = k;
        l.changed.appendAssumeCapacity(k);
        try l.touch(x);
        return k;
    }
    fn remove(l: *Lamps, k: u32) Allocator.Error!void {
        const x = l.lights.items[k];
        try l.free.ensureUnusedCapacity(l.gpa, 1);
        try l.touch(x);
        const link = &l.links.items[k];
        if (link.prev != none) l.links.items[link.prev].next = link.next else l.head[l.spot(sectionOf(x.position))] = link.next;
        if (link.next != none) l.links.items[link.next].prev = link.prev;
        link.next = gone;
        _ = l.slots.remove(keyOf(x, l.twin.items[k]));
        l.free.appendAssumeCapacity(k);
    }
    /// Merkt die Zellen vor, in die eine Lampe reicht
    fn touch(l: *Lamps, x: Light) Allocator.Error!void {
        const s = sectionOf(x.position);
        for (0..27) |i| {
            const c = [3]i32{ s[0] + @as(i32, @intCast(i % 3)) - 1, s[1] + @as(i32, @intCast(i / 3 % 3)) - 1, s[2] + @as(i32, @intCast(i / 9)) - 1 };
            if (!l.inside(c) or !near(c, x.position)) continue;
            const at = l.spot(c);
            if (l.marks[at]) continue;
            try l.cells.append(l.gpa, at);
            l.marks[at] = true;
        }
    }
    fn inside(l: *const Lamps, c: [3]i32) bool {
        for (c, l.window.low, l.window.size) |a, low, size| if (a < low or a - low >= size) return false;
        return true;
    }
    /// Sucht für eine Zelle alles, was in sie reicht: es steht in ihr oder gleich daneben.
    fn fill(l: *Lamps, at: u32) void {
        const n = l.window.n;
        const q = [3]u32{ at % n[0], at / n[0] / n[2], at / n[0] % n[2] };
        var c: [3]i32 = undefined; // die Zelle im Fenster, die dort liegt
        for (&c, q, l.window.low, n) |*a, b, low, m| a.* = low + @as(i32, @intCast((b -% @as(u32, @bitCast(low))) & (m - 1)));
        var ranks: [31]u32 = undefined;
        var cell = Cell{};
        const width = [3]u32{ @min(n[0], 3), @min(n[1], 3), @min(n[2], 3) }; // in kleinen Gittern liegt links auch rechts
        for (0..width[1]) |y| for (0..width[2]) |z| for (0..width[0]) |x| {
            var k = l.head[l.spot(.{ c[0] + @as(i32, @intCast(x)) - 1, c[1] + @as(i32, @intCast(y)) - 1, c[2] + @as(i32, @intCast(z)) - 1 })];
            while (k != none) {
                const link = l.links.items[k];
                const this = k;
                const rank = link.rank;
                k = link.next;
                if (cell.count == cell.index.len and rank > ranks[cell.count - 1]) continue;
                if (!near(c, link.position)) continue;
                var i = cell.count;
                if (i == cell.index.len) i -= 1 else cell.count += 1;
                while (i > 0 and ranks[i - 1] > rank) : (i -= 1) {
                    ranks[i] = ranks[i - 1];
                    cell.index[i] = cell.index[i - 1];
                }
                ranks[i] = rank;
                cell.index[i] = this;
            }
        };
        l.grid[at] = cell;
    }
};

test "Lichtgitter wie frisch gebaut" {
    const gpa = std.testing.allocator;
    var random = std.Random.DefaultPrng.init(7);
    const r = random.random();
    for ([_][3]u32{ .{ 16, 4, 16 }, .{ 8, 1, 2 } }) |n| {
        var crew = Crew{};
        defer crew.stop();
        var l = Lamps{ .gpa = gpa, .crew = if (n[0] == 16) &crew else null };
        defer l.deinit();
        const card = try gpa.alloc(Cell, n[0] * n[1] * n[2]); // was auf der Karte stünde
        defer gpa.free(card);
        var lights: std.ArrayList(Light) = .empty;
        defer lights.deinit(gpa);
        var list: std.ArrayList(Light) = .empty;
        defer list.deinit(gpa);
        var w = Window{ .low = .{ -3, 0, 5 }, .size = n, .n = n };
        var partly: usize = 0;
        for (0..300) |round| {
            if (round % 9 == 8) w.low[r.uintLessThan(usize, 3)] += r.intRangeAtMost(i32, -2, 2);
            for (0..r.uintLessThan(usize, 12)) |_| if (lights.items.len != 0) {
                _ = lights.orderedRemove(r.uintLessThan(usize, lights.items.len));
            };
            for (0..r.uintLessThan(usize, 16)) |_| {
                var x = Light{ .position = undefined, .intensity = 1, .color = @splat(1) };
                // gehäuft, damit Zellen überlaufen, und ab und zu außerhalb
                const wide: f32 = if (r.boolean()) 1 else 0.2;
                for (&x.position, w.low, n) |*p, low, m| p.* = @floatFromInt(low * 16 + r.intRangeAtMost(i32, -20, @intFromFloat(@as(f32, @floatFromInt(m * 16 + 20)) * wide)));
                const at = r.uintAtMost(usize, lights.items.len);
                try lights.insert(gpa, at, x);
                if (r.uintLessThan(u32, 9) == 0) try lights.insert(gpa, at, x);
            }
            try l.set(lights.items, w);
            if (l.whole) @memset(card, .{}) else partly += 1;
            for (l.cells.items) |c| card[c] = l.grid[c];
            l.sent();
            for (0..card.len) |at| {
                const c = [3]i32{
                    w.low[0] + @as(i32, @intCast((@as(u32, @intCast(at % n[0])) -% @as(u32, @bitCast(w.low[0]))) & (n[0] - 1))),
                    w.low[1] + @as(i32, @intCast((@as(u32, @intCast(at / n[0] / n[2])) -% @as(u32, @bitCast(w.low[1]))) & (n[1] - 1))),
                    w.low[2] + @as(i32, @intCast((@as(u32, @intCast(at / n[0] % n[2])) -% @as(u32, @bitCast(w.low[2]))) & (n[2] - 1))),
                };
                list.clearRetainingCapacity();
                for (lights.items) |x| if (Lamps.near(c, x.position) and list.items.len < 31) try list.append(gpa, x);
                try std.testing.expectEqual(list.items.len, card[at].count);
                for (list.items, card[at].index[0..list.items.len]) |x, k| try std.testing.expectEqual(x, l.lights.items[k]);
            }
        }
        if (n[0] == 16) try std.testing.expect(partly > 100);
    }
}
