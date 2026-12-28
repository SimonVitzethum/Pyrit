const std = @import("std");
const Allocator = std.mem.Allocator;

/// Vergibt Bereiche aus einem gedachten Feld; freie Bereiche sind sortiert und verschmolzen.
pub const Ranges = struct {
    free: std.ArrayList(Range) = .empty,
    end: u32 = 0,
    used: u32 = 0,

    pub const Range = struct { start: u32 = 0, len: u32 = 0 };

    pub fn take(r: *Ranges, len: u32) Range {
        if (len == 0) return .{};
        r.used += len;
        for (r.free.items, 0..) |*f, i| if (f.len >= len) {
            const out = Range{ .start = f.start, .len = len };
            f.start += len;
            f.len -= len;
            if (f.len == 0) _ = r.free.orderedRemove(i);
            return out;
        };
        r.end += len;
        return .{ .start = r.end - len, .len = len };
    }

    pub fn give(r: *Ranges, gpa: Allocator, x: Range) Allocator.Error!void {
        if (x.len == 0) return;
        r.used -= x.len;
        var lo: usize = 0;
        var hi = r.free.items.len;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (r.free.items[mid].start < x.start) lo = mid + 1 else hi = mid;
        }
        const f = r.free.items;
        const left = lo > 0 and f[lo - 1].start + f[lo - 1].len == x.start;
        const right = lo < f.len and x.start + x.len == f[lo].start;
        if (left and right) {
            f[lo - 1].len += x.len + f[lo].len;
            _ = r.free.orderedRemove(lo);
        } else if (left) {
            f[lo - 1].len += x.len;
        } else if (right) {
            f[lo].start = x.start;
            f[lo].len += x.len;
        } else try r.free.insert(gpa, lo, x);
        const last = r.free.getLastOrNull() orelse return;
        if (last.start + last.len == r.end) {
            r.end = last.start;
            _ = r.free.pop();
        }
    }

    /// Viele auf einmal, in einem Gang statt mit einer Suche und einem Verschieben für jeden; ordnet `list` um
    pub fn giveAll(r: *Ranges, gpa: Allocator, list: []Range) Allocator.Error!void {
        const old = r.free.items.len;
        if (list.len < 32) {
            for (list) |x| try r.give(gpa, x);
            return;
        }
        try r.free.ensureUnusedCapacity(gpa, list.len);
        std.mem.sortUnstable(Range, list, {}, struct {
            fn less(_: void, a: Range, b: Range) bool {
                return a.start < b.start;
            }
        }.less);
        // von hinten hineinmischen, danach von vorn verschmelzen
        r.free.items.len = old + list.len;
        const f = r.free.items;
        var i = old;
        var j = list.len;
        var to = f.len;
        while (j > 0) {
            to -= 1;
            if (i > 0 and f[i - 1].start > list[j - 1].start) {
                i -= 1;
                f[to] = f[i];
            } else {
                j -= 1;
                f[to] = list[j];
                r.used -= list[j].len;
            }
        }
        var n: usize = 0;
        for (f) |x| {
            if (x.len == 0) continue;
            if (n > 0 and f[n - 1].start + f[n - 1].len == x.start) f[n - 1].len += x.len else {
                f[n] = x;
                n += 1;
            }
        }
        r.free.items.len = n;
        if (n > 0 and f[n - 1].start + f[n - 1].len == r.end) {
            r.end = f[n - 1].start;
            r.free.items.len = n - 1;
        }
    }
};

test "viele auf einmal zurückgeben" {
    const gpa = std.testing.allocator;
    var rnd = std.Random.DefaultPrng.init(7);
    var one = Ranges{};
    defer one.free.deinit(gpa);
    var all = Ranges{};
    defer all.free.deinit(gpa);
    var held: std.ArrayList(Ranges.Range) = .empty;
    defer held.deinit(gpa);
    for (0..60) |_| {
        for (0..200) |_| {
            const n = rnd.random().uintLessThan(u32, 9);
            const x = one.take(n);
            try std.testing.expectEqual(x, all.take(n));
            try held.append(gpa, x);
        }
        rnd.random().shuffle(Ranges.Range, held.items);
        const n = rnd.random().uintLessThan(usize, held.items.len);
        for (held.items[n..]) |x| try one.give(gpa, x);
        try all.giveAll(gpa, held.items[n..]);
        held.shrinkRetainingCapacity(n);
        try std.testing.expectEqual(one.end, all.end);
        try std.testing.expectEqual(one.used, all.used);
        try std.testing.expectEqualSlices(Ranges.Range, one.free.items, all.free.items);
    }
}

test "Bereiche verschmelzen" {
    const gpa = std.testing.allocator;
    var r = Ranges{};
    defer r.free.deinit(gpa);
    const a = r.take(10);
    const b = r.take(5);
    const c = r.take(7);
    try r.give(gpa, a);
    try r.give(gpa, c);
    try std.testing.expectEqual(@as(u32, 15), r.end);
    try std.testing.expectEqual(@as(u32, 0), r.take(4).start);
    try r.give(gpa, b);
    try std.testing.expectEqual(@as(u32, 4), r.end);
    try std.testing.expectEqual(@as(usize, 0), r.free.items.len);
    try std.testing.expectEqual(@as(u32, 4), r.used);
}
