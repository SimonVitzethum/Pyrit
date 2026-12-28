//! Eine Tabelle für alles, was ständig kommt und geht. `std.AutoHashMapUnmanaged` lässt nach jedem Löschen eine Marke
//! stehen; zieht der Spieler lange genug weiter, gibt es keinen freien Platz mehr, und jede vergebliche Suche läuft
//! durch die ganze Tabelle: 1200 statt 30 ns. Hier rückt beim Löschen alles auf.
//!
//! Beim Löschen wechselt der letzte Eintrag den Platz: nicht aus einer laufenden Aufzählung löschen, und Zeiger auf
//! Werte gelten nur bis zum nächsten Ändern.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub fn Map(comptime K: type, comptime V: type) type {
    return struct {
        const Self = @This();
        const Inner = std.AutoArrayHashMapUnmanaged(K, V);
        pub const empty: Self = .{};
        pub const Iterator = Inner.Iterator;
        pub const Entry = Inner.Entry;
        pub const KV = Inner.KV;

        in: Inner = .empty,

        fn Walk(comptime T: type) type {
            return struct {
                rest: []T,
                pub fn next(w: *@This()) ?*T {
                    if (w.rest.len == 0) return null;
                    defer w.rest = w.rest[1..];
                    return &w.rest[0];
                }
            };
        }
        pub fn deinit(m: *Self, al: Allocator) void {
            m.in.deinit(al);
            m.* = undefined;
        }
        pub fn count(m: *const Self) u32 {
            return @intCast(m.in.count());
        }
        pub fn contains(m: *const Self, k: K) bool {
            return m.in.contains(k);
        }
        pub fn get(m: *const Self, k: K) ?V {
            return m.in.get(k);
        }
        pub fn getPtr(m: *const Self, k: K) ?*V {
            return m.in.getPtr(k);
        }
        pub fn put(m: *Self, al: Allocator, k: K, v: V) Allocator.Error!void {
            return m.in.put(al, k, v);
        }
        pub fn putAssumeCapacity(m: *Self, k: K, v: V) void {
            m.in.putAssumeCapacity(k, v);
        }
        pub fn fetchPut(m: *Self, al: Allocator, k: K, v: V) Allocator.Error!?Inner.KV {
            return m.in.fetchPut(al, k, v);
        }
        pub fn getOrPut(m: *Self, al: Allocator, k: K) Allocator.Error!Inner.GetOrPutResult {
            return m.in.getOrPut(al, k);
        }
        pub fn remove(m: *Self, k: K) bool {
            return m.in.swapRemove(k);
        }
        pub fn fetchRemove(m: *Self, k: K) ?Inner.KV {
            return m.in.fetchSwapRemove(k);
        }
        pub fn ensureTotalCapacity(m: *Self, al: Allocator, n: u32) Allocator.Error!void {
            return m.in.ensureTotalCapacity(al, n);
        }
        pub fn ensureUnusedCapacity(m: *Self, al: Allocator, n: u32) Allocator.Error!void {
            return m.in.ensureUnusedCapacity(al, n);
        }
        pub fn clearRetainingCapacity(m: *Self) void {
            m.in.clearRetainingCapacity();
        }
        pub fn clearAndFree(m: *Self, al: Allocator) void {
            m.in.clearAndFree(al);
        }
        pub fn iterator(m: *const Self) Iterator {
            return m.in.iterator();
        }
        pub fn keyIterator(m: *const Self) Walk(K) {
            return .{ .rest = m.in.keys() };
        }
        pub fn valueIterator(m: *const Self) Walk(V) {
            return .{ .rest = m.in.values() };
        }
    };
}

test "wie eine gewöhnliche Tabelle" {
    const gpa = std.testing.allocator;
    var a: Map([2]i32, u32) = .empty;
    defer a.deinit(gpa);
    var b: std.AutoHashMapUnmanaged([2]i32, u32) = .empty;
    defer b.deinit(gpa);
    var r = std.Random.DefaultPrng.init(1);
    const q = r.random();
    for (0..20000) |i| {
        const k = [2]i32{ q.intRangeLessThan(i32, -20, 20), q.intRangeLessThan(i32, 0, 20) };
        switch (q.uintLessThan(u8, 4)) {
            0, 1 => {
                try a.put(gpa, k, @intCast(i));
                try b.put(gpa, k, @intCast(i));
            },
            2 => try std.testing.expectEqual(b.remove(k), a.remove(k)),
            else => try std.testing.expectEqual(b.get(k), a.get(k)),
        }
        try std.testing.expectEqual(b.count(), a.count());
    }
    var it = a.iterator();
    var n: u32 = 0;
    while (it.next()) |e| : (n += 1) try std.testing.expectEqual(b.get(e.key_ptr.*).?, e.value_ptr.*);
    var keys = a.keyIterator();
    while (keys.next()) |k| try std.testing.expect(b.contains(k.*));
    try std.testing.expectEqual(b.count(), n);
}
