//! Speicher für viele Fäden neben einem, der nie warten darf: `mmap` und `munmap` sperren den Adressraum des ganzen
//! Prozesses, und dann steht, wer gerade ein Bild macht. Hier kommen Adressen in riesigen Bereichen vom System, belegt ist
//! davon nur, was jemand anfasst. Freigegebenes wird wiederverwendet; was zu viel wird, bekommt das System zurück, die
//! Adressen bleiben. Und auf eine Sperre wartet niemand: wer sie hält, ist vielleicht gerade verdrängt.

const std = @import("std");
const windows = @import("builtin").os.tag == .windows;
const linux = @import("builtin").os.tag == .linux;
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;
const pages = std.heap.PageAllocator;
const page = std.heap.page_size_min;

pub const allocator: Allocator = .{ .ptr = undefined, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
/// Wie `std.heap.page_allocator`: jedes Stück kommt voller Nullen und in kleinen Seiten. Für großes, lückenhaft Benutztes
pub const empty: Allocator = .{ .ptr = undefined, .vtable = &.{ .alloc = allocEmpty, .resize = resizeEmpty, .remap = remapEmpty, .free = freeEmpty } };

const area_size: usize = if (windows) 4 << 20 else 1 << 30; // Windows zählt schon, was nur bereitliegt
const slab_size = 64 << 10;
const slab_more = 256 << 10; // für Größen über 8 KB, sonst bliebe hinten zu viel übrig
const small_most = 32 << 10; // Größen gehen in Viertelschritten, ganz unten in 16 Bytes; wer mehr als 16 Bytes Ausrichtung will, bekommt Zweierpotenzen
const large_most = 256 << 20; // darüber geht alles direkt ans System
const cache_most = 128 << 20; // so viel Freigegebenes bleibt höchstens belegt, je Größe über `small_most`

const small_count = 4 + (15 - 6) * 4;
const large_count = (28 - 15) * 4;
const boxes = 16;

const Box = struct {
    _: void align(std.atomic.cache_line) = {},
    lock: std.atomic.Mutex = .unlocked,
    free: [small_count]?*Link = @splat(null),
    next: [small_count]usize = @splat(0), // der angebrochene Abschnitt
    left: [small_count]usize = @splat(0),
    large: [large_count]?*Link = @splat(null),
    cold: [large_count]?*Link = @splat(null), // nur Adressen: hinter der ersten Seite ist nichts belegt
    bare: [large_count]?*Link = @splat(null), // ebenso, für `empty`
};
const Link = struct { next: ?*Link };
var all: [boxes]Box = @splat(.{});
var cached: std.atomic.Value(usize) = .init(0);
threadlocal var mine: usize = 0; // 0: noch keins
var given: std.atomic.Value(usize) = .init(0);

/// Adressen, von denen noch niemand etwas hatte: überall Nullen
const Area = struct {
    next: std.atomic.Value(usize) = .init(0), // 0: noch keine; sonst liegt das letzte vergebene Byte im Bereich
    thin: bool,
    fn take(q: *Area, size: usize) ?usize {
        if (size > area_size / 4) return @intFromPtr(pages.map(size, .fromByteUnits(page)) orelse return null);
        var a = q.next.load(.monotonic);
        while (true) {
            if (a != 0 and ((a - 1) & (area_size - 1)) + 1 + size <= area_size) {
                a = q.next.cmpxchgWeak(a, a + size, .monotonic, .monotonic) orelse return a;
                continue;
            }
            // Macht nebenan jemand dasselbe, bleibt von einem der beiden Bereiche der Rest liegen: es sind nur Adressen
            const own = @intFromPtr(pages.map(area_size, .fromByteUnits(area_size)) orelse return @intFromPtr(pages.map(size, .fromByteUnits(page)) orelse return null));
            if (linux and q.thin) _ = std.os.linux.madvise(@ptrFromInt(own), area_size, std.os.linux.MADV.NOHUGEPAGE);
            _ = q.next.cmpxchgStrong(a, own + size, .monotonic, .monotonic);
            return own;
        }
    }
};
var plain = Area{ .thin = false };
var sparse = Area{ .thin = true };

const win = struct {
    extern "kernel32" fn VirtualAlloc(?*anyopaque, usize, u32, u32) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn VirtualFree(*anyopaque, usize, u32) callconv(.winapi) c_int;
};
/// Gibt ganze Seiten zurück, danach stehen dort Nullen; sperrt nur, wer im selben Bereich gerade dasselbe tut
fn discard(a: usize, n: usize) bool {
    if (linux) return std.os.linux.errno(std.os.linux.madvise(@ptrFromInt(a), n, std.os.linux.MADV.DONTNEED)) == .SUCCESS;
    if (windows) return win.VirtualFree(@ptrFromInt(a), n, 0x4000) != 0 and win.VirtualAlloc(@ptrFromInt(a), n, 0x1000, 0x04) != null;
    return false;
}

fn take() *Box {
    if (mine == 0) mine = 1 + given.fetchAdd(1, .monotonic) % boxes;
    var i = mine - 1;
    var round: usize = 0;
    while (true) : (round += 1) {
        if (all[i].lock.tryLock()) {
            mine = i + 1;
            return &all[i];
        }
        i = (i + 1) % boxes;
        if (round % boxes == boxes - 1) std.Thread.yield() catch {};
    }
}
fn smallClass(n: usize) usize {
    if (n <= 64) return (@max(n, 1) - 1) / 16;
    const top = std.math.log2_int(usize, n - 1);
    return 4 + (@as(usize, top) - 6) * 4 + ((n - 1) >> @intCast(top - 2) & 3);
}
fn smallSize(k: usize) usize {
    return if (k < 4) 16 * (k + 1) else (5 + k % 4) << @intCast(6 + k / 4 - 1 - 2);
}
/// Was zu suchen ist; null: das geht direkt ans System
fn need(len: usize, alignment: Alignment) ?usize {
    const a = alignment.toByteUnits();
    if (a > page or @max(len, a) > large_most) return null;
    return if (a > 16 and len <= small_most) std.math.ceilPowerOfTwoAssert(usize, @max(len, a)) else @max(len, a);
}
/// Klasse k fasst (4 + k % 4 + 1) / 4 * 2^(15 + k / 4)
fn largeClass(n: usize) usize {
    const top = std.math.log2_int(usize, n - 1);
    return (top - 15) * 4 + ((n - 1) >> @intCast(top - 2) & 3);
}
fn largeSize(k: usize) usize {
    return (5 + k % 4) << @intCast(15 + k / 4 - 2);
}
const Which = enum { large, cold, bare };
/// Sieht auch in den Fächern der anderen nach, aber wartet auf keines
fn find(comptime which: Which, k: usize) ?*Link {
    if (mine == 0) mine = 1 + given.fetchAdd(1, .monotonic) % boxes;
    for (0..boxes) |i| {
        const b = &all[(mine - 1 + i) % boxes];
        const list = &@field(b, @tagName(which))[k];
        if (@atomicLoad(?*Link, list, .monotonic) == null or !b.lock.tryLock()) continue;
        defer b.lock.unlock();
        const x = list.* orelse continue;
        list.* = x.next;
        return x;
    }
    return null;
}
fn put(comptime which: Which, k: usize, x: *Link) void {
    const b = take();
    defer b.lock.unlock();
    const list = &@field(b, @tagName(which))[k];
    x.next = list.*;
    list.* = x;
}

fn alloc(_: *anyopaque, len: usize, alignment: Alignment, _: usize) ?[*]u8 {
    const n = need(len, alignment) orelse return pages.map(len, alignment);
    if (n > small_most) {
        const k = largeClass(n);
        if (find(.large, k)) |x| {
            _ = cached.fetchSub(largeSize(k), .monotonic);
            return @ptrCast(x);
        }
        if (find(.cold, k)) |x| return @ptrCast(x);
        return @ptrFromInt(plain.take(largeSize(k)) orelse return null);
    }
    const k = smallClass(n);
    const size = smallSize(k);
    const b = take();
    defer b.lock.unlock();
    if (b.free[k]) |x| {
        b.free[k] = x.next;
        return @ptrCast(x);
    }
    if (b.left[k] < size) {
        const slab: usize = if (size > 8 << 10) slab_more else slab_size;
        b.next[k] = plain.take(slab) orelse return null;
        b.left[k] = slab;
    }
    defer {
        b.next[k] += size;
        b.left[k] -= size;
    }
    return @ptrFromInt(b.next[k]);
}
/// So viel steckt wirklich hinter einer Anforderung; null: direkt vom System
fn real(len: usize, alignment: Alignment) ?usize {
    const n = need(len, alignment) orelse return null;
    return if (n > small_most) largeSize(largeClass(n)) else smallSize(smallClass(n));
}
fn resize(_: *anyopaque, m: []u8, alignment: Alignment, len: usize, _: usize) bool {
    const a = real(m.len, alignment);
    const b = real(len, alignment);
    if (a == null and b == null) return pages.realloc(m, alignment, len, false) != null;
    return a != null and b != null and a.? == b.?;
}
fn remap(c: *anyopaque, m: []u8, alignment: Alignment, len: usize, ra: usize) ?[*]u8 {
    if (real(m.len, alignment) == null and real(len, alignment) == null) return pages.realloc(m, alignment, len, true);
    return if (resize(c, m, alignment, len, ra)) m.ptr else null;
}
fn free(_: *anyopaque, m: []u8, alignment: Alignment, _: usize) void {
    const size = real(m.len, alignment) orelse return pages.unmap(@alignCast(m));
    const x: *Link = @ptrCast(@alignCast(m.ptr));
    if (size > small_most) {
        if (cached.fetchAdd(size, .monotonic) + size > cache_most) {
            _ = cached.fetchSub(size, .monotonic);
            if (discard(@intFromPtr(x), size)) return put(.cold, largeClass(size), x);
            _ = cached.fetchAdd(size, .monotonic);
        }
        return put(.large, largeClass(size), x);
    }
    const k = smallClass(size);
    const b = take();
    defer b.lock.unlock();
    x.next = b.free[k];
    b.free[k] = x;
}

/// Kleines gibt es hier nicht: mindestens die erste Klasse über `small_most`
fn realEmpty(len: usize, alignment: Alignment) ?usize {
    return if (alignment.toByteUnits() > page or len > large_most) null else largeSize(largeClass(@max(len, small_most + 1)));
}
fn allocEmpty(_: *anyopaque, len: usize, alignment: Alignment, _: usize) ?[*]u8 {
    const size = realEmpty(len, alignment) orelse return pages.map(len, alignment);
    if (find(.bare, largeClass(size))) |x| {
        x.* = .{ .next = null };
        return @ptrCast(x);
    }
    return @ptrFromInt(sparse.take(size) orelse return null);
}
fn resizeEmpty(_: *anyopaque, m: []u8, alignment: Alignment, len: usize, _: usize) bool {
    const a = realEmpty(m.len, alignment) orelse return false;
    const b = realEmpty(len, alignment) orelse return false;
    return a == b and len <= m.len; // dahinter könnte noch etwas von früher stehen
}
fn remapEmpty(c: *anyopaque, m: []u8, alignment: Alignment, len: usize, ra: usize) ?[*]u8 {
    return if (resizeEmpty(c, m, alignment, len, ra)) m.ptr else null;
}
fn freeEmpty(_: *anyopaque, m: []u8, alignment: Alignment, _: usize) void {
    const size = realEmpty(m.len, alignment) orelse return pages.unmap(@alignCast(m));
    if (!discard(@intFromPtr(m.ptr), size)) @memset(m.ptr[0..size], 0);
    put(.bare, largeClass(size), @ptrCast(@alignCast(m.ptr)));
}

test "Größen" {
    const t = std.testing;
    for ([_]usize{ 32769, 40000, 40960, 40961, 65536, 65537, 1 << 20, (1 << 20) + 1, large_most - 1, large_most }) |n| {
        const k = largeClass(n);
        try t.expect(k < large_count and largeSize(k) >= n and largeSize(k) <= n + n / 4 + 1);
        try t.expectEqual(k, largeClass(largeSize(k)));
    }
    try t.expectEqual(small_count - 1, smallClass(small_most));
    for (1..small_most + 1) |n| {
        const z = smallSize(smallClass(n));
        try t.expect(z >= n and z <= @max(n + n / 4 + 1, n + 15) and smallClass(z) == smallClass(n) and z % 16 == 0);
    }
    for (0..13) |a| for ([_]usize{ 1, 40, 100, 700, 3000, 5000, 33000 }) |n| {
        const x = allocator.rawAlloc(n, @fromBackingInt(@intCast(a)), 0).?;
        try t.expect(std.mem.isAligned(@intFromPtr(x), @as(usize, 1) << @intCast(a)));
    };
}
test "viele Fäden" {
    const L = struct {
        fn run(seed: u64) void {
            var r = std.Random.DefaultPrng.init(seed);
            const q = r.random();
            var held: [64][]u8 = @splat(&.{});
            for (0..20000) |i| {
                const s = &held[q.uintLessThan(usize, held.len)];
                if (s.len != 0) {
                    std.debug.assert(s.*[0] == @as(u8, @truncate(s.len)) and s.*[s.len - 1] == @as(u8, @truncate(s.len >> 3)));
                    allocator.free(s.*);
                }
                const big = i % 50 == 0;
                s.* = allocator.alloc(u8, 2 + q.uintLessThan(usize, if (big) 3 << 20 else 5000)) catch unreachable;
                if (i % 3 == 0) s.* = allocator.realloc(s.*, 2 + q.uintLessThan(usize, 60000)) catch unreachable;
                s.*[0] = @truncate(s.len);
                s.*[s.len - 1] = @truncate(s.len >> 3);
                if (s.len == 1) unreachable;
            }
            for (held) |s| if (s.len != 0) allocator.free(s);
        }
    };
    var ts: [8]std.Thread = undefined;
    for (&ts, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, L.run, .{i});
    for (ts) |t| t.join();
    try std.testing.expect(cached.load(.monotonic) <= cache_most);
    try std.testing.expectError(error.OutOfMemory, allocator.alloc(u8, 1 << 60));
}

test "leer" {
    const L = struct {
        fn run(seed: u64) void {
            var r = std.Random.DefaultPrng.init(seed);
            const q = r.random();
            var held: [8][]u8 = @splat(&.{});
            for (0..2000) |_| {
                const s = &held[q.uintLessThan(usize, held.len)];
                if (s.len != 0) {
                    if (!std.mem.allEqual(u8, s.*, @truncate(seed + 1))) unreachable;
                    empty.free(s.*);
                }
                s.* = empty.alloc(u8, 1 + q.uintLessThan(usize, 300000)) catch unreachable;
                // `alloc` füllt in Prüfbauten mit 0xaa, darum hier am Ursprung vorbei
                empty.free(s.*);
                const m = empty.rawAlloc(s.len, .@"8", 0).?;
                s.* = m[0..s.len];
                if (!std.mem.allEqual(u8, s.*, 0)) unreachable;
                @memset(s.*, @truncate(seed + 1));
            }
            for (held) |x| if (x.len != 0) empty.free(x);
        }
    };
    var t: [16]std.Thread = undefined;
    for (&t, 0..) |*x, i| x.* = try .spawn(.{}, L.run, .{i});
    for (t) |x| x.join();
}
test "ein Bereich reicht bis zum letzten Byte" {
    var a = Area{ .thin = false };
    const n = area_size / 4;
    const first = a.take(n).?;
    for (1..4) |i| try std.testing.expectEqual(first + i * n, a.take(n).?);
    const next = a.take(n).?;
    try std.testing.expect(next < first or next >= first + area_size);
}
