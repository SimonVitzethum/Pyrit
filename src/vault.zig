//! Speicher für viele Fäden neben einem, der nie warten darf: `mmap` und `munmap` sperren den Adressraum des ganzen
//! Prozesses, und dann steht, wer gerade ein Bild macht. Hier kommt Speicher in großen Blöcken vom System, Freigegebenes
//! wird wiederverwendet, und auf eine Sperre wartet niemand, solange nebenan ein Fach frei ist.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;
const pages = std.heap.PageAllocator;
const page = std.heap.page_size_min;

pub const allocator: Allocator = .{ .ptr = undefined, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };

const block_size = 4 << 20;
const slab_size = 64 << 10;
const small_most = 32 << 10; // darüber: Größen in Viertelschritten, darunter Zweierpotenzen
const large_most = 32 << 20; // darüber geht alles direkt ans System
const cache_most = 128 << 20; // so viel Freigegebenes bleibt höchstens liegen, je Größe über `small_most`

const small_first = 4; // 16 Bytes
const small_count = 15 - small_first + 1;
const large_count = (25 - 15) * 4;
const boxes = 16;

const Box = struct {
    _: void align(std.atomic.cache_line) = {},
    lock: std.atomic.Mutex = .unlocked,
    free: [small_count]?*Link = @splat(null),
    next: [small_count]usize = @splat(0), // der angebrochene Abschnitt
    left: [small_count]usize = @splat(0),
    large: [large_count]?*Link = @splat(null),
};
const Link = struct { next: ?*Link };
var all: [boxes]Box = @splat(.{});
var cached: std.atomic.Value(usize) = .init(0);
var block_lock: std.atomic.Mutex = .unlocked;
var block_next: usize = 0;
var block_left: usize = 0;
threadlocal var mine: usize = 0; // 0: noch keins
var given: std.atomic.Value(usize) = .init(0);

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
    return @max(small_first, std.math.log2_int_ceil(usize, @max(1, n))) - small_first;
}
/// Klasse k fasst (4 + k % 4 + 1) / 4 * 2^(15 + k / 4)
fn largeClass(n: usize) usize {
    const top = std.math.log2_int(usize, n - 1);
    return (top - 15) * 4 + ((n - 1) >> @intCast(top - 2) & 3);
}
fn largeSize(k: usize) usize {
    return (5 + k % 4) << @intCast(15 + k / 4 - 2);
}
fn slab() ?usize {
    while (!block_lock.tryLock()) std.Thread.yield() catch {};
    defer block_lock.unlock();
    if (block_left < slab_size) {
        block_next = @intFromPtr(pages.map(block_size, .fromByteUnits(page)) orelse return null);
        block_left = block_size;
    }
    defer {
        block_next += slab_size;
        block_left -= slab_size;
    }
    return block_next;
}

fn alloc(_: *anyopaque, len: usize, alignment: Alignment, _: usize) ?[*]u8 {
    const n = @max(len, alignment.toByteUnits());
    if (alignment.toByteUnits() > page or n > large_most) return pages.map(len, alignment);
    if (n > small_most) {
        const k = largeClass(n);
        // auch in den Fächern der anderen nachsehen, aber auf keines warten
        if (mine == 0) mine = 1 + given.fetchAdd(1, .monotonic) % boxes;
        for (0..boxes) |i| {
            const b = &all[(mine - 1 + i) % boxes];
            if (@atomicLoad(?*Link, &b.large[k], .monotonic) == null or !b.lock.tryLock()) continue;
            defer b.lock.unlock();
            const x = b.large[k] orelse continue;
            b.large[k] = x.next;
            _ = cached.fetchSub(largeSize(k), .monotonic);
            return @ptrCast(x);
        }
        return pages.map(largeSize(k), .fromByteUnits(page));
    }
    const k = smallClass(n);
    const size = @as(usize, 1) << @intCast(k + small_first);
    const b = take();
    defer b.lock.unlock();
    if (b.free[k]) |x| {
        b.free[k] = x.next;
        return @ptrCast(x);
    }
    if (b.left[k] < size) {
        b.next[k] = slab() orelse return null;
        b.left[k] = slab_size;
    }
    defer {
        b.next[k] += size;
        b.left[k] -= size;
    }
    return @ptrFromInt(b.next[k]);
}
/// So viel steckt wirklich hinter einer Anforderung; null: direkt vom System
fn real(len: usize, alignment: Alignment) ?usize {
    const n = @max(len, alignment.toByteUnits());
    if (alignment.toByteUnits() > page or n > large_most) return null;
    return if (n > small_most) largeSize(largeClass(n)) else @as(usize, 1) << @intCast(smallClass(n) + small_first);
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
            return pages.unmap(@alignCast(m.ptr[0..size]));
        }
        const k = largeClass(size);
        const b = take();
        defer b.lock.unlock();
        x.next = b.large[k];
        b.large[k] = x;
        return;
    }
    const k = smallClass(size);
    const b = take();
    defer b.lock.unlock();
    x.next = b.free[k];
    b.free[k] = x;
}

test "Größen" {
    const t = std.testing;
    for ([_]usize{ 32769, 40000, 40960, 40961, 65536, 65537, 1 << 20, (1 << 20) + 1, large_most - 1, large_most }) |n| {
        const k = largeClass(n);
        try t.expect(k < large_count and largeSize(k) >= n and largeSize(k) <= n + n / 4 + 1);
        try t.expectEqual(k, largeClass(largeSize(k)));
    }
    try t.expectEqual(small_count - 1, smallClass(small_most));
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
