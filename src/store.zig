//! Grafikspeicher aus eigenem Vorrat: Der Treiber wird nur gefragt, wenn der Vorrat wächst. Seine
//! Aufrufe zum Belegen, Freigeben und Nachsehen halten gelegentlich 50 bis 120 ms auf, je nachdem,
//! was die Karte und andere Programme gerade tun.

const std = @import("std");
const cuda = @import("cuda.zig");
const system = @import("system.zig");
const gpu = @import("gpu.zig");
const Ranges = @import("ranges.zig").Ranges;
const Map = @import("map.zig").Map;
const Gpu = gpu.Gpu;
const Ptr = gpu.Ptr;
const Error = gpu.Error;
const gpa = @import("vault.zig").allocator;

/// Wie viel auf der Karte frei ist, ohne den Treiber zu fragen: Ein eigener Faden sieht regelmäßig nach,
/// was dieser Kontext selbst einblendet, wird sofort verrechnet
pub const Gauge = struct {
    taken: std.atomic.Value(usize) = .init(0), // selbst eingeblendet
    base: std.atomic.Value(usize) = .init(0), // frei, wäre davon nichts eingeblendet
    total: std.atomic.Value(usize) = .init(0),

    pub fn free(q: *const Gauge) usize {
        return q.base.load(.acquire) -| q.taken.load(.acquire);
    }
    pub fn took(q: *Gauge, bytes: usize) void {
        _ = q.taken.fetchAdd(bytes, .acq_rel);
    }
    pub fn gave(q: *Gauge, bytes: usize) void {
        _ = q.taken.fetchSub(bytes, .acq_rel);
    }
    /// Fragt den Treiber: kann dauern
    pub fn ask(q: *Gauge, g: *Gpu) Error!void {
        for (0..4) |_| {
            var left: usize = 0;
            var total: usize = 0;
            const before = q.taken.load(.acquire);
            try g.check(g.cu.cuMemGetInfo_v2(&left, &total));
            if (before != q.taken.load(.acquire)) continue; // inzwischen kam etwas dazu oder ging weg
            q.base.store(left + before, .release);
            q.total.store(total, .release);
            return;
        }
    }
};

/// Der Faden neben allem: sieht nach, was frei ist, und lässt Puffer wachsen, bevor sie voll sind
pub const Supply = struct {
    thread: ?std.Thread = null,
    quit: std.atomic.Value(bool) = .init(false),
    lock: system.Mutex = .{},
    list: std.ArrayList(*gpu.Growing) = .empty,
    slack: std.atomic.Value(usize) = .init(0), // eingeblendet und noch nicht verlangt

    const every = 500; // ms, so oft wird der Treiber gefragt
    const tick = 10; // ms, so oft nach den Puffern gesehen

    pub fn start(q: *Supply, g: *Gpu) void {
        q.thread = std.Thread.spawn(.{}, run, .{ q, g }) catch null; // ohne ihn wächst jeder erst, wenn er muss
    }
    pub fn stop(q: *Supply) void {
        q.quit.store(true, .release);
        if (q.thread) |t| t.join();
        q.thread = null;
    }
    pub fn join(q: *Supply, b: *gpu.Growing) error{OutOfMemory}!void {
        q.lock.lock();
        defer q.lock.unlock();
        for (q.list.items) |x| if (x == b) return;
        try q.list.append(gpa, b);
    }
    /// Danach rührt der Faden `b` nicht mehr an
    pub fn leave(q: *Supply, b: *gpu.Growing) void {
        q.lock.lock();
        defer q.lock.unlock();
        for (q.list.items, 0..) |x, i| if (x == b) {
            _ = q.list.swapRemove(i);
            break;
        };
        if (q.list.items.len == 0) q.list.clearAndFree(gpa);
    }
    /// Alles Vorausgehaltene zurück an den Treiber
    pub fn shed(q: *Supply, g: *Gpu) void {
        q.lock.lock();
        defer q.lock.unlock();
        g.check(g.cu.cuCtxSynchronize()) catch return; // liest vielleicht noch, was gerade frei wurde
        for (q.list.items) |b| b.shrink(g);
        q.slack.store(0, .monotonic);
    }
    fn run(q: *Supply, g: *Gpu) void {
        g.push() catch return;
        defer g.pop();
        var n: usize = 0;
        while (!q.quit.load(.acquire)) : (n += 1) {
            system.sleep(tick);
            if (n % (every / tick) == 0) g.gauge.ask(g) catch {};
            q.lock.lock();
            defer q.lock.unlock();
            var sum: usize = 0;
            for (q.list.items) |b| {
                b.foresee(g);
                sum += b.slack();
            }
            q.slack.store(sum, .monotonic);
        }
    }
};

/// Ein Adressbereich, der hinten wächst; vergeben wird darin selbst, das kostet Nanosekunden
pub const Store = struct {
    lock: system.Mutex = .{},
    ground: gpu.Growing = .{ .most = 0 },
    ranges: Ranges = .{},
    lens: Map(Ptr, u32) = .empty,

    const grain = 256; // so richtet auch der Treiber aus

    pub fn take(q: *Store, g: *Gpu, bytes: usize) Error!Ptr {
        q.lock.lock();
        defer q.lock.unlock();
        if (q.ground.most == 0) q.ground.most = std.mem.alignForward(usize, @max(g.gauge.total.load(.monotonic), 1 << 30) * 4, 1 << 30);
        const len = std.math.cast(u32, std.math.divCeil(usize, @max(bytes, 1), grain) catch unreachable) orelse return g.noMemory(bytes);
        if (@as(usize, q.ranges.end) + len > std.math.maxInt(u32)) return g.noMemory(bytes);
        const at = q.ranges.take(len);
        errdefer {
            q.ranges.give(gpa, at) catch {}; // liegt am Ende, braucht keinen Platz in der Liste
            q.ground.used.store(@as(usize, q.ranges.end) * grain, .monotonic);
        }
        try q.ground.extend(g, @as(usize, q.ranges.end) * grain);
        const p = q.ground.ptr + @as(u64, at.start) * grain;
        q.lens.put(gpa, p, len) catch return gpu.noRoom();
        return p;
    }
    pub fn give(q: *Store, p: Ptr) void {
        q.lock.lock();
        defer q.lock.unlock();
        const len = q.lens.get(p) orelse return;
        _ = q.lens.remove(p);
        // Schlägt das Merken fehl, bleibt das Stück nur ungenutzt
        q.ranges.give(gpa, .{ .start = @intCast((p - q.ground.ptr) / grain), .len = len }) catch {};
        q.ground.used.store(@as(usize, q.ranges.end) * grain, .monotonic);
    }
    pub fn deinit(q: *Store, g: *Gpu) void {
        q.ground.deinit(g);
        q.ranges.free.deinit(gpa);
        q.lens.deinit(gpa);
        q.* = .{};
    }
};
