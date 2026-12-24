//! Fäden, die bereitstehen: für Arbeit, die in jedem Bild anfällt und sich in Stücke teilen lässt.
//! Der Rufer arbeitet mit und kehrt zurück, wenn alles fertig ist.

const std = @import("std");
const c = std.c;

pub const Crew = struct {
    const most = 15;
    const Work = struct { run: *const fn (*anyopaque, usize, usize) void, what: *anyopaque, count: usize, grain: usize, next: std.atomic.Value(usize) = .init(0) };

    threads: [most]std.Thread = undefined,
    count: usize = 0,
    lock: c.pthread_mutex_t = .{},
    wake: c.pthread_cond_t = .{},
    done: c.pthread_cond_t = .{},
    work: ?*Work = null,
    turn: u64 = 0,
    busy: usize = 0, // so viele Helfer sind noch dran
    quit: bool = false,

    /// Erst beim ersten Mal gestartet; `q` darf danach nicht mehr umziehen
    fn start(q: *Crew) void {
        // die Hälfte der Kerne bleibt dem Rufer
        const n = @min(most, (std.Thread.getCpuCount() catch 2) / 2 -| 1);
        while (q.count < n) : (q.count += 1) q.threads[q.count] = std.Thread.spawn(.{}, serve, .{q}) catch return;
    }
    pub fn stop(q: *Crew) void {
        _ = c.pthread_mutex_lock(&q.lock);
        q.quit = true;
        _ = c.pthread_cond_broadcast(&q.wake);
        _ = c.pthread_mutex_unlock(&q.lock);
        for (q.threads[0..q.count]) |t| t.join();
        q.* = .{};
    }
    fn serve(q: *Crew) void {
        var seen: u64 = 0;
        _ = c.pthread_mutex_lock(&q.lock);
        while (true) {
            while (!q.quit and (q.work == null or q.turn == seen)) _ = c.pthread_cond_wait(&q.wake, &q.lock);
            if (q.quit) break;
            seen = q.turn;
            const w = q.work.?;
            q.busy += 1;
            _ = c.pthread_mutex_unlock(&q.lock);
            share(w);
            _ = c.pthread_mutex_lock(&q.lock);
            q.busy -= 1;
            if (q.busy == 0) _ = c.pthread_cond_signal(&q.done);
        }
        _ = c.pthread_mutex_unlock(&q.lock);
    }
    fn share(w: *Work) void {
        while (true) {
            const from = w.next.fetchAdd(w.grain, .monotonic);
            if (from >= w.count) return;
            w.run(w.what, from, @min(from + w.grain, w.count));
        }
    }

    /// Ruft `f(what, von, bis)` für lauter Stücke von höchstens `grain`, zusammen 0 .. `count`
    pub fn run(q: *Crew, what: anytype, comptime f: fn (@TypeOf(what), usize, usize) void, count: usize, grain: usize) void {
        if (count <= grain) return if (count != 0) f(what, 0, count);
        if (q.count == 0) q.start();
        const call = struct {
            fn call(x: *anyopaque, from: usize, to: usize) void {
                f(@ptrCast(@alignCast(x)), from, to);
            }
        }.call;
        var w = Work{ .run = call, .what = @ptrCast(@constCast(what)), .count = count, .grain = grain };
        _ = c.pthread_mutex_lock(&q.lock);
        q.work = &w;
        q.turn +%= 1;
        _ = c.pthread_cond_broadcast(&q.wake);
        _ = c.pthread_mutex_unlock(&q.lock);
        share(&w);
        _ = c.pthread_mutex_lock(&q.lock);
        q.work = null; // wer jetzt erst aufwacht, findet nichts mehr
        while (q.busy != 0) _ = c.pthread_cond_wait(&q.done, &q.lock);
        _ = c.pthread_mutex_unlock(&q.lock);
    }

    /// Große Stücke schneller als mit einem Faden
    pub fn copy(q: *Crew, to: []u8, from: []const u8) void {
        const Two = struct {
            to: []u8,
            from: []const u8,
            fn part(t: *const @This(), a: usize, b: usize) void {
                @memcpy(t.to[a..b], t.from[a..b]);
            }
        };
        const two = Two{ .to = to, .from = from };
        q.run(&two, Two.part, from.len, 1 << 19);
    }
};

test "alles genau einmal, oft hintereinander" {
    var q = Crew{};
    defer q.stop();
    var seen: [5000]std.atomic.Value(u32) = @splat(.init(0));
    const f = struct {
        fn f(s: *[5000]std.atomic.Value(u32), a: usize, b: usize) void {
            for (s[a..b]) |*x| _ = x.fetchAdd(1, .monotonic);
        }
    }.f;
    for (0..2000) |_| q.run(&seen, f, seen.len, 37);
    for (&seen) |*x| try std.testing.expectEqual(2000, x.load(.monotonic));
}
