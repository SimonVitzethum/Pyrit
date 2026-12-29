//! Was jedes Betriebssystem anders macht: Uhr, Sperren, Bibliotheken des Treibers, freier Speicher.

const std = @import("std");
const builtin = @import("builtin");
const c = std.c;
const windows = builtin.os.tag == .windows;

const w = struct {
    const Handle = *anyopaque;
    const Status = extern struct { length: u32 = @sizeOf(Status), load: u32 = 0, total: u64 = 0, free: u64 = 0, commit: u64 = 0, commit_free: u64 = 0, virtual: u64 = 0, virtual_free: u64 = 0, extended: u64 = 0 };
    extern "kernel32" fn QueryPerformanceFrequency(*i64) callconv(.winapi) c_int;
    extern "kernel32" fn QueryPerformanceCounter(*i64) callconv(.winapi) c_int;
    extern "kernel32" fn AcquireSRWLockExclusive(*?*anyopaque) callconv(.winapi) void;
    extern "kernel32" fn ReleaseSRWLockExclusive(*?*anyopaque) callconv(.winapi) void;
    extern "kernel32" fn SleepConditionVariableSRW(*?*anyopaque, *?*anyopaque, u32, u32) callconv(.winapi) c_int;
    extern "kernel32" fn WakeConditionVariable(*?*anyopaque) callconv(.winapi) void;
    extern "kernel32" fn WakeAllConditionVariable(*?*anyopaque) callconv(.winapi) void;
    extern "kernel32" fn LoadLibraryExW([*:0]const u16, ?Handle, u32) callconv(.winapi) ?Handle;
    extern "kernel32" fn GetProcAddress(Handle, [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn Sleep(c_uint) callconv(.winapi) void;
    extern "kernel32" fn FreeLibrary(Handle) callconv(.winapi) c_int;
    extern "kernel32" fn GlobalMemoryStatusEx(*Status) callconv(.winapi) c_int;
    extern "advapi32" fn RegGetValueW(usize, [*:0]const u16, [*:0]const u16, u32, ?*u32, ?*anyopaque, *u32) callconv(.winapi) c_long;
    const local_machine: usize = @bitCast(@as(isize, @as(i32, @bitCast(@as(u32, 0x8000_0002)))));
};

/// Millisekunden einer Uhr, die nie springt
pub fn now() f64 {
    if (windows) {
        var f: i64 = 1;
        var t: i64 = 0;
        _ = w.QueryPerformanceFrequency(&f);
        _ = w.QueryPerformanceCounter(&t);
        return @as(f64, @floatFromInt(t)) * 1e3 / @as(f64, @floatFromInt(f));
    }
    var t: c.timespec = undefined;
    _ = c.clock_gettime(.MONOTONIC, &t);
    return @as(f64, @floatFromInt(t.sec)) * 1e3 + @as(f64, @floatFromInt(t.nsec)) * 1e-6;
}

pub fn sleep(ms: f64) void {
    if (windows) return w.Sleep(@intFromFloat(@max(1, @ceil(ms))));
    const t = c.timespec{ .sec = @intFromFloat(@floor(ms / 1e3)), .nsec = @intFromFloat(@mod(ms, 1e3) * 1e6) };
    _ = c.nanosleep(&t, null);
}

pub const Mutex = struct {
    m: if (windows) ?*anyopaque else c.pthread_mutex_t = if (windows) null else .{},
    pub fn lock(q: *Mutex) void {
        if (windows) w.AcquireSRWLockExclusive(&q.m) else _ = c.pthread_mutex_lock(&q.m);
    }
    pub fn unlock(q: *Mutex) void {
        if (windows) w.ReleaseSRWLockExclusive(&q.m) else _ = c.pthread_mutex_unlock(&q.m);
    }
};
pub const Cond = struct {
    v: if (windows) ?*anyopaque else c.pthread_cond_t = if (windows) null else .{},
    pub fn wait(q: *Cond, m: *Mutex) void {
        _ = if (windows) w.SleepConditionVariableSRW(&q.v, &m.m, 0xffff_ffff, 0) else @backingInt(c.pthread_cond_wait(&q.v, &m.m));
    }
    /// Wartet höchstens etwa `ms` Millisekunden
    pub fn waitFor(q: *Cond, m: *Mutex, ms: f64) void {
        if (windows) {
            _ = w.SleepConditionVariableSRW(&q.v, &m.m, @intFromFloat(@ceil(std.math.clamp(ms, 0, 1e6))), 0);
            return;
        }
        var t: c.timespec = undefined;
        _ = c.clock_gettime(.REALTIME, &t);
        const ns = @as(i64, t.nsec) + @as(i64, @intFromFloat(std.math.clamp(ms, 0, 1e6) * 1e6));
        t.sec += @intCast(@divFloor(ns, 1_000_000_000));
        t.nsec = @intCast(@mod(ns, 1_000_000_000));
        _ = @backingInt(c.pthread_cond_timedwait(&q.v, &m.m, &t));
    }
    pub fn signal(q: *Cond) void {
        if (windows) w.WakeConditionVariable(&q.v) else _ = c.pthread_cond_signal(&q.v);
    }
    pub fn broadcast(q: *Cond) void {
        if (windows) w.WakeAllConditionVariable(&q.v) else _ = c.pthread_cond_broadcast(&q.v);
    }
};

/// Eine Bibliothek des Grafiktreibers
pub const Library = struct {
    lib: if (windows) w.Handle else std.DynLib,

    /// Die erste der `names`, die sich laden lässt
    pub fn open(names: []const [:0]const u8) error{NotFound}!Library {
        for (names) |n| {
            if (windows) {
                if (system32(n) orelse driverStore(n)) |h| return .{ .lib = h };
            } else if (std.DynLib.open(n)) |l| return .{ .lib = l } else |_| {}
        }
        return error.NotFound;
    }
    pub fn lookup(q: *Library, comptime T: type, name: [:0]const u8) ?T {
        if (!windows) return q.lib.lookup(T, name);
        return @ptrCast(@alignCast(w.GetProcAddress(q.lib, name) orelse return null));
    }
    pub fn close(q: *Library) void {
        if (windows) _ = w.FreeLibrary(q.lib) else q.lib.close();
    }

    fn system32(name: []const u8) ?w.Handle {
        var wide: [64:0]u16 = @splat(0);
        _ = std.unicode.utf8ToUtf16Le(wide[0..63], name) catch return null;
        return w.LoadLibraryExW(&wide, null, 0x800); // LOAD_LIBRARY_SEARCH_SYSTEM32
    }
    /// Neuere Treiber legen manches nur neben ihre OpenGL-Bibliothek; wo die liegt, steht bei der Grafikkarte
    fn driverStore(name: []const u8) ?w.Handle {
        const L = std.unicode.utf8ToUtf16LeStringLiteral;
        for (0..32) |i| {
            var text: [128]u8 = undefined;
            const key = std.fmt.bufPrint(&text, "SYSTEM\\CurrentControlSet\\Control\\Class\\{{4d36e968-e325-11ce-bfc1-08002be10318}}\\{d:0>4}", .{i}) catch return null;
            var wide: [128:0]u16 = @splat(0);
            _ = std.unicode.utf8ToUtf16Le(wide[0..127], key) catch return null;
            var path: [1024:0]u16 = @splat(0);
            var size: u32 = 2 * 900;
            if (w.RegGetValueW(w.local_machine, &wide, L("OpenGLDriverName"), 0x2 | 0x4 | 0x20, null, &path, &size) != 0) continue; // SZ, EXPAND_SZ, MULTI_SZ
            const first = std.mem.sliceTo(&path, 0);
            const at = (std.mem.lastIndexOfScalar(u16, first, '\\') orelse continue) + 1;
            const n = std.unicode.utf8ToUtf16Le(path[at..1023], name) catch continue;
            path[at + n] = 0;
            if (w.LoadLibraryExW(&path, null, 0x8)) |h| return h; // LOAD_WITH_ALTERED_SEARCH_PATH
        }
        return null;
    }
};

/// Freier und ganzer Arbeitsspeicher
pub fn memory() ?struct { free: usize, total: usize } {
    if (windows) {
        var s = w.Status{};
        if (w.GlobalMemoryStatusEx(&s) == 0) return null;
        return .{ .free = @min(s.free, s.commit_free), .total = s.total };
    }
    if (builtin.os.tag != .linux) return null;
    var buf: [512]u8 = undefined;
    const fd = c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY });
    if (fd < 0) return null;
    defer _ = c.close(fd);
    const n = c.read(fd, &buf, buf.len);
    if (n <= 0) return null;
    const text = buf[0..@intCast(n)];
    return .{ .free = field(text, "MemAvailable:") orelse return null, .total = field(text, "MemTotal:") orelse return null };
}
fn field(text: []const u8, name: []const u8) ?usize {
    const at = std.mem.indexOf(u8, text, name) orelse return null;
    var it = std.mem.tokenizeAny(u8, text[at + name.len ..], " \n");
    return (std.fmt.parseInt(usize, it.next() orelse return null, 10) catch return null) * 1024;
}
