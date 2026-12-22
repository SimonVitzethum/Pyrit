//! Fenster über reines Wayland: das Bild landet in einem Shared-Memory-Puffer,
//! den der Compositor anzeigt. Die Rückrufe schreiben in den Zustand `W`.

const std = @import("std");
const wl = @import("wayland.zig");

const Win = struct {
    c: wl.Client = undefined,
    display: *wl.Display = undefined,
    compositor: ?*wl.Proxy = null,
    shm: ?*wl.Proxy = null,
    seat: ?*wl.Proxy = null,
    wm_base: ?*wl.Proxy = null,
    surface: ?*wl.Proxy = null,
    xdg_surface: ?*wl.Proxy = null,
    toplevel: ?*wl.Proxy = null,
    pointer: ?*wl.Proxy = null,
    keyboard: ?*wl.Proxy = null,

    // Shared-Memory-Puffer (zwei, abwechselnd)
    pool: ?*wl.Proxy = null,
    bufs: [2]?*wl.Proxy = .{ null, null },
    busy: [2]bool = .{ false, false },
    mem: []align(std.heap.page_size_min) u8 = &.{},
    fd: std.posix.fd_t = -1,
    buf_w: u32 = 0,
    buf_h: u32 = 0,

    frame_cb: ?*wl.Proxy = null,
    frame_done: bool = true,

    width: u32 = 0,
    height: u32 = 0,
    configured: bool = false,
    running: bool = true,

    keys: [256]bool = @splat(false),
    dragging: bool = false,
    mouse: [2]f32 = .{ 0, 0 },
    have_mouse: bool = false,
    dyaw: f32 = 0,
    dpitch: f32 = 0,
    // seit der letzten Abfrage gedrückt; die Anwendung setzt zurück
    esc: bool = false,
    blast: bool = false,
    remove: bool = false,
    place: bool = false,
    toggle_full: bool = false,
    /// `windowed` ist die Fenstergröße vor dem Vollbild. Nach dem Verlassen
    /// schickt der Compositor 0x0 (Größe wählt der Client).
    fullscreen: bool = false,
    windowed: [2]u32 = .{ 0, 0 },

    pub fn marshal(self: *Win, p: *wl.Proxy, op: u32, iface: ?*const wl.Interface, args: anytype) ?*wl.Proxy {
        const ver = self.c.proxy_get_version(p);
        return @call(.auto, self.c.proxy_marshal_flags, .{ p, op, iface, ver, @as(u32, 0) } ++ args);
    }
};

pub var W: Win = .{};

fn fixedToFloat(v: i32) f32 {
    return @as(f32, @floatFromInt(v)) / 256.0;
}

const RegistryListener = extern struct {
    global: *const fn (?*anyopaque, *wl.Proxy, u32, [*:0]const u8, u32) callconv(.c) void,
    global_remove: *const fn (?*anyopaque, *wl.Proxy, u32) callconv(.c) void,
};

fn bindGlobal(reg: *wl.Proxy, name: u32, iface: *const wl.Interface, version: u32) ?*wl.Proxy {
    return W.c.proxy_marshal_flags(reg, wl.registry_bind, iface, version, 0, name, iface.name, version, @as(?*anyopaque, null));
}

fn onGlobal(_: ?*anyopaque, reg: *wl.Proxy, name: u32, iface: [*:0]const u8, version: u32) callconv(.c) void {
    const s = std.mem.span(iface);
    if (std.mem.eql(u8, s, "wl_compositor")) {
        W.compositor = bindGlobal(reg, name, W.c.compositor, @min(version, 4));
    } else if (std.mem.eql(u8, s, "wl_shm")) {
        W.shm = bindGlobal(reg, name, W.c.shm, 1);
    } else if (std.mem.eql(u8, s, "wl_seat")) {
        W.seat = bindGlobal(reg, name, W.c.seat, 1);
        if (W.seat) |sp| _ = W.c.proxy_add_listener(sp, @ptrCast(&seat_listener), null);
    } else if (std.mem.eql(u8, s, "xdg_wm_base")) {
        W.wm_base = bindGlobal(reg, name, &wl.xdg_wm_base_interface, 1);
        if (W.wm_base) |bp| _ = W.c.proxy_add_listener(bp, @ptrCast(&wm_base_listener), null);
    }
}

fn onGlobalRemove(_: ?*anyopaque, _: *wl.Proxy, _: u32) callconv(.c) void {}

var registry_listener = RegistryListener{ .global = onGlobal, .global_remove = onGlobalRemove };

const PingListener = extern struct {
    ping: *const fn (?*anyopaque, *wl.Proxy, u32) callconv(.c) void,
};

fn onPing(_: ?*anyopaque, base: *wl.Proxy, serial: u32) callconv(.c) void {
    _ = W.marshal(base, wl.wm_base_pong, null, .{serial});
}

var wm_base_listener = PingListener{ .ping = onPing };

const XdgSurfaceListener = extern struct {
    configure: *const fn (?*anyopaque, *wl.Proxy, u32) callconv(.c) void,
};

fn onSurfaceConfigure(_: ?*anyopaque, xs: *wl.Proxy, serial: u32) callconv(.c) void {
    _ = W.marshal(xs, wl.xdg_surface_ack_configure, null, .{serial});
    W.configured = true;
}

var xdg_surface_listener = XdgSurfaceListener{ .configure = onSurfaceConfigure };

const ToplevelListener = extern struct {
    configure: *const fn (?*anyopaque, *wl.Proxy, i32, i32, *anyopaque) callconv(.c) void,
    close: *const fn (?*anyopaque, *wl.Proxy) callconv(.c) void,
};

fn onToplevelConfigure(_: ?*anyopaque, _: *wl.Proxy, w: i32, h: i32, _: *anyopaque) callconv(.c) void {
    if (w > 0 and h > 0) {
        W.width = @intCast(w);
        W.height = @intCast(h);
    } else if (!W.fullscreen and W.windowed[0] > 0) {
        W.width = W.windowed[0];
        W.height = W.windowed[1];
    }
}

/// Vollbild an/aus (xdg_toplevel; der Compositor wählt den Bildschirm)
pub fn setFullscreen(on: bool) void {
    if (on == W.fullscreen) return;
    if (on) {
        W.windowed = .{ W.width, W.height };
        _ = W.marshal(W.toplevel.?, wl.toplevel_set_fullscreen, null, .{@as(?*anyopaque, null)});
    } else {
        _ = W.marshal(W.toplevel.?, wl.toplevel_unset_fullscreen, null, .{});
    }
    W.fullscreen = on;
    _ = W.marshal(W.surface.?, wl.surface_commit, null, .{});
}

fn onToplevelClose(_: ?*anyopaque, _: *wl.Proxy) callconv(.c) void {
    W.running = false;
}

var toplevel_listener = ToplevelListener{ .configure = onToplevelConfigure, .close = onToplevelClose };

const BufferListener = extern struct {
    release: *const fn (?*anyopaque, *wl.Proxy) callconv(.c) void,
};

fn onBufferRelease(_: ?*anyopaque, buf: *wl.Proxy) callconv(.c) void {
    for (W.bufs, 0..) |b, k| if (b == buf) {
        W.busy[k] = false;
    };
}

var buffer_listener = BufferListener{ .release = onBufferRelease };

const CallbackListener = extern struct {
    done: *const fn (?*anyopaque, *wl.Proxy, u32) callconv(.c) void,
};

fn onFrameDone(_: ?*anyopaque, cb: *wl.Proxy, _: u32) callconv(.c) void {
    W.c.proxy_destroy(cb);
    if (W.frame_cb == cb) W.frame_cb = null;
    W.frame_done = true;
}

var callback_listener = CallbackListener{ .done = onFrameDone };

const SeatListener = extern struct {
    capabilities: *const fn (?*anyopaque, *wl.Proxy, u32) callconv(.c) void,
    name: *const fn (?*anyopaque, *wl.Proxy, [*:0]const u8) callconv(.c) void,
};

fn onSeatCaps(_: ?*anyopaque, seat: *wl.Proxy, caps: u32) callconv(.c) void {
    if (caps & 1 != 0 and W.pointer == null) {
        W.pointer = W.marshal(seat, wl.seat_get_pointer, W.c.pointer, .{@as(?*anyopaque, null)});
        if (W.pointer) |p| _ = W.c.proxy_add_listener(p, @ptrCast(&pointer_listener), null);
    }
    if (caps & 2 != 0 and W.keyboard == null) {
        W.keyboard = W.marshal(seat, wl.seat_get_keyboard, W.c.keyboard, .{@as(?*anyopaque, null)});
        if (W.keyboard) |k| _ = W.c.proxy_add_listener(k, @ptrCast(&keyboard_listener), null);
    }
}

fn onSeatName(_: ?*anyopaque, _: *wl.Proxy, _: [*:0]const u8) callconv(.c) void {}

var seat_listener = SeatListener{ .capabilities = onSeatCaps, .name = onSeatName };

const KeyboardListener = extern struct {
    keymap: *const fn (?*anyopaque, *wl.Proxy, u32, i32, u32) callconv(.c) void,
    enter: *const fn (?*anyopaque, *wl.Proxy, u32, *wl.Proxy, *anyopaque) callconv(.c) void,
    leave: *const fn (?*anyopaque, *wl.Proxy, u32, *wl.Proxy) callconv(.c) void,
    key: *const fn (?*anyopaque, *wl.Proxy, u32, u32, u32, u32) callconv(.c) void,
    modifiers: *const fn (?*anyopaque, *wl.Proxy, u32, u32, u32, u32, u32) callconv(.c) void,
};

fn onKeymap(_: ?*anyopaque, _: *wl.Proxy, _: u32, fd: i32, _: u32) callconv(.c) void {
    // Wir werten evdev-Codes direkt aus, die Tabelle brauchen wir nicht.
    if (fd >= 0) _ = std.c.close(fd);
}

fn onKbdEnter(_: ?*anyopaque, _: *wl.Proxy, _: u32, _: *wl.Proxy, _: *anyopaque) callconv(.c) void {}

fn onKbdLeave(_: ?*anyopaque, _: *wl.Proxy, _: u32, _: *wl.Proxy) callconv(.c) void {
    W.keys = @splat(false);
}

fn onKey(_: ?*anyopaque, _: *wl.Proxy, _: u32, _: u32, key: u32, state: u32) callconv(.c) void {
    const down = state == 1;
    if (key < W.keys.len) W.keys[key] = down;
    if (!down) return;
    switch (key) {
        wl.key_esc => W.esc = true,
        wl.key_x => W.blast = true,
        wl.key_f11 => W.toggle_full = true,
        else => {},
    }
}

fn onModifiers(_: ?*anyopaque, _: *wl.Proxy, _: u32, _: u32, _: u32, _: u32, _: u32) callconv(.c) void {}

var keyboard_listener = KeyboardListener{
    .keymap = onKeymap,
    .enter = onKbdEnter,
    .leave = onKbdLeave,
    .key = onKey,
    .modifiers = onModifiers,
};

const PointerListener = extern struct {
    enter: *const fn (?*anyopaque, *wl.Proxy, u32, *wl.Proxy, i32, i32) callconv(.c) void,
    leave: *const fn (?*anyopaque, *wl.Proxy, u32, *wl.Proxy) callconv(.c) void,
    motion: *const fn (?*anyopaque, *wl.Proxy, u32, i32, i32) callconv(.c) void,
    button: *const fn (?*anyopaque, *wl.Proxy, u32, u32, u32, u32) callconv(.c) void,
    axis: *const fn (?*anyopaque, *wl.Proxy, u32, u32, i32) callconv(.c) void,
};

fn pointerAt(x: i32, y: i32) void {
    const px = fixedToFloat(x);
    const py = fixedToFloat(y);
    if (W.dragging and W.have_mouse) {
        W.dyaw += px - W.mouse[0];
        W.dpitch += py - W.mouse[1];
    }
    W.mouse = .{ px, py };
    W.have_mouse = true;
}

fn onPtrEnter(_: ?*anyopaque, _: *wl.Proxy, _: u32, _: *wl.Proxy, x: i32, y: i32) callconv(.c) void {
    W.mouse = .{ fixedToFloat(x), fixedToFloat(y) };
    W.have_mouse = true;
}

fn onPtrLeave(_: ?*anyopaque, _: *wl.Proxy, _: u32, _: *wl.Proxy) callconv(.c) void {
    W.have_mouse = false;
    W.dragging = false;
}

fn onPtrMotion(_: ?*anyopaque, _: *wl.Proxy, _: u32, x: i32, y: i32) callconv(.c) void {
    pointerAt(x, y);
}

fn onPtrButton(_: ?*anyopaque, _: *wl.Proxy, _: u32, _: u32, button: u32, state: u32) callconv(.c) void {
    if (button == wl.btn_left) W.dragging = state == 1;
    if (button == wl.btn_right and state == 1) W.remove = true;
    if (button == wl.btn_middle and state == 1) W.place = true;
}

fn onPtrAxis(_: ?*anyopaque, _: *wl.Proxy, _: u32, _: u32, _: i32) callconv(.c) void {}

var pointer_listener = PointerListener{
    .enter = onPtrEnter,
    .leave = onPtrLeave,
    .motion = onPtrMotion,
    .button = onPtrButton,
    .axis = onPtrAxis,
};

pub fn openWindow(title: [*:0]const u8, w: u32, h: u32) !void {
    W.c = try wl.Client.load();
    wl.initXdg(&W.c);
    W.display = W.c.display_connect(null) orelse return error.NoWaylandDisplay;
    W.width = w;
    W.height = h;

    const reg = W.c.proxy_marshal_flags(@ptrCast(W.display), wl.display_get_registry, W.c.registry, 1, 0, @as(?*anyopaque, null)) orelse return error.NoRegistry;
    _ = W.c.proxy_add_listener(reg, @ptrCast(&registry_listener), null);
    _ = W.c.display_roundtrip(W.display); // Globals
    _ = W.c.display_roundtrip(W.display); // Seat-Fähigkeiten

    const comp = W.compositor orelse return error.NoCompositor;
    const base = W.wm_base orelse return error.NoXdgShell;
    _ = W.shm orelse return error.NoShm;

    W.surface = W.marshal(comp, wl.compositor_create_surface, W.c.surface, .{@as(?*anyopaque, null)}) orelse return error.NoSurface;
    W.xdg_surface = W.marshal(base, wl.wm_base_get_xdg_surface, &wl.xdg_surface_interface, .{ @as(?*anyopaque, null), W.surface.? }) orelse return error.NoSurface;
    _ = W.c.proxy_add_listener(W.xdg_surface.?, @ptrCast(&xdg_surface_listener), null);
    W.toplevel = W.marshal(W.xdg_surface.?, wl.xdg_surface_get_toplevel, &wl.xdg_toplevel_interface, .{@as(?*anyopaque, null)}) orelse return error.NoSurface;
    _ = W.c.proxy_add_listener(W.toplevel.?, @ptrCast(&toplevel_listener), null);
    _ = W.marshal(W.toplevel.?, wl.toplevel_set_title, null, .{title});
    _ = W.marshal(W.toplevel.?, wl.toplevel_set_app_id, null, .{@as([*:0]const u8, "dev.velve.pyrit")});
    _ = W.marshal(W.surface.?, wl.surface_commit, null, .{});

    while (!W.configured and W.running) {
        if (W.c.display_dispatch(W.display) < 0) return error.WaylandLost;
    }
}

/// Legt Pool und zwei Puffer in der gewünschten Größe an.
pub fn resizeBuffers(w: u32, h: u32) !void {
    if (W.buf_w == w and W.buf_h == h) return;
    for (&W.bufs) |*b| if (b.*) |p| {
        W.c.proxy_destroy(p);
        b.* = null;
    };
    if (W.pool) |p| {
        W.c.proxy_destroy(p);
        W.pool = null;
    }
    if (W.mem.len != 0) {
        std.posix.munmap(W.mem);
        W.mem = &.{};
    }
    if (W.fd >= 0) {
        _ = std.c.close(W.fd);
        W.fd = -1;
    }

    const stride = w * 4;
    const size: usize = @as(usize, stride) * h * 2;
    W.fd = try std.posix.memfd_create("pyrit-view", 0);
    if (std.c.ftruncate(W.fd, @intCast(size)) != 0) return error.ShmResize;
    W.mem = try std.posix.mmap(null, size, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, W.fd, 0);

    W.pool = W.marshal(W.shm.?, wl.shm_create_pool, W.c.shm_pool, .{ @as(?*anyopaque, null), W.fd, @as(i32, @intCast(size)) }) orelse return error.NoShmPool;
    for (&W.bufs, 0..) |*b, k| {
        const off: i32 = @intCast(@as(usize, stride) * h * k);
        b.* = W.marshal(W.pool.?, wl.shm_pool_create_buffer, W.c.buffer, .{
            @as(?*anyopaque, null),     off,
            @as(i32, @intCast(w)),      @as(i32, @intCast(h)),
            @as(i32, @intCast(stride)), wl.shm_format_xrgb8888,
        }) orelse return error.NoShmBuffer;
        _ = W.c.proxy_add_listener(b.*.?, @ptrCast(&buffer_listener), null);
        W.busy[k] = false;
    }
    W.buf_w = w;
    W.buf_h = h;
}

/// Liefert den Index eines freien Puffers (wartet notfalls auf release).
pub fn acquireBuffer() !usize {
    var guard: u32 = 0;
    while (true) {
        for (W.busy, 0..) |b, k| if (!b) return k;
        if (W.c.display_dispatch(W.display) < 0) return error.WaylandLost;
        guard += 1;
        if (guard > 1000) return 0;
    }
}

pub fn present(index: usize, vsync: bool) void {
    const surf = W.surface.?;
    _ = W.marshal(surf, wl.surface_attach, null, .{ W.bufs[index].?, @as(i32, 0), @as(i32, 0) });
    _ = W.marshal(surf, wl.surface_damage_buffer, null, .{
        @as(i32, 0),                 @as(i32, 0),
        @as(i32, @intCast(W.buf_w)), @as(i32, @intCast(W.buf_h)),
    });
    if (vsync) {
        W.frame_done = false;
        W.frame_cb = W.marshal(surf, wl.surface_frame, W.c.callback, .{@as(?*anyopaque, null)});
        if (W.frame_cb) |cb| _ = W.c.proxy_add_listener(cb, @ptrCast(&callback_listener), null);
    }
    _ = W.marshal(surf, wl.surface_commit, null, .{});
    W.busy[index] = true;
    _ = W.c.display_flush(W.display);
}
