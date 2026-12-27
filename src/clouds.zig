//! Wolken, die über die Welt ziehen, und was sonst am Himmel geschieht: Regenbogen, Polarlicht, Wetterleuchten.
//!
//! Die Wolken sind ein Körper im Raum. Je Bild rechnet die Karte einen kleinen Teil einer neuen Himmelskarte davon
//! (`cloud`) und des Schattens am Boden (`shade`). `heaven` legt die letzten beiden Karten über den klaren Himmel,
//! jede so verschoben, wie sich Wolken und Auge seither bewegt haben, und blendet von einer zur anderen: nichts springt.

const std = @import("std");
const gpu = @import("gpu.zig");
const cuda = @import("cuda.zig");
const Gpu = gpu.Gpu;

/// drift: so weit sind die Wolken gezogen (x, z); change: wie weit sich ihre Form gewandelt hat
pub const Clouds = extern struct { low: f32, high: f32, size: f32, cover: f32, drift: [2]f64, change: f32, shadow: f32 };

const parts = 128; // auf so viele Bilder verteilt sich eine Karte des Himmels ...
const bands = 4; // je Bild zieht nur ein Teil des Himmels weiter, das sind Bruchteile eines Bildpunkts
const shade_parts = 32; // ... und eine des Schattens
const shade_edge = 512;
const low_size = 64;
const noise_edge = 32;
const period = 256; // nach so vielen Wolken wiederholt sich alles

/// Reihenfolge wie bei den Kernen in pyrit.ptx.S beschrieben
pub const Arguments = extern struct {
    noise: u64 = 0,
    painted: gpu.Ptr = 0,
    before: gpu.Ptr = 0,
    last: gpu.Ptr = 0,
    clear: gpu.Ptr = 0,
    sky: gpu.Ptr = 0,
    sky_low: gpu.Ptr = 0,
    shade: gpu.Ptr = 0,
    size: u32 = 0,
    row: u32 = 0,
    share: f32 = -1,
    time: f32 = 0,
    shift_before: [2]f32 = @splat(0),
    shift_last: [2]f32 = @splat(0),
    low: f32 = 1,
    high: f32 = 2,
    unit: f32 = 1,
    cover: f32 = 0,
    sun: [4]f32 = @splat(0),
    sun_color: [4]f32 = @splat(0),
    zenith: [4]f32 = @splat(0),
    eye: [2]f32 = @splat(0),
    change: f32 = 0,
    fade: f32 = 0,
    rainbow: f32 = 0,
    aurora: f32 = 0,
    flash: f32 = 0,
    texel: f32 = 0,
    flash_at: [4]f32 = @splat(0),
    flash_color: [4]f32 = @splat(0),
    bow: [4]f32 = @splat(0),
    middle: [2]f32 = @splat(0),
    launch: [2]u32 = @splat(0),
};
comptime {
    const at = struct {
        fn f(comptime name: []const u8) usize {
            return @offsetOf(Arguments, name);
        }
    }.f;
    std.debug.assert(@sizeOf(Arguments) == 256 and at("size") == 64 and at("shift_before") == 80 and at("low") == 96 and at("sun") == 112 and at("eye") == 160 and at("rainbow") == 176 and at("flash_at") == 192 and at("middle") == 240);
}
pub const Kernel = enum { cloud, heaven, lower, shade };

const Painted = struct { ptr: gpu.Ptr = 0, at: [2]f64 = @splat(0), valid: bool = false }; // `at`: wo das Auge unter den Wolken stand
const Shadow = struct { ptr: gpu.Ptr = 0, middle: [2]f64 = @splat(0), slope: [2]f32 = @splat(0) };

pub const Heavens = struct {
    clouds: ?Clouds = null,
    rainbow: f32 = 0,
    aurora: f32 = 0,
    arrays: cuda.CUmipmappedArray = null,
    noise: u64 = 0,
    size: u32 = 0, // Kantenlänge der Karten
    maps: [3]Painted = @splat(.{}), // vorletzte, letzte, die entsteht
    part: u32 = 0,
    shadows: [2]Shadow = @splat(.{}), // gültige, die entsteht
    shadow_part: u32 = 0,
    painting: [2]Clouds = undefined, // womit die entstehenden Karten begonnen wurden: Himmel, Schatten
    lit: [3][4]f32 = @splat(@splat(0)), // Sonne, ihre Farbe und die des Himmels, als die Karte begann: innerhalb einer bleibt es dabei, sonst sähe man die Streifen
    shaded: bool = false,
    sky: gpu.Ptr = 0,
    sky_low: gpu.Ptr = 0,
    shown: bool = false, // `sky` ist gerade der Himmel
    ages: u32 = 0,
    flashed: bool = false, // im letzten Bild war ein Blitz

    pub fn deinit(h: *Heavens, g: *Gpu) void {
        h.release(g);
        if (h.noise != 0) _ = g.cu.cuTexObjectDestroy(h.noise);
        if (h.arrays != null) _ = g.cu.cuMipmappedArrayDestroy(h.arrays);
        for (&h.shadows) |*s| g.free(&s.ptr);
        g.free(&h.sky_low);
        h.* = .{};
    }
    fn release(h: *Heavens, g: *Gpu) void {
        for (&h.maps) |*m| {
            g.free(&m.ptr);
            m.valid = false;
        }
        g.free(&h.sky);
        h.size = 0;
    }

    pub fn set(h: *Heavens, c: ?Clouds) void {
        if (h.clouds == null or c == null) {
            for (&h.maps) |*m| m.valid = false;
            h.shaded = false;
        }
        h.clouds = c;
    }

    fn makeNoise(h: *Heavens, g: *Gpu) !void {
        var data: [noise_edge * noise_edge * noise_edge]f32 = undefined;
        var r = std.Random.DefaultPrng.init(11);
        for (&data) |*x| x.* = r.random().float(f32);
        var arrays: cuda.CUmipmappedArray = null;
        try g.check(g.cu.cuMipmappedArrayCreate(&arrays, &.{ .width = noise_edge, .height = noise_edge, .depth = noise_edge, .format = cuda.format_float, .channels = 1 }, 1));
        errdefer _ = g.cu.cuMipmappedArrayDestroy(arrays);
        var level: cuda.CUarray = null;
        try g.check(g.cu.cuMipmappedArrayGetLevel(&level, arrays, 0));
        try g.check(g.cu.cuMemcpy3D_v2(&.{ .src_type = 1, .src_host = &data, .src_pitch = noise_edge * 4, .src_height = noise_edge, .dst_type = 3, .dst_array = level, .width_bytes = noise_edge * 4, .height = noise_edge, .depth = noise_edge }));
        try g.check(g.cu.cuTexObjectCreate(&h.noise, &.{ .array = arrays }, &.{ .flags = cuda.texture_normalized, .anisotropy = 1, .mip_filter = 0, .max_level = 0 }, null));
        h.arrays = arrays;
    }

    fn run(h: *Heavens, g: *Gpu, kernel: Kernel, a: *Arguments, width: u32, height: u32) !void {
        a.noise = h.noise;
        a.launch = .{ width, height };
        try g.heaven(kernel, a);
    }

    /// Trägt auf, was der Himmel für dieses Bild braucht, und stellt `p` darauf ein. `clear` ist der klare Himmel,
    /// `zenith` seine Farbe oben, `fresh`: er ist neu
    pub fn prepare(h: *Heavens, g: *Gpu, p: *gpu.Params, zenith: [3]f32, fresh: bool) !void {
        p.cloud_shade = 0;
        const flash = p.flash_at[3] != 0;
        if (h.clouds == null and h.rainbow <= 0 and h.aurora <= 0 and !flash) {
            h.shown = false;
            return;
        }
        if (h.noise == 0) try h.makeNoise(g);
        const n = p.sky_size;
        if (h.size != n) {
            h.release(g);
            errdefer h.release(g);
            h.sky = try g.allocZero(@as(usize, n) * n * 8);
            for (&h.maps) |*m| m.ptr = try g.alloc(@as(usize, n) * n * 8);
            h.size = n;
            h.shown = false;
        }
        if (h.sky_low == 0) h.sky_low = try g.alloc(low_size * low_size * 8);

        const eye: [3]f32 = p.eye[0..3].*;
        const sun: [3]f32 = p.sun[0..3].*;
        const strong = p.sun_color;
        var a = Arguments{ .clear = p.sky, .sky = h.sky, .size = n, .time = p.time, .sun = .{ sun[0], sun[1], sun[2], 0 }, .sun_color = strong, .zenith = .{ zenith[0], zenith[1], zenith[2], 0 } };
        a.rainbow = if (sun[1] < 0.67) h.rainbow else 0; // steht die Sonne höher, liegt er unter dem Horizont
        a.aurora = h.aurora;
        a.bow = .{ strong[0] * 0.03, strong[1] * 0.03, strong[2] * 0.03, 0 };
        if (flash) {
            const d = [3]f32{ p.flash_at[0] - eye[0], @max(p.flash_at[1] - eye[1], 1), p.flash_at[2] - eye[2] };
            const l = @sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            a.flash = 1;
            a.flash_at = .{ d[0] / l, d[1] / l, d[2] / l, 0 };
            a.flash_color = p.flash_color;
        }
        if (h.clouds) |now| {
            const round = period * @as(f64, now.size);
            const at = [2]f64{ eye[0] - now.drift[0], eye[2] - now.drift[1] };
            try h.paint(g, a, now, at, eye[1]);
            a.low = @max(now.low - eye[1], (now.high - now.low) * 0.2);
            a.high = a.low + now.high - now.low;
            a.before = h.maps[0].ptr;
            a.last = h.maps[1].ptr;
            a.share = @as(f32, @floatFromInt(h.part)) / parts;
            for ([_]*[2]f32{ &a.shift_before, &a.shift_last }, h.maps[0..2]) |s, m| for (s, at, m.at) |*x, b, c| {
                x.* = @floatCast(b - c);
            };
            if (now.shadow > 0) try h.cast(g, a, now, at, round, p);
        }
        const all = !h.shown or fresh or flash or h.flashed;
        h.flashed = flash;
        const band = n / bands;
        a.row = if (all) 0 else h.ages % bands * band;
        try h.run(g, .heaven, &a, n, if (all) n else band);
        // Blitze sind zu kurz für das Streulicht
        if (!h.shown or fresh or (h.ages % 8 == 0 and !flash)) {
            a.sky_low = h.sky_low;
            try h.run(g, .lower, &a, low_size, low_size);
        }
        h.ages +%= 1;
        h.shown = true;
        p.sky = h.sky;
        p.sky_low = h.sky_low;
    }

    fn mod(x: [2]f64, round: f64) [2]f32 {
        return .{ @floatCast(@mod(x[0], round)), @floatCast(@mod(x[1], round)) };
    }

    /// Der nächste Teil der entstehenden Himmelskarte; ohne brauchbare gleich eine ganze
    fn paint(h: *Heavens, g: *Gpu, base: Arguments, now: Clouds, at: [2]f64, up: f32) !void {
        const far = @as(f64, now.low) * 0.5;
        const last = &h.maps[1];
        const other = struct {
            fn f(x: [4]f32, y: [4]f32) bool {
                const l = x[0] + x[1] + x[2];
                const m = y[0] + y[1] + y[2];
                return @max(l, m) > 2 * @min(l, m) + 0.02;
            }
        }.f;
        const whole = !last.valid or other(h.lit[1], base.sun_color) or other(h.lit[2], base.zenith) or @abs(at[0] - last.at[0]) + @abs(at[1] - last.at[1]) > far;
        if (whole) h.part = 0;
        if (h.part == 0) {
            h.painting[0] = now;
            h.maps[2].at = at;
            h.lit = .{ base.sun, base.sun_color, base.zenith };
        }
        const c = &h.painting[0];
        var a = base;
        a.painted = h.maps[2].ptr;
        a.sun, a.sun_color, a.zenith = h.lit;
        a.low = @max(c.low - up, (c.high - c.low) * 0.2);
        a.high = a.low + c.high - c.low;
        a.unit = 1 / c.size;
        a.cover = c.cover;
        a.change = @floatCast(@mod(@as(f64, c.change) + (c.low - a.low) / c.size, period));
        a.fade = 1 / (c.low * 12.3);
        a.eye = mod(h.maps[2].at, period * @as(f64, c.size));
        const rows = (h.size + parts - 1) / parts;
        if (whole) {
            try h.run(g, .cloud, &a, h.size, h.size);
            h.maps[2].valid = true;
            std.mem.swap(Painted, &h.maps[1], &h.maps[2]);
            // auch die davor: es gibt nichts, wovon überzublenden wäre
            a.painted = h.maps[0].ptr;
            h.maps[0].at = h.maps[1].at;
            h.maps[0].valid = true;
            try g.check(g.cu.cuMemcpyDtoDAsync_v2(h.maps[0].ptr, h.maps[1].ptr, @as(usize, h.size) * h.size * 8, g.stream));
            return;
        }
        a.row = h.part * rows;
        if (a.row < h.size) try h.run(g, .cloud, &a, h.size, @min(rows, h.size - a.row));
        h.part += 1;
        if (h.part < parts) return;
        h.part = 0;
        h.maps[2].valid = true;
        const oldest = h.maps[0];
        h.maps[0] = h.maps[1];
        h.maps[1] = h.maps[2];
        h.maps[2] = oldest;
    }

    fn slopes(sun: [4]f32) [2]f32 {
        const y = @max(sun[1], 0.08);
        return .{ sun[0] / y, sun[2] / y };
    }
    /// Der Schatten am Boden, eine Karte unter den Wolken: sie zieht mit ihnen
    fn cast(h: *Heavens, g: *Gpu, base: Arguments, now: Clouds, at: [2]f64, round: f64, p: *gpu.Params) !void {
        for (&h.shadows) |*s| if (s.ptr == 0) {
            s.ptr = try g.alloc(shade_edge * shade_edge * 4);
        };
        const texel = now.size * 21 / shade_edge;
        const slope = slopes(base.sun);
        const s = &h.shadows[1];
        const old = &h.shadows[0];
        const far = @abs(at[0] - old.middle[0]) + @abs(at[1] - old.middle[1]) > texel * shade_edge / 4;
        const whole = !h.shaded or far;
        if (whole) h.shadow_part = 0;
        if (h.shadow_part == 0) {
            h.painting[1] = now;
            s.middle = at;
            s.slope = slope;
        }
        const c = &h.painting[1];
        var a = base;
        a.shade = s.ptr;
        a.low = c.low;
        a.high = c.high;
        a.unit = 1 / c.size;
        a.cover = c.cover;
        a.change = @mod(c.change, period);
        a.sun = .{ s.slope[0], 1, s.slope[1], 0 };
        a.texel = texel;
        a.middle = mod(s.middle, round);
        const rows = shade_edge / shade_parts;
        a.row = if (whole) 0 else h.shadow_part * rows;
        try h.run(g, .shade, &a, shade_edge, if (whole) shade_edge else rows);
        h.shadow_part += 1;
        if (whole or h.shadow_part == shade_parts) {
            h.shadow_part = 0;
            std.mem.swap(Shadow, &h.shadows[0], &h.shadows[1]);
            h.shaded = true;
        }
        const good = &h.shadows[0];
        p.cloud_shade = good.ptr;
        p.cloud_scale = 1 / texel;
        p.cloud_shadow = now.shadow;
        // seither ist die Sonne weiter: was sie jetzt auf Höhe null bescheint, ging in Wolkenhöhe durch eine andere Stelle
        const mid = now.low + (now.high - now.low) * 0.35;
        for (p.cloud_at[0..2], good.middle, now.drift, slope, good.slope) |*x, m, d, new, was| x.* = @floatCast(m + d - (new - was) * mid);
        p.cloud_at[2..4].* = slope;
    }
};
