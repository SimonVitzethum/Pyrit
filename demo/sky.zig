//! Klarer Himmel: einfach gestreutes Sonnenlicht in einer Lufthülle (Rayleigh und Mie), nachts mit
//! Mond und Sternen, als oktaedrische Karte. Die Wolken davor malt Pyrit (pyr_set_clouds).

const std = @import("std");
const V3 = @Vector(3, f32);

const earth: f32 = 6360e3;
const air_top: f32 = 6420e3;
const rayleigh = V3{ 5.8e-6, 13.5e-6, 33.1e-6 };
const ozone = V3{ 0.65e-6, 1.88e-6, 0.085e-6 };
const mie: f32 = 9e-6;

fn s3(a: f32) V3 {
    return @splat(a);
}
fn dot(a: V3, b: V3) f32 {
    return @reduce(.Add, a * b);
}
fn exp3(a: V3) V3 {
    return .{ @exp(a[0]), @exp(a[1]), @exp(a[2]) };
}
/// Strecke bis zum Austritt aus einer Kugel um den Erdmittelpunkt
fn exit(p: V3, d: V3, radius: f32) f32 {
    const b = dot(p, d);
    return -b + @sqrt(@max(0, b * b - dot(p, p) + radius * radius));
}

const Depth = struct { r: f32 = 0, m: f32 = 0 };
fn density(h: f32) Depth {
    return .{ .r = @exp(-h / 8000), .m = @exp(-h / 1200) };
}
fn extinction(d: Depth) V3 {
    return exp3(-(rayleigh + ozone) * s3(d.r) - s3(mie * 1.1 * d.m));
}
fn toSun(p: V3, sun: V3) Depth {
    const len = exit(p, sun, air_top) / 8;
    var d = Depth{};
    for (0..8) |i| {
        const q = p + sun * s3((@as(f32, @floatFromInt(i)) + 0.5) * len);
        const x = density(@max(0, @sqrt(dot(q, q)) - earth));
        d.r += x.r * len;
        d.m += x.m * len;
    }
    return d;
}

/// Farbe der Sonne am Boden, wenn sie außerhalb der Luft weiß mit Stärke 1 ist
pub fn sunlight(sun: V3) V3 {
    return extinction(toSun(.{ 0, earth + 60, 0 }, sun));
}

fn atmosphere(dir: V3, sun: V3) V3 {
    const eye = V3{ 0, earth + 60, 0 };
    const total = exit(eye, dir, air_top);
    const c = dot(dir, sun);
    const phase_r = 3.0 / (16.0 * std.math.pi) * (1 + c * c);
    const g: f32 = 0.78;
    const phase_m = 3.0 / (8.0 * std.math.pi) * (1 - g * g) * (1 + c * c) / ((2 + g * g) * std.math.pow(f32, 1 + g * g - 2 * g * c, 1.5));
    var depth = Depth{};
    var sum: V3 = @splat(0);
    var last: f32 = 0;
    for (0..24) |i| {
        const f = (@as(f32, @floatFromInt(i)) + 1) / 24;
        const next = total * f * f;
        const step = next - last;
        const p = eye + dir * s3(last + step * 0.5);
        last = next;
        const x = density(@max(0, @sqrt(dot(p, p)) - earth));
        depth.r += x.r * step;
        depth.m += x.m * step;
        const s = toSun(p, sun);
        const t = extinction(.{ .r = depth.r + s.r, .m = depth.m + s.m });
        sum += t * (rayleigh * s3(phase_r * x.r) + s3(mie * phase_m * x.m)) * s3(step);
        // mehrfach gestreutes Licht, grob: gleichmäßig aus allen Richtungen
        sum += extinction(depth) * rayleigh * s3(x.r * step * 0.022 * @max(0, 0.3 + sun[1])) * V3{ 1, 1, 1 };
    }
    return sum * s3(std.math.pi); // Sonne = Bestrahlungsstärke / pi, wie im Renderer
}

const Job = struct {
    size: usize,
    moon: V3,
    night: f32, // 1: tiefe Nacht mit Sternen und Mond
    low: []const V3, // Luft allein, kleinere Karte
    low_size: usize,
    out: [][4]f32,
    next: std.atomic.Value(usize) = .init(0),

    fn run(j: *Job) void {
        while (true) {
            const row = j.next.fetchAdd(1, .monotonic);
            if (row >= j.size) return;
            for (0..j.size) |x| j.out[row * j.size + x] = j.pixel(x, row);
        }
    }

    fn air(j: *const Job, x: usize, y: usize) V3 {
        const k = @as(f32, @floatFromInt(j.low_size)) / @as(f32, @floatFromInt(j.size));
        const top: f32 = @floatFromInt(j.low_size - 1);
        const u = std.math.clamp((@as(f32, @floatFromInt(x)) + 0.5) * k - 0.5, 0, top);
        const v = std.math.clamp((@as(f32, @floatFromInt(y)) + 0.5) * k - 0.5, 0, top);
        const iu: usize = @intFromFloat(u);
        const iv: usize = @intFromFloat(v);
        const fu = s3(u - @floor(u));
        const fv = s3(v - @floor(v));
        const ju = @min(iu + 1, j.low_size - 1);
        const jv = @min(iv + 1, j.low_size - 1);
        const a = j.low[iv * j.low_size + iu] * (s3(1) - fu) + j.low[iv * j.low_size + ju] * fu;
        const b = j.low[jv * j.low_size + iu] * (s3(1) - fu) + j.low[jv * j.low_size + ju] * fu;
        return a * (s3(1) - fv) + b * fv;
    }

    fn pixel(j: *const Job, x: usize, y: usize) [4]f32 {
        const base = j.air(x, y);
        const d = direction(j.size, x, y);
        if (d[1] < 0.02 or j.night <= 0) return .{ base[0], base[1], base[2], 1 };
        const out = base + stars(x, y, d, j.moon) * s3(j.night * @exp(-0.08 / d[1]));
        return .{ out[0], out[1], out[2], 1 };
    }
};

/// Sterne und die Scheibe des Mondes hinter den Wolken
fn stars(x: usize, y: usize, d: V3, moon: V3) V3 {
    const away = std.math.acos(std.math.clamp(dot(d, moon), -1, 1)) / 0.045;
    if (away < 1.04) {
        // dunkle Ebenen auf der Scheibe, Rand über einen Bildpunkt weich
        const side = V3{ moon[2], 0, -moon[0] } / s3(@sqrt(moon[0] * moon[0] + moon[2] * moon[2] + 1e-9));
        const u = dot(d, side) / 0.045;
        const v = dot(d, V3{ side[1] * moon[2] - side[2] * moon[1], side[2] * moon[0] - side[0] * moon[2], side[0] * moon[1] - side[1] * moon[0] }) / 0.045;
        var shade: f32 = 1;
        for ([_][4]f32{ .{ -0.35, 0.3, 0.33, 0.5 }, .{ 0.2, 0.4, 0.24, 0.45 }, .{ 0.4, 0.05, 0.22, 0.4 }, .{ -0.5, -0.15, 0.28, 0.45 }, .{ -0.05, -0.45, 0.2, 0.3 } }) |m| {
            const q = ((u - m[0]) * (u - m[0]) + (v - m[1]) * (v - m[1])) / (m[2] * m[2]);
            shade -= m[3] * @exp(-q * 1.5);
        }
        return V3{ 0.052, 0.054, 0.058 } * s3(shade * std.math.clamp((1.04 - away) / 0.08, 0, 1));
    }
    const h = std.hash.int(@as(u32, @intCast(x)) ^ std.hash.int(@as(u32, @intCast(y))));
    if (h % 420 != 0) return s3(0);
    const k = @as(f32, @floatFromInt(h >> 12 & 1023)) / 1023;
    const warm = @as(f32, @floatFromInt(h >> 22)) / 1023;
    return V3{ 0.8 + 0.3 * warm, 0.95, 1.15 - 0.3 * warm } * s3(0.006 + 0.07 * k * k * k * k);
}

/// Anteil des Mondlichts am Sonnenlicht, leicht bläulich
const moonlight = V3{ 0.010, 0.013, 0.020 };

pub fn direction(size: usize, x: usize, y: usize) V3 {
    const n: f32 = @floatFromInt(size);
    const a = (@as(f32, @floatFromInt(x)) + 0.5) / n * 2 - 1;
    const b = (@as(f32, @floatFromInt(y)) + 0.5) / n * 2 - 1;
    const up = 1 - @abs(a) - @abs(b);
    const v = if (up < 0) V3{ std.math.copysign(1 - @abs(b), a), up, std.math.copysign(1 - @abs(a), b) } else V3{ a, up, b };
    return v / s3(@sqrt(dot(v, v)));
}

/// Karte mit size x size Punkten; `strength` ist die Stärke der Sonne über der Luft.
pub fn build(gpa: std.mem.Allocator, size: usize, sun: [3]f32, strength: f32, dull: f32) ![][4]f32 {
    const low_size = 256;
    const night = std.math.clamp((-sun[1] - 0.02) / 0.12, 0, 1);
    const moon = -@as(V3, sun);
    const low = try gpa.alloc(V3, low_size * low_size);
    defer gpa.free(low);
    for (low, 0..) |*p, i| {
        var d = direction(low_size, i % low_size, i / low_size);
        d[1] = @max(d[1], 0.012); // unter dem Horizont: Dunst
        const n = d / s3(@sqrt(dot(d, d)));
        p.* = atmosphere(n, sun);
        if (night > 0) p.* += atmosphere(n, moon) * moonlight * s3(night);
        // unter der Wolkendecke verliert auch der Dunst seine Farbe
        p.* += (@as(V3, @splat(dot(p.*, .{ 0.3, 0.5, 0.2 }) * 0.7)) - p.*) * s3(dull * 0.8);
    }
    const out = try gpa.alloc([4]f32, size * size);
    errdefer gpa.free(out);
    var job = Job{ .size = size, .moon = moon, .night = night, .low = low, .low_size = low_size, .out = out };
    var threads: [32]?std.Thread = @splat(null);
    const n = @min(threads.len, std.Thread.getCpuCount() catch 1);
    for (threads[1..n]) |*t| t.* = std.Thread.spawn(.{}, Job.run, .{&job}) catch null;
    job.run();
    for (threads) |t| if (t) |x| x.join();
    for (out) |*p| for (p[0..3]) |*c| {
        c.* *= strength;
    };
    return out;
}
