//! Bildpuffer und Ablauf eines Frames.
//!
//! render   verfolgt Pfade und mischt mit dem reprojizierten Vorgängerbild
//! filter   glättet das Licht mit wachsender Schrittweite; der letzte Durchlauf setzt
//!          das Bild zusammen, das Ergebnis des ersten ist die Historie des nächsten
//! resolve  zeitliche Kantenglättung
//! shrink, blur  Schein um Helles, nur auf Wunsch
//! meter    misst die Helligkeit, wenn sich die Belichtung anpassen soll
//! finish   Schärfe, Belichtung, Tonwertkurve

const std = @import("std");
const gpu = @import("gpu.zig");
const noise = @import("noise.zig");
const texture = @import("texture.zig");
const dustm = @import("dust.zig");
const caustic = @import("caustic.zig");
const clouds = @import("clouds.zig");
const World = @import("world.zig").World;
const Gpu = gpu.Gpu;

pub const Camera = extern struct { eye: [3]f32, forward: [3]f32, up: [3]f32, fov_y: f32 };
pub const Settings = extern struct { bounces: u32 = 2, light_samples: u32 = 4, history: u32 = 48, filter_passes: u32 = 2, flags: u32 = 0, exposure: f32 = 1, glow: f32 = 0, adapt: f32 = 0, time: f32 = 0, budget_ms: f32 = 0, reach: f32 = 0 };
pub const RenderStats = extern struct { trace_ms: f32 = 0, filter_ms: f32 = 0 };
pub const no_restir = 1;
pub const reset = 2;
pub const no_aa = 4;
pub const overlap = 8;

/// Was ein Material über seine Farbe hinaus tut, wie der Kernel es liest
pub const Trait = extern struct { through: f32 = 0, depth: f32 = 0, film: f32 = 0, stain: [4]u8 = @splat(64) };
/// Einträge im Lichtcache, je 16 Byte
const cache_entries = 1 << 21;
/// Kantenlänge der groben Umgebung für Streulicht
pub const low_size = 64;
/// So viele Bilder lang gilt nach einer Änderung noch: schnell umlernen
pub const settle_frames = 16;

const V3 = @Vector(3, f32);
fn dot(a: V3, b: V3) f32 {
    return @reduce(.Add, a * b);
}
fn cross(a: V3, b: V3) V3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
fn vec4(a: V3) [4]f32 {
    return .{ a[0], a[1], a[2], 0 };
}

pub const Renderer = struct {
    g: *Gpu,
    hurry: bool = false,
    full: [2]u32 = .{ 0, 0 }, // Größe des fertigen Bildes; gerechnet wird mit `params.width` x `params.height`
    scale: f32 = 1,
    took: f32 = 0, // Zeichenzeit des letzten Bildes in ms
    params: gpu.Params = .{}, // Kamera des letzten Bildes und feste Werte
    palette: gpu.Ptr = 0, // 4096 Farben, dahinter 4096 texture.Set, dahinter 4096 Trait
    guide: [3]gpu.Ptr = @splat(0), // der dritte erst, wenn sich Bilder überlappen
    guide_at: u32 = 0,
    reservoir: [2]gpu.Ptr = .{ 0, 0 },
    light: [4]gpu.Ptr = .{ 0, 0, 0, 0 }, // [2], [3]: Historie
    shade: [4]gpu.Ptr = .{ 0, 0, 0, 0 }, // Sicht auf die Sonne; [0], [1]: Historie
    image: gpu.Ptr = 0,
    images: [2]gpu.Ptr = @splat(0), // abwechselnd: das letzte darf noch jemand lesen, während das nächste entsteht
    accumulation: gpu.Ptr = 0,
    bounce: gpu.Ptr = 0,
    hdr: gpu.Ptr = 0,
    mover_pixels: gpu.Ptr = 0,
    resolved: [2]gpu.Ptr = .{ 0, 0 },
    glow: [2]gpu.Ptr = .{ 0, 0 },
    meter: gpu.Ptr = 0,
    noise: gpu.Ptr = 0,
    cache: gpu.Ptr = 0,
    sky: gpu.Ptr = 0,
    sky_low: gpu.Ptr = 0,
    dust: dustm.Dust = .{},
    lenses: caustic.Caustics = .{},
    heavens: clouds.Heavens = .{},
    zenith: [3]f32 = @splat(0), // Farbe des klaren Himmels oben
    sky_fresh: bool = true,
    traits: bool = false, // es gibt Materialien mit Eigenheiten
    open: f32 = -1, // wie viel Himmel über dem Wasser steht, in dem das Auge ist
    flashed: u32 = 0, // so viele Bilder ist ein Blitz noch nicht her
    settle: u32 = 0, // so viele Bilder lang lernt der Lichtcache noch schnell um
    fresh: bool = true, // keine brauchbare Historie
    origin: [2]i64 = .{ 0, 0 }, // so weit ist der Nullpunkt der Szene gerückt, x und z
    scene_changed: bool = false,
    lights_changed: bool = false,

    pub fn init(g: *Gpu, width: u32, height: u32) !Renderer {
        var r = Renderer{ .g = g };
        errdefer r.deinit();
        r.palette = try g.allocZero(4096 * (16 + @sizeOf(texture.Set) + @sizeOf(Trait)));
        const air = [4]f32{ 0.35, 0.33, 0.30, -3 };
        try g.write(r.palette, std.mem.asBytes(&air));
        var blue: [noise.size * noise.size][2]f32 = undefined;
        noise.blue(&blue);
        r.noise = try g.alloc(@sizeOf(@TypeOf(blue)));
        try g.write(r.noise, std.mem.sliceAsBytes(&blue));
        r.meter = try g.allocZero(4);
        r.cache = try g.allocZero(cache_entries * 16);
        var plain: [low_size * low_size][4]f32 = undefined; // schlichter Himmel, bis einer gesetzt wird
        for (&plain, 0..) |*p, i| {
            const y = @max(0, octahedral(low_size, i)[1]);
            p.* = .{ 0.8 - 0.55 * @sqrt(y), 0.82 - 0.37 * @sqrt(y), 0.98 - 0.02 * @sqrt(y), 1 };
        }
        var ready: [2 * low_size * low_size][4]f16 = undefined;
        packSky(low_size, &plain, &ready);
        try r.setSky(low_size, &ready);
        try r.resize(width, height);
        return r;
    }

    pub fn deinit(r: *Renderer) void {
        r.freeImages();
        r.dust.deinit(r.g);
        r.lenses.deinit(r.g);
        r.heavens.deinit(r.g);
        for ([_]*gpu.Ptr{ &r.palette, &r.noise, &r.meter, &r.cache, &r.sky, &r.sky_low }) |p| r.g.free(p);
    }

    fn freeImages(r: *Renderer) void {
        for (&r.guide) |*p| r.g.free(p);
        for (&r.reservoir) |*p| r.g.free(p);
        for (&r.light) |*p| r.g.free(p);
        for (&r.shade) |*p| r.g.free(p);
        for (&r.resolved) |*p| r.g.free(p);
        for (&r.glow) |*p| r.g.free(p);
        r.g.free(&r.bounce);
        r.g.free(&r.mover_pixels);
        r.g.free(&r.hdr);
        for (&r.images) |*p| r.g.free(p);
        r.image = 0;
        r.g.free(&r.accumulation);
        r.params.width = 0;
        r.params.height = 0;
    }

    pub fn resize(r: *Renderer, width: u32, height: u32) !void {
        r.freeImages();
        errdefer r.freeImages();
        const m = @as(usize, width) * height;
        const small = [2]u32{ shrunk(width, r.scale), shrunk(height, r.scale) };
        const n = @as(usize, small[0]) * small[1];
        for (r.guide[0..2]) |*p| p.* = try r.g.allocZero(n * 16);
        for (&r.reservoir) |*p| p.* = try r.g.allocZero(n * 8);
        for (&r.light) |*p| p.* = try r.g.allocZero(n * 8);
        r.bounce = try r.g.allocZero(n * 40 + 16);
        for (&r.shade) |*p| p.* = try r.g.allocZero(n * 8);
        for (&r.resolved) |*p| p.* = try r.g.allocZero(m * 8);
        r.params.glow_width = (width + 7) / 8;
        r.params.glow_height = (height + 7) / 8;
        for (&r.glow) |*p| p.* = try r.g.allocZero(@as(usize, r.params.glow_width) * r.params.glow_height * 8);
        r.mover_pixels = try r.g.allocZero((n + 3) * 44); // drei Sätze, dann zweimal die Orte; die liegen auf 16 Byte
        r.hdr = try r.g.allocZero(m * 8);
        for (&r.images) |*p| p.* = try r.g.allocZero(m * 4);
        r.image = r.images[0];
        r.params.width = small[0];
        r.params.height = small[1];
        r.full = .{ width, height };
        r.fresh = true;
    }
    fn shrunk(x: u32, scale: f32) u32 {
        return std.math.clamp(@as(u32, @intFromFloat(@round(@as(f32, @floatFromInt(x)) * scale))), 1, x);
    }

    /// Umgebung als oktaedrische Karte, oben in der Mitte; Alpha = Anteil der
    /// Sonnenscheibe, der durchkommt. Streulicht liest eine gemittelte Fassung.
    /// Fertig umgerechnete Umgebung: erst die kleine Fassung, dann die ganze
    pub fn skyBytes(size: u32) usize {
        return (low_size * low_size + @as(usize, size) * size) * @sizeOf([4]f16);
    }
    /// Reine Rechenarbeit, in jedem Faden erlaubt
    pub fn packSky(size: u32, map: []const [4]f32, out: []align(1) [4]f16) void {
        const k = size / low_size;
        for (out[0 .. low_size * low_size], 0..) |*p, i| {
            var sum: @Vector(4, f32) = @splat(0);
            for (0..k) |y| for (map[(i / low_size * k + y) * size + i % low_size * k ..][0..k]) |x| {
                sum += x;
            };
            p.* = toHalf(sum / @as(@Vector(4, f32), @splat(@floatFromInt(k * k))));
        }
        for (out[low_size * low_size ..][0..map.len], map) |*q, x| q.* = toHalf(x);
    }
    pub fn setSky(r: *Renderer, size: u32, ready: []align(1) const [4]f16) !void {
        const low = ready[0 .. low_size * low_size];
        const map = ready[low.len..];
        if (r.sky_low == 0) r.sky_low = try r.g.alloc(low.len * 8);
        // Bei gleicher Größe dient der vorige Himmel wieder: anlegen und freigeben hielte das Bild auf
        if (r.sky == 0 or r.params.sky_size != size) {
            const full = try r.g.alloc(map.len * 8);
            r.g.free(&r.sky);
            r.sky = full;
        }
        try r.g.write(r.sky, std.mem.sliceAsBytes(map));
        try r.g.write(r.sky_low, std.mem.sliceAsBytes(low));
        r.params.sky_size = size;
        r.sky_fresh = true;
        const top = low_size / 2 * low_size + low_size / 2;
        for (&r.zenith, 0..) |*z, i| z.* = (@as(f32, low[top][i]) + low[top - 1][i] + low[top - low_size][i] + low[top - low_size - 1][i]) / 4;
        r.scene_changed = true;
    }

    fn toHalf(v: @Vector(4, f32)) [4]f16 {
        return @as(@Vector(4, f16), @floatCast(@min(v, @as(@Vector(4, f32), @splat(60000)))));
    }

    /// Richtung zum Bildpunkt i einer oktaedrischen Karte
    fn octahedral(size: u32, i: usize) [3]f32 {
        const n: f32 = @floatFromInt(size);
        const a = (@as(f32, @floatFromInt(i % size)) + 0.5) / n * 2 - 1;
        const b = (@as(f32, @floatFromInt(i / size)) + 0.5) / n * 2 - 1;
        const y = 1 - @abs(a) - @abs(b);
        const x = if (y < 0) std.math.copysign(1 - @abs(b), a) else a;
        const z = if (y < 0) std.math.copysign(1 - @abs(a), b) else b;
        const l = @sqrt(x * x + y * y + z * z);
        return .{ x / l, y / l, z / l };
    }

    /// Der Nullpunkt der Szene ist um `by` weitergerückt (`World.moveOrigin`)
    pub fn moveOrigin(r: *Renderer, by: [3]i32) void {
        const p = &r.params;
        for (0..3) |a| p.eye[a] -= @floatFromInt(by[a]);
        r.origin[0] += by[0];
        r.origin[1] += by[2];
        p.moved = 0;
        for (r.origin, &p.wave, 0..) |o, *x, k| {
            p.moved |= @as(u32, @as(u16, @bitCast(@as(i16, @truncate(@divFloor(o, @import("world.zig").origin_step)))))) << @intCast(16 * k);
            x.* = @floatCast(@mod(@as(f64, @floatFromInt(o)), 200 * std.math.pi));
        }
    }
    fn setCamera(r: *Renderer, c: *const Camera) !void {
        const p = &r.params;
        const f: V3 = c.forward;
        const right = cross(f, c.up);
        const lf = dot(f, f);
        const lr = dot(right, right);
        if (!(lf > 0 and lr > 0 and c.fov_y > 0 and c.fov_y < 3.1) or !std.math.isFinite(lf + lr + c.eye[0] + c.eye[1] + c.eye[2])) {
            gpu.setMessage("ungültige Kamera", .{});
            return error.Invalid;
        }
        const w = f / @as(V3, @splat(@sqrt(lf)));
        const u = right / @as(V3, @splat(@sqrt(lr)));
        const v = cross(u, w);
        const h = @tan(c.fov_y / 2);
        const a = h * @as(f32, @floatFromInt(p.width)) / @as(f32, @floatFromInt(p.height));
        // Vorgänger in der Form, die der Shader zum Zurückrechnen braucht (U / |U|^2)
        p.prev_eye = p.eye;
        p.prev_w = p.w;
        inline for (.{ .{ "prev_u", "u" }, .{ "prev_v", "v" } }) |x| {
            const q: V3 = @field(p, x[1])[0..3].*;
            @field(p, x[0]) = vec4(q / @as(V3, @splat(@max(dot(q, q), 1e-20))));
        }
        p.eye = vec4(c.eye);
        p.w = vec4(w);
        p.u = vec4(u * @as(V3, @splat(a)));
        p.v = vec4(v * @as(V3, @splat(h)));
    }

    fn prepare(r: *Renderer, world: *const World, c: *const Camera, s: *const Settings) !gpu.Params {
        if (s.bounces > 16 or s.light_samples < 1 or s.light_samples > 64 or s.history < 1 or s.history > 1024 or s.filter_passes < 2 or s.filter_passes > 6 or !std.math.isFinite(s.exposure + s.glow + s.adapt + s.time + s.budget_ms + s.reach) or s.budget_ms < 0 or s.reach < 0) {
            gpu.setMessage("Einstellungen außerhalb der erlaubten Bereiche", .{});
            return error.Invalid;
        }
        if (r.params.width == 0) {
            gpu.setMessage("keine Bildpuffer (letztes pyr_resize fehlgeschlagen)", .{});
            return error.Invalid;
        }
        try r.setCamera(c);
        const p = &r.params;
        p.frame +%= 1;
        p.other_width = r.full[0];
        p.other_height = r.full[1];
        p.scene = if (world.movers.accel_handle != 0) world.movers.accel_handle else world.scene.handle;
        p.attributes = world.attributes_gpu.ptr;
        p.dag = world.dag_gpu.ptr;
        p.root = world.root;
        p.nodes = world.nodes_gpu.ptr;
        if (world.field) |*f| {
            p.field_records = f.records_gpu.ptr;
            p.field_masks = f.masks_gpu.ptr;
            p.field_refs = f.refs_gpu.ptr;
            p.field_lists = f.lists_gpu.ptr;
            p.field_kinds = f.kinds_gpu;
            p.field_shapes = f.shapes_gpu;
        }
        // Größe eines Pixels je Abstand
        p.eye[3] = 2 * @tan(c.fov_y / 2) / @as(f32, @floatFromInt(p.height));
        p.u[3] = world.near_box[0][0];
        p.v[3] = world.near_box[0][1];
        p.w[3] = world.near_box[1][0];
        p.sun[3] = world.near_box[1][1];
        p.movers = world.movers.accel_handle;
        p.mover_base = world.movers.base;
        p.mover_motion = world.movers.sets[world.movers.set].motion.ptr;
        p.mover_pixels = r.mover_pixels;
        p.instances = if (world.movers.accel_handle != 0) world.movers.sets[world.movers.set].instances.ptr else world.instances_gpu.ptr;
        p.lights = world.lights_gpu.ptr;
        p.light_count = world.light_count;
        p.light_grid = world.grid_gpu.ptr;
        p.grid = world.grid_size;
        p.palette = r.palette;
        p.smooth = world.smooth_gpu.ptr;
        p.noise = r.noise;
        p.cache = r.cache;
        p.cache_mask = cache_entries - 1;
        p.sky = r.sky;
        p.sky_low = r.sky_low;
        p.sky_low_size = low_size;
        p.hdr = r.hdr;
        p.exposure = s.exposure;
        p.glow = s.glow;
        p.adapt = s.adapt;
        p.reach = if (s.reach > 0) @min(s.reach, 1e6) else 1e6;
        p.meter = r.meter;
        p.time = s.time;
        // jedes Bild blickt durch eine andere Stelle des Pixels
        // Je weniger Pixel gerechnet werden, desto mehr Stellen: jeder des fertigen Bildes soll drankommen
        const i = p.frame % @as(u32, @intFromFloat(@round(16 / (r.scale * r.scale)))) + 1;
        p.jitter = if (s.flags & no_aa != 0) .{ 0, 0 } else .{ halton(i, 2) - 0.5, halton(i, 3) - 0.5 };
        p.bounces = s.bounces;
        p.light_samples = s.light_samples;
        const k = p.frame & 1;
        p.guide_prev = r.guide[r.guide_at];
        r.guide_at = (r.guide_at + 1) % @as(u32, if (r.guide[2] != 0) 3 else 2);
        p.guide = r.guide[r.guide_at];
        p.reservoir = r.reservoir[k];
        p.reservoir_prev = r.reservoir[k ^ 1];
        p.history = r.light[2 + (k ^ 1)];
        p.light = r.light[0];
        p.shade = r.shade[k];
        p.shade_other = r.shade[k ^ 1];
        r.image = r.images[p.frame & 1];
        p.image = r.image;
        p.accumulation = r.accumulation;
        p.bounce = r.bounce;
        return p.*;
    }

    fn halton(index: u32, base: u32) f32 {
        var f: f32 = 1;
        var x: f32 = 0;
        var i = index;
        while (i != 0) : (i /= base) {
            f /= @floatFromInt(base);
            x += f * @as(f32, @floatFromInt(i % base));
        }
        return x;
    }

    /// Zwei Achsen quer zur Sonne
    fn sunAxes(p: *gpu.Params) void {
        const s: V3 = p.sun[0..3].*;
        const a = if (@abs(s[1]) < 0.9) V3{ s[2], 0, -s[0] } else V3{ 0, -s[2], s[1] };
        p.sun_a = vec4(a / @as(V3, @splat(@sqrt(dot(a, a)))));
        p.sun_b = vec4(cross(s, p.sun_a[0..3].*));
    }

    /// Trägt ein Bild auf; `finish` wartet darauf.
    pub fn begin(r: *Renderer, world: *const World, c: *const Camera, s: *const Settings) !void {
        _ = try r.finish();
        // Dauert es zu lange, holt sich nur noch ein Viertel der Pixel je Bild neues Licht statt der Hälfte
        r.hurry = r.g.rivals.count == 0 and s.budget_ms > 0 and r.took > s.budget_ms * @as(f32, if (r.hurry) 0.8 else 1);
        const over = s.flags & overlap != 0 and s.filter_passes == 2;
        if (over and r.guide[2] == 0 and r.params.width != 0) r.guide[2] = try r.g.allocZero(@as(usize, r.params.width) * r.params.height * 16);
        var p = try r.prepare(world, c, s);
        // Nach Änderungen gilt altes Licht nur noch wenig, alte Lichtauswahl gar nicht
        if (r.scene_changed or r.lights_changed) r.settle = settle_frames;
        p.max_history = if (r.scene_changed or r.lights_changed) @min(s.history, 8) else s.history;
        // ein Blitz ändert das Bild, aber nicht, was der Cache weiß: unter 64 hält `resolve` nichts fest
        if (p.flash_at[3] != 0) r.flashed = settle_frames else r.flashed -|= 1;
        p.cache_history = if (r.settle != 0) 8 else if (r.flashed != 0) 63 else 64;
        p.flags = @as(u32, if (s.flags & no_restir == 0 and !r.lights_changed) gpu.flag_restir else 0) |
            @as(u32, if (r.fresh or s.flags & reset != 0) gpu.flag_reset else 0) |
            @as(u32, if (s.flags & no_aa != 0) gpu.flag_no_aa else 0) |
            @as(u32, if (r.hurry) gpu.flag_hurry else 0) |
            @as(u32, if (r.traits) gpu.flag_traits else 0);
        p.flicker = @intFromBool(world.flickers);
        p.sea = 0;
        if (world.sea(c.eye)) |x| {
            r.open = if (r.open < 0) x.open else r.open + (x.open - r.open) * 0.1;
            p.sea = x.material | @as(u32, @min(x.above, 4095)) << 12 | @as(u32, @intFromFloat(r.open * 255)) << 24;
        } else r.open = -1;
        const k = p.frame & 1;
        var passes: [Gpu.max_launches]gpu.Pass = undefined;
        var n: usize = 0;
        const add = struct {
            fn f(list: []gpu.Pass, at: *usize, program: gpu.Program, q: gpu.Params) void {
                const area: [2]u32 = switch (program) {
                    .shrink, .blur => .{ q.glow_width, q.glow_height },
                    .meter => .{ 1, 1 },
                    .cast => .{ caustic.lattice, caustic.lattice },
                    .splat => .{ caustic.lattice - 1, caustic.lattice - 1 },
                    .settle => .{ caustic.edge, caustic.edge },
                    .veil, .project => .{ dustm.row, (q.dust_count + dustm.row - 1) / dustm.row },
                    .bounce => .{ q.width * q.height, 1 },
                    .reach => .{ (q.width + 3) / 4, (q.height + 3) / 4 },
                    .collect => .{ q.dust_wide, (q.height + 31) / 32 },
                    // unter dem Bild holen sich die Teilchen ihr Licht
                    .render => .{ q.width, q.height + (q.dust_count + q.width - 1) / q.width },
                    .resolve => .{ q.other_width, q.other_height },
                    else => .{ q.width, q.height },
                };
                list[at.*] = .{ .program = program, .width = area[0], .height = area[1], .params = q };
                at.* += 1;
            }
        }.f;
        sunAxes(&p);
        try r.heavens.prepare(r.g, &p, r.zenith, r.sky_fresh);
        r.sky_fresh = false;
        if (try r.lenses.prepare(r.g, &p, world.lenses.items, r.scene_changed)) for ([_]gpu.Program{ .cast, .splat, .settle }) |x| add(&passes, &n, x, p);
        if (r.dust.count != 0) {
            const front = try r.dust.prepare(r.g, &p, over);
            if (p.veil != 0) add(&passes, &n, .veil, p);
            for ([_]gpu.Program{ .reach, .project, .collect }) |x| {
                add(&passes, &n, x, p);
                if (x == .reach) passes[n - 1].params.dust_front = front;
            }
        }
        add(&passes, &n, .render, p);
        for ([_]gpu.Program{ .gather, .bounce }) |x| add(&passes, &n, x, p);
        for (0..s.filter_passes) |i| {
            p.step = @as(u32, 1) << @intCast(i);
            p.last = @intFromBool(i + 1 == s.filter_passes);
            p.in = r.light[if (i == 0) 0 else if (i == 1) 2 + k else i & 1];
            p.out = r.light[if (i == 0) 2 + k else if (over) i & 1 else (i & 1) ^ 1]; // [0] beschreibt schon das nächste
            p.shade = r.shade[if (i == 0) k else 2 + (i - 1 & 1)];
            p.shade_other = r.shade[2 + (i & 1)];
            add(&passes, &n, .filter, p);
        }
        p.in = r.hdr;
        p.history = r.resolved[k ^ 1];
        p.out = r.resolved[k];
        if (s.adapt > 0) add(&passes, &n, .meter, p);
        add(&passes, &n, .resolve, p);
        // ab hier in der Größe des fertigen Bildes
        std.mem.swap(u32, &p.width, &p.other_width);
        std.mem.swap(u32, &p.height, &p.other_height);
        // Teilchen kommen über das fertige Bild; seine Historie bleibt ohne sie
        var done = r.resolved[k];
        if (r.dust.count != 0) {
            p.in = done;
            p.out = r.hdr;
            add(&passes, &n, .blend, p);
            done = r.hdr;
        }
        if (s.glow > 0) {
            p.in = done;
            p.out = r.glow[0];
            add(&passes, &n, .shrink, p);
            for (0..3) |i| {
                p.step = @as(u32, 1) << @intCast(i);
                p.in = r.glow[i & 1];
                p.out = r.glow[(i & 1) ^ 1];
                add(&passes, &n, .blur, p);
            }
        }
        p.in = done;
        p.glow_image = r.glow[1];
        add(&passes, &n, .finish, p);
        try r.g.submit(passes[0..n], over);
        r.fresh = false;
        r.scene_changed = false;
        r.lights_changed = false;
        r.settle -|= 1;
    }
    pub fn finish(r: *Renderer) !RenderStats {
        const t = try r.g.finish();
        if (t[0] > 0) {
            r.took = t[0] + t[1];
            r.g.picture_ms = r.took;
        }
        return .{ .trace_ms = t[0], .filter_ms = t[1] };
    }

    pub fn reference(r: *Renderer, world: *const World, c: *const Camera, s: *const Settings, frames: u32) !void {
        const n = @as(usize, r.params.width) * r.params.height;
        _ = try r.finish();
        try r.g.sync();
        r.g.free(&r.accumulation);
        r.accumulation = try r.g.allocZero(n * 16);
        r.fresh = true;
        for (0..frames) |_| {
            var p = try r.prepare(world, c, s);
            p.flags = gpu.flag_accumulate | gpu.flag_reset | gpu.flag_no_seed;
            p.max_history = 1;
            p.eye[3] = 0; // alles bis zum Voxel
            try r.g.submit(&.{.{ .program = .render, .width = p.width, .height = p.height, .params = p }}, false);
            _ = try r.finish();
        }
    }

    pub fn readLight(r: *Renderer, gpa: std.mem.Allocator, from_reference: bool, out: []f32) !void {
        const n = @as(usize, r.params.width) * r.params.height;
        if (from_reference) {
            if (r.accumulation == 0) {
                gpu.setMessage("vorher pyr_render_reference aufrufen", .{});
                return error.Invalid;
            }
            const raw = try gpa.alloc([4]f32, n);
            defer gpa.free(raw);
            try r.g.read(std.mem.sliceAsBytes(raw), r.accumulation);
            for (raw, 0..) |p, i| for (0..3) |c| {
                out[i * 3 + c] = p[c] / @max(p[3], 1);
            };
        } else {
            const raw = try gpa.alloc([4]f16, n);
            defer gpa.free(raw);
            try r.g.read(std.mem.sliceAsBytes(raw), r.light[2 + (r.params.frame & 1)]);
            for (raw, 0..) |p, i| for (0..3) |c| {
                out[i * 3 + c] = p[c];
            };
        }
    }
};
