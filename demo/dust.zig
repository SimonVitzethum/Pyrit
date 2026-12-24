//! Teilchen der Demo: Explosionen, Feuer, Splitter, Regen und Schnee. Explosionen, Rauch und Flammen
//! laufen wie in Minecraft: eckige Bilder, deren Folge, Größe, Tempo und Dauer von dort stammen.
const std = @import("std");
const p = @import("pyrit");
const regions = @import("regions.zig");
const worldm = @import("world.zig");
const check = worldm.check;
const V3 = worldm.V3;

pub const Weather = enum { none, rain, snow };

const Mote = struct {
    at: V3,
    v: V3,
    size: f32,
    grow: f32 = 0, // Einheiten je Sekunde
    color: [3]f32,
    opacity: f32 = 1,
    emission: f32 = 0,
    softness: f32 = 0,
    sprite: u32 = 0,
    strip: i32 = 0, // so viele Bilder folgen über das Leben, negativ: rückwärts
    spin: f32 = 0,
    turn: f32 = 0,
    stretch: f32 = 0, // Belichtungszeit
    weight: f32 = 0,
    drag: f32 = 0,
    age: f32 = 0,
    life: f32,
    id: u32 = 0,
    lies: bool = false,
    kind: Kind = .other,
};
const Kind = enum { blast, smoke, other };
/// Bilder der Reihe nach: explosion_0..15, generic_0..7, flame
const blast_first = 1;
const smoke_first = 17;
const flame = 25;
/// So viele hat auch das Spiel höchstens von einer Art
const most_kind = 16384;
/// 20 Takte je Sekunde
const tick = 0.05;
const Source = struct { at: V3, spread: f32, age: f32 = 0, owed: f32 = 0 };

pub const Swarm = struct {
    gpa: std.mem.Allocator,
    ctx: *p.Context,
    world: *worldm.World,
    motes: std.ArrayList(Mote) = .empty,
    list: std.ArrayList(p.Particle) = .empty,
    random: std.Random.DefaultPrng = .init(9),
    weather: Weather = .none,
    drops: u32 = 0,
    fire: ?V3 = null,
    owed: f32 = 0, // Flammen, die noch kommen
    time: f32 = 0,
    named: u32 = 0,
    sprite: u32 = flame,
    sources: std.ArrayList(Source) = .empty,
    alive: std.EnumArray(Kind, u32) = .initFill(0),
    known: std.AutoHashMapUnmanaged(u16, u32) = .empty, // Bild je Material
    count: u32 = 0,
    worker: ?std.Thread = null, // rechnet das nächste Bild, während dieses gezeichnet wird
    failed: bool = false,
    begun: bool = false,

    pub fn deinit(s: *Swarm) void {
        s.wait() catch {};
        s.motes.deinit(s.gpa);
        s.list.deinit(s.gpa);
        s.known.deinit(s.gpa);
        s.sources.deinit(s.gpa);
    }

    fn add(s: *Swarm, m: Mote) !void {
        if (s.motes.items.len >= 120_000 or m.kind != .other and s.alive.get(m.kind) >= most_kind) return;
        s.alive.getPtr(m.kind).* += 1;
        var q = m;
        s.named = s.named % 0x3fffffff + 1;
        q.id = s.named;
        try s.motes.append(s.gpa, q);
    }
    /// Zufälliger Punkt der Einheitskugel
    fn ball(r: std.Random) V3 {
        while (true) {
            const v = V3{ r.float(f32) * 2 - 1, r.float(f32) * 2 - 1, r.float(f32) * 2 - 1 };
            if (@reduce(.Add, v * v) <= 1) return v;
        }
    }
    fn splat(x: f32) V3 {
        return @splat(x);
    }

    /// Ein Stück der Textur des Blocks, der hier fliegt
    fn piece(s: *Swarm, at: V3) !u32 {
        const l = s.world.land orelse return 0;
        const pack = &l.pack;
        const cell = try l.get(.{ @intFromFloat(@floor(at[0])), @intFromFloat(@floor(at[1])), @intFromFloat(@floor(at[2])) });
        if (cell == 0 or cell > pack.cells.len) return 0;
        const v: [4096]u16 = pack.cells[cell - 1];
        const m = for (v) |m| {
            if (m != 0) break m;
        } else return 0;
        if (pack.water[m]) return 0;
        const known = try s.known.getOrPut(s.gpa, m);
        if (known.found_existing) return known.value_ptr.*;
        errdefer _ = s.known.remove(m);
        known.value_ptr.* = 0;
        if (s.sprite == 1000) return 0;
        const image = &pack.images[pack.materials[m - 1].faces[0]][0];
        const n = std.math.sqrt(image.len);
        var out: [256][4]u8 = undefined;
        for (&out, 0..) |*o, i| {
            const q = image[(i / 16 + n / 4) * n + i % 16 + n / 4];
            o.* = .{ q[0], q[1], q[2], 255 };
        }
        s.sprite += 1;
        known.value_ptr.* = s.sprite;
        try check(p.pyr_set_sprite(s.ctx, s.sprite, 16, &out));
        return s.sprite;
    }

    /// Die Bilder des Spiels aus teilchen.bin (bench/minecraft/particles.py), sonst selbst gezeichnete dieser Art
    pub fn open(s: *Swarm, dir: ?[]const u8) !void {
        const data: ?[]align(8) u8 = if (dir) |d| regions.load(s.gpa, d, "teilchen.bin") catch null else null;
        defer if (data) |d| s.gpa.free(d);
        var at: usize = 8;
        for (1..flame + 1) |i| {
            if (data) |d| {
                const size = std.mem.bytesToValue(u32, d[at..][0..4]);
                try check(p.pyr_set_sprite(s.ctx, @intCast(i), size, @ptrCast(d.ptr + at + 4)));
                at += 4 + 4 * size * size;
            } else {
                var out: [1024][4]u8 = undefined;
                const size = drawn(i, &out);
                try check(p.pyr_set_sprite(s.ctx, @intCast(i), size, &out));
            }
        }
    }
    fn drawn(i: usize, out: *[1024][4]u8) u32 {
        var prng = std.Random.DefaultPrng.init(3);
        const r = prng.random();
        const size: usize = if (i < smoke_first) 32 else 8;
        const n: f32 = @floatFromInt(size);
        for (0..size) |y| for (0..size) |x| {
            const q = [2]f32{ @as(f32, @floatFromInt(x)) + 0.5 - n / 2, @as(f32, @floatFromInt(y)) + 0.5 - n / 2 };
            const far = @sqrt(q[0] * q[0] + q[1] * q[1]);
            const o = &out[x + size * y];
            const noise = r.float(f32);
            o.* = .{ 255, 255, 255, 0 };
            if (i < smoke_first) { // eine Scheibe wächst, dann frisst sie eine zweite von oben links auf
                const t = @as(f32, @floatFromInt(i - blast_first)) / 15;
                const wide = 15 * @min(1, 0.2 + t * 1.6);
                const bite = 22 * @max(0, t - 0.35) / 0.65;
                const b = [2]f32{ q[0] + 6 * (1.4 - t), q[1] + 6 * (1.4 - t) };
                if (far < wide and @sqrt(b[0] * b[0] + b[1] * b[1]) >= bite) o[3] = 255;
            } else if (i < flame) {
                const t = @as(f32, @floatFromInt(i - smoke_first + 1)) / 8;
                if (far < 4.4 * @sqrt(t) and noise < 0.35 + 0.4 * t) o[3] = 255;
            } else {
                const wide = 0.6 + 2.6 * std.math.clamp((q[1] + 4) / 5, 0, 1);
                if (@abs(q[0]) < wide) o.* = if (q[1] > 1 and @abs(q[0]) < 1.6) .{ 255, 250, 190, 255 } else if (q[1] > -1) .{ 255, 200, 20, 255 } else .{ 255, 90, 0, 255 };
            }
        };
        return @intCast(size);
    }

    /// Anteil je Sekunde, den etwas verliert, das je Takt `k` seines Tempos behält
    fn drag(k: f32) f32 {
        return -@log(k) / tick;
    }
    fn grey(v: f32) [3]f32 {
        return @splat(std.math.pow(f32, v, 2.2));
    }
    fn fireball(s: *Swarm, at: V3) !void {
        const r = s.random.random();
        const c = grey(0.4 + 0.6 * r.float(f32));
        try s.add(.{ .kind = .blast, .at = at, .v = @splat(0), .size = 4 - 2 * r.float(f32), .color = c, .emission = glow, .sprite = blast_first, .strip = 16, .life = tick * @as(f32, @floatFromInt(6 + r.uintLessThan(u32, 4))) });
    }
    /// Volle Helligkeit, wie das Spiel sie malt
    const glow = 1.6;
    /// Zwei Wolken von einem Block, den eine Explosion bei `mid` zerlegt hat
    fn puffs(s: *Swarm, block: V3, mid: V3, power: f32) !void {
        const r = s.random.random();
        const at = block + V3{ r.float(f32), r.float(f32), r.float(f32) };
        const d = at - mid;
        const far = @max(@sqrt(@reduce(.Add, d * d)), 0.1);
        const v = d * splat(0.5 / (far / power + 0.1) * (r.float(f32) * r.float(f32) + 0.3) / far);
        const wild = ball(r) * splat(0.05);
        const u = r.float(f32);
        try s.add(.{ .kind = .smoke, .at = (at + mid) * splat(0.5), .v = (v + wild) * splat(1.0 / tick), .size = 0.2 * (u * u * 6 + 1), .color = grey(0.7 + 0.3 * r.float(f32)), .sprite = smoke_first + 7, .strip = -8, .weight = -0.163, .drag = drag(0.9), .life = tick * (16 / (r.float(f32) * 0.8 + 0.2) + 2) });
        try s.smoke(at, v + wild, 1);
    }
    fn smoke(s: *Swarm, at: V3, v: V3, size: f32) !void {
        const r = s.random.random();
        try s.add(.{ .kind = .smoke, .at = at, .v = v * splat(1.0 / tick), .size = 0.15 * size * (1 + r.float(f32)), .color = grey(0.02 + 0.3 * r.float(f32)), .sprite = smoke_first + 7, .strip = -8, .weight = -0.163, .drag = drag(0.96), .life = tick * 8 / (r.float(f32) * 0.8 + 0.2) * size });
    }

    /// Eine Explosion, die eine Kugel von `r` Blöcken wegreißt; vor `World.blast` rufen
    pub fn blast(s: *Swarm, at: V3, r: f32) !void {
        try s.wait();
        const rand = s.random.random();
        const many: usize = @intFromFloat(@ceil(@max(1, r * r / 16)));
        for (0..@min(many, 1024)) |i| try s.sources.append(s.gpa, .{ .at = if (i == 0) at else at + ball(rand) * splat(@max(0, r - 3)), .spread = @min(4, 0.5 + r), .age = if (i == 0) 0 else -0.25 * rand.float(f32) });
        const n: usize = @intFromFloat(@min(4.2 * r * r * r, 6000));
        for (0..n) |_| {
            const q = @floor(at + ball(rand) * splat(r));
            if (!try s.filled(q)) continue;
            try s.puffs(q, at, r);
        }
    }
    fn filled(s: *Swarm, q: V3) !bool {
        if (s.world.land) |l| return try l.get(.{ @intFromFloat(q[0]), @intFromFloat(q[1]), @intFromFloat(q[2]) }) != 0;
        return q[1] < s.world.height(q[0], q[2]);
    }
    /// Alles, was in einem Takt losging; `broken`: zerstörte Blöcke und die Mitte ihrer Explosion
    pub fn booms(s: *Swarm, list: []const V3, broken: []const [2]V3) !void {
        try s.wait();
        const rand = s.random.random();
        // im Spiel verdrängt das Neue das Älteste; hier kommt gleich nur so viel dazu, wie Platz hat
        for (0..@min(list.len, 2048 / 6)) |i| {
            const k = if (list.len <= 2048 / 6) i else rand.uintLessThan(usize, list.len);
            try s.sources.append(s.gpa, .{ .at = list[k], .spread = 4 });
        }
        for (broken) |q| try s.puffs(q[0], q[1], 4);
    }
    /// Die Krümel eines abgebauten Blocks
    pub fn shatter(s: *Swarm, at: V3) !void {
        try s.wait();
        const sprite = try s.piece(at + splat(0.5));
        if (sprite == 0) return;
        const r = s.random.random();
        for (0..64) |i| {
            const o = V3{ @floatFromInt(i % 4), @floatFromInt(i / 4 % 4), @floatFromInt(i / 16) } / splat(4) + splat(0.125);
            const v = (o - splat(0.5)) + ball(r) * splat(0.4);
            const l = @sqrt(@reduce(.Add, v * v)) + 0.01;
            const speed = (r.float(f32) + r.float(f32) + 1) * 0.15 * 0.4;
            try s.add(.{ .at = at + o, .v = (v * splat(speed / l) + V3{ 0, 0.1, 0 }) * splat(1.0 / tick), .size = 0.1 * (0.5 + 0.5 * r.float(f32)), .color = .{ 0.6, 0.6, 0.6 }, .sprite = sprite, .weight = 1.63, .drag = drag(0.98), .life = tick * 4 / (r.float(f32) * 0.9 + 0.1) });
        }
    }

    fn burn(s: *Swarm, at: V3, dt: f32) !void {
        const rand = s.random.random();
        s.owed += dt * 90;
        while (s.owed >= 1) : (s.owed -= 1) {
            const d = ball(rand) * V3{ 0.45, 0.1, 0.45 };
            if (rand.float(f32) < 0.6) {
                try s.add(.{ .at = at + d, .v = .{ -d[0] * 0.5, 0.7 + 0.8 * rand.float(f32), -d[2] * 0.5 }, .size = 0.16 + 0.22 * rand.float(f32), .grow = -0.12, .color = .{ 1, 1, 1 }, .emission = 2.5, .sprite = flame, .drag = drag(0.96), .life = 0.5 + 0.8 * rand.float(f32) });
            } else try s.smoke(at + d + V3{ 0, 0.7, 0 }, ball(rand) * splat(0.01) + V3{ 0, 0.05, 0 }, 1 + 1.5 * rand.float(f32));
        }
    }

    /// Übergibt alle für das nächste Bild und bewegt sie nebenher um `dt` Sekunden weiter
    pub fn step(s: *Swarm, eye: V3, dt: f32) !void {
        if (!s.begun) try s.advance(eye, dt);
        s.begun = true;
        try s.wait();
        try s.land();
        s.count = @intCast(s.list.items.len);
        try check(p.pyr_set_particles(s.ctx, s.list.items.ptr, s.count));
        if (s.motes.items.len + s.sources.items.len + s.drops == 0 and s.fire == null) return s.list.clearRetainingCapacity();
        s.worker = try std.Thread.spawn(.{}, run, .{ s, eye, dt });
    }
    pub fn wait(s: *Swarm) !void {
        if (s.worker) |t| t.join();
        s.worker = null;
        if (s.failed) return error.OutOfMemory;
    }
    fn run(s: *Swarm, eye: V3, dt: f32) void {
        s.advance(eye, dt) catch {
            s.failed = true;
        };
    }
    /// Splitter bleiben liegen. Das fragt das Land und läuft deshalb nie nebenher
    fn land(s: *Swarm) !void {
        const l = s.world.land orelse return;
        for (s.motes.items) |*m| {
            if (m.kind != .other or m.lies or m.sprite == 0 or m.weight <= 0 or m.v[1] >= 0) continue;
            const b = [3]i32{ @intFromFloat(@floor(m.at[0])), @intFromFloat(@floor(m.at[1] - m.size / 2)), @intFromFloat(@floor(m.at[2])) };
            const k = try l.get(b);
            if (k == 0 or !l.t.solid[k]) continue;
            m.at[1] = @as(f32, @floatFromInt(b[1] + 1)) + m.size / 2;
            m.lies = true;
        }
    }
    fn advance(s: *Swarm, eye: V3, dt: f32) !void {
        s.time += dt;
        if (s.fire) |at| try s.burn(at, dt);
        const rand = s.random.random();
        var j: usize = 0;
        while (j < s.sources.items.len) { // acht Takte lang je sechs
            const q = &s.sources.items[j];
            q.age += dt;
            if (q.age > 0) q.owed += dt * 6 / tick;
            while (q.owed >= 1) : (q.owed -= 1) try s.fireball(q.at + V3{ rand.float(f32) - rand.float(f32), rand.float(f32) - rand.float(f32), rand.float(f32) - rand.float(f32) } * splat(q.spread));
            if (q.age > 8 * tick) _ = s.sources.swapRemove(j) else j += 1;
        }
        s.list.clearRetainingCapacity();
        try s.list.ensureTotalCapacity(s.gpa, s.motes.items.len + s.drops);
        var i: usize = 0;
        while (i < s.motes.items.len) {
            const m = &s.motes.items[i];
            m.age += dt;
            if (m.age >= m.life) {
                s.alive.getPtr(m.kind).* -= 1;
                _ = s.motes.swapRemove(i);
                continue;
            }
            i += 1;
            if (!m.lies) {
                m.v[1] -= 9.81 * m.weight * dt;
                m.v *= splat(@exp(-m.drag * dt));
                m.at += m.v * splat(dt);
                m.turn += m.spin * dt;
            }
            m.size = @max(m.size + m.grow * dt, 0.01);
            const left = 1 - m.age / m.life;
            const fade = if (m.strip != 0) 1 else if (m.softness > 0) @min(1, left * 2) * @min(1, m.age * 12) else @min(1, left * 6);
            const frame: i32 = @intFromFloat((1 - left) * @as(f32, @floatFromInt(@abs(m.strip))));
            const sprite: u32 = @intCast(@as(i32, @intCast(m.sprite)) + if (m.strip < 0) -frame else frame);
            s.list.appendAssumeCapacity(.{ .position = m.at, .size = m.size, .axis = m.v * splat(m.stretch), .angle = m.turn, .color = m.color, .opacity = m.opacity * fade, .emission = if (m.strip != 0) m.emission else m.emission * left, .softness = m.softness, .sprite = sprite, .id = m.id });
        }
        try s.fall(eye);
    }

    /// Regen oder Schnee in einem Würfel um das Auge, der sich mit ihm durch dieselben Tropfen bewegt
    fn fall(s: *Swarm, eye: V3) !void {
        if (s.weather == .none) return;
        const rain = s.weather == .rain;
        const edge: f32 = if (rain) 48 else 40;
        const v: V3 = if (rain) .{ 1.5, -11, 0.5 } else .{ 0.5, -1.3, 0.3 };
        const low = eye - splat(edge / 2);
        for (0..s.drops) |i| {
            var k = (@as(u32, @intCast(i)) +% 1) *% 0x9E3779B1;
            var place: [3]f32 = undefined;
            for (&place) |*c| {
                k = (k ^ k >> 15) *% 0x2C1B3C6D;
                k ^= k >> 12;
                c.* = @as(f32, @floatFromInt(k & 0xffffff)) / 0x1000000 * edge;
            }
            var q: V3 = place;
            const own: f32 = @floatFromInt(k >> 24);
            if (!rain) q += V3{ @sin(s.time * 1.3 + own), 0, @cos(s.time * 1.1 + own * 1.7) } * splat(0.35);
            q += v * splat(s.time * (0.85 + own / 850));
            const d = q - low;
            q = low + d - @floor(d / splat(edge)) * splat(edge);
            s.list.appendAssumeCapacity(if (rain)
                .{ .position = q, .size = 0.006, .axis = v * splat(1.0 / 60.0), .color = .{ 0.75, 0.8, 0.85 }, .opacity = 0.45, .id = @intCast(0x40000000 + i) }
            else
                .{ .position = q, .size = 0.018 + own / 9000, .color = .{ 0.9, 0.92, 0.95 }, .opacity = 0.95, .softness = 0.3, .id = @intCast(0x40000000 + i) });
        }
    }
};
