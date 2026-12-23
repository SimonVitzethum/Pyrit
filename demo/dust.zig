//! Teilchen der Demo: Explosionen, Feuer, Regen und Schnee.
const std = @import("std");
const p = @import("pyrit");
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
    spin: f32 = 0,
    turn: f32 = 0,
    stretch: f32 = 0, // Belichtungszeit
    weight: f32 = 0,
    drag: f32 = 0,
    age: f32 = 0,
    life: f32,
    id: u32 = 0,
    lies: bool = false,
};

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
    sprite: u32 = 0,
    known: std.AutoHashMapUnmanaged(u16, u32) = .empty, // Bild je Material
    count: u32 = 0,

    pub fn deinit(s: *Swarm) void {
        s.motes.deinit(s.gpa);
        s.list.deinit(s.gpa);
        s.known.deinit(s.gpa);
    }

    fn add(s: *Swarm, m: Mote) !void {
        if (s.motes.items.len >= 120_000) return;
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

    pub fn blast(s: *Swarm, at: V3, r: f32) !void {
        const rand = s.random.random();
        const many = r * r;
        const n: usize = @intFromFloat(@min(30 * many, 12_000));
        var sprites: [6]u32 = undefined;
        var found: usize = 0;
        for (0..200) |_| { // auch in dünnen Böden etwas treffen
            if (found == sprites.len) break;
            sprites[found] = try s.piece(at + ball(rand) * splat(r));
            if (sprites[found] != 0) found += 1;
        }
        for (0..n) |i| { // Splitter
            const d = ball(rand);
            const k = 0.3 + rand.float(f32);
            const sprite = if (found != 0) sprites[i % found] else 0;
            const grey = 0.12 + 0.2 * rand.float(f32);
            try s.add(.{ .at = at + d * splat(r * 0.7), .v = (d * splat(5 + 2.2 * r) + V3{ 0, 5 + 1.6 * r, 0 }) * splat(k), .size = 0.05 + 0.13 * rand.float(f32) * rand.float(f32) * @sqrt(r), .color = if (sprite != 0) .{ 0.9, 0.9, 0.9 } else .{ grey, grey * 0.85, grey * 0.7 }, .sprite = sprite, .spin = rand.float(f32) * 16 - 8, .turn = rand.float(f32) * 6, .weight = 1, .drag = 0.25, .life = 2 + 2 * rand.float(f32) });
        }
        for (0..n / 5 + 40) |_| { // Funken
            const d = ball(rand);
            try s.add(.{ .at = at + d * splat(r * 0.4), .v = d * splat(12 + 4 * r) + V3{ 0, 4 + r, 0 }, .size = 0.03 + 0.03 * rand.float(f32), .color = .{ 1, 0.36, 0.08 }, .emission = 10, .stretch = 1.0 / 60.0, .weight = 0.6, .drag = 0.8, .life = 0.4 + 1.2 * rand.float(f32) });
        }
        for (0..90) |_| { // Feuerball
            const d = ball(rand);
            try s.add(.{ .at = at + d * splat(r * 0.6), .v = d * splat(2 * r) + V3{ 0, r, 0 }, .size = r * (0.25 + 0.45 * rand.float(f32)), .grow = r * 1.2, .color = .{ 1, 0.22 + 0.16 * rand.float(f32), 0.035 }, .opacity = 0.5, .emission = 0.8 + 4 * rand.float(f32) * rand.float(f32), .softness = 1, .drag = 3, .life = 0.25 + 0.3 * rand.float(f32) });
        }
        for (0..@as(usize, @intFromFloat(@min(60 + 6 * many, 1200)))) |_| { // Rauch
            const d = ball(rand);
            const grey = 0.10 + 0.25 * rand.float(f32);
            try s.add(.{ .at = at + d * splat(r * 0.8), .v = d * splat(2.2 * r) + V3{ 0, 1 + 0.9 * r * rand.float(f32), 0 }, .size = r * (0.25 + 0.4 * rand.float(f32)), .grow = 0.35 * r, .color = .{ grey, grey * 0.96, grey * 0.9 }, .opacity = 0.6, .softness = 1, .drag = 2.2, .weight = -0.04, .life = 2.5 + 3.5 * rand.float(f32) });
        }
    }

    fn burn(s: *Swarm, at: V3, dt: f32) !void {
        const rand = s.random.random();
        s.owed += dt * 260;
        while (s.owed >= 1) : (s.owed -= 1) {
            const d = ball(rand) * V3{ 0.45, 0.1, 0.45 };
            const pick = rand.float(f32);
            if (pick < 0.62) {
                try s.add(.{ .at = at + d, .v = .{ -d[0] * 0.9, 1.2 + rand.float(f32), -d[2] * 0.9 }, .size = 0.30 + 0.25 * rand.float(f32), .grow = -0.25, .color = .{ 1, 0.30 + 0.15 * rand.float(f32), 0.05 }, .opacity = 0.05, .emission = 1.7, .softness = 1, .life = 0.5 + 0.5 * rand.float(f32) });
            } else if (pick < 0.80) {
                try s.add(.{ .at = at + d, .v = .{ d[0] * 2, 2 + 2 * rand.float(f32), d[2] * 2 }, .size = 0.02 + 0.015 * rand.float(f32), .color = .{ 1, 0.42, 0.10 }, .emission = 10, .stretch = 1.0 / 60.0, .weight = -0.05, .drag = 0.4, .life = 0.8 + 1.5 * rand.float(f32) });
            } else {
                const grey = 0.05 + 0.12 * rand.float(f32);
                try s.add(.{ .at = at + d + V3{ 0, 1.1, 0 }, .v = .{ 0.25 + d[0], 1.3 + 0.5 * rand.float(f32), 0.1 + d[2] }, .size = 0.35, .grow = 0.45, .color = @splat(grey), .opacity = 0.20, .softness = 1, .drag = 0.1, .life = 4 + 2 * rand.float(f32) });
            }
        }
    }

    pub fn step(s: *Swarm, eye: V3, dt: f32) !void {
        s.time += dt;
        if (s.fire) |at| try s.burn(at, dt);
        s.list.clearRetainingCapacity();
        try s.list.ensureTotalCapacity(s.gpa, s.motes.items.len + s.drops);
        var i: usize = 0;
        while (i < s.motes.items.len) {
            const m = &s.motes.items[i];
            m.age += dt;
            if (m.age >= m.life) {
                _ = s.motes.swapRemove(i);
                continue;
            }
            i += 1;
            if (!m.lies) {
                m.v[1] -= 9.81 * m.weight * dt;
                m.v *= splat(@exp(-m.drag * dt));
                m.at += m.v * splat(dt);
                m.turn += m.spin * dt;
                if (m.sprite != 0 and m.v[1] < 0) if (s.world.land) |l| { // Splitter bleiben liegen
                    const b = [3]i32{ @intFromFloat(@floor(m.at[0])), @intFromFloat(@floor(m.at[1] - m.size / 2)), @intFromFloat(@floor(m.at[2])) };
                    const k = try l.get(b);
                    if (k != 0 and l.t.solid[k]) {
                        m.at[1] = @as(f32, @floatFromInt(b[1] + 1)) + m.size / 2;
                        m.lies = true;
                    }
                };
            }
            m.size = @max(m.size + m.grow * dt, 0.01);
            const left = 1 - m.age / m.life;
            const fade = if (m.softness > 0) @min(1, left * 2) * @min(1, m.age * 12) else @min(1, left * 6);
            s.list.appendAssumeCapacity(.{ .position = m.at, .size = m.size, .axis = m.v * splat(m.stretch), .angle = m.turn, .color = m.color, .opacity = m.opacity * fade, .emission = m.emission * left, .softness = m.softness, .sprite = m.sprite, .id = m.id });
        }
        try s.fall(eye);
        s.count = @intCast(s.list.items.len);
        try check(p.pyr_set_particles(s.ctx, s.list.items.ptr, s.count));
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
