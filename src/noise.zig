//! Blaues Rauschen (void-and-cluster nach Ulichney): benachbarte Pixel bekommen
//! möglichst verschiedene Werte, der Fehler lässt sich darum leicht wegfiltern.

const std = @import("std");

pub const size = 64;
const count = size * size;

/// Zwei unabhängige Kanäle in [0, 1)
pub fn blue(out: *[count][2]f32) void {
    var kernel: [count]f32 = undefined; // Einfluss eines Punkts, ringsum fortgesetzt
    for (&kernel, 0..) |*k, i| {
        const x: f32 = @floatFromInt(@min(i % size, size - i % size));
        const y: f32 = @floatFromInt(@min(i / size, size - i / size));
        k.* = @exp(-(x * x + y * y) / (2 * 1.9 * 1.9));
    }
    for (0..2) |c| {
        var s = State{ .kernel = &kernel };
        var prng = std.Random.DefaultPrng.init(c + 1);
        var n: usize = 0;
        while (n < count / 10) {
            const i = prng.random().uintLessThan(usize, count);
            if (s.on[i]) continue;
            s.set(i, true);
            n += 1;
        }
        for (0..count) |_| { // Punkte gleichmäßig verteilen
            const a = s.extreme(true);
            s.set(a, false);
            const b = s.extreme(false);
            s.set(b, true);
            if (a == b) break;
        }
        const start = s;
        var rank = n;
        while (rank > 0) {
            rank -= 1;
            const i = s.extreme(true);
            s.set(i, false);
            out[i][c] = @as(f32, @floatFromInt(rank)) / count;
        }
        s = start;
        while (n < count) : (n += 1) {
            const i = s.extreme(false);
            s.set(i, true);
            out[i][c] = @as(f32, @floatFromInt(n)) / count;
        }
    }
}

const State = struct {
    kernel: *const [count]f32,
    energy: [count]f32 = @splat(0),
    on: [count]bool = @splat(false),

    fn set(s: *State, at: usize, on: bool) void {
        s.on[at] = on;
        const sign: f32 = if (on) 1 else -1;
        for (0..size) |y| {
            const row = ((y + size - at / size) % size) * size;
            for (0..size) |x| s.energy[y * size + x] += sign * s.kernel[row + (x + size - at % size) % size];
        }
    }
    /// dichtester gesetzter oder leerster freier Platz
    fn extreme(s: *const State, on: bool) usize {
        var best: usize = 0;
        var value: f32 = -std.math.inf(f32);
        for (s.energy, s.on, 0..) |e, o, i| {
            const v = if (on) e else -e;
            if (o == on and v > value) {
                value = v;
                best = i;
            }
        }
        return best;
    }
};

test "jeder Rang genau einmal, Nachbarn verschieden" {
    var v: [count][2]f32 = undefined;
    blue(&v);
    for (0..2) |c| {
        var seen: [count]bool = @splat(false);
        var step: f32 = 0;
        for (v, 0..) |x, i| {
            seen[@intFromFloat(@round(x[c] * count))] = true;
            step += @abs(x[c] - v[i / size * size + (i + 1) % size][c]);
        }
        try std.testing.expect(std.mem.indexOfScalar(bool, &seen, false) == null);
        try std.testing.expect(step / count > 0.37); // weißes Rauschen: 0,33
    }
}
