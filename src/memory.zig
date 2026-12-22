//! Wie viel Arbeitsspeicher das System noch hergibt.
//!
//! Linux gibt Speicher großzügig aus und beendet später Prozesse, wenn er fehlt.
//! Pyrit fragt deshalb vor großen Belegungen nach und meldet lieber einen Fehler.

const std = @import("std");
const builtin = @import("builtin");

/// Passt eine Belegung, wenn danach ein Sechzehntel des Speichers (mindestens
/// 512 MB) frei bleibt?
pub fn fits(bytes: usize) bool {
    if (builtin.os.tag != .linux) return true;
    var buf: [512]u8 = undefined;
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY });
    if (fd < 0) return true;
    defer _ = std.c.close(fd);
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return true;
    const text = buf[0..@intCast(n)];
    const free = field(text, "MemAvailable:") orelse return true;
    const total = field(text, "MemTotal:") orelse return true;
    return free >= bytes +| @max(512 << 20, total / 16);
}

fn field(text: []const u8, name: []const u8) ?usize {
    const at = std.mem.indexOf(u8, text, name) orelse return null;
    var it = std.mem.tokenizeAny(u8, text[at + name.len ..], " \n");
    return (std.fmt.parseInt(usize, it.next() orelse return null, 10) catch return null) * 1024;
}

test "freier Speicher" {
    try std.testing.expect(fits(4096));
    try std.testing.expect(!fits(1 << 50));
}
