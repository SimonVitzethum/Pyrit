//! Wie viel Arbeitsspeicher das System noch hergibt.
//!
//! Linux gibt Speicher großzügig aus und beendet später Prozesse, wenn er fehlt.
//! Pyrit fragt deshalb vor großen Belegungen nach und meldet lieber einen Fehler.

const std = @import("std");
const system = @import("system.zig");

/// Passt eine Belegung, wenn danach ein Sechzehntel des Speichers (mindestens
/// 512 MB) frei bleibt?
pub fn fits(bytes: usize) bool {
    const m = system.memory() orelse return true;
    return m.free >= bytes +| @max(512 << 20, m.total / 16);
}

test "freier Speicher" {
    try std.testing.expect(fits(4096));
    try std.testing.expect(!fits(1 << 50));
}
