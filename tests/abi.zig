//! Der C-Header und die Zig-Seite müssen dasselbe Speicherbild haben.
const std = @import("std");
const c = @import("c");
const p = @import("pyrit");

fn same(comptime C: type, comptime Z: type) !void {
    try std.testing.expectEqual(@sizeOf(C), @sizeOf(Z));
    const cf = @typeInfo(C).@"struct";
    const zf = @typeInfo(Z).@"struct";
    try std.testing.expectEqual(cf.field_names.len, zf.field_names.len);
    inline for (cf.field_names, cf.field_types, zf.field_names, zf.field_types) |cn, ct, zn, zt| {
        try std.testing.expectEqualStrings(cn, zn);
        try std.testing.expectEqual(@offsetOf(C, cn), @offsetOf(Z, zn));
        try std.testing.expectEqual(@sizeOf(ct), @sizeOf(zt));
    }
}

test "Strukturen" {
    try same(c.PyrInfo, p.Info);
    try same(c.PyrMaterial, p.Material);
    try same(c.PyrVoxel, p.Voxel);
    try same(c.PyrLight, p.Light);
    try same(c.PyrHit, p.Hit);
    try same(c.PyrTrait, p.Trait);
    try same(c.PyrClouds, p.Clouds);
    try same(c.PyrRipple, p.Ripple);
    try same(c.PyrLook, p.Look);
    try same(c.PyrFacet, p.Facet);
    try same(c.PyrMover, p.Mover);
    try same(c.PyrParticle, p.Particle);
    try same(c.PyrCamera, p.Camera);
    try same(c.PyrSettings, p.Settings);
    try same(c.PyrRenderStats, p.RenderStats);
    try same(c.PyrCommitStats, p.CommitStats);
}

test "Funktionen" {
    @setEvalBranchQuota(100000);
    inline for (comptime std.meta.declarations(c)) |d| {
        if (comptime std.mem.startsWith(u8, d, "pyr_")) {
            if (!@hasDecl(p, d)) {
                std.debug.print("fehlt in Zig: {s}\n", .{d});
                return error.Missing;
            }
            const a = @typeInfo(@TypeOf(@field(c, d))).@"fn".param_types.len;
            const b = @typeInfo(@TypeOf(@field(p, d))).@"fn".param_types.len;
            try std.testing.expectEqual(a, b);
        }
    }
}
