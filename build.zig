const std = @import("std");

//   zig build                 Bibliothek (statisch + dynamisch), Header, Demo
//   zig build test            Tests ohne GPU
//   zig build gpu-test        Tests auf der GPU
//   zig build demo            Fenster (Wayland); mit -- --bench ohne Fenster messen

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.option(std.builtin.OptimizeMode, "optimize", "debug, safe, fast (Vorgabe) oder small") orelse .fast;

    // PTX ist von Hand geschrieben, der C-Präprozessor löst nur die Makros auf
    var ptx = Ptx{ .rays = undefined, .image = expand(b, &.{"-DIMAGE"}, "image.ptx"), .field = preprocess(b, "src/field.ptx.S", &.{}, "field.ptx") };
    for (&ptx.rays, 0..) |*x, i| { // je Fähigkeit ein Bit, siehe Gpu.enable
        var defines: [6][]const u8 = undefined;
        defines[0] = "-DRAYS";
        defines[1] = "-DSPLIT";
        var n: usize = 2;
        for ([_][]const u8{ "-DTEXTURES", "-DMOVERS", "-DGLASS", "-DDUST" }, 0..) |d, k| if (i >> @intCast(k) & 1 != 0) {
            defines[n] = d;
            n += 1;
        };
        x.* = expand(b, defines[0..n], b.fmt("rays{d}.ptx", .{i}));
    }

    const lib = module(b, "src/root.zig", target, optimize, ptx, null);
    b.installArtifact(b.addLibrary(.{ .name = "pyrit", .root_module = lib, .linkage = .static }));
    b.installArtifact(b.addLibrary(.{ .name = "pyrit", .root_module = module(b, "src/root.zig", target, optimize, ptx, null), .linkage = .dynamic }));
    b.installFile("include/pyrit.h", "include/pyrit.h");

    const demo = b.addExecutable(.{ .name = "pyrit-demo", .root_module = module(b, "demo/main.zig", target, optimize, ptx, lib) });
    const options = b.addOptions();
    options.addOption(u16, "world", b.option(u16, "world", "Kantenlänge der Demowelt in Zellen (512)") orelse 512);
    demo.root_module.addOptions("options", options);
    b.installArtifact(demo);
    const run = b.addRunArtifact(demo);
    run.addPassthruArgs();
    b.step("demo", "Demo starten").dependOn(&run.step);

    // Tests
    const t = b.step("test", "Tests ohne GPU");
    t.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module(b, "src/root.zig", target, optimize, ptx, null) })).step);
    const tc = b.addTranslateC(.{ .root_source_file = b.path("include/pyrit.h"), .target = target, .optimize = optimize });
    const abi = module(b, "tests/abi.zig", target, optimize, ptx, lib);
    abi.addImport("c", tc.createModule());
    t.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = abi })).step);

    const gpu = b.addExecutable(.{ .name = "pyrit-gpu-test", .root_module = module(b, "tests/gpu.zig", target, optimize, ptx, lib) });
    b.step("gpu-test", "Tests auf der GPU").dependOn(&b.addRunArtifact(gpu).step);
}

const Ptx = struct { rays: [16]std.Build.LazyPath, image: std.Build.LazyPath, field: std.Build.LazyPath };

fn expand(b: *std.Build, defines: []const []const u8, name: []const u8) std.Build.LazyPath {
    return preprocess(b, "src/pyrit.ptx.S", defines, name);
}
fn preprocess(b: *std.Build, file: []const u8, defines: []const []const u8, name: []const u8) std.Build.LazyPath {
    const cpp = b.addSystemCommand(&.{ b.graph.zig_exe, "cc", "-E", "-P", "-undef", "-nostdinc", "-x", "c" });
    cpp.addArgs(defines);
    cpp.addFileArg(b.path(file));
    cpp.addArg("-o");
    return cpp.addOutputFileArg(name);
}

fn module(b: *std.Build, path: []const u8, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, ptx: Ptx, pyrit: ?*std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path(path), .target = target, .optimize = optimize, .link_libc = true });
    if (pyrit) |p| m.addImport("pyrit", p) else {
        for (ptx.rays, 0..) |p, i| m.addAnonymousImport(b.fmt("rays{d}_ptx", .{i}), .{ .root_source_file = p });
        m.addAnonymousImport("image_ptx", .{ .root_source_file = ptx.image });
        m.addAnonymousImport("field_ptx", .{ .root_source_file = ptx.field });
    }
    return m;
}
