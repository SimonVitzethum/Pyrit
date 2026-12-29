//! C-Schnittstelle von Pyrit; Beschreibung der Funktionen in include/pyrit.h.

const std = @import("std");
const gpu = @import("gpu.zig");
const worldm = @import("world.zig");
const detail = @import("detail.zig");
const field = @import("field.zig");
pub const Section = field.Section;
pub const unseen = field.unseen;
pub const inner = field.inner;
pub const Crew = gpu.Crew;
pub const section_bytes = field.most_bytes;
comptime {
    std.debug.assert(section_bytes == 27632); // PYR_SECTION_BYTES
}
pub const Look = detail.Look;
pub const Facet = detail.Facet;
pub const Mover = worldm.Mover;
pub const Particle = dustm.Particle;
const dustm = @import("dust.zig");
pub const layer = @import("mesher.zig").layer;
const renderer = @import("renderer.zig");
const dag = @import("dag.zig");
const texture = @import("texture.zig");
const clouds = @import("clouds.zig");

pub const Info = extern struct { cells: [3]u32, width: u32, height: u32 };
pub const Material = extern struct { color: [3]f32, emission: f32 = 0, kind: u32 = 0, ior: f32 = 0 };
pub const Voxel = worldm.Voxel;
pub const Light = worldm.Light;
pub const Clouds = clouds.Clouds;
pub const Trait = extern struct { through: f32 = 0, depth: f32 = 0, loose: u32 = 0, film: f32 = 0, shimmer: f32 = 0, flicker: f32 = 0, stain: [3]f32 = .{ 1, 1, 1 } };
pub const Ripple = extern struct { position: [3]f32, age: f32, strength: f32 };
pub const Hit = worldm.Hit;
pub const Distant = worldm.Block;
pub const Camera = renderer.Camera;
pub const Settings = renderer.Settings;
pub const overlap = renderer.overlap;
pub const RenderStats = renderer.RenderStats;
pub const CommitStats = worldm.CommitStats;

const gpa = vault;
/// Für Zig: derselbe Speicher, den auch der Renderer benutzt
pub const vault = @import("vault.zig").allocator;
/// Ebenso, aber voller Nullen und in kleinen Seiten
pub const empty = @import("vault.zig").empty;
pub const system = @import("system.zig");
pub const Map = @import("map.zig").Map;

pub const Context = struct {
    g: gpu.Gpu,
    world: worldm.World,
    r: renderer.Renderer,
    textures: std.ArrayList([2]texture.Image) = .empty,
    loose: std.ArrayList(struct { [2]u64, [3]f32 }) = .empty, // aus pyr_add_texture
    glass: std.StaticBitSet(dag.max_material + 1) = .empty,
    sets: [dag.max_material + 1]texture.Set = @splat(@splat(@splat(0))), // Texturen je Material und Seite
    ready: ?Camera = null, // dafür hat `pyr_ready_render` die Szene schon aufgetragen
    tints: [dag.max_material + 1][3][3]f32 = @splat(@splat(@splat(0))), // mittlere Farbe je Material und Seite
};

fn code(e: anyerror) c_int {
    return switch (e) {
        error.NoDevice => 1,
        error.Invalid => 2,
        error.Gpu => 3,
        error.OutOfVideoMemory => 4,
        error.OutOfMemory => blk: {
            gpu.setMessage("Arbeitsspeicher reicht nicht", .{});
            break :blk 4;
        },
        error.Full => blk: {
            gpu.setMessage("Arbeitsspeicher wird knapp: der HashDAG kann nicht weiter wachsen", .{});
            break :blk 4;
        },
        else => unreachable,
    };
}
fn result(r: anytype) c_int {
    r catch |e| return code(e);
    return 0;
}
fn bad(comptime text: []const u8) c_int {
    gpu.setMessage(text, .{});
    return 2;
}

pub export fn pyr_error() [*:0]const u8 {
    return &gpu.message;
}

pub export fn pyr_create(info: *const Info, out: *?*Context) c_int {
    out.* = null;
    return result(create(info, out));
}
fn create(info: *const Info, out: *?*Context) !void {
    try checkSize(info.width, info.height);
    const c = try gpa.create(Context);
    errdefer gpa.destroy(c);
    try c.g.init();
    errdefer c.g.deinit();
    try c.g.push();
    defer c.g.pop();
    c.world = try worldm.World.init(gpa, &c.g, info.cells);
    errdefer c.world.deinit();
    c.textures = .empty;
    c.loose = .empty;
    c.tints = @splat(@splat(@splat(0)));
    c.sets = @splat(@splat(@splat(0)));
    c.r = try renderer.Renderer.init(&c.g, info.width, info.height);
    out.* = c;
}
fn checkSize(w: u32, h: u32) !void {
    if (w < 1 or h < 1 or w > 16384 or h > 16384) {
        gpu.setMessage("Bildgröße {d}x{d} liegt nicht in 1..16384", .{ w, h });
        return error.Invalid;
    }
}

pub export fn pyr_destroy(ctx: ?*Context) void {
    const c = ctx orelse return;
    c.g.push() catch return;
    _ = c.g.finish() catch {};
    c.g.sync() catch {};
    for (c.textures.items) |*t| for (t) |*i| texture.destroy(&c.g, i);
    c.textures.deinit(gpa);
    c.loose.deinit(gpa);
    c.r.deinit();
    c.world.deinit();
    c.g.pop();
    c.g.deinit();
    gpa.destroy(c);
}

pub export fn pyr_memory(c: *Context, free: *u64, total: *u64) c_int {
    free.* = c.g.freeBytes();
    total.* = c.g.gauge.total.load(.monotonic);
    return 0;
}
pub export fn pyr_set_scale(c: *Context, scale: f32) c_int {
    if (!(scale >= 0.25 and scale <= 1)) return bad("Anteil liegt nicht zwischen 1/4 und 1");
    if (scale == c.r.scale) return 0;
    const old = c.r.scale;
    c.r.scale = scale;
    resize(c, c.r.full[0], c.r.full[1]) catch |e| {
        c.r.scale = old;
        return code(e);
    };
    return 0;
}
pub export fn pyr_resize(c: *Context, width: u32, height: u32) c_int {
    return result(resize(c, width, height));
}
fn resize(c: *Context, width: u32, height: u32) !void {
    try checkSize(width, height);
    try c.g.push();
    defer c.g.pop();
    _ = try c.g.finish();
    try c.g.sync();
    try c.g.check(c.g.cu.cuCtxSynchronize()); // wer das Bild in einem eigenen Strom liest
    try c.r.resize(width, height);
}

pub export fn pyr_set_material(c: *Context, index: u32, m: *const Material) c_int {
    if (index < 1 or index > dag.max_material) return bad("Material liegt nicht in 1..4095");
    if (m.kind > 3) return bad("unbekannte Materialart");
    const index_ = if (m.ior == 0) 1.5 else m.ior;
    if (m.kind == 3 and !(index_ >= 1 and index_ <= 4)) return bad("Brechungsindex liegt nicht in 1..4");
    if (!(m.emission >= 0)) return bad("Leuchtstärke ist negativ");
    c.world.setClear(index, m.kind == 1 or m.kind == 3, m.kind == 1) catch |e| return code(e);
    const w: f32 = switch (m.kind) {
        1 => -1,
        2 => -2,
        3 => -2 - @max(index_, 1.0001) - 0.5,
        else => m.emission,
    };
    c.glass.setValue(index, m.kind == 3);
    c.r.settle = renderer.settle_frames;
    return result(setMaterial(c, index, .{ m.color[0], m.color[1], m.color[2], w }));
}
fn setMaterial(c: *Context, index: u32, v: [4]f32) !void {
    try c.g.push();
    defer c.g.pop();
    if (v[3] < -2.5) try c.g.enable(4);
    try c.g.write(c.r.palette + index * 16, std.mem.asBytes(&v));
}

/// Texturen eines Materials; seine Farbe wird deren Mittel
pub export fn pyr_set_texture(c: *Context, index: u32, faces: u32, size: u32, color: [*]const [4]u8, surface: ?[*]const [4]u8) c_int {
    if (!texture.validSize(size)) return bad(wrong_size);
    const data = gpa.alloc(u8, texture.length(size, surface != null)) catch |e| return code(e);
    defer gpa.free(data);
    const e = pyr_compress_texture(size, color, surface, data.ptr);
    return if (e != 0) e else pyr_set_compressed_texture(c, index, faces, data.ptr, data.len);
}
const wrong_size = "Kantenlänge muss eine Zweierpotenz von 4 bis 4096 sein";
pub export fn pyr_texture_bytes(size: u32, has_surface: c_int) usize {
    return if (texture.validSize(size)) texture.length(size, has_surface != 0) else 0;
}
pub export fn pyr_compress_texture(size: u32, color: [*]const [4]u8, surface: ?[*]const [4]u8, out: [*]u8) c_int {
    if (!texture.validSize(size)) return bad(wrong_size);
    const n = @as(usize, size) * size;
    texture.compress(gpa, size, color[0..n], if (surface) |s| s[0..n] else null, out[0..texture.length(size, surface != null)]) catch |e| return code(e);
    return 0;
}
pub export fn pyr_set_compressed_texture(c: *Context, index: u32, faces: u32, data: [*]const u8, bytes: usize) c_int {
    if (index < 1 or index > dag.max_material) return bad("Material liegt nicht in 1..4095");
    if (faces == 0 or faces > 7) return bad("unbekannte Seiten");
    if (!texture.check(data[0..bytes])) return bad("keine komprimierte Textur");
    return result(setTexture(c, index, faces, data[0..bytes]));
}
fn setTexture(c: *Context, index: u32, faces: u32, data: []const u8) !void {
    try c.g.push();
    defer c.g.pop();
    var x = try texture.load(&c.g, data, false);
    errdefer for (&x.images) |*i| texture.destroy(&c.g, i);
    try hang(c, index, faces, x);
}
fn hang(c: *Context, index: u32, faces: u32, x: Prepared) !void {
    try c.g.enable(1);
    try c.textures.ensureUnusedCapacity(gpa, 1);
    try place(c, index, faces, .{ x.images[0].object, x.images[1].object }, x.mean);
    c.textures.appendAssumeCapacity(x.images); // ersetzte Bilder bleiben bis zum Ende: ein Bild könnte noch laufen
}
/// Liegt schon auf der Karte, gehört aber noch zu keinem Material
pub const Prepared = texture.Loaded;
/// In jedem Faden, auch während ein Bild entsteht: Anlegen und Hochladen wartet auf den Treiber
pub export fn pyr_prepare_texture(c: *Context, data: [*]const u8, bytes: usize, out: *?*Prepared) c_int {
    out.* = null;
    if (!texture.check(data[0..bytes])) return bad("keine komprimierte Textur");
    const x = gpa.create(Prepared) catch |e| return code(e);
    c.g.push() catch |e| {
        gpa.destroy(x);
        return code(e);
    };
    defer c.g.pop();
    x.* = texture.load(&c.g, data[0..bytes], true) catch |e| {
        gpa.destroy(x);
        return code(e);
    };
    out.* = x;
    return 0;
}
/// In jedem Faden: legt leere Bilder an, aus denen sich spätere bedienen, höchstens ein Zwölftel des freien Speichers
pub export fn pyr_stock_textures(c: *Context, size: u32, count: u32) c_int {
    if (!texture.validSize(size)) return bad("Kante ist keine Zweierpotenz von 4 bis 4096");
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    c.g.rack.fill(&c.g, size, @min(count, c.g.gauge.free() / 12 / texture.length(size, true))) catch |e| return code(e);
    return 0;
}
pub export fn pyr_free_prepared_texture(c: *Context, x: ?*Prepared) void {
    const q = x orelse return;
    defer gpa.destroy(q);
    c.g.push() catch return;
    defer c.g.pop();
    for (&q.images) |*i| texture.destroy(&c.g, i);
}
/// Übernimmt `x`, wenn es gelingt
pub export fn pyr_set_prepared_texture(c: *Context, index: u32, faces: u32, x: *Prepared) c_int {
    if (index < 1 or index > dag.max_material) return bad("Material liegt nicht in 1..4095");
    if (faces == 0 or faces > 7) return bad("unbekannte Seiten");
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    hang(c, index, faces, x.*) catch |e| return code(e);
    gpa.destroy(x);
    return 0;
}
pub export fn pyr_add_prepared_texture(c: *Context, x: *Prepared, out: *u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    add(c, x.*, out) catch |e| return code(e);
    gpa.destroy(x);
    return 0;
}
pub export fn pyr_add_texture(c: *Context, data: [*]const u8, bytes: usize, out: *u32) c_int {
    if (!texture.check(data[0..bytes])) return bad("keine komprimierte Textur");
    return result(addTexture(c, data[0..bytes], out));
}
fn addTexture(c: *Context, data: []const u8, out: *u32) !void {
    try c.g.push();
    defer c.g.pop();
    var x = try texture.load(&c.g, data, false);
    errdefer for (&x.images) |*i| texture.destroy(&c.g, i);
    try add(c, x, out);
}
fn add(c: *Context, x: Prepared, out: *u32) !void {
    try c.g.enable(1);
    try c.textures.ensureUnusedCapacity(gpa, 1);
    try c.loose.ensureUnusedCapacity(gpa, 1);
    c.textures.appendAssumeCapacity(x.images);
    c.loose.appendAssumeCapacity(.{ .{ x.images[0].object, x.images[1].object }, x.mean });
    out.* = @intCast(c.loose.items.len);
}
pub export fn pyr_use_texture(c: *Context, index: u32, faces: u32, id: u32) c_int {
    if (index < 1 or index > dag.max_material) return bad("Material liegt nicht in 1..4095");
    if (faces == 0 or faces > 7) return bad("unbekannte Seiten");
    if (id == 0 or id > c.loose.items.len) return bad("unbekannte Textur");
    const settle = c.r.settle; // Bilder einer Bewegung: das Licht muss nicht neu gelernt werden
    defer c.r.settle = settle;
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    const x = c.loose.items[id - 1];
    return result(place(c, index, faces, x[0], x[1]));
}
pub export fn pyr_share_texture(c: *Context, index: u32, faces: u32, from: u32, from_face: u32) c_int {
    if (index < 1 or index > dag.max_material or from < 1 or from > dag.max_material) return bad("Material liegt nicht in 1..4095");
    if (faces == 0 or faces > 7 or @popCount(from_face) != 1 or from_face > 4) return bad("unbekannte Seiten");
    const f = @ctz(from_face);
    if (c.sets[from][f][0] == 0) return bad("dort ist keine Textur");
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(place(c, index, faces, c.sets[from][f], c.tints[from][f]));
}
/// Trägt eine Textur für Seiten eines Materials ein.
fn place(c: *Context, index: u32, faces: u32, pair: [2]u64, mean: [3]f32) !void {
    for (0..3) |f| if (faces >> @intCast(f) & 1 != 0) {
        c.sets[index][f] = pair;
    };
    try c.g.write(c.r.palette + (dag.max_material + 1) * 16 + index * @sizeOf(texture.Set), std.mem.asBytes(&c.sets[index]));
    // Die Farbe von Glas sagt, was es durchlässt, nicht was darauf ist
    c.r.settle = renderer.settle_frames;
    if (c.glass.isSet(index)) return;
    // Abpraller sehen nur diese Farbe; was von oben beschienen wird, zählt am meisten
    const old = &c.tints[index];
    for (0..3) |f| if (faces >> @intCast(f) & 1 != 0) {
        old[f] = mean;
    };
    var all: [3]f32 = undefined;
    for (&all, 0..) |*a, k| a.* = (old[0][k] * 2 + old[1][k] * 3 + old[2][k]) / 6;
    try c.g.write(c.r.palette + index * 16, std.mem.asBytes(&all));
}

pub export fn pyr_create_cell(c: *Context, voxels: *const dag.Voxels, out: *u32) c_int {
    out.* = c.world.createCell(voxels) catch |e| return code(e);
    return 0;
}
pub export fn pyr_set_cells(c: *Context, origin: *const [3]i32, size: *const [3]i32, cells: [*]const u32) c_int {
    return result(c.world.setCells(origin.*, size.*, cells));
}
pub export fn pyr_set_window(c: *Context, origin: *const [3]i32) c_int {
    return result(c.world.move(origin.*));
}
pub export fn pyr_make_distant(c: *const Context, size: *const [3]u32, cubes: [*]const u16, heights: *const [2]f32, out: *?*worldm.Block) c_int {
    out.* = c.world.makeBlock(size.*, cubes, heights.*) catch |e| return code(e);
    return 0;
}
pub export fn pyr_make_distant_smooth(c: *const Context, size: *const [3]u32, cubes: [*]const u16, fill: [*]const u8, looks: [*]const Look, look_count: u32, out: *?*worldm.Block) c_int {
    out.* = c.world.makeSmooth(size.*, cubes, fill, looks[0..look_count]) catch |e| return code(e);
    return 0;
}
pub export fn pyr_add_distant(c: *const Context, block: *worldm.Block, facets: [*]const Facet, count: u32) c_int {
    return result(c.world.addToBlock(block, facets[0..count]));
}
pub export fn pyr_detail_distance(fov_y: f32, height: u32, size: f32, points: f32) f32 {
    return detail.distance(fov_y, height, size, points);
}
pub export fn pyr_reduce_cubes(size: *const [3]u32, cubes: [*]const u16, fill: [*]const u8, looks: [*]const Look, out_cubes: [*]u16, out_fill: [*]u8) void {
    const n = @as(usize, size[0]) * size[1] * size[2];
    const m = @as(usize, size[0] / 2) * (size[1] / 2) * (size[2] / 2);
    detail.reduceCubes(size.*, cubes[0..n], fill[0..n], looks, out_cubes[0..m], out_fill[0..m]);
}
pub export fn pyr_keep_thin(size: *const [3]u32, fill: [*]const u8, out: [*]u8) void {
    const n = @as(usize, size[0]) * size[1] * size[2];
    detail.keepThin(size.*, fill[0..n], out[0..n]);
}
pub export fn pyr_reduce_cell(voxels: *align(1) const [4096]u16, looks: [*]const Look, pixel: f32, facets: [*]Facet, room: u32) u32 {
    return @intCast(detail.reduceCell(gpa, voxels, looks, pixel, facets[0..room]) catch 0);
}
pub export fn pyr_count_distant(block: *const worldm.Block) u32 {
    return @intCast(block.mesh.len());
}
pub export fn pyr_free_distant(c: *const Context, block: ?*worldm.Block) void {
    if (block) |b| c.world.freeBlock(b);
}
pub export fn pyr_set_distant(c: *Context, level: u32, at: *const [3]i32, block: ?*worldm.Block) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(c.world.setDistant(level, at.*, block));
}
pub export fn pyr_open_field(c: *Context, origin: *const [3]i32, size: *const [3]u32, cells: [*]const u32, count: u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(c.world.openField(origin.*, size.*, cells[0..count]));
}
pub export fn pyr_set_field_cell(c: *Context, index: u32, cell: u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(c.world.setFieldCell(index, cell));
}
pub export fn pyr_unpack_section(section: [*]align(8) const u8, cells: *field.Section) void {
    field.unpack(section, cells);
}
pub export fn pyr_pack_section(parts: [*]const u8, count: u32, cells: *const field.Section, out: [*]align(8) u8) usize {
    return field.pack(parts[0 .. count + 1], cells, out[0..field.most_bytes]);
}
pub export fn pyr_set_sections(c: *Context, at: [*]const [3]u32, packs: [*]const ?[*]const u8, count: u32, hidden: c_int) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(c.world.setField(at[0..count], packs[0..count], hidden != 0));
}
pub export fn pyr_open_ring(c: *Context, cell: u32, tile: u32, tiles: u32, ring: *u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    ring.* = c.world.openRing(cell, tile, tiles) catch |e| return code(e);
    return 0;
}
pub export fn pyr_set_ring_sections(c: *Context, ring: u32, at: [*]const [3]i32, packs: [*]const ?[*]const u8, count: u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(c.world.setRing(ring, at[0..count], packs[0..count]));
}
pub export fn pyr_show_ring_tile(c: *Context, ring: u32, tile: *const [2]i32, on: c_int) c_int {
    return result(c.world.showRing(ring, tile.*, on != 0));
}
pub export fn pyr_place_rings(c: *Context, to: *const [3]i64) c_int {
    return result(c.world.placeRings(to.*));
}
/// So viele Millisekunden der GPU je Bild gehen an Bauarbeit, die nicht eilt
pub export fn pyr_set_side_work(c: *Context, ms: f32) c_int {
    if (!(ms >= 0 and ms <= 1000)) return bad("Nebenarbeit liegt nicht in 0..1000 ms");
    c.world.beside_ms = ms;
    return 0;
}
/// Aus jedem Faden: solange gesetzt, hört `pyr_follow` in einem anderen Faden beim nächsten Schritt auf
pub export fn pyr_hurry(c: *Context, on: c_int) void {
    c.world.hurry.store(on != 0, .monotonic);
}
/// Abschnitte des Felds werden der Reihe nach sichtbar, nicht immer gleich mit dem nächsten `pyr_commit`:
/// Was vor `given` kam, ist zu sehen, sobald `shown` es erreicht
pub export fn pyr_field_progress(c: *const Context, given: *u64, shown: *u64) void {
    given.* = if (c.world.field) |*f| f.turn else 0;
    shown.* = if (c.world.field) |*f| f.done else 0;
}
pub export fn pyr_slide_field(c: *Context, origin: *const [3]i32) c_int {
    return result(c.world.slideField(origin.*));
}
pub export fn pyr_move_origin(c: *Context, by: *const [3]i32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    c.ready = null;
    _ = c.world.moveOrigin(by.*) catch |e| return code(e);
    c.r.moveOrigin(by.*); // im Bild ändert sich nichts: es behält alles, was es gelernt hat
    return 0;
}
pub export fn pyr_follow(c: *Context, eye: *const [3]f32, ms: f32, done: ?*c_int) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    var x = worldm.World.Changed{};
    const r = c.world.follow(eye.*, ms, &x) catch |e| return code(e);
    if (done) |d| d.* = @intFromBool(r);
    return 0;
}
pub export fn pyr_set_voxels(c: *Context, voxels: [*]const Voxel, count: usize) c_int {
    return result(c.world.setVoxels(voxels[0..count]));
}
pub export fn pyr_get_voxel(c: *Context, x: i32, y: i32, z: i32, material: *u32) c_int {
    material.* = c.world.getVoxel(x, y, z);
    return 0;
}
pub export fn pyr_raycast(c: *Context, origin: *const [3]f32, direction: *const [3]f32, max_t: f32, hit: *Hit, found: *c_int) c_int {
    const h = c.world.raycast(origin.*, direction.*, max_t) catch |e| return code(e);
    found.* = @intFromBool(h != null);
    if (h) |x| hit.* = x;
    return 0;
}

pub export fn pyr_create_shape(c: *Context, positions: [*]const [3]f32, vertex_count: u32, indices: ?[*]const u32, normals: ?[*]const [3]f32, triangle_count: u32, materials: [*]const u16, voxels: ?*const dag.Voxels, out: *u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    if (indices == null and @as(u64, triangle_count) * 3 > vertex_count) return bad("zu wenige Eckpunkte");
    out.* = c.world.createShape(positions[0..vertex_count], if (indices) |i| i[0 .. @as(usize, triangle_count) * 3] else null, if (normals) |n| n[0..vertex_count] else null, materials[0..triangle_count], voxels) catch |e| return code(e);
    return 0;
}
pub export fn pyr_create_mesh(c: *Context, positions: [*]const [3]f32, vertex_count: u32, indices: ?[*]const u32, normals: ?[*]const [3]f32, triangle_count: u32, materials: [*]const u16, out: *u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    if (indices == null and @as(u64, triangle_count) * 3 > vertex_count) return bad("zu wenige Eckpunkte");
    out.* = c.world.createMesh(positions[0..vertex_count], if (indices) |i| i[0 .. @as(usize, triangle_count) * 3] else null, if (normals) |n| n[0..vertex_count] else null, materials[0..triangle_count]) catch |e| return code(e);
    return 0;
}
pub export fn pyr_create_facet_mesh(c: *Context, facets: [*]const Facet, count: u32, out: *u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    out.* = c.world.createFacetMesh(facets[0..count]) catch |e| return code(e);
    return 0;
}
pub export fn pyr_set_movers(c: *Context, movers: ?[*]const Mover, count: u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    c.ready = null;
    return result(c.world.setMovers(if (movers) |m| m[0..count] else &.{}));
}
pub export fn pyr_set_particles(c: *Context, particles: ?[*]const Particle, count: u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    if (count != 0) c.g.enable(8) catch |e| return result(@as(gpu.Error!void, e));
    return result(c.r.dust.set(&c.g, c.r.params.eye[0..3].*, c.r.params.eye[3], if (particles) |q| q[0..count] else &.{}));
}
pub export fn pyr_set_sprite(c: *Context, index: u32, size: u32, color: [*]const [4]u8) c_int {
    if (index < 1 or index >= dustm.most_sprites) return bad("Bild liegt nicht in 1..1023");
    if (!texture.validSize(size)) return bad(wrong_size);
    return result(setSprite(c, index, size, color));
}
fn setSprite(c: *Context, index: u32, size: u32, color: [*]const [4]u8) !void {
    const data = try gpa.alloc(u8, texture.length(size, false));
    defer gpa.free(data);
    try texture.compress(gpa, size, color[0 .. @as(usize, size) * size], null, data);
    try c.g.push();
    defer c.g.pop();
    var x = try texture.load(&c.g, data, false);
    errdefer texture.destroy(&c.g, &x.images[0]);
    try c.r.dust.setSprite(&c.g, index, size, x.images[0]);
}
/// `segments` null: jeder Punkt eine Kugel
fn roundArguments(points: [*]const [4]f32, point_count: u32, segments: ?[*]const u32, count: u32, materials: [*]const u16) ?struct { []const [4]f32, ?[]const u32, []const u16 } {
    if (segments == null and count != point_count) return null;
    return .{ points[0..point_count], if (segments) |s| s[0..count] else null, materials[0..count] };
}
pub export fn pyr_create_round_shape(c: *Context, points: [*]const [4]f32, point_count: u32, segments: ?[*]const u32, count: u32, materials: [*]const u16, out: *u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    const a = roundArguments(points, point_count, segments, count, materials) orelse return bad("ohne Strecken braucht jeder Punkt ein Material");
    out.* = c.world.createRoundShape(a[0], a[1], a[2]) catch |e| return code(e);
    return 0;
}
pub export fn pyr_create_round_mesh(c: *Context, points: [*]const [4]f32, point_count: u32, segments: ?[*]const u32, count: u32, materials: [*]const u16, out: *u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    const a = roundArguments(points, point_count, segments, count, materials) orelse return bad("ohne Strecken braucht jeder Punkt ein Material");
    out.* = c.world.createRoundMesh(a[0], a[1], a[2]) catch |e| return code(e);
    return 0;
}
pub export fn pyr_destroy_mesh(c: *Context, mesh: u32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(c.world.destroyMesh(mesh));
}
pub export fn pyr_add_instance(c: *Context, mesh: u32, transform: *const [12]f32, out: *u32) c_int {
    out.* = c.world.addInstance(mesh, transform) catch |e| return code(e);
    return 0;
}
pub export fn pyr_move_instance(c: *Context, instance: u32, transform: *const [12]f32) c_int {
    return result(c.world.moveInstance(instance, transform));
}
pub export fn pyr_remove_instance(c: *Context, instance: u32) c_int {
    return result(c.world.removeInstance(instance));
}

pub export fn pyr_set_lights(c: *Context, lights: ?[*]const Light, count: u32) c_int {
    if (lights == null and count != 0) return bad("lights ist NULL");
    return result(c.world.setLights(if (lights) |l| l[0..count] else &.{}));
}
pub export fn pyr_set_sun(c: *Context, direction: *const [3]f32, color: *const [3]f32) c_int {
    const l = @sqrt(direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]);
    if (!(l > 0) or !std.math.isFinite(l)) return bad("ungültige Sonnenrichtung");
    // Rot ist im Shader das Maß für die Strahlauswahl und darf nicht 0 sein
    c.r.params.sun = .{ direction[0] / l, direction[1] / l, direction[2] / l, 0 };
    c.r.params.sun_color = .{ @max(color[0], 1e-6), color[1], color[2], 0 };
    c.r.scene_changed = true;
    return 0;
}

/// Umgebung mit size x size Bildpunkten zu je 4 Werten
pub export fn pyr_set_environment(c: *Context, size: u32, rgba: [*]const [4]f32) c_int {
    const n = pyr_environment_bytes(size);
    if (n == 0) return bad(sky_wrong);
    const ready = gpa.alloc([4]f16, n / 8) catch |e| return code(e);
    defer gpa.free(ready);
    renderer.Renderer.packSky(size, rgba[0 .. @as(usize, size) * size], ready);
    return pyr_set_packed_environment(c, size, @ptrCast(ready.ptr));
}
const sky_wrong = "Umgebung: Größe muss ein Vielfaches von 64 bis 8192 sein";
pub export fn pyr_environment_bytes(size: u32) usize {
    return if (size < renderer.low_size or size > 8192 or size % renderer.low_size != 0) 0 else renderer.Renderer.skyBytes(size);
}
/// Ohne Kontext und in jedem Faden: `out` fasst `pyr_environment_bytes(size)`
pub export fn pyr_pack_environment(size: u32, rgba: [*]const [4]f32, out: [*]u8) c_int {
    const n = pyr_environment_bytes(size);
    if (n == 0) return bad(sky_wrong);
    renderer.Renderer.packSky(size, rgba[0 .. @as(usize, size) * size], @as([*]align(1) [4]f16, @ptrCast(out))[0 .. n / 8]);
    return 0;
}
pub export fn pyr_set_packed_environment(c: *Context, size: u32, ready: [*]const u8) c_int {
    const n = pyr_environment_bytes(size);
    if (n == 0) return bad(sky_wrong);
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(c.r.setSky(size, @as([*]align(1) const [4]f16, @ptrCast(ready))[0 .. n / 8]));
}

/// Nässe auf allem mit Textur, was offen unter dem Himmel liegt, und wie dicht Tropfen in Wasser und Pfützen fallen, je 0..1
pub export fn pyr_set_wet(c: *Context, wet: f32, drops: f32) c_int {
    if (!(wet >= 0 and wet <= 1 and drops >= 0 and drops <= 1)) return bad("Nässe und Tropfen gehen von 0 bis 1");
    c.r.params.wet = wet;
    c.r.params.drops = drops;
    return 0;
}
/// Schnee, der auf allem mit Textur liegen bleibt, was offen unter dem Himmel liegt: 0 keiner, 1 geschlossene Decke
pub export fn pyr_set_snow(c: *Context, amount: f32) c_int {
    if (!(amount >= 0 and amount <= 1)) return bad("Schnee geht von 0 bis 1");
    c.r.params.snow = amount;
    return 0;
}
pub export fn pyr_set_clouds(c: *Context, x: ?*const Clouds) c_int {
    if (x) |q| {
        const sum: f64 = q.low + q.high + q.size + q.cover + q.drift[0] + q.drift[1] + q.change + q.shadow;
        if (!(q.low > 0 and q.high > q.low and q.size > 0 and q.shadow >= 0 and q.shadow <= 1) or !std.math.isFinite(sum)) return bad("ungültige Wolken");
    }
    c.r.heavens.set(if (x) |q| q.* else null);
    return 0;
}
pub export fn pyr_set_heavens(c: *Context, rainbow: f32, aurora: f32) c_int {
    if (!(rainbow >= 0 and aurora >= 0) or !std.math.isFinite(rainbow + aurora)) return bad("Regenbogen und Polarlicht sind mindestens 0");
    c.r.heavens.rainbow = rainbow;
    c.r.heavens.aurora = aurora;
    return 0;
}
pub export fn pyr_set_flash(c: *Context, position: *const [3]f32, color: *const [3]f32) c_int {
    for (color) |v| if (!(v >= 0) or !std.math.isFinite(v)) return bad("ungültiger Blitz");
    const on = color[0] + color[1] + color[2] > 0;
    c.r.params.flash_at = .{ position[0], position[1], position[2], if (on) 1 else 0 };
    c.r.params.flash_color = .{ color[0], color[1], color[2], 0 };
    return 0;
}
/// Schaum am Wasser und Ringe, die Körper darin hinterlassen
pub export fn pyr_set_foam(c: *Context, foam: f32, ripples: ?[*]const Ripple, count: u32) c_int {
    if (!(foam >= 0 and foam <= 1)) return bad("Schaum geht von 0 bis 1");
    if (ripples == null and count != 0) return bad("ripples ist NULL");
    const p = &c.r.params;
    p.foam = foam;
    p.ring_count = 0;
    // sind es zu viele, zählen die nächsten
    var far: [gpu.most_rings]f32 = undefined;
    if (ripples) |list| for (list[0..count]) |x| {
        if (!(x.age >= 0 and x.age < 1 and x.strength > 0)) continue;
        var d: f32 = 0;
        for (x.position, p.eye[0..3]) |a, b| d += (a - b) * (a - b);
        var at = p.ring_count;
        if (at == gpu.most_rings) {
            at = 0;
            for (far, 0..) |f, i| if (f > far[at]) {
                at = @intCast(i);
            };
            if (far[at] <= d) continue;
        } else p.ring_count += 1;
        far[at] = d;
        p.rings[at] = .{ x.position[0], x.position[1], x.position[2], @round(@min(x.strength, 1) * 255) + @min(x.age, 0.999) };
    };
    return 0;
}
/// Eigenheiten eines Materials, siehe pyrit.h
pub export fn pyr_set_trait(c: *Context, index: u32, t: *const Trait) c_int {
    if (index < 1 or index > dag.max_material) return bad("Material liegt nicht in 1..4095");
    for ([_]f32{ t.through, t.film, t.shimmer, t.flicker }) |v| if (!(v >= 0 and v <= 1)) return bad("Eigenheiten gehen von 0 bis 1");
    if (t.through > 0 and !(t.depth > 0) or t.film > 0 and t.shimmer > 0) return bad("Durchscheinendes braucht eine Tiefe, und Film und Schimmer schließen sich aus");
    var x = renderer.Trait{ .through = t.through, .depth = if (t.loose != 0) -t.depth else t.depth, .film = if (t.shimmer > 0) -t.shimmer else t.film };
    for (x.stain[0..3], t.stain) |*a, b| a.* = @intFromFloat(std.math.clamp(b, 0, 3.98) * 64);
    x.stain[3] = @intFromFloat(t.flicker * 255);
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    c.r.traits = true;
    return result(c.g.write(c.r.palette + (dag.max_material + 1) * (16 + @sizeOf(texture.Set)) + index * 16, std.mem.asBytes(&x)));
}
/// Zelle, die im Wind schwankt: um so viel ihr Fuß und ihre Spitze bei Stärke 1
pub export fn pyr_set_sway(c: *Context, cell: u32, low: f32, high: f32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(c.world.setSway(cell, low, high, false));
}
/// Dasselbe in einer Strömung unter Wasser: langsam und auch ohne Wind
pub export fn pyr_set_current(c: *Context, cell: u32, low: f32, high: f32) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(c.world.setSway(cell, low, high, true));
}
pub export fn pyr_set_wind(c: *Context, direction: *const [2]f32, strength: f32, time: f64) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    c.ready = null;
    return result(c.world.setWind(direction.*, strength, time));
}
pub export fn pyr_set_fog(c: *Context, density: f32, base_height: f32, half_height: f32) c_int {
    if (!(density >= 0) or !(half_height > 0) or !std.math.isFinite(density + base_height)) return bad("ungültiger Nebel");
    c.r.settle = renderer.settle_frames;
    c.r.params.fog = .{ density, 1 / half_height, base_height, 0 };
    return 0;
}

pub export fn pyr_set_ambient(c: *Context, radiance: *const [3]f32) c_int {
    for (radiance) |v| if (!(v >= 0) or !std.math.isFinite(v)) return bad("ungültiges Grundlicht");
    c.r.settle = renderer.settle_frames;
    c.r.params.ambient = .{ radiance[0], radiance[1], radiance[2], if (radiance[0] + radiance[1] + radiance[2] > 0) 1 else 0 };
    return 0;
}

const now = @import("system.zig").now;

pub export fn pyr_commit(c: *Context, stats: ?*CommitStats) c_int {
    return commit(c, null, true, stats);
}
pub export fn pyr_commit_within(c: *Context, ms: f32, show: c_int, stats: ?*CommitStats) c_int {
    return commit(c, ms, show != 0, stats);
}
fn commit(c: *Context, ms: ?f64, show: bool, stats: ?*CommitStats) c_int {
    const start = now();
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    c.ready = null;
    var x = c.world.commit(ms, show) catch |e| return code(e);
    c.r.scene_changed = c.r.scene_changed or x.scene;
    c.r.lights_changed = c.r.lights_changed or x.lights;
    x.stats.ms = @floatCast(now() - start);
    if (stats) |s| s.* = x.stats;
    return 0;
}

fn checkCommitted(c: *Context) !void {
    if (c.world.ready) return;
    gpu.setMessage("kein gültiger Stand: vorher muss pyr_commit gelingen", .{});
    return error.Invalid;
}

pub export fn pyr_render(c: *Context, camera: *const Camera, settings: ?*const Settings, stats: ?*RenderStats) c_int {
    return result(render(c, camera, settings orelse &.{}, stats));
}
fn joinWorld(c: *Context, camera: *const Camera) !void {
    try c.world.join(camera.eye, 2 * @tan(camera.fov_y / 2) / @as(f32, @floatFromInt(@max(1, c.r.params.height))));
}
fn render(c: *Context, camera: *const Camera, settings: *const Settings, stats: ?*RenderStats) !void {
    try checkCommitted(c);
    try c.g.push();
    defer c.g.pop();
    c.world.renew();
    try c.world.gatherLenses();
    try joinWorld(c, camera);
    try c.r.begin(&c.world, camera, settings);
    const s = try c.r.finish();
    if (stats) |x| x.* = s;
}
pub export fn pyr_begin_render(c: *Context, camera: *const Camera, settings: ?*const Settings) c_int {
    return result(begin(c, camera, settings orelse &.{}));
}
fn begin(c: *Context, camera: *const Camera, settings: *const Settings) !void {
    try checkCommitted(c);
    try c.g.push();
    defer c.g.pop();
    if (c.ready == null or !std.meta.eql(c.ready.?, camera.*)) try getReady(c, camera);
    c.ready = null;
    try c.r.begin(&c.world, camera, settings);
}
fn getReady(c: *Context, camera: *const Camera) !void {
    c.ready = null;
    c.world.renew();
    try c.world.gatherLenses();
    try joinWorld(c, camera);
    c.ready = camera.*;
}
pub export fn pyr_ready_render(c: *Context, camera: *const Camera) c_int {
    checkCommitted(c) catch |e| return code(e);
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(getReady(c, camera));
}
/// stream: CUstream desselben Kontexts
pub export fn pyr_follow_render(c: *Context, stream: ?*anyopaque) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(c.g.follow(@ptrCast(stream)));
}
pub export fn pyr_render_done(c: *Context) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return @intFromBool(c.g.drawn());
}
pub export fn pyr_finish_render(c: *Context, stats: ?*RenderStats) c_int {
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    const s = c.r.finish() catch |e| return code(e);
    if (stats) |x| x.* = s;
    return 0;
}

pub export fn pyr_render_reference(c: *Context, camera: *const Camera, settings: ?*const Settings, frames: u32) c_int {
    return result(reference(c, camera, settings orelse &.{}, frames));
}
fn reference(c: *Context, camera: *const Camera, settings: *const Settings, frames: u32) !void {
    try checkCommitted(c);
    try c.g.push();
    defer c.g.pop();
    try joinWorld(c, camera);
    try c.r.reference(&c.world, camera, settings, frames);
}

fn pixels(c: *Context) usize {
    return @as(usize, c.r.full[0]) * c.r.full[1];
}
pub export fn pyr_read_light(c: *Context, from_reference: c_int, rgb: [*]f32, floats: usize) c_int {
    const n = @as(usize, c.r.params.width) * c.r.params.height; // Licht gibt es nur je Strahl
    if (floats < n * 3) return bad("Puffer zu klein");
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(c.r.readLight(gpa, from_reference != 0, rgb[0 .. n * 3]));
}
pub export fn pyr_read_image(c: *Context, bgra8: [*]u8, bytes: usize) c_int {
    if (bytes < pixels(c) * 4) return bad("Puffer zu klein");
    c.g.push() catch |e| return code(e);
    defer c.g.pop();
    return result(c.g.readPicture(bgra8[0 .. pixels(c) * 4], c.r.image));
}
pub export fn pyr_image_pointer(c: *Context) u64 {
    return c.r.image;
}

test {
    _ = @import("detail.zig");
    _ = dag;
    _ = @import("mesher.zig");
    _ = @import("texture.zig");
    _ = @import("vault.zig");
    _ = @import("map.zig");
    _ = worldm;
    _ = field;
    _ = @import("ranges.zig");
    _ = @import("noise.zig");
    _ = @import("lamps.zig");
    _ = @import("memory.zig");
}
