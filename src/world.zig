//! Szene auf der GPU: Voxelwelt (HashDAG), freie Netze, Lichter.
//!
//! Die Welt ist in Abschnitte von 16^3 Zellen geteilt; ein Abschnitt entspricht
//! genau einem DAG-Knoten der Ebene 2. Er hat ein Netz aus den Außenflächen voller
//! Zellen (zusammengefasst). Jeder andere Zelleninhalt hat genau ein Netz und je
//! Vorkommen eine Instanz. Eine Formzelle bringt ihr Netz selbst mit, statt es aus Voxeln
//! zu bekommen; alles andere (teilen, instanziieren, ändern, aufräumen) ist gleich.
//!
//! Die Welt ist ein Ausschnitt, der wandern kann (`move`): Platz im DAG, in den Abschnitten und
//! im Lichtraster wiederholt sich ringförmig, darum bleibt beim Wandern alles andere liegen.
//! Dahinter setzen Fernabschnitte die Landschaft fort: Netze aus groben Würfeln mit Material am
//! Dreieck, ohne Inhalt im DAG.
//!
//! Alle Instanzen, auch freie Netze, liegen in einer Struktur. Jeder Abschnitt hat
//! darin etwas Reserve; so genügt es bei Änderungen, neue Zelleninhalte zu vernetzen
//! und die Struktur anzupassen, statt sie neu zu bauen.

const std = @import("std");
const Map = @import("map.zig").Map;
const optix = @import("optix.zig");
const mesher = @import("mesher.zig");
const caustic = @import("caustic.zig");
const detail = @import("detail.zig");
const cuda = @import("cuda.zig");
const gpu = @import("gpu.zig");
const dagm = @import("dag.zig");
const fieldm = @import("field.zig");
const Ranges = @import("ranges.zig").Ranges;
const Allocator = std.mem.Allocator;
const Gpu = gpu.Gpu;
const Dag = dagm.Dag;

pub const Error = error{ OutOfMemory, OutOfVideoMemory, Full, Gpu, NoDevice, Invalid };

/// Freie Plätze je Abschnitt und am Ende der Liste: solange sie reichen, wird die
/// Szenenstruktur nur angepasst
const spare_section = 16;
const tidy_step = 4096; // so viele unbenutzte Zellen dürfen liegen bleiben, ehe `tidy` sie vergisst
const spare_scene = 256;
/// Fertige Dreiecke zeigen kostet einen Neubau der Szene: höchstens jede so vielte Millisekunde geht dafür drauf
pub const origin_step = 1024; // so weit reichen die Stellen, die der DAG kennt, bis sie sich wiederholen
const show_share = 60;
/// So viele Abschnitte liegen gefüllt bereit, bevor ihre Netze entstehen: genug, dass die Nachbarn meist schon da sind
const ahead = 2048;
/// Das Anpassen lässt Hüllen wachsen, wenn Plätze wandern; sehr viel schlechter als ein
/// Neubau wird die Struktur, wenn sie quer durch die Welt springen. Ab dieser Summe wird
/// neu gebaut: ein neu vergebener Platz zählt `stray_slot`, eine bewegte Instanz 1.
const stray_limit = 4096;
const stray_slot = 256;
/// Beim Übernehmen vieler Änderungen: so viele Dreiecke höchstens auf einmal
const batch_triangles = 1 << 20;
/// Mit begrenzter Zeit: was der Bau von Netzen kostet, gelernt an den letzten Stapeln
const Pace = struct {
    each: f64 = 0.1, // Millisekunden je Netz
    fn cost(p: Pace, meshes: usize, triangles: usize) f64 {
        return p.each * weight(meshes, triangles) + 0.2;
    }
    fn learn(p: *Pace, meshes: usize, triangles: usize, ms: f64) void {
        if (meshes == 0) return;
        const x = @max(0, ms - 0.2) / weight(meshes, triangles);
        p.each = std.math.clamp(x, 0.03, 0.5) * 0.3 + p.each * 0.7;
    }
    fn weight(meshes: usize, triangles: usize) f64 {
        return @as(f64, @floatFromInt(meshes)) + @as(f64, @floatFromInt(triangles)) / 1024;
    }
};
const max_triangles = 1 << 28; // so viel fasst die instanceId

const lamps = @import("lamps.zig");
pub const Light = lamps.Light;
pub const light_reach = lamps.reach;
const LightCell = lamps.Cell;

const now = @import("system.zig").now;

pub const Hit = extern struct { voxel: [3]i32, normal: [3]i32, t: f32, material: u32 };
pub const Voxel = extern struct { x: i32, y: i32, z: i32, material: u32 };
pub const CommitStats = extern struct { sections: u32 = 0, instances: u32 = 0, triangles: u64 = 0, dag_bytes: u64 = 0, gpu_bytes: u64 = 0, ms: f32 = 0, waiting: u32 = 0 };

fn invalid(comptime fmt: []const u8, args: anytype) Error {
    gpu.setMessage(fmt, args);
    return error.Invalid;
}

/// Netz auf der GPU: Struktur und Bereich in der Attributtabelle
const Geometry = struct { accel: gpu.Accel = .{}, attributes: Ranges.Range = .{}, smooth: Ranges.Range = .{}, hit: u32 = 0 };
/// Deckendes und Durchsichtiges (Wasser) getrennt: Schattenstrahlen sehen nur [0]
const Pair = [2]Geometry;
const mask_of = [2]u32{ 1, 2 };
/// Was aus Dreiecken ist, trägt noch ein Bit: Strahlen können sich darauf beschränken
const mesh_mask = [2]u32{ 1 | 4, 2 };
/// Zusätzlich, wo Glas dabei ist: nur danach sucht, wer wissen will, welche Farbe das Sonnenlicht hat
const glass_mask = 8;
fn maskOf(side: usize, glass: bool) u32 {
    return if (side == 1 and glass) mesh_mask[1] | glass_mask else mesh_mask[side];
}
/// Kennzeichen eines Abschnitts in der Nummer am Dreieck
const node_section = 1 << 23;

/// Zellen mit höchstens so vielen Dreiecken stehen im Netz ihres Abschnitts statt als Instanz
const small_limit = 32;
/// `side`: Seite der Zelle, in der das Dreieck liegt (wie mesher.Cover), sonst 6
const Small = struct { triangle: mesher.Triangle, attribute: mesher.Attribute, side: u8 };

const Cell = struct {
    /// Ganz gefüllte Zellen verdecken die Flächen ihrer Nachbarn
    kind: enum { mixed, solid, clear },
    /// Seiten, die ganz deckend sind (wie mesher.Cover)
    sides: u8 = 0,
    /// Seiten, die ganz gefüllt sind, sei es auch mit Durchsichtigem: dort beginnt kein Wasser
    wet: u8 = 0,
    /// Umriss dessen, was an jeder Seite steht (0: nichts). Wo er sich gleicht, liegt keine Fläche dazwischen
    rims: [6]u32 = @splat(0),
    glass: bool = false, // enthält Glas
    shape: u32 = 0, // Nummer + 1 in `shapes`: Netz von dort statt aus den Voxeln
    uses: u32 = 0, // Vorkommen in der Welt
    refs: u32 = 0, // Abschnitte, die `shared` instanziieren (je Instanz eins)
    handle: u32 = 0,
    number: u32 = 0, // Platz in `nodes`, solange nicht `bare`
    shared: Pair = .{ .{}, .{} },
    small: ?[]const Small = null, // Netz, wenn es klein ist: erst die `solid` deckenden Dreiecke
    solid: u32 = 0,
    sized: bool = false, // `small` ist entschieden
    sway: [2]f32 = .{ 0, 0 }, // so weit trägt der Wind Fuß und Spitze
    state: enum { bare, queued, built } = .bare, // `shared` fehlt, ist vorgemerkt oder angelegt
};

/// So viele Abschnitte je Achse teilen sich höchstens ein Netz. Mehr spart beim Nachladen, kostet aber bei jeder Änderung
const group = [3]u32{ 4, 2, 4 };
const group_len = group[0] * group[1] * group[2];

const Section = struct {
    geometry: Pair = .{ .{}, .{} }, // hat er `mates`, die aller zusammen, beim ersten von ihnen
    mates: u32 = 0, // welche seiner Gruppe sich mit ihm ein Netz teilen, er selbst auch
    picked: bool = false, // steht im Stapel, der gerade entsteht
    instances: Ranges.Range = .{}, // mit Reserve
    live: u32 = 0, // davon sichtbar
    shared: []Use = &.{}, // Zellen, die nicht ganz gefüllt sind
    dirty: bool = false,
    glass: bool = false, // enthält Glas
    edited: bool = false, // war fertig und wurde geändert: das neue Netz lohnt sich sofort
    urgent: bool = true, // das alte Netz ist auch zu sehen falsch
    hidden: bool = false, // ausgeblendet, bis das neue Netz da ist
    queued: bool = false, // steht in `near_queue` oder `restless`, sein Inhalt ist noch der alte
    touched: f64 = 0, // zuletzt geändert, solange er in `restless` steht
};

/// Bis zu so vielen Abschnitten auf einmal lohnt es, ihre Netze sofort neu zu bauen
const most_direct = 12;
/// So lange muss ein Abschnitt nach einer großen Änderung ruhen, bevor er wieder ein Netz bekommt
const rest_ms = 300;

/// Vorkommen einer Zelle in einem Abschnitt; `at` = x + 16 (y + 16 z)
const Use = struct { id: u32, at: u16 };

/// Lage eines Fernabschnitts: 16^3 Würfel mit Kantenlänge 2^level ab `at` * 16 * 2^level
const DistantKey = struct { level: u32, at: [3]i32 };
/// Fertig zerlegter Fernabschnitt, noch nicht auf der GPU; ab `middle` Durchsichtiges
pub const Block = struct { size: [3]u32, mesh: mesher.Mesh = .{}, middle: u32 = 0, glass: bool = false };
const Distant = struct { geometry: Pair = .{ .{}, .{} }, slots: Ranges.Range = .{}, live: u32 = 0, pending: u32 = 0 };
pub const max_level = 10;

/// Vorgegebenes Netz einer Zelle in [0, 1]^3; `mesh.smooth` liegt schon auf der GPU
const Shape = struct { mesh: mesher.Mesh, middle: usize, handle: u32, hash: u64 };

const FreeMesh = struct { geometry: Geometry, mask: u32, instances: u32 = 0, moving: bool = false, corners: gpu.Ptr = 0, count: u32 = 0, box: [2][3]f32 = .{ @splat(0), @splat(0) }, lenses: []const caustic.Body = &.{} };
/// Liegt so auch auf der GPU: mit `corners` (Dreiecke der vorigen Haltung) bildet `matrix` sie in die
/// Welt des vorigen Bildes ab, ohne den jetzigen Ort in der Welt.
const Motion = extern struct { matrix: [12]f32, corners: gpu.Ptr, before: u32, pad: u32 = 0 };
/// Etwas Bewegtes; an `id` erkennt Pyrit es im nächsten Bild wieder
pub const Mover = extern struct { mesh: u32, id: u32, transform: [12]f32 };
const most_movers = 1 << 24;
const mover_direct = 1 << 31; // nur vom Auge aus zu sehen
const mask_direct = 16;
const mask_mover = 32;
const Movers = struct {
    count: usize = 0,
    last: std.ArrayList(struct { transform: [12]f32 = @splat(0), stamp: u32 = 0, mesh: u32 = 0, corners: gpu.Ptr = 0, index: u32 = 0 }) = .empty, // nach Nummer
    meshes: std.ArrayList(u32) = .empty, // die darin vorkommen
    stamp: u32 = 1,
    /// Eins zeigt das laufende Bild, ins andere kommt schon das nächste
    sets: [2]struct {
        instances: gpu.Buffer = .{}, // vorn die der Welt
        motion: gpu.Buffer = .{},
        base: usize = 0,
        turn: u32 = 0, // Stand der Welt darin; 0: noch keiner
        swung: bool = false, // sie stehen gebogen darin
        // der Baum darüber: jeder Satz hat seinen eigenen, denn der andere wird gerade gezeichnet
        accel: gpu.Buffer = .{},
        tree: u64 = 0,
        how: gpu.Building = .once,
        total: usize = 0,
        world: u32 = 0,
        fits: bool = false, // seit er entstand, hat sich nur wenig verschoben
    } = @splat(.{}),
    set: u1 = 0,
    shown: bool = false, // `sets[set]` gehört schon zu einem Bild
    moved: gpu.Buffer = .{},
    hauled: bool = false, // was sich bewegt, kam über `haul`
    picture: u32 = 0, // danach wurde er vorbereitet
    lone: bool = false, // das letzte Bild liest nur seinen Satz, nicht die Instanzen der Welt
    accel_handle: u64 = 0,
    base: u32 = 0, // so viele Instanzen der Welt stehen davor
    present: bool = false,
    /// Wie alles stand, als die Szene zuletzt neu gebaut wurde
    built: std.ArrayList(struct { handle: u64, at: [3]f32, per_size: f32 }) = .empty,
    adapt: bool = false, // seither nur wenig verschoben
};

const Wind = struct {
    direction: [2]f32 = .{ 1, 0 },
    strength: f32 = 0,
    time: f64 = 0,
    /// Böen und zwei schnellere Schwingungen, als Winkel: so bleibt es nach Stunden noch genau
    fn phases(q: *const Wind) [3]f32 {
        var out: [3]f32 = undefined;
        for (&out, [3]f64{ 1.5, 4.2, 3.1 }) |*x, speed| x.* = @floatCast(@mod(q.time * speed, 2 * std.math.pi));
        return out;
    }
    fn tide(q: *const Wind) f32 {
        return @floatCast(@mod(q.time * 0.8, 2 * std.math.pi));
    }
};

pub const World = struct {
    gpa: Allocator,
    g: *Gpu,
    size: [3]u32,
    origin: [3]i32 = .{ 0, 0, 0 }, // erste Zelle des Ausschnitts, Vielfache von 16
    sections_size: [3]u32,
    dag: Dag,
    cells: Cells = .empty,
    handles: std.ArrayList(u32) = .empty,
    unused: std.ArrayList(u32) = .empty,
    unused_seen: usize = 0, // so viele davon hat `freeUnused` schon angesehen
    tidy_at: usize = tidy_step, // so viele, dann räumt `tidy` auf
    sections: []Section,
    unready: []bool, // je Abschnitt: sein Netz fehlt oder ist auch zu sehen falsch (`note`)
    coming: []bool, // je Abschnitt: steht in `near_queue`, sein Inhalt kommt gleich
    early: []Early, // je Gruppe, siehe `nearestLast`
    dirty: std.ArrayList(u32) = .empty,
    dag_gpu: gpu.Buffer = .{},
    dag_uploaded: usize = 0,
    dag_moved: bool = false, // aufgeräumt, aber auf der GPU steht noch der alte Stand, den das Bild liest
    dag_limit: usize = 1 << 22, // darüber wird aufgeräumt
    /// Stand auf der GPU; Änderungen gelten erst nach dem nächsten commit
    root: u32 = 0,
    light_count: u32 = 0,
    ready: bool = false, // false: kein gültiger Stand (vor oder nach gescheitertem commit)
    retired: std.ArrayList(Geometry) = .empty, // bis zum commit noch sichtbar

    attributes: Ranges = .{},
    attributes_gpu: gpu.Growing = .{ .most = max_triangles * 8 },
    smooth: Ranges = .{},
    smooth_gpu: gpu.Growing = .{ .most = 192 << 20 },

    /// Einstieg in den DAG je Abschnitt (ab 1) und danach je vernetzter Zelle: ein
    /// Treffer beginnt dort statt an der Wurzel. Netze bleiben so gültig, wenn der DAG
    /// aufgeräumt wird und alle Verweise sich ändern.
    nodes: std.ArrayList(u32) = .empty,
    nodes_dirty: std.ArrayList(u32) = .empty,
    /// Von `follow` geändert und noch nicht zu sehen
    later_instances: std.ArrayList(Ranges.Range) = .empty,
    later_nodes: std.ArrayList(u32) = .empty,
    nodes_all: bool = true,
    nodes_gpu: gpu.Buffer = .{},
    numbers: Ranges = .{},
    clear: [dagm.max_material + 1]bool = @splat(false), // durchsichtige Materialien
    flat: [dagm.max_material + 1]bool = @splat(false), // davon Wasser: steht nicht bis zum Rand

    slots: Ranges = .{},
    instances: std.ArrayList(optix.Instance) = .empty,
    instances_dirty: std.ArrayList(Ranges.Range) = .empty,
    live: u32 = 0, // sichtbare Instanzen
    built: u32 = 0, // Plätze in `scene`
    next: gpu.Accel = .{}, // Nachfolger der Szene, noch im Bau, und so viele Netze löst er ab
    retired_next: usize = 0,
    stale: bool = false, // Instanzen auf der GPU sind neuer als die Szene
    stray: u32 = 0, // seit dem Neubau gewanderte Plätze
    nothing: gpu.Accel, // Netz unbenutzter Plätze; leere Verweise lassen sich nicht anpassen
    instances_gpu: gpu.Buffer = .{},
    scene: gpu.Accel = .{},
    /// `scene` ist nur ein Platzhalter: weht Wind, entsteht der Baum für jedes Bild neu (`join`), und
    /// einen zweiten über dasselbe sähe niemand
    hollow: bool = false,

    meshes: std.ArrayList(?FreeMesh) = .empty,
    placed: Map(u32, u32) = .empty, // Instanzplatz -> Netz
    lenses: std.ArrayList(caustic.Lens) = .empty, // Glas, das Licht bündelt, wo es steht
    lenses_stale: bool = false,
    shapes: std.ArrayList(Shape) = .empty,

    left: std.ArrayList(u32) = .empty, // Knoten verlassener Abschnitte, noch nicht abgezählt
    lights: std.ArrayList(Light) = .empty,
    lights_dirty: bool = true,
    lamps: lamps.Lamps,
    hurry: std.atomic.Value(bool) = .init(false), // aus einem anderen Faden: `follow` soll bald enden
    lights_gpu: gpu.Buffer = .{},
    grid_size: [3]u32,
    grid_gpu: gpu.Buffer = .{},

    distant: Map(DistantKey, Distant) = .empty,
    distant_queue: std.ArrayList(struct { key: DistantKey, block: *Block }) = .empty, // noch nicht auf der GPU
    sliced: bool = false, // zuletzt `commit` mit begrenzter Zeit
    sweeper: ?*Sweeper = null,
    pace: Pace = .{},
    pace_gpu: Pace = .{ .each = 0.25 },
    distant_done: usize = 0, // so viele davon sind schon gebaut
    distant_triangles: usize = 0,

    movers: Movers = .{},
    shown: gpu.Buffer = .{}, // Instanzen der sichtbaren Szene, und derer, die nebenher entsteht
    shown_next: gpu.Buffer = .{},
    seen: std.ArrayList(bool) = .empty, // je Platz in `instances_gpu`: steht dort etwas Sichtbares
    seen_list: std.ArrayList(u32) = .empty, // und welche das sind
    seen_gpu: gpu.Buffer = .{},
    wind: Wind = .{},
    wind_before: Wind = .{}, // im vorigen Bild
    flickers: bool = false, // es gibt flackernde Lichter
    swaying: bool = false, // es gibt Zellen, die er bewegt
    drifting: bool = false, // und solche, die eine Strömung bewegt
    shown_count: usize = 0,
    shown_turn: u32 = 1, // zählt, wie oft sie gewechselt haben
    shown_next_count: usize = 0,
    field: ?fieldm.Field = null,
    following: bool = false, // der Ausschnitt gehört `follow`
    covered: bool = false,
    near_queue: std.ArrayList([3]i32) = .empty, // Abschnitte, die ihm noch fehlen
    restless: std.ArrayList([3]i32) = .empty, // eben geändert: ihr Netz lohnt erst, wenn sie eine Weile gleich bleiben
    near_pending: bool = false,
    editing: bool = false,
    edits: usize = 0, // so viele Abschnitte sind seit dem letzten Übernehmen sichtbar anders
    quiet: bool = false, // was gerade geändert wird, war und bleibt verborgen
    mesh_pace: MeshPace = .{},
    near_eye: [3]f32 = @splat(0), // darum liegt der Ausschnitt; das Nächste entsteht zuerst
    near_shown: f64 = 0, // wann zuletzt etwas davon sichtbar wurde
    tile_ms: f64 = 0.4, // so lange baut die GPU an einer Kachel des Felds, gelernt
    beside_ms: f64 = 2.5, // Millisekunden der GPU je Bild für alles, was nebenher entsteht und nicht eilt: Kacheln des Felds und Netze
    spare_ms: f64 = 2.5, // was von `beside_ms` in diesem Bild noch übrig ist
    tiles_fresh: bool = true, // in diesem Bild noch keine gebaut
    ring_waits: f64 = 0, // seit wann ein Ring zurückgehalten wird; 0: keiner
    near_box: [2][2]f32 = .{ .{ 1e9, -1e9 }, .{ 1e9, -1e9 } }, // x und z: darin ist alles als Dreiecke da

    mesh: mesher.Mesh = .{}, // Arbeitsspeicher
    drafts: [2 * group_len]Draft = @splat(.{}),
    batch: Batch = .{},

    pub fn init(gpa: Allocator, g: *Gpu, size: [3]u32) Error!World {
        var n: usize = 1;
        var s: [3]u32 = undefined;
        for (&s, size) |*a, b| {
            if (b < 1 or b > dagm.extent_cells) return invalid("Weltgröße {d} liegt nicht in 1..{d}", .{ b, dagm.extent_cells });
            a.* = (b + 15) / 16;
            n *= a.*;
        }
        var grid = s; // Zweierpotenzen: der Kernel maskiert nur
        for (&grid) |*a| a.* = std.math.ceilPowerOfTwoAssert(u32, a.*);
        var d = try Dag.init(gpa);
        errdefer d.deinit();
        const unready = try gpa.alloc(bool, n);
        errdefer gpa.free(unready);
        @memset(unready, false);
        const coming = try gpa.alloc(bool, n);
        errdefer gpa.free(coming);
        @memset(coming, false);
        const early = try gpa.alloc(Early, n);
        errdefer gpa.free(early);
        const sections = try gpa.alloc(Section, n);
        errdefer gpa.free(sections);
        @memset(sections, .{});
        const nothing = try g.buildTriangles(&.{.{ .{ 0, 0, 0 }, .{ 1e-3, 0, 0 }, .{ 0, 1e-3, 0 } }});
        var nodes: std.ArrayList(u32) = .empty;
        errdefer nodes.deinit(gpa);
        try nodes.appendNTimes(gpa, 0, n + 1);
        return .{ .unready = unready, .coming = coming, .early = early, .nodes = nodes, .gpa = gpa, .g = g, .size = size, .sections_size = s, .grid_size = grid, .lamps = .{ .gpa = gpa }, .dag = d, .sections = sections, .nothing = nothing };
    }

    /// Unsichtbarer Platz; er liegt dort, wo er später gebraucht wird.
    fn hidden(w: *const World, at: [3]f32) optix.Instance {
        return .{ .transform = .{ 1, 0, 0, at[0], 0, 1, 0, at[1], 0, 0, 1, at[2] }, .instanceId = 0, .visibilityMask = 0, .traversableHandle = w.nothing.handle };
    }

    pub fn deinit(w: *World) void {
        const gpa = w.gpa;
        if (w.field) |*f| f.deinit();
        w.g.freeAccel(&w.nothing);
        w.batch.deinit(gpa);
        for (&w.drafts) |*d| d.deinit(gpa);
        for (w.sections) |*s| {
            for (&s.geometry) |*x| w.g.freeAccel(&x.accel);
            gpa.free(s.shared);
        }
        var it = w.cells.valueIterator();
        while (it.next()) |c| {
            for (&c.shared) |*x| w.g.freeAccel(&x.accel);
            if (c.small) |m| gpa.free(m);
        }
        for (w.meshes.items) |*m| if (m.*) |*x| {
            w.g.freeAccel(&x.geometry.accel);
            w.g.free(&x.corners);
            gpa.free(x.lenses);
        };
        var far = w.distant.valueIterator();
        while (far.next()) |d| for (&d.geometry) |*x| w.g.freeAccel(&x.accel);
        w.distant.deinit(gpa);
        w.lenses.deinit(gpa);
        w.seen.deinit(gpa);
        w.seen_list.deinit(gpa);
        for (w.distant_queue.items[w.distant_done..]) |q| w.freeBlock(q.block);
        for (w.retired.items) |*x| w.g.freeAccel(&x.accel);
        w.g.freeAccel(&w.next);
        w.g.freeAccel(&w.scene);
        for ([_]*gpu.Growing{ &w.attributes_gpu, &w.smooth_gpu }) |b| b.deinit(w.g);
        inline for (.{ "last", "meshes", "built" }) |f| @field(w.movers, f).deinit(gpa);
        for ([_]*gpu.Buffer{ &w.movers.sets[0].instances, &w.movers.sets[1].instances, &w.movers.sets[0].motion, &w.movers.sets[1].motion, &w.movers.moved, &w.movers.sets[0].accel, &w.movers.sets[1].accel, &w.seen_gpu, &w.shown, &w.shown_next, &w.dag_gpu, &w.nodes_gpu, &w.instances_gpu, &w.lights_gpu, &w.grid_gpu }) |b| b.deinit(w.g);
        gpa.free(w.sections);
        gpa.free(w.unready);
        gpa.free(w.coming);
        gpa.free(w.early);
        w.endSweep();
        w.dag.deinit();
        w.lamps.deinit();
        w.cells.deinit(gpa);
        w.placed.deinit(gpa);
        w.mesh.deinit(gpa);
        for (w.shapes.items) |*x| x.mesh.deinit(gpa);
        w.smooth.free.deinit(gpa);
        w.attributes.free.deinit(gpa);
        w.slots.free.deinit(gpa);
        w.numbers.free.deinit(gpa);
        inline for (.{ "left", "restless", "nodes", "nodes_dirty", "later_nodes", "later_instances", "handles", "unused", "dirty", "instances", "instances_dirty", "meshes", "shapes", "lights", "retired", "distant_queue", "near_queue" }) |f| @field(w, f).deinit(gpa);
        w.* = undefined;
    }

    // ------------------------------------------------------------ Voxel

    pub fn createCell(w: *World, v: *const dagm.Voxels) Error!u32 {
        for (v) |m| if (m > dagm.max_material) return invalid("Material {d} > {d}", .{ m, dagm.max_material });
        const id = try w.dag.makeCell(v);
        if (id == 0) return 0;
        return w.handle(id, try w.cell(id));
    }

    fn handle(w: *World, id: u32, c: *Cell) Error!u32 {
        if (c.handle == 0) {
            if (w.handles.items.len == 0) try w.handles.append(w.gpa, 0);
            try w.handles.append(w.gpa, id);
            c.handle = @intCast(w.handles.items.len - 1);
        }
        return c.handle;
    }

    /// Zelle aus einem Netz in [0, 1]^3. Im DAG steht sie vergröbert auf 16^3 Voxel (für
    /// `getVoxel` und `raycast`) mit eigener Kennung: ähnliche Formen bleiben verschieden,
    /// gleiche gibt es nur einmal.
    pub fn createShape(w: *World, positions: []const [3]f32, indices: ?[]const u32, normals: ?[]const [3]f32, materials: []const u16, voxels: ?*const dagm.Voxels) Error!u32 {
        if (voxels) |x| for (x) |m| if (m > dagm.max_material) return invalid("Material {d} > {d}", .{ m, dagm.max_material });
        const mask = try w.readMesh(positions, indices, normals, materials);
        var v: dagm.Voxels = if (voxels) |x| x.* else @splat(0);
        for (w.mesh.triangles.items, w.mesh.attributes.items) |t, a| {
            for (t) |q| for (q) |x| if (!(x >= -1e-4 and x <= 1.0001)) return invalid(sticks_out, .{});
            if (voxels == null) rasterize(&v, t, a.material);
        }
        return w.addShape(&v, mask);
    }
    const sticks_out = "Form ragt aus ihrer Zelle (0..1)";

    /// Dasselbe aus Kugeln oder runden Strecken. Ihre Enden dürfen etwas herausragen, damit
    /// sich Stäbe über Zellen fortsetzen und Stämme im Boden stecken.
    pub fn createRoundShape(w: *World, points: []const [4]f32, segments: ?[]const u32, materials: []const u16) Error!u32 {
        try w.readRound(points, segments, materials);
        var v: dagm.Voxels = @splat(0);
        for (materials, 0..) |m, i| {
            const a: @Vector(4, f32) = points[if (segments) |s| s[i] else i];
            const b: @Vector(4, f32) = if (segments) |s| points[s[i] + 1] else a;
            var lo: [3]usize = undefined;
            var hi: [3]usize = undefined;
            inline for (0..3) |k| {
                const from = @min(a[k] - a[3], b[k] - b[3]);
                const to = @max(a[k] + a[3], b[k] + b[3]);
                if (!(from >= -0.25 and to <= 1.25)) return invalid("Runde Form ragt mehr als 1/4 aus ihrer Zelle", .{});
                lo[k] = @intFromFloat(std.math.clamp(from * 16 - 0.5, 0, 15));
                hi[k] = @intFromFloat(std.math.clamp(to * 16 + 0.5, 0, 15));
            }
            const d = b - a;
            const dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            for (lo[2]..hi[2] + 1) |z| for (lo[1]..hi[1] + 1) |y| for (lo[0]..hi[0] + 1) |x| {
                const q = (@Vector(4, f32){ @floatFromInt(x), @floatFromInt(y), @floatFromInt(z), 0 } + @as(@Vector(4, f32), @splat(0.5))) / @as(@Vector(4, f32), @splat(16));
                const e = q - a;
                const t = if (dd == 0) 0 else std.math.clamp((e[0] * d[0] + e[1] * d[1] + e[2] * d[2]) / dd, 0, 1);
                const r = q - a - d * @as(@Vector(4, f32), @splat(t));
                const reach = @max(a[3] + d[3] * t, 0.5 / 16.0); // Dünnes soll nicht verschwinden
                if (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] <= reach * reach) v[dagm.voxelIndex(x, y, z)] = m;
            };
        }
        return w.addShape(&v, mesh_mask[0]);
    }

    /// Nimmt das Netz in `w.mesh` als Form auf; `v`: ihr Voxelbild
    fn addShape(w: *World, v: *const dagm.Voxels, mask: u32) Error!u32 {
        const gpa = w.gpa;
        var hash = std.hash.Wyhash.init(0);
        inline for (.{ "triangles", "attributes", "smooth", "points", "segments" }) |f| hash.update(std.mem.sliceAsBytes(@field(w.mesh, f).items));
        hash.update(std.mem.asBytes(v));
        const h = hash.final();
        for (w.shapes.items) |s| {
            if (s.hash != h) continue;
            const same = inline for (.{ "triangles", "smooth", "points", "segments" }) |f| {
                if (!std.mem.eql(u8, std.mem.sliceAsBytes(@field(w.mesh, f).items), std.mem.sliceAsBytes(@field(s.mesh, f).items))) break false;
            } else if (w.mesh.len() != s.mesh.len()) false else for (w.mesh.attributes.items, s.mesh.attributes.items) |a, b| {
                if (a.material != b.material) break false; // `index` steht dort schon
            } else true;
            if (same) return s.handle;
        }
        try w.shapes.ensureUnusedCapacity(gpa, 1);
        const tag: u32 = @intCast(w.shapes.items.len + 1);
        const id = try w.dag.makeTagged(v, tag);
        const c = try w.cell(id);
        c.kind = .mixed; // verdeckt nie die Flächen der Nachbarn
        c.sides = 0;
        c.glass = mask & glass_mask != 0;
        var mesh = mesher.Mesh{};
        errdefer mesh.deinit(gpa);
        inline for (.{ "triangles", "attributes", "smooth", "points", "segments" }) |f| try @field(mesh, f).appendSlice(gpa, @field(w.mesh, f).items);
        const r = try w.uploadSmooth(&mesh);
        errdefer w.smooth.give(gpa, r) catch {};
        const n = try w.handle(id, c);
        c.shape = tag;
        w.shapes.appendAssumeCapacity(.{ .mesh = mesh, .middle = for (mesh.attributes.items, 0..) |a, i| {
            if (w.clear[a.material]) break i;
        } else mesh.len(), .handle = n, .hash = h });
        return n;
    }

    /// Trägt ein Dreieck in ein 16^3-Raster ein; abgetastet in halber Voxelweite.
    fn rasterize(v: *dagm.Voxels, t: mesher.Triangle, material: u16) void {
        var long: f32 = 0;
        for (0..3) |a| {
            const b = t[(a + 1) % 3];
            long = @max(long, @max(@abs(b[0] - t[a][0]), @max(@abs(b[1] - t[a][1]), @abs(b[2] - t[a][2]))));
        }
        const n: usize = @intFromFloat(@ceil(long * 32) + 1);
        for (0..n + 1) |i| for (0..n + 1 - i) |j| {
            const p = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n));
            const q = @as(f32, @floatFromInt(j)) / @as(f32, @floatFromInt(n));
            var at: [3]usize = undefined;
            for (&at, 0..) |*x, a| x.* = @intFromFloat(std.math.clamp((t[0][a] * (1 - p - q) + t[1][a] * p + t[2][a] * q) * 16, 0, 15.5));
            v[dagm.voxelIndex(at[0], at[1], at[2])] = material;
        };
    }

    fn cell(w: *World, id: u32) Error!*Cell {
        const e = try w.cells.getOrPut(w.gpa, id);
        if (!e.found_existing) e.value_ptr.* = w.classify(id);
        return e.value_ptr;
    }

    fn classify(w: *const World, id: u32) Cell {
        var v: dagm.Voxels = undefined;
        w.dag.readCell(id, &v);
        var solid = true;
        var clear = true;
        var glass = false;
        for (v) |m| {
            glass = glass or w.isGlass(m);
            solid = solid and m != 0 and !w.clear[m];
            clear = clear and w.clear[m];
        }
        if (solid) return .{ .kind = .solid, .sides = mesher.covered, .wet = mesher.covered };
        if (clear) return .{ .kind = .clear, .wet = mesher.covered, .glass = glass };
        var sides: u8 = mesher.covered;
        var wet: u8 = mesher.covered;
        var outline: [6][256]bool = undefined;
        for (0..16) |a| for (0..16) |b| for ([6][3]usize{ .{ 0, a, b }, .{ 15, a, b }, .{ a, 0, b }, .{ a, 15, b }, .{ a, b, 0 }, .{ a, b, 15 } }, 0..) |q, k| {
            const m = v[dagm.voxelIndex(q[0], q[1], q[2])];
            const side = @as(u8, 1) << @intCast(k);
            if (m == 0 or w.clear[m]) sides &= ~side;
            if (m == 0) wet &= ~side;
            outline[k][16 * a + b] = m != 0;
        };
        var rims: [6]u32 = @splat(0);
        for (&rims, &outline) |*x, *o| if (std.mem.indexOfScalar(bool, o, true) != null) {
            x.* = @truncate(std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(o)) | 1);
        };
        return .{ .kind = .mixed, .sides = sides, .wet = wet, .rims = rims, .glass = glass };
    }

    fn isGlass(w: *const World, m: u32) bool {
        return w.clear[m] and !w.flat[m];
    }

    /// Ob ein Material durchsichtig ist, bestimmt die Netze; es muss vor den Voxeln feststehen.
    pub fn setClear(w: *World, material: u32, clear: bool, flat: bool) Error!void {
        w.flat[material] = flat;
        if (w.clear[material] == clear) return;
        if (w.cells.count() != 0 or w.placed.count() != 0) return invalid("Durchsichtiges muss festgelegt sein, bevor es Zellen oder Netze gibt", .{});
        w.clear[material] = clear;
    }

    fn inside(w: *const World, p: [3]i32, scale: i32) bool {
        return for (p, w.origin, w.size) |a, o, n| {
            if (a < o * scale or a >= (o + @as(i32, @intCast(n))) * scale) break false;
        } else true;
    }
    /// Platz einer Zelle im DAG
    fn wrap(p: [3]i32) [3]u32 {
        var q: [3]u32 = undefined;
        for (&q, p) |*a, b| a.* = @intCast(b & (dagm.extent_cells - 1));
        return q;
    }
    fn unwrap(w: *const World, q: [3]u32) [3]i32 {
        var p: [3]i32 = undefined;
        for (&p, q, w.origin) |*a, b, o| a.* = o + (@as(i32, @intCast(b)) - o & (dagm.extent_cells - 1));
        return p;
    }
    /// Nummer des Abschnitts, der bei Zelle 16 * `s` beginnt
    fn indexOf(w: *const World, s: [3]i32) u32 {
        const n = w.sections_size;
        var q: [3]u32 = undefined;
        for (&q, s, n) |*a, b, c| a.* = @intCast(@mod(b, @as(i32, @intCast(c))));
        return q[0] + n[0] * (q[1] + n[1] * q[2]);
    }
    fn originOf(w: *const World, index: u32) [3]i32 {
        const n = w.sections_size;
        var p: [3]i32 = undefined;
        for (&p, [3]u32{ index % n[0], index / n[0] % n[1], index / (n[0] * n[1]) }, n, w.origin) |*a, i, c, o|
            a.* = o + @mod(@as(i32, @intCast(i)) - (o >> 4), @as(i32, @intCast(c))) * 16;
        return p;
    }

    /// Verschiebt den Ausschnitt. Was ihn verlässt, wird vergessen; neu Hinzugekommenes ist leer.
    pub fn move(w: *World, to: [3]i32) Error!void {
        for (to) |a| if (a & 15 != 0 or @abs(a) > 1 << 20) return invalid("Der Ausschnitt muss bei einem Vielfachen von 16 beginnen", .{});
        var lo = w.origin;
        var hi = w.origin;
        for (&hi, w.size) |*a, n| a.* += @intCast(n);
        for (0..3) |a| {
            var from = lo;
            var until = hi;
            const edge = to[a] + @as(i32, @intCast(w.size[a]));
            if (to[a] > lo[a]) {
                until[a] = @min(hi[a], to[a]);
                lo[a] = until[a];
            } else if (edge < hi[a]) {
                from[a] = @max(lo[a], edge);
                hi[a] = from[a];
            } else continue;
            try w.leave(from, until);
        }
        w.origin = to;
        w.lights_dirty = true;
    }

    /// Leert ganze Abschnitte. Ihre Zellen zählt `settle` später ab.
    fn leave(w: *World, from: [3]i32, until: [3]i32) Error!void {
        var z = from[2];
        while (z < until[2]) : (z += 16) {
            var y = from[1];
            while (y < until[1]) : (y += 16) {
                var x = from[0];
                while (x < until[0]) : (x += 16) {
                    const q = wrap(.{ x, y, z });
                    const n = w.dag.nodeAt(q[0], q[1], q[2], 2);
                    if (n == 0) continue;
                    try w.mark(w.indexOf(.{ x >> 4, y >> 4, z >> 4 }));
                    try w.left.ensureUnusedCapacity(w.gpa, 1);
                    try w.dag.setCells(.{ .min = q, .size = .{ 16, 16, 16 } }, null);
                    w.left.appendAssumeCapacity(n);
                }
            }
        }
    }
    fn settle(w: *World, end: f64) void {
        while (w.left.items.len != 0 and now() < end) {
            var old = Run{ .w = w, .sign = -1 };
            w.dag.each(w.left.pop().?, 2, &old);
            old.flush();
        }
    }

    pub fn setCells(w: *World, origin: [3]i32, size: [3]i32, handles: [*]const u32) Error!void {
        var first: [3]u32 = undefined; // Teil vor der Naht des Rings
        const at = wrap(origin);
        for (0..3) |a| {
            if (size[a] < 1 or origin[a] < w.origin[a] or @as(i64, origin[a]) + size[a] > @as(i64, w.origin[a]) + w.size[a])
                return invalid("Quader liegt nicht in der Welt", .{});
            first[a] = @min(@as(u32, @intCast(size[a])), dagm.extent_cells - at[a]);
        }
        const n = [3]usize{ @intCast(size[0]), @intCast(size[1]), @intCast(size[2]) };
        const ids = try w.gpa.alloc(u32, n[0] * n[1] * n[2]);
        defer w.gpa.free(ids);
        for (ids, handles[0..ids.len]) |*id, h| {
            if (h != 0 and h >= w.handles.items.len) return invalid("unbekannte Zelle {d}", .{h});
            id.* = if (h == 0) 0 else w.handles.items[h];
        }
        const fresh = w.arrives(origin, size);
        try if (fresh) w.touch(.{ origin[0] + 1, origin[1] + 1, origin[2] + 1 }, .{ size[0] - 2, size[1] - 2, size[2] - 2 }) else w.touch(origin, size);
        if (first[0] == n[0] and first[1] == n[1] and first[2] == n[2]) return w.writeCells(.{ .min = at, .size = first }, ids, fresh);
        const part = try w.gpa.alloc(u32, ids.len);
        defer w.gpa.free(part);
        for (0..8) |k| {
            var box: Dag.Box = undefined;
            var skip: [3]usize = undefined;
            for (0..3) |a| {
                const second = k >> @intCast(a) & 1 != 0;
                skip[a] = if (second) first[a] else 0;
                box.min[a] = if (second) 0 else at[a];
                box.size[a] = if (second) @intCast(n[a] - first[a]) else first[a];
            }
            const count = @as(usize, box.size[0]) * box.size[1] * box.size[2];
            if (count == 0) continue;
            var i: usize = 0;
            for (0..box.size[2]) |z| for (0..box.size[1]) |y| {
                @memcpy(part[i..][0..box.size[0]], ids[skip[0] + n[0] * (skip[1] + y + n[1] * (skip[2] + z)) ..][0..box.size[0]]);
                i += box.size[0];
            };
            try w.writeCells(box, part[0..count], fresh);
        }
    }

    /// Kommen nur ganze Abschnitte hinzu, wo nichts war? Dann verlieren die Nachbarn höchstens
    /// Flächen, die nun verdeckt sind; dafür lohnt kein neues Netz.
    fn arrives(w: *const World, origin: [3]i32, size: [3]i32) bool {
        for (origin, size) |a, n| if ((a | n) & 15 != 0) return false;
        var z: i32 = 0;
        while (z < size[2]) : (z += 16) {
            var y: i32 = 0;
            while (y < size[1]) : (y += 16) {
                var x: i32 = 0;
                while (x < size[0]) : (x += 16) {
                    const q = wrap(.{ origin[0] + x, origin[1] + y, origin[2] + z });
                    if (w.dag.nodeAt(q[0], q[1], q[2], 2) != 0) return false;
                }
            }
        }
        return true;
    }

    /// Erst alles, was scheitern kann; dann ist die Änderung ganz oder gar nicht da.
    /// `fresh`: dort war nichts
    fn writeCells(w: *World, box: Dag.Box, ids: []const u32, fresh: bool) Error!void {
        const before = w.dag.root;
        try w.dag.setCells(box, ids);
        var new = Run{ .w = w, .sign = 1 };
        for (ids) |id| new.add(id);
        new.flush();
        if (before != 0 and !fresh) {
            var old = Run{ .w = w, .sign = -1 };
            for (0..box.size[2]) |z| for (0..box.size[1]) |y| for (0..box.size[0]) |x|
                old.add(w.dag.descend(before, dagm.levels, 0, box.min[0] + @as(u32, @intCast(x)), box.min[1] + @as(u32, @intCast(y)), box.min[2] + @as(u32, @intCast(z))));
            old.flush();
        }
        try w.tidy();
    }

    fn mark(w: *World, i: u32) Error!void {
        const s = &w.sections[i];
        if (w.editing and !w.quiet and (!s.dirty or !s.urgent)) s.edited = true;
        if (!w.quiet) w.sections[i].urgent = true else if (!w.sections[i].dirty) w.sections[i].urgent = false;
        if (!w.sections[i].dirty) {
            try w.dirty.append(w.gpa, i);
            w.sections[i].dirty = true;
        }
        w.note(i);
    }
    /// Nach jeder Änderung an `queued`, `dirty` oder `urgent`: `isNear` sieht jedes Bild alle durch
    /// und soll dafür nicht die ganzen Abschnitte holen
    fn note(w: *World, i: usize) void {
        const s = &w.sections[i];
        w.unready[i] = s.queued or s.dirty and s.urgent;
    }

    /// Merkt Abschnitte zum Neuvernetzen vor; auch Nachbarzellen können Flächen
    /// gewinnen oder verlieren.
    fn touch(w: *World, min: [3]i32, size: [3]i32) Error!void {
        var lo: [3]i32 = undefined;
        var hi: [3]i32 = undefined;
        for (0..3) |a| {
            lo[a] = @max(min[a] - 1, w.origin[a]) >> 4;
            hi[a] = @min(min[a] + size[a], w.origin[a] + @as(i32, @intCast(w.size[a])) - 1) >> 4;
        }
        var z = lo[2];
        while (z <= hi[2]) : (z += 1) {
            var y = lo[1];
            while (y <= hi[1]) : (y += 1) {
                var x = lo[0];
                while (x <= hi[0]) : (x += 1) try w.mark(w.indexOf(.{ x, y, z }));
            }
        }
    }

    const Run = struct {
        w: *World,
        sign: i2,
        id: u32 = 0,
        n: u32 = 0,
        pub inline fn add(r: *Run, id: u32) void {
            if (id != r.id) {
                r.flush();
                r.id = id;
            }
            r.n += 1;
        }
        fn flush(r: *Run) void {
            defer r.n = 0;
            if (r.id == 0 or r.n == 0) return;
            const c = r.w.cells.getPtr(r.id).?;
            if (r.sign > 0) c.uses += r.n else c.uses -= r.n;
            if (c.uses == 0) r.w.mayFree(r.id);
        }
    };

    /// Schlägt das Merken fehl, bleibt die Zelle nur länger liegen.
    fn mayFree(w: *World, id: u32) void {
        w.unused.append(w.gpa, id) catch {};
    }

    pub fn setVoxels(w: *World, list: []const Voxel) Error!void {
        // Nach Zellen ordnen; in jeder bleibt die Reihenfolge, der letzte Voxel gilt
        const Item = struct { group: u32, voxel: u16, material: u16 };
        const Group = struct { cell: u32, len: u32 = 0, end: u32 = 0 };
        const items = try w.gpa.alloc(Item, list.len);
        defer w.gpa.free(items);
        const order = try w.gpa.alloc(u32, list.len);
        defer w.gpa.free(order);
        var groups: std.ArrayList(Group) = .empty;
        defer groups.deinit(w.gpa);
        var find: std.AutoHashMapUnmanaged(u32, u32) = .empty;
        defer find.deinit(w.gpa);
        var last: u32 = 0;
        for (items, list) |*i, v| {
            if (!w.inside(.{ v.x, v.y, v.z }, 16)) return invalid("Voxel ({d}, {d}, {d}) liegt nicht in der Welt", .{ v.x, v.y, v.z });
            if (v.material > dagm.max_material) return invalid("Material {d} > {d}", .{ v.material, dagm.max_material });
            const q = wrap(.{ v.x >> 4, v.y >> 4, v.z >> 4 });
            const key = Dag.pathKey(q[0], q[1], q[2]);
            if (groups.items.len == 0 or groups.items[last].cell != key) {
                const e = try find.getOrPut(w.gpa, key);
                if (!e.found_existing) {
                    e.value_ptr.* = @intCast(groups.items.len);
                    try groups.append(w.gpa, .{ .cell = key });
                }
                last = e.value_ptr.*;
            }
            groups.items[last].len += 1;
            i.* = .{ .group = last, .voxel = @intCast(dagm.voxelIndex(@intCast(v.x & 15), @intCast(v.y & 15), @intCast(v.z & 15))), .material = @intCast(v.material) };
        }
        var sum: u32 = 0;
        for (groups.items) |*g| {
            g.end = sum; // wächst beim Verteilen bis zum Ende der Gruppe
            sum += g.len;
        }
        for (items, 0..) |it, i| {
            const g = &groups.items[it.group];
            order[g.end] = @intCast(i);
            g.end += 1;
        }
        std.mem.sortUnstable(Group, groups.items, {}, struct {
            fn less(_: void, a: Group, b: Group) bool {
                return a.cell < b.cell;
            }
        }.less);
        const Change = struct { old: u32, new: u32 };
        var updates: std.ArrayList(Dag.Update) = .empty;
        defer updates.deinit(w.gpa);
        var changes: std.ArrayList(Change) = .empty;
        defer changes.deinit(w.gpa);
        for (groups.items) |g| {
            const key = g.cell;
            const at = Dag.keyCell(key);
            const old = w.dag.getCell(at[0], at[1], at[2]);
            var v: dagm.Voxels = undefined;
            w.dag.readCell(old, &v);
            for (order[g.end - g.len .. g.end]) |i| v[items[i].voxel] = items[i].material;
            const new = try w.dag.makeCell(&v);
            if (new == old) continue;
            if (new != 0) _ = try w.cell(new);
            try updates.append(w.gpa, .{ .key = key, .cell = new });
            try changes.append(w.gpa, .{ .old = old, .new = new });
            try w.touch(w.unwrap(at), .{ 1, 1, 1 });
        }
        if (updates.items.len == 0) return;
        try w.dag.setMany(updates.items);
        for (changes.items) |c| {
            if (c.new != 0) w.cells.getPtr(c.new).?.uses += 1;
            if (c.old != 0) {
                const x = w.cells.getPtr(c.old).?;
                x.uses -= 1;
                if (x.uses == 0) w.mayFree(c.old);
            }
        }
        try w.tidy();
    }

    pub fn getVoxel(w: *const World, x: i32, y: i32, z: i32) u16 {
        if (!w.inside(.{ x, y, z }, 16)) return 0;
        const m = dagm.extent_cells * 16 - 1;
        return w.dag.getVoxel(@intCast(x & m), @intCast(y & m), @intCast(z & m));
    }

    pub const Sea = struct { material: u16, above: u32, open: f32 };
    /// Das Wasser, in dem ein Punkt liegt: sein Material, wie viele Voxel darüber es endet, wie viel Himmel darüber steht
    pub fn sea(w: *const World, p: [3]f32) ?Sea {
        var at: [3]i32 = undefined;
        for (&at, p) |*a, x| {
            if (!(@abs(x) < 1e6)) return null;
            a.* = @intFromFloat(@floor(x * 16));
        }
        // dicht unter der Oberfläche zählt es noch nicht: die Wellen und Schrägen darauf kennt das Raster nicht
        const m = w.liquidAt(at) orelse return null;
        if (w.liquidAt(.{ at[0], at[1] + 1, at[2] }) == null) return null;
        var above: u32 = 1;
        while (above < 4080 and w.liquidAt(.{ at[0], at[1] + @as(i32, @intCast(above)), at[2] }) != null) above += if (above & 15 == @as(u32, @intCast(-at[1] & 15)) and w.liquidAt(.{ at[0], at[1] + @as(i32, @intCast(above)) + 15, at[2] }) != null) 16 else 1;
        var open: f32 = 0;
        for (0..9) |i| {
            const d = [3]i32{ @as(i32, @intCast(i % 3)) * 8 - 8, 16, @as(i32, @intCast(i / 3)) * 8 - 8 };
            open += for (1..33) |t| {
                const s: i32 = @intCast(t);
                const v = w.getVoxel(at[0] + d[0] * s, at[1] + d[1] * s, at[2] + d[2] * s);
                if (v != 0 and !w.clear[v]) break 0;
            } else 1.0 / 9.0;
        }
        return .{ .material = m, .above = above, .open = open };
    }
    /// Auch zwischen Blättern steht Wasser, wenn es in derselben Höhe der Zelle welches gibt
    fn liquidAt(w: *const World, p: [3]i32) ?u16 {
        const m = w.getVoxel(p[0], p[1], p[2]);
        if (m == 0) return null;
        if (w.clear[m]) return if (w.flat[m]) m else null;
        for ([4][2]i32{ .{ 0, 0 }, .{ 15, 0 }, .{ 0, 15 }, .{ 15, 15 } }) |c| {
            const n = w.getVoxel((p[0] & ~@as(i32, 15)) + c[0], p[1], (p[2] & ~@as(i32, 15)) + c[1]);
            if (n != 0 and w.clear[n] and w.flat[n]) return n;
        }
        return null;
    }

    /// Erster Voxel entlang eines Strahls (3D-DDA).
    pub fn raycast(w: *const World, origin: [3]f32, direction: [3]f32, max_t: f32) Error!?Hit {
        var o: [3]f64 = undefined;
        var d: [3]f64 = undefined;
        var l: f64 = 0;
        for (0..3) |a| {
            o[a] = (@as(f64, origin[a]) - @as(f64, @floatFromInt(w.origin[a]))) * 16; // ab der Ecke des Ausschnitts
            d[a] = direction[a];
            l += d[a] * d[a];
        }
        if (!(l > 0) or !std.math.isFinite(l + o[0] + o[1] + o[2])) return invalid("ungültiger Strahl", .{});
        var t: f64 = 0;
        var end: f64 = @as(f64, max_t) * 16;
        var axis: ?usize = null;
        for (0..3) |a| { // auf die Welt begrenzen
            d[a] /= @sqrt(l);
            const edge: f64 = @floatFromInt(w.size[a] * 16);
            if (d[a] == 0) {
                if (o[a] < 0 or o[a] >= edge) return null;
                continue;
            }
            const in = ((if (d[a] > 0) 0 else edge) - o[a]) / d[a];
            const out = ((if (d[a] > 0) edge else 0) - o[a]) / d[a];
            if (in > t) {
                t = in;
                axis = a;
            }
            end = @min(end, out);
        }
        var p: [3]i32 = undefined;
        var next: [3]f64 = undefined;
        for (0..3) |a| {
            const top: i32 = @intCast(w.size[a] * 16 - 1);
            const x = o[a] + d[a] * t;
            p[a] = if (axis == a) (if (d[a] > 0) 0 else top) else @intFromFloat(std.math.clamp(@floor(x), 0, @as(f64, @floatFromInt(top))));
            const plane: f64 = @floatFromInt(p[a] + @intFromBool(d[a] > 0));
            next[a] = if (d[a] == 0) std.math.inf(f64) else (plane - o[a]) / d[a];
        }
        while (t <= end) {
            const at = [3]i32{ p[0] + w.origin[0] * 16, p[1] + w.origin[1] * 16, p[2] + w.origin[2] * 16 };
            const m = w.getVoxel(at[0], at[1], at[2]);
            if (m != 0) {
                var h = Hit{ .voxel = at, .normal = .{ 0, 0, 0 }, .t = @floatCast(t / 16), .material = m };
                if (axis) |a| h.normal[a] = if (d[a] > 0) -1 else 1;
                return h;
            }
            const a: usize = if (next[0] <= next[1] and next[0] <= next[2]) 0 else if (next[1] <= next[2]) 1 else 2;
            t = next[a];
            axis = a;
            p[a] += if (d[a] > 0) 1 else -1;
            next[a] += 1 / @abs(d[a]);
        }
        return null;
    }

    // ------------------------------------------------------------ freie Netze

    fn upload(w: *World, m: *const mesher.Mesh) Error!Geometry {
        if (m.len() == 0) return .{};
        const round = m.points.items.len != 0;
        if (w.attributes.end + m.len() >= max_triangles) return invalid("mehr als 2^28 Dreiecke", .{});
        var x = Geometry{
            .accel = if (round) try w.g.buildRound(m.points.items, m.segments.items) else try w.g.buildTriangles(m.triangles.items),
            .hit = if (!round) 0 else if (m.segments.items.len == 0) gpu.hit_sphere else gpu.hit_segment,
        };
        errdefer w.g.freeAccel(&x.accel);
        x.attributes = w.attributes.take(@intCast(m.len()));
        errdefer w.attributes.give(w.gpa, x.attributes) catch {};
        try w.attributes_gpu.grow(w.g, @as(usize, w.attributes.end) * 8);
        x.smooth = try w.uploadSmooth(m);
        errdefer w.smooth.give(w.gpa, x.smooth) catch {};
        try w.g.write(w.attributes_gpu.ptr + @as(u64, x.attributes.start) * 8, std.mem.sliceAsBytes(m.attributes.items));
        return x;
    }

    /// Lädt die Eckennormalen und trägt ihre Nummern bei den Dreiecken ein.
    fn uploadSmooth(w: *World, m: *const mesher.Mesh) Error!Ranges.Range {
        if (m.smooth.items.len == 0) return .{};
        const r = w.smooth.take(@intCast(m.smooth.items.len));
        errdefer w.smooth.give(w.gpa, r) catch {};
        if (w.smooth.end >= 1 << 24) return invalid("mehr als 2^24 Dreiecke mit Eckennormalen", .{});
        try w.smooth_gpu.grow(w.g, @as(usize, w.smooth.end) * 12);
        try w.g.write(w.smooth_gpu.ptr + @as(u64, r.start) * 12, std.mem.sliceAsBytes(m.smooth.items));
        for (m.attributes.items, 1..) |*a, i| a.index = @intCast(r.start + i);
        return r;
    }

    fn drop(w: *World, x: *Geometry) Error!void {
        w.g.freeAccel(&x.accel);
        try w.attributes.give(w.gpa, x.attributes);
        try w.smooth.give(w.gpa, x.smooth);
        x.* = .{};
    }

    /// Prüft ein Netz und legt es in `w.mesh` ab. Ergebnis: seine Strahlenmaske
    fn readMesh(w: *World, positions: []const [3]f32, indices: ?[]const u32, normals: ?[]const [3]f32, materials: []const u16) Error!u32 {
        const mesh = &w.mesh;
        mesh.clear();
        var mask: u32 = 0;
        // erst Undurchsichtiges, dann Durchsichtiges
        for ([2]bool{ false, true }) |side| for (materials, 0..) |m, i| {
            if (m <= dagm.max_material and w.clear[m] != side) continue;
            var t: mesher.Triangle = undefined;
            var corner: [3]u32 = undefined;
            for (&t, &corner, 0..) |*p, *c, k| {
                const v = if (indices) |x| x[i * 3 + k] else i * 3 + k;
                if (v >= positions.len) return invalid("Index {d} liegt nicht im Netz", .{v});
                p.* = positions[v];
                if (normals) |q| {
                    const s = @abs(q[v][0]) + @abs(q[v][1]) + @abs(q[v][2]);
                    if (!(s > 0) or !std.math.isFinite(s)) return invalid("Normale {d} ist ungültig", .{v});
                    c.* = mesher.packNormal(q[v]);
                }
            }
            if (m == 0 or m > dagm.max_material) return invalid("Material {d} liegt nicht in 1..{d}", .{ m, dagm.max_material });
            const before = mesh.len();
            try mesh.add(w.gpa, t, m);
            if (mesh.len() == before) continue; // entartet
            if (normals != null) try mesh.smooth.append(w.gpa, corner);
            mask |= maskOf(@intFromBool(w.clear[m]), w.isGlass(m));
        };
        if (mesh.len() == 0) return invalid("Netz ohne Fläche", .{});
        return mask;
    }

    /// Prüft Kugeln oder runde Strecken und legt sie in `w.mesh` ab.
    fn readRound(w: *World, points: []const [4]f32, segments: ?[]const u32, materials: []const u16) Error!void {
        const mesh = &w.mesh;
        mesh.clear();
        if (materials.len == 0) return invalid("Netz ohne Fläche", .{});
        for (points, 0..) |p, i| {
            if (!(p[3] > 0) or !std.math.isFinite(@abs(p[0]) + @abs(p[1]) + @abs(p[2]) + p[3])) return invalid("Punkt {d} ist ungültig oder hat keinen Radius", .{i});
        }
        if (segments) |s| for (s) |i| {
            if (i >= points.len or i + 1 >= points.len) return invalid("Strecke ab Punkt {d} liegt nicht im Netz", .{i});
            if (std.mem.eql(f32, points[i][0..3], points[i + 1][0..3])) return invalid("Strecke ab Punkt {d} hat keine Länge", .{i});
        };
        for (materials) |m| {
            if (m == 0 or m > dagm.max_material) return invalid("Material {d} liegt nicht in 1..{d}", .{ m, dagm.max_material });
            if (w.clear[m]) return invalid("Durchsichtiges geht nur mit Dreiecken", .{}); // Strahlen treffen Kugeln nie von innen
            try mesh.attributes.append(w.gpa, .{ .normal = if (segments == null) mesher.normal_sphere else mesher.normal_segment, .material = m });
        }
        try mesh.points.appendSlice(w.gpa, points);
        if (segments) |s| try mesh.segments.appendSlice(w.gpa, s);
    }

    pub fn createMesh(w: *World, positions: []const [3]f32, indices: ?[]const u32, normals: ?[]const [3]f32, materials: []const u16) Error!u32 {
        const mask = try w.readMesh(positions, indices, normals, materials);
        if (mask & 3 == 3) return invalid("Durchsichtiges und anderes Material brauchen getrennte Netze", .{});
        return w.addMesh(mask);
    }

    pub fn createRoundMesh(w: *World, points: []const [4]f32, segments: ?[]const u32, materials: []const u16) Error!u32 {
        try w.readRound(points, segments, materials);
        return w.addMesh(mesh_mask[0]);
    }

    fn addMesh(w: *World, mask: u32) Error!u32 {
        const i = for (w.meshes.items, 0..) |m, i| {
            if (m == null) break i;
        } else blk: {
            try w.meshes.append(w.gpa, null);
            break :blk w.meshes.items.len - 1;
        };
        for (w.mesh.attributes.items) |*a| a.material |= mesher.placed;
        w.meshes.items[i] = .{ .geometry = try w.upload(&w.mesh), .mask = mask }; // bei Fehler bleibt der Platz leer
        if (w.mesh.len() != 0) {
            var low: @Vector(3, f32) = @splat(std.math.inf(f32));
            var high = -low;
            for (w.mesh.triangles.items) |t| for (t) |v| {
                low = @min(low, @as(@Vector(3, f32), v));
                high = @max(high, @as(@Vector(3, f32), v));
            };
            w.meshes.items[i].?.box = .{ low, high };
            if (mask & glass_mask != 0) w.meshes.items[i].?.lenses = try caustic.bodies(w.gpa, w.mesh.triangles.items);
        }
        return @intCast(i);
    }

    fn getMesh(w: *World, i: u32) Error!*FreeMesh {
        if (i < w.meshes.items.len) if (w.meshes.items[i]) |*m| return m;
        return invalid("unbekanntes Netz {d}", .{i});
    }

    pub fn destroyMesh(w: *World, i: u32) Error!void {
        const m = try w.getMesh(i);
        if (m.moving) return invalid("Netz {d} bewegt sich noch", .{i});
        if (m.instances != 0) return invalid("Netz {d} hat noch {d} Instanzen", .{ i, m.instances });
        try w.retired.append(w.gpa, m.geometry); // die alte Szene zeigt noch darauf
        w.g.free(&m.corners);
        w.gpa.free(m.lenses);
        w.meshes.items[i] = null;
    }

    fn checkTransform(t: *const [12]f32) Error!void {
        const det = t[0] * (t[5] * t[10] - t[6] * t[9]) - t[1] * (t[4] * t[10] - t[6] * t[8]) + t[2] * (t[4] * t[9] - t[5] * t[8]);
        if (!(@abs(det) > 0) or !std.math.isFinite(det + t[3] + t[7] + t[11])) return invalid("Matrix ist nicht umkehrbar", .{});
    }

    pub fn addInstance(w: *World, mesh: u32, transform: *const [12]f32) Error!u32 {
        const m = try w.getMesh(mesh);
        try checkTransform(transform);
        const r = try w.takeSlots(1, .{ 0, 0, 0 });
        errdefer w.giveSlots(r) catch {};
        try w.placed.put(w.gpa, r.start, mesh);
        w.instances.items[r.start] = .{ .transform = transform.*, .instanceId = m.geometry.attributes.start, .sbtOffset = m.geometry.hit, .visibilityMask = m.mask, .traversableHandle = m.geometry.accel.handle };
        m.instances += 1;
        w.live += 1;
        w.lenses_stale = w.lenses_stale or m.lenses.len != 0;
        return r.start;
    }

    pub fn moveInstance(w: *World, i: u32, transform: *const [12]f32) Error!void {
        const mesh = w.placed.get(i) orelse return invalid("unbekannte Instanz {d}", .{i});
        try checkTransform(transform);
        const s = &w.instances.items[i];
        s.transform = transform.*;
        w.lenses_stale = w.lenses_stale or (try w.getMesh(mesh)).lenses.len != 0;
        s.instanceId = (try w.getMesh(mesh)).geometry.attributes.start;
        try w.instances_dirty.append(w.gpa, .{ .start = i, .len = 1 });
        w.stray +|= 1;
    }

    /// Trägt zusammen, was Licht bündelt; nur nach Änderungen
    pub fn gatherLenses(w: *World) Error!void {
        if (!w.lenses_stale) return;
        w.lenses.clearRetainingCapacity();
        var it = w.placed.iterator();
        while (it.next()) |e| {
            const m = if (w.meshes.items[e.value_ptr.*]) |*x| x else continue;
            for (m.lenses, 0..) |b, k| try w.lenses.append(w.gpa, .of(b, &w.instances.items[e.key_ptr.*].transform, @as(u64, e.key_ptr.*) << 32 | k));
        }
        w.lenses_stale = false;
    }

    pub fn removeInstance(w: *World, i: u32) Error!void {
        const e = w.placed.fetchRemove(i) orelse return invalid("unbekannte Instanz {d}", .{i});
        const m = try w.getMesh(e.value);
        m.instances -= 1;
        w.lenses_stale = w.lenses_stale or m.lenses.len != 0;
        w.live -= 1;
        try w.giveSlots(.{ .start = i, .len = 1 });
    }

    fn takeSlots(w: *World, n: u32, at: [3]f32) Error!Ranges.Range {
        const r = w.slots.take(n);
        errdefer w.slots.give(w.gpa, r) catch {};
        w.stray +|= n * stray_slot;
        const old = w.instances.items.len;
        if (r.start + n > old) {
            try w.instances.resize(w.gpa, r.start + n);
            @memset(w.instances.items[old..], w.hidden(at));
        }
        try w.instances_dirty.append(w.gpa, r);
        @memset(w.instances.items[r.start..][0..n], w.hidden(at));
        return r;
    }

    fn giveSlots(w: *World, r: Ranges.Range) Error!void {
        if (r.len == 0) return;
        for (w.instances.items[r.start..][0..r.len]) |*x| {
            const t = x.transform;
            x.* = w.hidden(.{ t[3], t[7], t[11] });
        }
        try w.instances_dirty.append(w.gpa, r);
        try w.slots.give(w.gpa, r);
    }

    // ------------------------------------------------------------ Bewegtes

    /// Ein Netz aus Flächen, die ihre Farbe selbst tragen können
    pub fn createFacetMesh(w: *World, facets: []const detail.Facet) Error!u32 {
        const mesh = &w.mesh;
        mesh.clear();
        for (facets) |f| {
            const own = f.material == 0 or f.material & mesher.own_color != 0;
            if (f.material & ~@as(u32, mesher.own_color) > dagm.max_material) return invalid("Material {d} > {d}", .{ f.material, dagm.max_material });
            if (!own and w.clear[f.material]) return invalid("Durchsichtiges braucht ein eigenes Netz", .{});
            const n = mesh.len();
            try mesh.add(w.gpa, f.position, @intCast(f.material));
            if (mesh.len() == n or !own) continue;
            const a = &mesh.attributes.items[n];
            a.material = mesher.own_color | @as(u16, @intCast(f.material));
            a.index = mesher.packColor(f.color);
        }
        if (mesh.len() == 0) return invalid("Netz ohne Fläche", .{});
        const bytes = std.mem.sliceAsBytes(mesh.triangles.items);
        var corners = try w.g.alloc(bytes.len);
        errdefer w.g.free(&corners);
        try w.g.write(corners, bytes);
        const count: u32 = @intCast(mesh.len());
        const i = try w.addMesh(mesh_mask[0]);
        w.meshes.items[i].?.corners = corners;
        w.meshes.items[i].?.count = count;
        return i;
    }

    /// Alles, was sich bewegt, für das nächste Bild; ersetzt das Vorige ganz. Es steht in einer
    /// eigenen kleinen Szene, die jedes Mal neu entsteht: die große rührt das nicht an.
    pub fn setMovers(w: *World, list: []const Mover) Error!void {
        const m = &w.movers;
        for (m.meshes.items) |i| if (w.meshes.items[i]) |*x| {
            x.moving = false;
        };
        m.meshes.clearRetainingCapacity();
        m.present = false;
        m.stamp +%= 1;
        if (list.len == 0) return;
        try w.g.enable(2);
        var top: u32 = 0;
        for (list) |x| top = @max(top, x.id & ~@as(u32, mover_direct));
        if (top > most_movers) return invalid("Nummer {d} > {d}", .{ top, most_movers });
        if (top >= m.last.items.len) try m.last.appendNTimes(w.gpa, .{}, top + 1 - m.last.items.len);
        // jedes Netz kommt höchstens einmal in die Liste
        try m.meshes.ensureTotalCapacity(w.gpa, w.meshes.items.len);
        const size = list.len * @sizeOf(optix.Instance);
        const moves = std.mem.alignForward(usize, size, 64);
        const moves_size = (list.len + 1) * @sizeOf(Motion); // vorn der Quader um alles
        if (m.shown) m.set ^= 1;
        m.shown = false;
        const set = &m.sets[m.set];
        set.base = if (w.scene.handle != 0) w.shown_count else 0;
        const start = set.base * @sizeOf(optix.Instance);
        const before = set.instances.ptr;
        try set.instances.reserve(w.g, start + size);
        if (set.instances.ptr != before) set.turn = 0;
        try set.motion.reserve(w.g, moves_size);
        const staged = try w.g.stage(moves + moves_size);
        const room = staged orelse try w.gpa.alignedAlloc(u8, .@"64", moves + moves_size);
        defer if (staged == null) w.gpa.free(room);
        const motion: []Motion = @alignCast(std.mem.bytesAsSlice(Motion, room[moves..]));
        motion[0] = .{ .matrix = @splat(0), .corners = 0, .before = 0 };
        var job = Placing{ .w = w, .list = list, .instances = @alignCast(std.mem.bytesAsSlice(optix.Instance, room[0..size])), .motion = motion[1..] };
        w.g.crew.run(&job, Placing.some, list.len, 1024);
        const bad = job.bad.load(.monotonic);
        if (bad != std.math.maxInt(u32)) {
            const mesh = try w.getMesh(list[bad].mesh);
            return if (mesh.geometry.hit != 0) invalid("Bewegtes geht nur mit Dreiecken", .{}) else invalid("Matrix ist nicht umkehrbar", .{});
        }
        // Verschoben um einen guten Teil der eigenen Größe: dann lohnt ein neuer Baum
        m.adapt = m.adapt and m.built.items.len == list.len and !job.other.load(.monotonic) and job.drift.load(.monotonic) < list.len * Placing.drift_unit / 2;
        if (!m.adapt) {
            for (&m.sets) |*x| x.fits = false;
            try m.built.resize(w.gpa, list.len);
            w.g.crew.run(&job, Placing.remember, list.len, 4096);
        }
        m.hauled = staged != null;
        if (staged != null) try w.g.launch(room, &.{ .{ .at = 0, .bytes = size, .to = set.instances.ptr + start }, .{ .at = moves, .bytes = moves_size, .to = set.motion.ptr } }) else {
            try w.g.write(set.instances.ptr + start, room[0..size]);
            try w.g.write(set.motion.ptr, room[moves..]);
        }
        m.count = list.len;
        m.present = true;
    }
    /// Der Teil von `setMovers`, der sich auf Fäden verteilt
    const Placing = struct {
        w: *World,
        list: []const Mover,
        instances: []optix.Instance,
        motion: []Motion,
        bad: std.atomic.Value(u32) = .init(std.math.maxInt(u32)),
        other: std.atomic.Value(bool) = .init(false), // andere Netze als im Baum
        drift: std.atomic.Value(u64) = .init(0), // Weg seit dem letzten Bau in eigenen Größen
        lock: std.atomic.Mutex = .unlocked,

        const drift_unit = 1024;

        fn some(q: *Placing, from: usize, to: usize) void {
            for (from..to) |i| if (!q.one(i)) {
                _ = q.bad.fetchMin(@intCast(i), .monotonic);
                return;
            };
            const m = &q.w.movers;
            if (!m.adapt or m.built.items.len != q.list.len) return;
            var drift: f32 = 0;
            for (from..to) |i| {
                const b = &m.built.items[i];
                const x = &q.list[i];
                if (b.handle != q.w.meshes.items[x.mesh].?.geometry.accel.handle) return q.other.store(true, .monotonic);
                const d = [3]f32{ x.transform[3] - b.at[0], x.transform[7] - b.at[1], x.transform[11] - b.at[2] };
                const way = @sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) * b.per_size;
                // ein einzelner weit weg zieht einen Ast quer durch die Szene
                if (way > 30) return q.other.store(true, .monotonic);
                drift += way;
            }
            _ = q.drift.fetchAdd(@intFromFloat(drift * drift_unit), .monotonic);
        }
        fn remember(q: *Placing, from: usize, to: usize) void {
            for (q.list[from..to], q.w.movers.built.items[from..to]) |*x, *b| {
                const mesh = &q.w.meshes.items[x.mesh].?;
                const t = &x.transform;
                var size: f32 = 0;
                for (0..3) |i| {
                    const e = (mesh.box[1][i] - mesh.box[0][i]) * @sqrt(t[i] * t[i] + t[4 + i] * t[4 + i] + t[8 + i] * t[8 + i]);
                    size += e * e;
                }
                b.* = .{ .handle = mesh.geometry.accel.handle, .at = .{ t[3], t[7], t[11] }, .per_size = 1 / @max(@sqrt(size), 1e-6) };
            }
        }
        fn use(q: *Placing, i: u32, mesh: *FreeMesh) void {
            if (@atomicLoad(bool, &mesh.moving, .monotonic) or @atomicRmw(bool, &mesh.moving, .Xchg, true, .monotonic)) return;
            while (!q.lock.tryLock()) std.atomic.spinLoopHint();
            q.w.movers.meshes.appendAssumeCapacity(i);
            q.lock.unlock();
        }
        fn one(q: *Placing, index: usize) bool {
            const w = q.w;
            const m = &w.movers;
            const x = &q.list[index];
            const o = &q.instances[index];
            const d = &q.motion[index];
            const mesh = if (x.mesh < w.meshes.items.len and w.meshes.items[x.mesh] != null) &w.meshes.items[x.mesh].? else return false;
            if (mesh.geometry.hit != 0) return false;
            q.use(x.mesh, mesh);
            const direct = x.id & mover_direct != 0;
            const id = x.id & ~@as(u32, mover_direct);
            const t = &x.transform;
            const c = [9]f32{ t[5] * t[10] - t[6] * t[9], t[2] * t[9] - t[1] * t[10], t[1] * t[6] - t[2] * t[5], t[6] * t[8] - t[4] * t[10], t[0] * t[10] - t[2] * t[8], t[2] * t[4] - t[0] * t[6], t[4] * t[9] - t[5] * t[8], t[1] * t[8] - t[0] * t[9], t[0] * t[5] - t[1] * t[4] };
            const det = t[0] * c[0] + t[1] * c[3] + t[2] * c[6];
            if (!(@abs(det) > 0) or !std.math.isFinite(det + t[3] + t[7] + t[11])) return false;
            o.* = .{ .transform = t.*, .instanceId = mesh.geometry.attributes.start, .sbtOffset = 0, .visibilityMask = if (direct) mask_direct else mask_mover, .traversableHandle = mesh.geometry.accel.handle };
            const l = &m.last.items[id];
            const known = l.stamp == m.stamp -% 1;
            defer l.* = .{ .transform = t.*, .stamp = m.stamp, .mesh = x.mesh, .corners = mesh.corners, .index = @intCast(index) };
            d.* = .{ .matrix = undefined, .corners = 0, .before = if (known) l.index + 1 else std.math.maxInt(u32) };
            if (known and l.corners != 0) if (w.meshes.items[l.mesh]) |*b| if (b.corners == l.corners and b.count == mesh.count) {
                // andere Haltung desselben Körpers: jedes Dreieck hat seinen eigenen Weg
                q.use(l.mesh, b);
                d.matrix = l.transform;
                d.corners = b.corners;
                return true;
            };
            const old = if (known) &l.transform else t; // neu: steht
            for (0..3) |i| {
                var shift = old[4 * i + 3];
                for (0..3) |j| {
                    const v = (old[4 * i] * c[j] + old[4 * i + 1] * c[3 + j] + old[4 * i + 2] * c[6 + j]) / det;
                    d.matrix[4 * i + j] = v;
                    shift -= v * t[4 * j + 3];
                }
                d.matrix[4 * i + 3] = shift;
            }
            return true;
        }
    };
    /// Bewegt sich etwas in der Welt selbst?
    fn stirs(w: *const World) bool {
        return w.drifting or (w.swaying and w.wind.strength > 0);
    }
    /// Welt und Bewegtes in einer Szene, für jedes Bild neu: so genügt jedem Strahl ein Durchlauf.
    /// Zwei Szenen nacheinander kosten bei jedem Strahl fast das Doppelte, der Neubau nur einmal.
    pub fn join(w: *World, eye: [3]f32, pixel: f32) Error!void {
        const m = &w.movers;
        m.accel_handle = 0;
        const count = if (m.present) m.count else 0;
        const base = if (w.scene.handle != 0) w.shown_count else 0;
        const windy = w.stirs() and base != 0;
        if (count == 0 and !windy and !(w.hollow and base != 0)) {
            m.lone = false;
            return;
        }
        const size = @sizeOf(optix.Instance);
        const copy = w.g.cu.cuMemcpyDtoDAsync_v2;
        // Neben dem laufenden Bild, wenn es geht: dann beginnt das nächste gleich nach ihm
        const again = m.shown and w.g.drawing and m.picture != w.g.picture; // dieser Satz gehört dem laufenden
        const stream = if (count == 0 or m.hauled) try w.lane() else w.g.stream;
        m.lone = false;
        if (stream != w.g.ahead) {
            w.g.tied = true;
            try w.g.receive();
        } else if (again) {
            const from = &m.sets[m.set];
            m.set ^= 1;
            const to = &m.sets[m.set];
            try to.instances.reserve(w.g, (base + count) * size);
            try to.motion.reserve(w.g, (count + 1) * @sizeOf(Motion));
            if (count != 0) {
                try w.g.check(copy(to.instances.ptr + base * size, from.instances.ptr + from.base * size, count * size, stream));
                try w.g.check(copy(to.motion.ptr, from.motion.ptr, (count + 1) * @sizeOf(Motion), stream));
            }
            to.base = base;
            to.turn = 0;
        }
        const set = &m.sets[m.set];
        m.shown = true;
        m.picture = w.g.picture;
        if (set.base != base) {
            // die Welt davor ist inzwischen eine andere: Platz machen
            try m.moved.reserve(w.g, count * size);
            try w.g.check(copy(m.moved.ptr, set.instances.ptr + set.base * size, count * size, stream));
            try set.instances.reserve(w.g, (base + count) * size);
            try w.g.check(copy(set.instances.ptr + base * size, m.moved.ptr, count * size, stream));
            set.base = base;
            set.turn = 0;
        }
        // im Wind schreibt der Kernel selbst alles; ist die Welt noch dieselbe, nur, was sich biegt
        const other = set.turn != w.shown_turn;
        if (base != 0 and !windy and (other or set.swung)) try w.g.check(copy(set.instances.ptr, w.shown.ptr, base * size, stream));
        set.turn = w.shown_turn;
        set.swung = windy;
        if (windy) {
            const wind = &w.wind;
            const old = if (w.wind_before.strength > 0) &w.wind_before else wind;
            const b = &w.near_box;
            try w.g.sway(stream, &.{ .from = w.shown.ptr, .to = set.instances.ptr, .count = @intCast(base), .pixel = pixel, .eye = eye, .strength = .{ wind.strength, old.strength }, .direction = wind.direction, .box = .{ b[0][0], b[0][1], b[1][0], b[1][1] }, .phase = wind.phases(), .phase_before = old.phases(), .tide = .{ wind.tide(), if (@abs(w.wind_before.time - wind.time) < 1) w.wind_before.tide() else wind.tide() }, .whole = @intFromBool(other) });
        }
        w.wind_before = w.wind;
        const total = base + count;
        const how: gpu.Building = if (total < 4096) .once else if (m.adapt and set.fits and set.how != .once and set.total == total and set.world == w.shown_turn) .adapt else .keep;
        set.tree = try w.g.buildFast(&set.accel, set.instances.ptr, total, how, set.tree, stream == w.g.ahead);
        m.accel_handle = set.tree;
        try w.g.arrive(stream);
        m.lone = true;
        set.how = how;
        set.total = total;
        set.world = w.shown_turn;
        set.fits = true;
        m.adapt = true;
        m.base = @intCast(base);
    }
    /// Wie weit der Wind (Stärke 1) Fuß und Spitze einer Zelle trägt. Gleich weit: sie schwankt als
    /// Ganzes, sonst biegt sie sich. Nur bevor sie zum ersten Mal in der Nähe steht.
    /// Mit `drift` bewegt sie eine Strömung im Wasser, ob Wind weht oder nicht.
    pub fn setSway(w: *World, cell_handle: u32, low: f32, high_: f32, drift: bool) Error!void {
        const high = if (drift) high_ + 4 else high_; // so erkennt sie der Kernel
        if (cell_handle == 0 or cell_handle >= w.handles.items.len) return invalid("Zelle {d} gibt es nicht", .{cell_handle});
        if (!(@abs(low) <= 1 and @abs(high_) <= 1)) return invalid("Zellen schwanken um höchstens 1", .{});
        const c = w.cells.getPtr(w.handles.items[cell_handle]) orelse return invalid("Zelle {d} gibt es nicht mehr", .{cell_handle});
        if (c.sway[0] == low and c.sway[1] == high) return;
        if (c.kind != .mixed) return invalid("ganz gefüllte Zellen schwanken nicht", .{});
        if (c.shape != 0 and w.shapes.items[c.shape - 1].mesh.points.items.len != 0) return invalid("runde Formen schwanken nicht", .{});
        if (c.sized or c.state != .bare) return invalid("die Zelle ist schon vernetzt", .{});
        c.sway = .{ low, high };
        if (drift) w.drifting = true else w.swaying = true;
        if (drift or w.wind.strength > 0) try w.g.enable(2);
    }
    pub fn setWind(w: *World, direction: [2]f32, strength: f32, time: f64) Error!void {
        const l = @sqrt(direction[0] * direction[0] + direction[1] * direction[1]);
        if (!(strength >= 0 and strength <= 4) or !(l > 0) or !std.math.isFinite(l + time)) return invalid("Wind braucht eine Richtung und eine Stärke von 0 bis 4", .{});
        if (strength > 0 and w.swaying) try w.g.enable(2);
        w.wind = .{ .direction = .{ direction[0] / l, direction[1] / l }, .strength = strength, .time = time };
    }
    /// Wo die Instanzen des nächsten Bilds entstehen: neben dem laufenden, wenn das sie nicht selbst liest und nichts
    /// davon schon hinter ihm wartet
    fn lane(w: *World) Error!cuda.CUstream {
        if (w.g.drawing and !w.g.tied and w.hollow and w.stirs() and w.movers.lone) return w.g.leave();
        w.g.tied = true;
        return w.g.stream;
    }
    /// Hält fest, was in der Szene zu sehen ist, die gerade gebaut wird, dicht an dicht, und nennt
    /// die Anzahl. Leere und verdeckte Plätze braucht nur der Baum, der sich anpassen lässt; in dem,
    /// der jedes Bild neu entsteht (`join`), kosteten sie Bauzeit und machten ihn schlechter.
    fn preserve(w: *World, stream: cuda.CUstream, to: *gpu.Buffer) Error!usize {
        const list = &w.seen_list;
        list.clearRetainingCapacity();
        try list.ensureTotalCapacity(w.gpa, w.built);
        for (w.seen.items[0..@min(w.built, w.seen.items.len)], 0..) |seen, i| {
            // ohne Sprung: gut die Hälfte ist zu sehen, bunt gemischt
            list.allocatedSlice()[list.items.len] = @intCast(i);
            list.items.len += @intFromBool(seen);
        }
        if (list.items.len == 0) return 0;
        // Auf eine runde Zahl aufgefüllt mit etwas Verdecktem: dahinter stehen die bewegten Dinge, und die
        // müssten sonst mit jeder Änderung umziehen
        const full = std.mem.alignForward(usize, list.items.len, 1024);
        if (std.mem.indexOfScalar(bool, w.seen.items[0..@min(w.built, w.seen.items.len)], false)) |none| try list.appendNTimes(w.gpa, @intCast(none), full - list.items.len);
        const count = list.items.len;
        try to.reserve(w.g, count * @sizeOf(optix.Instance));
        try w.seen_gpu.reserve(w.g, count * 4);
        try w.g.send(stream, w.seen_gpu.ptr, std.mem.sliceAsBytes(list.items));
        try w.g.pick(stream, w.instances_gpu.ptr, w.seen_gpu.ptr, to.ptr, @intCast(count));
        return count;
    }
    /// Merkt sich, was auf der GPU zu sehen ist: Wartendes steht dort noch nicht.
    fn noteSeen(w: *World, start: usize, until: usize) void {
        for (w.seen.items[start..until], w.instances.items[start..until]) |*s, *x| s.* = x.visibilityMask != 0;
    }

    // ------------------------------------------------------------ Feld

    /// Legt das Feld an: `size` Zellen ab `origin` (Vielfache von 16), noch leer. Seine Abschnitte
    /// nennen Zellen nach ihrer Stelle in `cells`, 0 ist leer.
    pub fn openField(w: *World, origin: [3]i32, size: [3]u32, cells: []const u32) Error!void {
        if (w.field != null) return invalid("es gibt schon ein Feld", .{});
        if (cells.len > fieldm.most_kinds) return invalid("mehr als {d} Arten von Zellen im Feld", .{fieldm.most_kinds});
        var f = fieldm.Field{ .gpa = w.gpa, .g = w.g, .origin = origin, .size = undefined };
        for (&f.frame, origin) |*a, o| a.* = -o;
        errdefer f.deinit();
        var n: usize = 1;
        for (origin, size, &f.size) |o, s, *a| {
            if (@mod(o, 16) != 0 or s == 0 or s % 16 != 0 or s > 1 << 18 or @abs(o) > 1 << 22) return invalid("Feld liegt nicht auf ganzen Abschnitten oder ist zu groß", .{});
            a.* = s / 16;
        }
        for (f.size, fieldm.wide, &f.base.count) |a, k, *b| {
            b.* = (a + k - 1) / k;
            n *= b.*;
        }
        if (n > 1 << 20) return invalid("Feld ist zu groß", .{});
        f.base.tiles = try w.gpa.alloc(fieldm.Tile, n);
        @memset(f.base.tiles, .{});
        const kinds = try w.gpa.alloc(fieldm.Kind, cells.len + 1);
        defer w.gpa.free(kinds);
        kinds[0] = .{};
        f.handles = try w.gpa.alloc(u32, cells.len + 1);
        f.handles[0] = 0;
        @memcpy(f.handles[1..], cells);
        for (cells, kinds[1..]) |c, *k| {
            k.* = try w.fieldKind(&f, c);
            if (f.filler == 0 and k.what[0][1] == fieldm.full) f.filler = c;
        }
        const shapes = try w.gpa.alloc(fieldm.Shape, 2 * kinds.len);
        defer w.gpa.free(shapes);
        for (kinds, 0..) |*k, i| for (&k.what, 0..) |*q, side| {
            if (q[1] == fieldm.full) continue;
            q[1] = @intCast(2 * i + side);
            if (i > 1 and cells[i - 1] == 0 and cells[i - 2] == 0) { // hinter den meisten Nummern steht noch nichts
                shapes[q[1]] = shapes[q[1] - 2];
                continue;
            }
            var v: dagm.Voxels = @splat(0);
            if (q[0] >> 12 != 0) w.dag.readCell(w.nodes.items[q[0] >> 12], &v);
            shapes[q[1]] = fieldm.shapeOf(&v);
            if (i != 0) shapes[q[1]][66] = try w.exactShape(&f, cells[i - 1], side);
        };
        f.shapes_gpu = try w.g.alloc(shapes.len * @sizeOf(fieldm.Shape));
        try w.g.write(f.shapes_gpu, std.mem.sliceAsBytes(shapes));
        f.kinds_gpu = try w.g.alloc(kinds.len * @sizeOf(fieldm.Kind));
        try w.g.write(f.kinds_gpu, std.mem.sliceAsBytes(kinds));
        w.field = f;
    }
    /// Tauscht, was Nummer `k` im Feld bedeutet
    pub fn setFieldCell(w: *World, k: u32, cell_handle: u32) Error!void {
        const f = if (w.field) |*f| f else return invalid("es gibt kein Feld", .{});
        if (k == 0 or k >= f.handles.len) return invalid("das Feld kennt die Nummer {d} nicht", .{k});
        var kind = try w.fieldKind(f, cell_handle);
        for (&kind.what, 0..) |*q, side| {
            if (q[1] == fieldm.full) continue;
            q[1] = @intCast(2 * k + side);
            var v: dagm.Voxels = @splat(0);
            if (q[0] >> 12 != 0) w.dag.readCell(w.nodes.items[q[0] >> 12], &v);
            var shape = fieldm.shapeOf(&v);
            shape[66] = try w.exactShape(f, cell_handle, side);
            try w.g.write(f.shapes_gpu + q[1] * @sizeOf(fieldm.Shape), std.mem.asBytes(&shape));
        }
        // Zu sehen ist das schon im nächsten Bild, nicht erst mit dem nächsten Stand der Welt: was die Nummer nennt, muss dann da sein
        try w.uploadDag();
        if (w.nodes_all or w.nodes.items.len * 4 > w.nodes_gpu.capacity) try w.uploadNodes() else for (kind.what) |q| {
            if (q[0] >> 12 != 0) try w.uploadNode(q[0] >> 12);
        }
        try w.g.write(f.kinds_gpu + k * @sizeOf(fieldm.Kind), std.mem.asBytes(&kind));
        f.handles[k] = cell_handle;
        if (f.filler == 0 and kind.what[0][1] == fieldm.full) f.filler = cell_handle;
    }
    fn exactShape(w: *World, f: *fieldm.Field, cell_handle: u32, side: usize) Error!gpu.Ptr {
        if (cell_handle == 0) return 0;
        const c = w.cells.getPtr(w.handles.items[cell_handle]) orelse return 0;
        return if (c.shape == 0) 0 else f.putExact(cell_handle, &w.shapes.items[c.shape - 1].mesh, &w.clear, side);
    }
    fn fieldKind(w: *World, f: *fieldm.Field, cell_handle: u32) Error!fieldm.Kind {
        var out = fieldm.Kind{};
        if (cell_handle == 0) return out;
        if (cell_handle >= w.handles.items.len) return invalid("unbekannte Zelle {d}", .{cell_handle});
        var v: dagm.Voxels = undefined;
        w.dag.readCell(w.handles.items[cell_handle], &v);
        for (&out.what, [2]bool{ false, true }) |*k, clear| {
            var part: dagm.Voxels = undefined;
            var full = true;
            var one: ?u16 = null; // das einzige Material
            for (v, &part) |m, *q| {
                q.* = if (w.clear[m] == clear) m else 0;
                full = full and q.* != 0;
                if (q.* != 0) one = if (one == null or one.? == q.*) q.* else 0;
            }
            const h = try w.createCell(&part);
            if (h == 0) continue;
            const id = w.handles.items[h];
            const i = w.sections.len + 1 + w.numbers.take(1).start;
            if (i >= 1 << 20) return invalid("zu viele verschiedene Zellen", .{});
            if (i >= w.nodes.items.len) try w.nodes.resize(w.gpa, i + 1);
            try w.setNode(i, id);
            try f.numbers.append(w.gpa, .{ @intCast(i), id });
            k.* = .{ @as(u32, @intCast(i)) << 12 | (one orelse 0), if (full) fieldm.full else 0 };
        }
        return out;
    }
    /// Ein weiteres Raster mit Zellen von `cell` Einheiten, das um das Feld oder über ihm liegt
    pub fn openRing(w: *World, size: u32, tile: u32, tiles: u32) Error!u32 {
        const f = if (w.field) |*f| f else return invalid("es gibt kein Feld", .{});
        if (size == 0 or size > 1 << 12 or tile == 0 or tile > 16 or tiles == 0 or tiles > 512) return invalid("Ring: Zelle, Kachel oder Zahl der Kacheln geht nicht", .{});
        const list = try w.gpa.alloc(fieldm.Tile, tiles * tiles);
        errdefer w.gpa.free(list);
        @memset(list, .{});
        try f.rings.append(w.gpa, .{ .tiles = list, .count = .{ tiles, 1, tiles }, .wide = .{ tile, 32, tile }, .cell = size, .ring = true });
        return @intCast(f.rings.items.len - 1);
    }
    fn ringOf(w: *World, ring: u32) Error!*fieldm.Grid {
        const f = if (w.field) |*f| f else return invalid("es gibt kein Feld", .{});
        return if (ring < f.rings.items.len) &f.rings.items[ring] else invalid("es gibt keinen Ring {d}", .{ring});
    }
    pub fn setRing(w: *World, ring: u32, at: []const [3]i32, packs: []const ?[*]const u8) Error!void {
        const g = try w.ringOf(ring);
        for (at) |q| if (q[1] < 0 or q[1] >= g.wide[1]) return invalid("Abschnitt {any} liegt über oder unter dem Ring", .{q});
        try w.field.?.set(g, at, packs);
    }
    /// Wo in der Szene der Punkt liegt, ab dem die Stellen aller Ringe zählen
    pub fn placeRings(w: *World, to: [3]i64) Error!void {
        const f = if (w.field) |*f| f else return invalid("es gibt kein Feld", .{});
        if (std.mem.eql(i64, &f.shift, &to)) return;
        f.shift = to;
        for (f.rings.items) |*g| for (g.tiles, 0..) |*t, i| if (t.slots.len != 0) {
            const at = f.tileAt(g, i);
            for (w.instances.items[t.slots.start..][0..t.slots.len]) |*x| for (0..3) |a| {
                x.transform[4 * a + 3] = at[a];
            };
            try w.instances_dirty.append(w.gpa, t.slots);
        };
    }
    /// Das Feld beginnt jetzt bei `to`; was darin bleibt, rührt sich nicht
    pub fn slideField(w: *World, to: [3]i32) Error!void {
        const f = if (w.field) |*f| f else return invalid("es gibt kein Feld", .{});
        try f.slide(to);
    }
    /// Der Nullpunkt der Szene rückt um `by`. Alles behält seinen Platz in der Welt und hat danach
    /// andere Koordinaten. Sofort sichtbar.
    pub fn moveOrigin(w: *World, by: [3]i32) Error!Changed {
        const f = if (w.field) |*f| f else return invalid("ohne Feld bleibt der Nullpunkt, wo er ist", .{});
        for (by, 0..) |d, a| if (@mod(d, origin_step) != 0 or @abs(d) > 1 << 20 or a == 1 and d != 0) return invalid("der Nullpunkt rückt nur waagerecht um Vielfache von {d}", .{origin_step});
        for (w.sections_size) |n| std.debug.assert(origin_step / 16 % n == 0);
        var d: [3]f32 = undefined;
        for (&d, by) |*a, b| a.* = @floatFromInt(b);
        for (w.instances.items) |*x| for (0..3) |a| {
            x.transform[4 * a + 3] -= d[a];
        };
        for (w.movers.last.items) |*x| for (0..3) |a| {
            x.transform[4 * a + 3] -= d[a];
        };
        for (w.lights.items) |*l| for (&l.position, d) |*a, b| {
            a.* -= b;
        };
        w.lights_dirty = true;
        for ([_][][3]i32{ w.near_queue.items, w.restless.items }) |list| for (list) |*s| for (s, by) |*a, b| {
            a.* -= @divExact(b, 16);
        };
        for (0..3) |a| {
            w.near_eye[a] -= d[a];
            w.origin[a] -= by[a];
            f.origin[a] -= by[a];
            f.frame[a] += by[a];
            f.shift[a] -= by[a];
        }
        for (&w.near_box, 0..) |*b, k| for (b) |*a| {
            if (@abs(a.*) < 1e9) a.* -= d[2 * k];
        };
        w.instances_dirty.clearRetainingCapacity();
        try w.instances_dirty.append(w.gpa, .{ .start = 0, .len = @intCast(w.instances.items.len) });
        return w.commit(null, true);
    }
    /// Zeigt oder verbirgt eine Kachel; ihr Inhalt bleibt
    pub fn showRing(w: *World, ring: u32, tile: [2]i32, on: bool) Error!void {
        const g = try w.ringOf(ring);
        const t = &g.tiles[g.tileOf(.{ tile[0] * @as(i32, @intCast(g.wide[0])), 0, tile[1] * @as(i32, @intCast(g.wide[2])) })];
        if (t.near == !on) return;
        t.near = !on;
        if (t.slots.len == 0) return;
        for (w.instances.items[t.slots.start..][0..2], t.accel, 0..) |*x, a, side| x.visibilityMask = if (!on or a.handle == 0) 0 else mask_of[side];
        // erst mit dem Nächsten, das ganz zu sehen ist: eine Änderung mitten im Flug zeigt noch nicht, was
        // an die Stelle der Kachel tritt
        try w.later_instances.append(w.gpa, t.slots);
        if (w.ring_waits == 0) w.ring_waits = now();
    }
    pub fn setField(w: *World, at: []const [3]u32, packs: []const ?[*]const u8, unseen: bool) Error!void {
        const f = if (w.field) |*f| f else return invalid("es gibt kein Feld", .{});
        const signed = try w.gpa.alloc([3]i32, at.len);
        defer w.gpa.free(signed);
        for (signed, at) |*o, q| {
            for (o, q, f.size) |*a, b, n| {
                if (b >= n) return invalid("Abschnitt {any} liegt außerhalb des Felds", .{q});
                a.* = @intCast(b);
            }
            o.* = f.seatOf(o.*);
        }
        // Was dasselbe noch einmal ist, etwa vorab berechnetes Gelände, das nun wirklich eintrifft, behält sein Netz
        const same = try w.gpa.alloc(bool, at.len);
        defer w.gpa.free(same);
        var changed: usize = 0;
        for (same, at, packs) |*x, q, new| {
            var s: [3]i32 = undefined;
            for (&s, q, f.origin) |*a, b, o| a.* = @divExact(o, 16) + @as(i32, @intCast(b));
            const old = f.packAt(s);
            x.* = if (old != null and new != null) fieldm.equal(old.?, new.?) else old == null and new == null;
            changed += @intFromBool(!x.*);
        }
        f.hasty = !unseen;
        defer f.hasty = false;
        try f.set(&f.base, signed, packs);
        // was davon im Ausschnitt liegt, auch dort
        w.quiet = unseen;
        // Wenige Abschnitte bekommen ihr Netz sofort. Bei vielen zeigt das Feld das Neue, und die
        // Netze folgen in Scheiben: dann kostet es kaum mehr, ob ein Haus verschwindet oder ein Berg
        if (!unseen) w.edits += changed;
        const late = !unseen and w.edits > most_direct;
        w.editing = true;
        defer {
            w.quiet = false;
            w.editing = false;
        }
        for (at, same) |q, kept| {
            if (kept) continue;
            var s: [3]i32 = undefined;
            for (&s, q, f.origin) |*a, b, o| a.* = @divExact(o, 16) + @as(i32, @intCast(b));
            if (!w.following or !w.holds(s)) continue;
            const x = &w.sections[w.indexOf(s)];
            if (late) {
                try w.conceal(x);
                x.touched = now();
            }
            if (x.queued) continue;
            if (late) {
                try w.restless.append(w.gpa, s);
                x.queued = true;
                w.note(w.indexOf(s));
            } else try w.fillSection(s);
            w.near_pending = true;
        }
    }
    /// Blendet Abschnitte aus, deren Netz nicht mehr stimmt.
    fn hideOld(w: *World) Error!void {
        for (w.dirty.items) |i| {
            const s = &w.sections[i];
            if (s.urgent) try w.conceal(s);
        }
    }
    fn conceal(w: *World, s: *Section) Error!void {
        const index: u32 = @intCast((@intFromPtr(s) - @intFromPtr(w.sections.ptr)) / @sizeOf(Section));
        if (s.mates != 0) try w.concealOne(&w.sections[w.mate(index, @ctz(s.mates)).?]); // dort hängt das Netz
        try w.concealOne(s);
    }
    fn concealOne(w: *World, s: *Section) Error!void {
        if (s.hidden or s.instances.len == 0) return;
        for (w.instances.items[s.instances.start..][0..s.instances.len]) |*x| x.visibilityMask = 0;
        try w.instances_dirty.append(w.gpa, s.instances);
        s.hidden = true;
    }
    fn enqueue(w: *World, s: [3]i32) Error!void {
        try w.near_queue.append(w.gpa, s);
        w.sections[w.indexOf(s)].queued = true;
        w.coming[w.indexOf(s)] = true;
        w.note(w.indexOf(s));
    }
    fn holds(w: *const World, s: [3]i32) bool {
        for (s, w.origin, w.size) |a, o, n| if (a * 16 < o or a * 16 + 16 > o + @as(i32, @intCast(n))) return false;
        return true;
    }
    /// Legt einen Abschnitt des Felds in den Ausschnitt.
    fn fillSection(w: *World, s: [3]i32) Error!void {
        const f = &w.field.?;
        var cells: fieldm.Section = undefined;
        if (f.packAt(s)) |d| fieldm.unpack(d, &cells) else @memset(&cells, 0);
        var ids: [4096]u32 = undefined;
        for (cells, &ids) |k, *id| id.* = if (k == fieldm.unseen) f.filler else f.handles[k & ~@as(u16, fieldm.inner)];
        const at = [3]i32{ s[0] * 16, s[1] * 16, s[2] * 16 };
        const q = wrap(at);
        const node = w.dag.nodeAt(q[0], q[1], q[2], 2);
        if (!w.editing and node == 0) return w.setCells(at, .{ 16, 16, 16 }, &ids);
        // nur der Quader, in dem sich etwas ändert: sonst entstünden alle Nachbarn mit neu
        var lo = [3]usize{ 16, 16, 16 };
        var hi = [3]usize{ 0, 0, 0 };
        for (ids, 0..) |id, i| {
            const o = [3]usize{ i & 15, i >> 4 & 15, i >> 8 };
            const old = if (node == 0) 0 else w.dag.descend(node, 2, 0, @intCast(o[0]), @intCast(o[1]), @intCast(o[2]));
            if (old == (if (id == 0) 0 else w.handles.items[id])) continue;
            for (&lo, &hi, o) |*a, *b, k| {
                a.* = @min(a.*, k);
                b.* = @max(b.*, k + 1);
            }
        }
        if (hi[0] == 0) return;
        const n = [3]usize{ hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2] };
        var part: [4096]u32 = undefined;
        for (0..n[2]) |z| for (0..n[1]) |y| @memcpy(part[n[0] * (y + n[1] * z) ..][0..n[0]], ids[lo[0] + 16 * (lo[1] + y + 16 * (lo[2] + z)) ..][0..n[0]]);
        try w.setCells(.{ at[0] + @as(i32, @intCast(lo[0])), at[1] + @as(i32, @intCast(lo[1])), at[2] + @as(i32, @intCast(lo[2])) }, .{ @intCast(n[0]), @intCast(n[1]), @intCast(n[2]) }, &part);
    }

    /// Hält den Ausschnitt um `eye`: dort liegt das Feld zusätzlich als Dreiecke vor, die RT-Kerne
    /// ohne Programm schneiden. Das ändert nur die Zeit je Bild, nie das Bild. Arbeitet etwa `ms`
    /// Millisekunden; true: es ist nichts mehr zu tun.
    /// Zeit um, oder jemand will die Welt haben
    fn over(w: *const World, end: f64) bool {
        return w.hurry.load(.monotonic) or now() > end;
    }
    pub fn follow(w: *World, eye: [3]f32, ms: f64, out: *Changed) Error!bool {
        const f = if (w.field) |*f| f else return invalid("es gibt kein Feld", .{});
        const end = now() + ms;
        w.mesh_pace.travel(w.near_eye, eye, @floatFromInt(@min(w.size[0], w.size[2]) / 2));
        w.near_eye = eye;
        const before = .{ w.instances_dirty.items.len, w.nodes_dirty.items.len };
        defer w.setAside(before[0], before[1]) catch {
            w.nodes_all = true; // dann eben alles zusammen
        };
        var k_: usize = 0;
        while (k_ < w.restless.items.len) {
            const s = w.restless.items[k_];
            if (end - ms - w.sections[w.indexOf(s)].touched < rest_ms) {
                k_ += 1;
                continue;
            }
            try w.enqueue(s);
            _ = w.restless.swapRemove(k_);
        }
        // Der Ausschnitt zieht mit, auch wenn noch nicht alles darin fertig ist: sonst entstünden bei einem langen Flug
        // Netze weit hinten, und zu sehen wäre nur das Feld
        if (w.whereTo(eye)) |to| {
            const old = w.origin;
            const all = !w.following;
            try w.letGo(to);
            try w.move(to);
            w.following = true;
            for (0..2) |k| {
                const q = 2 * k;
                const lo: f32 = @floatFromInt(to[q]);
                const hi = lo + @as(f32, @floatFromInt(w.size[q]));
                w.near_box[k] = if (all) .{ 1e9, -1e9 } else .{ @max(w.near_box[k][0], lo), @min(w.near_box[k][1], hi) };
            }
            var s: [3]i32 = undefined;
            for (0..w.sections_size[0]) |x| for (0..w.sections_size[2]) |z| for (0..w.sections_size[1]) |y| {
                for (&s, to, [3]usize{ x, y, z }) |*a, o, q| a.* = @divExact(o, 16) + @as(i32, @intCast(q));
                const had = !all and for (s, old, w.size) |a, o, n| {
                    if (a * 16 < o or a * 16 + 16 > o + @as(i32, @intCast(n))) break false;
                } else true;
                if (!had and w.holds(s) and f.packAt(s) != null) try w.enqueue(s);
            };
            // das Nächste zuletzt: von hinten geht es los
            const Order = struct {
                w: *const World,
                fn more(q: @This(), a: [3]i32, b: [3]i32) bool {
                    return q.w.tileDistance(a) > q.w.tileDistance(b);
                }
            };
            std.mem.sort([3]i32, w.near_queue.items, Order{ .w = w }, Order.more);
            w.near_pending = true;
        }
        while (w.near_queue.items.len != 0 and w.dirty.items.len < ahead and !w.over(end)) {
            const s = w.near_queue.items[w.near_queue.items.len - 1];
            try w.fillSection(s);
            w.near_queue.items.len -= 1;
            const x = &w.sections[w.indexOf(s)];
            x.queued = false;
            w.coming[w.indexOf(s)] = false;
            w.note(w.indexOf(s));
            if (x.hidden and !x.dirty) try w.mark(w.indexOf(s)); // am Ende doch wie vorher
        }
        if (w.near_queue.items.len == 0 and w.dirty.items.len == 0 and w.restless.items.len != 0) return false;
        if (w.near_queue.items.len == 0 and !w.near_pending) return true;
        if (w.hurry.load(.monotonic)) return false;
        out.* = try w.commit(@max(end - now(), 0.2), false);
        if (out.stats.waiting == 0 and w.near_queue.items.len == 0 and w.restless.items.len == 0) {
            w.near_pending = false;
            for (&w.near_box, 0..) |*b, k| {
                const lo: f32 = @floatFromInt(w.origin[2 * k]);
                b.* = .{ lo, lo + @as(f32, @floatFromInt(w.size[2 * k])) };
            }
        }
        return !w.near_pending;
    }
    /// Wohin der Ausschnitt rücken muss, damit das Auge in seiner Mitte bleibt; null: er liegt noch gut
    fn whereTo(w: *const World, eye: [3]f32) ?[3]i32 {
        const f = &w.field.?;
        var to = w.origin;
        var far = !w.following;
        for (&to, eye, w.size, fieldm.wide, f.origin, f.size) |*o, e, n, k, from, whole| {
            const step = @as(i32, @intCast(k)) * 16;
            if (n >= whole * 16) {
                o.* = from; // passt ganz hinein
                continue;
            }
            const half: i32 = @intCast(n / 2);
            const want = from + @divFloor(@as(i32, @intFromFloat(@floor(e))) - half - from + @divExact(step, 2), step) * step;
            const off = @as(i32, @intFromFloat(@floor(e))) - half - o.*;
            if (@abs(off) > @divExact(step, 2) + 16) far = true else if (w.following) continue;
            o.* = want;
        }
        return if (far and !(w.following and std.mem.eql(i32, &to, &w.origin))) to else null;
    }
    /// Streicht vorgemerkte Abschnitte, die nicht mehr im Ausschnitt liegen, sobald er bei `to` steht
    fn letGo(w: *World, to: [3]i32) Error!void {
        for ([_]*std.ArrayList([3]i32){ &w.near_queue, &w.restless }) |list| {
            var n: usize = 0;
            for (list.items) |s| {
                const stays = for (s, to, w.size) |a, o, l| {
                    if (a * 16 < o or a * 16 + 16 > o + @as(i32, @intCast(l))) break false;
                } else true;
                if (stays) {
                    list.items[n] = s;
                    n += 1;
                    continue;
                }
                w.sections[w.indexOf(s)].queued = false;
                w.coming[w.indexOf(s)] = false;
                w.note(w.indexOf(s));
            }
            list.items.len = n;
        }
    }
    /// Hält getrennt, was in diesem Aufruf dazukam und noch nicht zu sehen ist.
    fn setAside(w: *World, instances: usize, nodes: usize) Error!void {
        const a = &w.instances_dirty;
        const b = &w.nodes_dirty;
        try w.later_instances.ensureUnusedCapacity(w.gpa, a.items.len);
        try w.later_nodes.ensureUnusedCapacity(w.gpa, b.items.len);
        if (a.items.len > instances) {
            w.later_instances.appendSliceAssumeCapacity(a.items[instances..]);
            a.shrinkRetainingCapacity(instances);
        }
        if (b.items.len > nodes) {
            w.later_nodes.appendSliceAssumeCapacity(b.items[nodes..]);
            b.shrinkRetainingCapacity(nodes);
        }
    }
    /// Verdeckt die Kacheln des Felds, die der Ausschnitt fertig als Netz hat.
    /// `partly`: nur wieder zeigen, was es nicht mehr hat.
    fn coverField(w: *World, partly: bool) Error!void {
        const f = if (w.field) |*f| f else return;
        if (!w.following and !w.covered) return;
        w.covered = w.following;
        var any = false;
        defer if (any) {
            w.mesh_pace.way = 0;
            w.mesh_pace.futile = std.math.inf(f32);
        };
        for (f.base.tiles, 0..) |*t, i| {
            if (!t.near and !w.reaches(f, i)) continue; // weitaus die meisten
            const near = w.following and w.isNear(f, f.tileIn(i));
            any = any or near;
            if (near == t.near or partly and near) continue;
            t.near = near;
            if (!near) t.hasty = true; // jetzt ist sie selbst zu sehen
            if (t.slots.len == 0) continue; // `buildField` legt sie erst an
            for (w.instances.items[t.slots.start..][0..2], t.accel, 0..) |*x, a, side| x.visibilityMask = if (near or a.handle == 0) 0 else mask_of[side];
            try w.instances_dirty.append(w.gpa, t.slots);
        }
    }
    /// Ob die Kachel in dem Ausschnitt liegen kann, der Netze hat: sie steht irgendwo im Raster, das im Kreis weiterläuft
    pub fn reaches(w: *const World, f: *const fieldm.Field, i: usize) bool {
        if (!w.following) return false;
        const n = f.base.count;
        const seat = [3]usize{ i % n[0], 0, i / n[0] / n[1] };
        for ([2]usize{ 0, 2 }) |a| {
            const wide: i32 = @intCast(fieldm.wide[a] * 16);
            const from = @divFloor(w.origin[a] + f.frame[a], wide);
            const across = @divFloor(@as(i32, @intCast(w.size[a])), wide) + 1;
            if (@mod(@as(i32, @intCast(seat[a])) - from, @as(i32, @intCast(n[a]))) > across) return false;
        }
        return true;
    }
    fn isNear(w: *const World, f: *const fieldm.Field, tile_: [3]i32) bool {
        var tile: [3]usize = undefined;
        for (&tile, tile_) |*a, b| a.* = @intCast(b);
        var lo: [3]i32 = undefined;
        var hi: [3]i32 = undefined;
        for (&lo, &hi, tile, fieldm.wide, f.size, f.origin, w.origin, w.size) |*a, *b, k, n, whole, from, o, len| {
            a.* = @divExact(from, 16) + @as(i32, @intCast(k * n));
            b.* = @divExact(from, 16) + @as(i32, @intCast(@min((k + 1) * n, whole)));
            if (a.* * 16 < o or b.* * 16 > o + @as(i32, @intCast(len))) return false;
        }
        var z = lo[2];
        while (z < hi[2]) : (z += 1) {
            var y = lo[1];
            while (y < hi[1]) : (y += 1) {
                var x = lo[0];
                while (x < hi[0]) : (x += 1) {
                    if (w.unready[w.indexOf(.{ x, y, z })]) return false;
                }
            }
        }
        return true;
    }
    /// `partly`: Ringe warten, bis wieder alles zu sehen ist
    /// Neben einem Bild kommen nur so viele veraltete Kacheln dran, wie die GPU in `beside_ms` schafft, die
    /// ältesten zuerst: alle vor diesem `since` und so viele mit ihm. Was sich sichtbar ändert, geht immer
    fn lastTurn(w: *World, partly: bool) Error!struct { u64, usize } {
        const f = &w.field.?;
        const all = .{ std.math.maxInt(u64), 0 };
        if (w.g.tilesTime()) |x| w.tile_ms += 0.2 * (std.math.clamp(x.ms / @as(f64, @floatFromInt(x.count)), 0.02, 10) - w.tile_ms);
        if (!w.g.drawing or !w.ready) return all;
        var turns: std.ArrayList(u64) = .empty;
        defer turns.deinit(w.gpa);
        var room = w.spare_ms / w.tile_ms;
        for (0..if (partly) 1 else f.rings.items.len + 1) |k| {
            const g = if (k == 0) &f.base else &f.rings.items[k - 1];
            for (g.waits.items) |i| {
                const t = &g.tiles[i];
                if (t.hasty) room -= 1 else if (!t.near or t.slots.len == 0) try turns.append(w.gpa, t.since);
            }
        }
        const n: usize = @intFromFloat(@max(@as(f64, if (w.tiles_fresh) 1 else 0), room)); // eine je Bild immer
        w.tiles_fresh = false;
        if (n >= turns.items.len) return all;
        if (n == 0) return .{ 0, 0 };
        std.mem.sort(u64, turns.items, {}, std.sort.asc(u64));
        const last = turns.items[n - 1];
        return .{ last, n - std.sort.lowerBound(u64, turns.items, last, struct {
            fn order(a: u64, b: u64) std.math.Order {
                return std.math.order(a, b);
            }
        }.order) };
    }
    /// Ein neues Bild beginnt
    pub fn renew(w: *World) void {
        w.spare_ms = @min(@max(w.spare_ms, 0) + w.beside_ms, 2 * w.beside_ms); // nicht jedes übernimmt etwas
        w.tiles_fresh = true;
    }
    fn buildField(w: *World, later: bool, partly: bool) Error!void {
        const f = if (w.field) |*f| f else return;
        if (!f.changed) return;
        var rest = false;
        var list: std.ArrayList(*fieldm.Tile) = .empty;
        defer list.deinit(w.gpa);
        const last, var ties = try w.lastTurn(partly);
        var kept: u64 = std.math.maxInt(u64);
        var done = f.turn;
        var ends: std.ArrayList(usize) = .empty; // bis wohin die Kacheln jedes Rasters gehen
        defer ends.deinit(w.gpa);
        for (0..f.rings.items.len + 1) |k| {
            const g = if (k == 0) &f.base else &f.rings.items[k - 1];
            for (g.waits.items) |i| {
                const t = &g.tiles[i];
                const unseen = later and t.near and t.slots.len != 0; // nicht zu sehen: das hat Zeit
                if (partly and k != 0 or unseen or !t.hasty and (t.since > last or t.since == last and ties == 0)) {
                    if (!unseen) kept = @min(kept, t.first);
                    if (!unseen) done = @min(done, t.since - 1);
                    if (k != 0 and w.ring_waits == 0) w.ring_waits = now();
                    rest = true;
                    continue;
                }
                if (!t.hasty and t.since == last) ties -|= 1;
                try list.append(w.gpa, t);
                if (t.slots.len != 0) continue;
                t.slots = try w.takeSlots(2, f.tileAt(g, i));
                w.live += 2;
            }
            try ends.append(w.gpa, list.items.len);
        }
        if (w.g.drawing) w.g.startTiles(list.items.len);
        try f.build(list.items);
        for (0..f.rings.items.len + 1) |k| {
            const g = if (k == 0) &f.base else &f.rings.items[k - 1];
            var n: usize = 0;
            for (g.waits.items) |i| if (g.tiles[i].dirty) {
                g.waits.items[n] = i;
                n += 1;
            };
            g.waits.shrinkRetainingCapacity(n);
        }
        if (w.g.drawing) try w.g.endTiles();
        w.spare_ms -= @as(f64, @floatFromInt(list.items.len)) * w.tile_ms;
        f.kept = kept;
        f.done = done;
        var k: usize = 0;
        for (list.items, 0..) |t, n| {
            while (ends.items[k] <= n) k += 1;
            const g = if (k == 0) &f.base else &f.rings.items[k - 1];
            const at = f.tileAt(g, (@intFromPtr(t) - @intFromPtr(g.tiles.ptr)) / @sizeOf(fieldm.Tile));
            for (w.instances.items[t.slots.start..][0..2], t.accel, t.records, 0..) |*x, a, r, side| {
                x.* = w.hidden(at);
                for ([_]usize{ 0, 5, 10 }) |d| x.transform[d] = @floatFromInt(g.cell);
                if (a.handle == 0) continue;
                x.instanceId = r.start | @as(u32, @intCast(side)) << 27;
                x.sbtOffset = gpu.hit_field;
                x.visibilityMask = if (t.near) 0 else mask_of[side];
                x.traversableHandle = a.handle;
            }
            try w.instances_dirty.append(w.gpa, t.slots);
        }
        f.changed = rest;
    }

    // ------------------------------------------------------------ Lichter

    pub fn setLights(w: *World, list: []const Light) Error!void {
        for (list) |l| if (!std.math.isFinite(l.position[0] + l.position[1] + l.position[2] + l.intensity)) return invalid("ungültiges Licht", .{});
        w.flickers = for (list) |l| {
            if (l.flicker != 0) break true;
        } else false;
        w.lights.clearRetainingCapacity();
        for (list) |l| try w.lights.append(w.gpa, .{ .position = l.position, .intensity = l.intensity, .color = l.color, .flicker = l.flicker });
        w.lights_dirty = true;
    }

    fn uploadLights(w: *World) Error!void {
        const l = &w.lamps;
        var low: [3]i32 = undefined;
        for (&low, w.origin) |*a, b| a.* = b >> 4;
        const cells = @as(usize, w.grid_size[0]) * w.grid_size[1] * w.grid_size[2];
        const size = @sizeOf(LightCell);
        errdefer l.window.n = @splat(0); // beim nächsten Mal ganz von vorn
        if (w.grid_gpu.capacity < cells * size) l.window.n = @splat(0);
        l.crew = &w.g.crew;
        try l.set(w.lights.items, .{ .low = low, .size = w.sections_size, .n = w.grid_size });
        // was flackert, lesen auch die späten Durchläufe des Bildes davor
        if (w.flickers) try w.g.settle();
        if (l.whole) {
            try w.grid_gpu.reserve(w.g, cells * size);
            try w.g.clear(w.grid_gpu.ptr, cells * size);
        }
        try w.writeSpots(w.grid_gpu.ptr, LightCell, l.grid, l.cells.items);
        const count = l.lights.items.len;
        if (@max(1, count) * @sizeOf(Light) > w.lights_gpu.capacity) {
            try w.lights_gpu.reserve(w.g, (count + count / 4 + 1) * @sizeOf(Light));
            try w.g.write(w.lights_gpu.ptr, std.mem.sliceAsBytes(l.lights.items));
        } else try w.writeSpots(w.lights_gpu.ptr, Light, l.lights.items, l.changed.items);
        l.sent();
        w.lights_dirty = false;
    }
    /// Schreibt von `all` die Stellen `spots` (ordnet sie dabei). Kleine Lücken mitzuschreiben ist
    /// billiger als ein weiterer Auftrag.
    fn writeSpots(w: *World, to: gpu.Ptr, comptime T: type, all: []const T, spots: []u32) Error!void {
        std.mem.sortUnstable(u32, spots, {}, std.sort.asc(u32));
        var from: usize = 0;
        while (from < spots.len) {
            var until = from + 1;
            while (until < spots.len and spots[until] - spots[until - 1] <= 16) until += 1;
            const first = spots[from];
            try w.g.write(to + @as(u64, first) * @sizeOf(T), std.mem.sliceAsBytes(all[first .. spots[until - 1] + 1]));
            from = until;
        }
    }

    // ------------------------------------------------------------ Übernehmen

    pub const Changed = struct { scene: bool = false, lights: bool = false, stats: CommitStats = .{} };

    /// Arbeitet höchstens etwa `ms` Millisekunden (null: bis zum Ende) und schaltet die Szene um,
    /// wenn alles fertig ist, mit `show` in diesem oder dem nächsten Aufruf. Bis dahin bleibt die alte sichtbar.
    /// Zuletzt Geändertes kommt zuerst dran.
    ///
    /// Reicht der Speicher nicht, gibt es danach keine sichtbare Szene, aber der
    /// Inhalt bleibt: etwas entfernen und erneut `commit` aufrufen genügt.
    pub fn commit(w: *World, ms: ?f64, show: bool) Error!Changed {
        errdefer {
            w.g.sync() catch {};
            w.g.freeAccel(&w.next);
            w.g.freeAccel(&w.scene);
            w.ready = false;
        }
        defer if (ms == null) w.g.trim();
        const end = if (ms) |x| now() + x else std.math.inf(f64);
        const all = ms == null or show;
        w.sliced = ms != null;
        if (ms == null) if (w.sweeper) |q| if (q.done.load(.acquire)) w.endSweep(); // sonst später, ohne zu warten
        var out = Changed{};
        if (w.next.handle != 0) {
            if (!all and !w.g.sceneDone()) {
                out.stats.waiting = 1;
                return out;
            }
            w.g.sceneTime();
            try w.g.awaitScene();
            w.g.freeAccel(&w.scene);
            w.scene = w.next;
            w.hollow = false;
            w.next = .{};
            std.mem.swap(gpu.Buffer, &w.shown, &w.shown_next);
            w.shown_count = w.shown_next_count;
            w.shown_turn +%= 1;
            out.scene = true;
            try w.publish(&out, w.retired_next);
        }
        out.stats.sections = @intCast(w.dirty.items.len);
        // Mit einem Feld eilt kein Netz: solange es fehlt, ist dort das Feld selbst zu sehen
        const direct = w.following and ms == null;
        // Was um die Kamera schon als Dreiecke da ist, hilft gleich, nicht erst, wenn alles da ist. Dann aber ohne neue
        // Netze: auf die müsste das nächste Bild warten
        const part = w.following and ms != null and now() - w.near_shown > @max(50, show_share * w.g.scene_ms);
        if (direct) {
            // Wenige Abschnitte lohnen es sofort, sonst fiele die ganze Kachel auf das Feld zurück
            var n: usize = w.dirty.items.len; // Eiliges nach hinten: dort fängt `rebuild` an
            if (w.edits != 0 and w.edits <= most_direct) for (0..w.dirty.items.len) |i| {
                const k = w.dirty.items.len - 1 - i;
                if (!w.sections[w.dirty.items[k]].edited) continue;
                n -= 1;
                std.mem.swap(u32, &w.dirty.items[k], &w.dirty.items[n]);
            };
            const edited = w.dirty.items.len - n;
            const until = now() + 2;
            if (edited <= most_direct) while (w.dirty.items.len > n and now() < until) try w.rebuild(until, n);
            try w.hideOld();
            w.edits = 0;
        } else if (!part and !(w.following and w.vain())) {
            const many = w.dirty.items.len;
            const from = now();
            const keep = if (w.following and ms != null) w.nearestLast() else 0;
            try w.rebuild(end, keep);
            w.mesh_pace.note(from, many - w.dirty.items.len, w.dirty.items.len > keep + w.drafts.len);
        }
        out.stats.sections -= @intCast(w.dirty.items.len);
        if (w.dirty.items.len == 0 or direct) try w.buildDistant(end);
        out.stats.waiting = @intCast(w.dirty.items.len + w.near_queue.items.len + w.restless.items.len + w.distant_queue.items.len - w.distant_done);
        w.settle(if (direct and w.g.drawing) now() + 0.5 else end); // neben einem Bild eilt es nicht
        if (part) try w.hideOld();
        if (out.stats.waiting != 0 and !show and !part) {
            w.sweep(end) catch w.endSweep(); // kein Platz für die Kopie: später
            // Was schon feststeht, gleich hinüber: dann bleibt fürs Umschalten wenig
            if (!w.following) {
                w.g.require();
                const stream = try w.lane();
                try w.uploadInstances(stream);
                try w.g.arrive(stream);
            }
            const n = @min(w.dag.words.items.len, w.dag_gpu.capacity / 4);
            if (n > w.dag_uploaded and !w.dag_moved) try w.uploadWords(@min(n, w.dag_uploaded + (1 << 18)));
            return out;
        }
        // Eine Änderung mitten im Flug: gezeigt wird nur sie. Was `follow` schon bereitgelegt hat,
        // brächte einen Neubau der ganzen Szene mit sich; das macht es selbst, nebenher
        const partly = direct and w.later_instances.items.len != 0 and w.scene.handle != 0 and w.withinScene() and
            (w.stray >= stray_limit or w.slots.end > w.built) and w.instances.items.len * @sizeOf(optix.Instance) <= w.instances_gpu.capacity and !w.nodes_all and w.nodes.items.len * 4 <= w.nodes_gpu.capacity and
            // ändert sich ohne Pause etwas, kommt trotzdem auch der Rest an die Reihe
            (w.ring_waits == 0 or now() - w.ring_waits < @max(150, show_share * w.g.scene_ms));
        if (!partly) {
            try w.takeLater();
            w.ring_waits = 0; // `buildField` setzt es neu, wenn etwas übrig bleibt
        }
        if (w.following) w.near_shown = now();
        try w.coverField(partly);
        try w.buildField(direct, partly);
        if (w.instances_dirty.items.len != 0 or w.stale or !w.ready) {
            const refit = partly or w.scene.handle != 0 and w.slots.end <= w.built and w.stray < stray_limit;
            if (ms != null and w.ready and w.live != 0 and !refit and !w.stirs()) {
                // Der Neubau dauert länger als eine Scheibe: nebenher, die alte bleibt solange
                try w.spread();
                w.g.require();
                const stream = try w.lane();
                try w.uploadInstances(stream);
                if (w.g.buildInstances(&w.next, w.instances_gpu.ptr, w.built, false, true)) {
                    w.shown_next_count = try w.preserve(stream, &w.shown_next);
                    w.stale = false;
                    w.retired_next = w.retired.items.len;
                    out.stats.waiting += 1;
                    return out;
                } else |_| {} // zu wenig Speicher für beide
            }
            out.scene = true;
            try w.buildScene(refit);
        }
        if (partly) {
            try w.uploadDag();
            for (w.nodes_dirty.items) |k| try w.uploadNode(k);
            // Zellen von dort kann das Geänderte schon benutzen, Abschnitte nicht
            for (w.later_nodes.items) |k| if (k > w.sections.len) try w.uploadNode(k);
            w.nodes_dirty.clearRetainingCapacity();
            // wartet ein Ring, zeigt er noch, was darin schon abgelöst ist
            if (w.field) |*f| try f.forget();
            w.tally(&out);
            return out;
        }
        try w.publish(&out, w.retired.items.len);
        if (w.field) |*f| try f.forget();
        if (ms == null) {
            // Platz zum Weiterbauen, damit es später nicht stockt
            w.dag_limit = @max(w.dag_limit, limitFor(w.dag.words.items.len));
            w.dag.prepare(@min(w.dag_limit, w.dag.words.items.len * 2));
        }
        return out;
    }

    /// Macht alles sichtbar, was zur gerade fertigen Szene gehört, und gibt die ersten `retired`
    /// abgelösten Netze frei.
    fn publish(w: *World, out: *Changed, retired: usize) Error!void {
        try w.takeLater();
        out.lights = out.lights or w.lights_dirty;
        if (w.lights_dirty) try w.uploadLights();
        for (w.retired.items[0..retired]) |*x| try w.drop(x);
        w.retired.replaceRangeAssumeCapacity(0, retired, &.{});
        try w.freeUnused();
        try w.finishSweep();
        try w.tidy();
        try w.uploadDag();
        try w.uploadNodes();
        w.light_count = @intCast(w.lamps.lights.items.len);
        w.ready = true;
        w.tally(out);
    }
    /// Gibt die Netze der Zellen frei, die niemand mehr benutzt. Angesehen wird nur, was seit dem
    /// letzten Mal dazukam: wer erst später frei wird, meldet sich dann noch einmal (`mayFree`).
    fn freeUnused(w: *World) Error!void {
        const until = w.unused.items.len;
        while (w.unused_seen < until) : (w.unused_seen += 1) {
            const id = w.unused.items[w.unused_seen];
            const c = w.cells.getPtr(id) orelse continue;
            if (c.uses != 0 or c.refs != 0) continue;
            for (&c.shared) |*x| try w.drop(x);
            if (c.state == .built) try w.giveNumber(c);
            if (c.state == .queued) w.mayFree(id); // entsteht gerade noch
        }
    }
    fn tally(w: *const World, out: *Changed) void {
        out.stats.instances = w.live;
        out.stats.triangles = w.attributes.used;
        out.stats.dag_bytes = w.dag.words.items.len * 4;
        out.stats.gpu_bytes = w.g.accel_bytes - w.nothing.bytes;
        if (w.field) |*f| {
            out.stats.sections += @intCast(f.sections);
            out.stats.gpu_bytes += f.bytes();
        }
    }
    /// Hat alles Geänderte seinen Platz schon in der sichtbaren Szene?
    fn withinScene(w: *const World) bool {
        for (w.instances_dirty.items) |r| if (r.start + r.len > w.built) return false;
        return true;
    }
    /// Was `follow` bereitgelegt hat, wird mit gezeigt.
    fn takeLater(w: *World) Error!void {
        try w.instances_dirty.appendSlice(w.gpa, w.later_instances.items);
        w.later_instances.clearRetainingCapacity();
        try w.nodes_dirty.appendSlice(w.gpa, w.later_nodes.items);
        w.later_nodes.clearRetainingCapacity();
    }
    fn uploadDag(w: *World) Error!void {
        const words = w.dag.words.items.len;
        if (w.dag_uploaded < words) {
            if (words * 4 > w.dag_gpu.capacity) {
                w.dag_uploaded = 0; // nie alt und neu zugleich
                w.dag_gpu.reserve(w.g, (words + words / 4) * 4) catch try w.dag_gpu.reserve(w.g, words * 4);
            }
            try w.uploadWords(words);
        }
        w.root = w.dag.root;
        w.dag_moved = false;
    }
    fn uploadWords(w: *World, until: usize) Error!void {
        try w.g.write(w.dag_gpu.ptr + w.dag_uploaded * 4, std.mem.sliceAsBytes(w.dag.words.items[w.dag_uploaded..until]));
        w.dag_uploaded = until;
    }
    fn limitFor(words: usize) usize {
        return @max(1 << 22, words * 2);
    }

    /// Passt die Szenenstruktur an oder baut sie neu, wenn die Reserve nicht reicht.
    fn buildScene(w: *World, refit: bool) Error!void {
        if (w.live == 0) {
            w.g.freeAccel(&w.scene);
            w.instances_dirty.clearRetainingCapacity();
            w.stale = false;
            return;
        }
        const fresh = !refit or w.scene.handle == 0;
        w.g.require();
        const hollow = w.stirs();
        if (fresh or hollow != w.hollow) {
            w.g.freeAccel(&w.scene);
        }
        if (fresh) try w.spread();
        const stream = try w.lane();
        try w.uploadInstances(stream);
        if (hollow) w.scene = .{ .handle = w.nothing.handle } else try w.g.buildInstances(&w.scene, w.instances_gpu.ptr, w.built, w.scene.handle != 0, false);
        w.hollow = hollow;
        w.shown_count = try w.preserve(stream, &w.shown);
        try w.g.arrive(stream);
        w.shown_turn +%= 1;
        w.stale = false;
    }
    /// Verteilt die Reserve für einen Neubau dorthin, wo schon etwas ist.
    fn spread(w: *World) Error!void {
        const n = w.slots.end;
        try w.instances.resize(w.gpa, n + spare_scene);
        for (w.instances.items[n..], 0..) |*x, i| {
            const t = w.instances.items[i * n / spare_scene].transform;
            x.* = w.hidden(.{ t[3], t[7], t[11] });
        }
        try w.instances_dirty.append(w.gpa, .{ .start = n, .len = spare_scene });
        w.built = n + spare_scene;
        w.stray = 0;
    }
    /// Bringt geänderte Instanzen auf die GPU; die fertige Szene liest sie nicht mehr.
    fn uploadInstances(w: *World, stream: cuda.CUstream) Error!void {
        const list = w.instances_dirty.items;
        if (list.len == 0) return;
        w.stale = true;
        const size = @sizeOf(optix.Instance);
        const n = w.instances.items.len;
        if (w.seen.items.len < n) try w.seen.appendNTimes(w.gpa, false, n - w.seen.items.len);
        if (n * size > w.instances_gpu.capacity) {
            try w.instances_gpu.reserve(w.g, (n + n / 4) * size);
            try w.g.send(stream, w.instances_gpu.ptr, std.mem.sliceAsBytes(w.instances.items));
            w.noteSeen(0, n);
        } else {
            std.mem.sort(Ranges.Range, list, {}, struct {
                fn less(_: void, a: Ranges.Range, b: Ranges.Range) bool {
                    return a.start < b.start;
                }
            }.less);
            // Kleine Lücken gehen mit, außer darin wartet etwas, das noch nicht zu sehen sein darf
            const gap: u32 = if (w.later_instances.items.len == 0) 64 else 0;
            var i: usize = 0;
            while (i < list.len) {
                const start = list[i].start;
                var until = start + list[i].len;
                i += 1;
                while (i < list.len and list[i].start <= until + gap) : (i += 1) until = @max(until, list[i].start + list[i].len);
                until = @min(until, @as(u32, @intCast(n)));
                if (start >= until) continue;
                try w.g.send(stream, w.instances_gpu.ptr + @as(u64, start) * size, std.mem.sliceAsBytes(w.instances.items[start..until]));
                w.noteSeen(start, until);
            }
        }
        w.instances_dirty.clearRetainingCapacity();
    }

    /// Vergisst unbenutzte Zellen und räumt den DAG auf, wenn er stark gewachsen ist.
    fn tidy(w: *World) Error!void {
        const large = w.dag.words.items.len > w.dag_limit and !w.sliced;
        if (!large and w.unused.items.len < w.tidy_at) return;
        var kept: usize = 0;
        for (w.unused.items) |id| {
            const c = w.cells.getPtr(id) orelse continue;
            if (c.uses != 0) continue;
            if (c.refs != 0 or c.state != .bare) { // noch in der sichtbaren Szene
                w.unused.items[kept] = id;
                kept += 1;
            } else if (c.handle == 0) {
                if (c.small) |m| w.gpa.free(m);
                _ = w.cells.remove(id);
            }
        }
        w.unused.shrinkRetainingCapacity(kept);
        w.unused_seen = 0;
        w.tidy_at = kept + tidy_step;
        if (large) w.collect() catch {
            // kein Platz für die Kopie: später erneut versuchen
            w.dag_limit = w.dag.words.items.len + w.dag.words.items.len / 4;
        };
    }

    /// Räumt nicht mehr erreichbare DAG-Knoten weg; alle Verweise ändern sich.
    fn collect(w: *World) Error!void {
        w.endSweep();
        w.settle(std.math.inf(f64));
        const keep = try w.keepList();
        defer w.gpa.free(keep);
        var cells: Cells = .empty;
        errdefer cells.deinit(w.gpa);
        try cells.ensureTotalCapacity(w.gpa, w.cells.count());
        var map = try w.dag.compact(keep);
        defer map.deinit(w.gpa);
        w.remapCells(cells, &map);
        w.dag_uploaded = 0;
        w.dag_moved = true;
    }
    fn keepList(w: *World) Error![]Dag.Keep {
        const keep = try w.gpa.alloc(Dag.Keep, w.cells.count());
        var it = w.cells.iterator();
        for (keep) |*k| {
            const x = it.next().?;
            k.* = .{ .cell = x.key_ptr.*, .tag = x.value_ptr.shape };
        }
        return keep;
    }
    /// Setzt nach dem Umzug des DAG alle Verweise um. `empty`: leer, mit Platz für alle Zellen
    fn remapCells(w: *World, empty: Cells, map: *const Dag.Remap) void {
        var cells = empty;
        var e = w.cells.iterator();
        while (e.next()) |x| cells.putAssumeCapacity(map.get(x.key_ptr.*).?, x.value_ptr.*);
        w.cells.deinit(w.gpa);
        w.cells = cells;
        for (w.handles.items) |*h| if (h.* != 0) {
            h.* = map.get(h.*).?;
        };
        for (w.sections) |s| for (s.shared) |*c| {
            c.id = map.get(c.id).?;
        };
        for (w.unused.items) |*c| c.* = map.get(c.*).?;
        // Einstiege: Abschnitte und vernetzte Zellen
        for (w.nodes.items[1 .. w.sections.len + 1], 0..) |*k, i| {
            const o = wrap(w.originOf(@intCast(i)));
            k.* = w.dag.nodeAt(o[0], o[1], o[2], 2);
        }
        var c = w.cells.iterator();
        while (c.next()) |x| if (x.value_ptr.state != .bare) {
            w.nodes.items[x.value_ptr.number] = x.key_ptr.*;
        };
        if (w.field) |*f| for (f.numbers.items) |*x| {
            x[1] = map.get(x[1]).?;
            w.nodes.items[x[0]] = x[1];
        };
        w.nodes_all = true;
        w.dag_limit = limitFor(w.dag.words.items.len);
    }

    /// Aufräumen in Scheiben: ein Faden kopiert den DAG, wie er war, `commit` lädt die Kopie nach
    /// und nach hoch, und beim nächsten Umschalten kommt nur noch dazu, was seitdem neu ist.
    const Cells = std.AutoHashMapUnmanaged(u32, Cell);
    const Sweeper = struct {
        view: Dag,
        keep: []Dag.Keep,
        copy: Dag.Copy,
        thread: std.Thread = undefined,
        done: std.atomic.Value(bool) = .init(false),
        failed: bool = false,
        memory: gpu.Buffer = .{},
        uploaded: usize = 0,

        fn run(q: *Sweeper) void {
            q.view.copy(&q.copy, q.keep) catch {
                q.failed = true;
            };
            q.copy.new.prepare(limitFor(q.copy.new.words.items.len));
            q.done.store(true, .release);
        }
    };
    fn sweep(w: *World, end: f64) Error!void {
        const q = w.sweeper orelse {
            if (w.dag.words.items.len < w.dag_limit / 4 * 3) return;
            const q = try w.gpa.create(Sweeper);
            errdefer w.gpa.destroy(q);
            const keep = try w.keepList();
            errdefer w.gpa.free(keep);
            q.* = .{ .view = w.dag, .keep = keep, .copy = .{ .new = try .init(w.gpa) } };
            errdefer q.copy.deinit();
            q.copy.new.max_words = w.dag.max_words;
            q.thread = std.Thread.spawn(.{}, Sweeper.run, .{q}) catch return error.OutOfMemory;
            w.dag.reader = &q.done;
            w.sweeper = q;
            return;
        };
        if (!q.done.load(.acquire)) return;
        if (q.failed) {
            w.endSweep();
            w.dag_limit = w.dag.words.items.len * 2;
            return;
        }
        const words = q.copy.new.words.items;
        if (q.memory.ptr == 0) try q.memory.reserve(w.g, limitFor(words.len) * 4);
        while (q.uploaded < words.len and now() < end) {
            const n = @min(words.len, q.uploaded + (1 << 18));
            try w.g.write(q.memory.ptr + q.uploaded * 4, std.mem.sliceAsBytes(words[q.uploaded..n]));
            q.uploaded = n;
        }
    }
    /// Zieht in die fertige Kopie um.
    fn finishSweep(w: *World) Error!void {
        const q = w.sweeper orelse return;
        if (!q.done.load(.acquire) or q.failed or q.uploaded < q.copy.new.words.items.len) return;
        defer w.endSweep();
        w.settle(std.math.inf(f64));
        const keep = try w.keepList();
        defer w.gpa.free(keep);
        var cells: Cells = .empty;
        errdefer cells.deinit(w.gpa);
        try cells.ensureTotalCapacity(w.gpa, w.cells.count());
        try w.dag.copy(&q.copy, keep);
        w.dag.unread();
        std.mem.swap(Dag, &w.dag, &q.copy.new);
        std.mem.swap(gpu.Buffer, &w.dag_gpu, &q.memory);
        w.dag_uploaded = q.uploaded;
        w.remapCells(cells, &q.copy.map);
    }
    fn endSweep(w: *World) void {
        const q = w.sweeper orelse return;
        q.thread.join();
        w.dag.unread();
        q.copy.deinit();
        q.memory.deinit(w.g);
        w.gpa.free(q.keep);
        w.gpa.destroy(q);
        w.sweeper = null;
    }

    fn takeNumber(w: *World, c: *Cell, id: u32) Error!void {
        const first = w.sections.len + 1;
        const r = w.numbers.take(1);
        errdefer w.numbers.give(w.gpa, r) catch {};
        const k = first + r.start;
        if (k >= node_section) return invalid("mehr als 2^23 verschiedene Zellen", .{});
        if (k >= w.nodes.items.len) try w.nodes.resize(w.gpa, k + 1);
        try w.setNode(k, id);
        c.number = @intCast(k);
    }
    fn giveNumber(w: *World, c: *Cell) Error!void {
        c.state = .bare;
        try w.numbers.give(w.gpa, .{ .start = @intCast(c.number - w.sections.len - 1), .len = 1 });
    }
    fn setNode(w: *World, k: usize, id: u32) Error!void {
        try w.nodes_dirty.append(w.gpa, @intCast(k));
        w.nodes.items[k] = id;
    }

    fn uploadNodes(w: *World) Error!void {
        const all = std.mem.sliceAsBytes(w.nodes.items);
        if (w.nodes_all or all.len > w.nodes_gpu.capacity or w.nodes_dirty.items.len > 256) {
            w.nodes_all = true; // bis es gelungen ist
            if (all.len > w.nodes_gpu.capacity) try w.nodes_gpu.reserve(w.g, all.len + all.len / 4);
            try w.g.write(w.nodes_gpu.ptr, all);
            w.nodes_all = false;
        } else for (w.nodes_dirty.items) |k| try w.uploadNode(k);
        w.nodes_dirty.clearRetainingCapacity();
    }
    fn uploadNode(w: *World, k: u32) Error!void {
        try w.g.write(w.nodes_gpu.ptr + @as(u64, k) * 4, std.mem.asBytes(&w.nodes.items[k]));
    }

    /// Netze, die gemeinsam gebaut werden. Reihenfolge: zuerst die der Abschnitte
    /// (je zwei), dann die der Zellen (je zwei).
    const Batch = struct {
        sections: std.ArrayList(u32) = .empty,
        leads: std.ArrayList(u32) = .empty, // je zwei `counts` einer: der erste einer Gruppe
        cells: std.ArrayList(u32) = .empty,
        flat: mesher.Mesh = .{}, // Flächen voller Zellen
        counts: std.ArrayList(u32) = .empty,
        accels: std.ArrayList(gpu.Accel) = .empty,

        fn clear(b: *Batch) void {
            b.flat.clear();
            inline for (.{ "sections", "leads", "cells", "counts", "accels" }) |f| @field(b, f).clearRetainingCapacity();
        }
        fn deinit(b: *Batch, gpa: Allocator) void {
            b.flat.deinit(gpa);
            inline for (.{ "sections", "leads", "cells", "counts", "accels" }) |f| @field(b, f).deinit(gpa);
        }
    };

    /// Bringt alle vorgemerkten Abschnitte auf den neuen Stand. Nach einem Fehler sind
    /// fertige Stapel übernommen, der Rest bleibt vorgemerkt.
    /// Die ersten `keep` bleiben auf jeden Fall liegen.
    fn rebuild(w: *World, end: f64, keep: usize) Error!void {
        const b = &w.batch;
        const whole = end == std.math.inf(f64);
        w.g.later = !whole; // `buildScene` braucht sie dann
        defer w.g.later = false;
        // Neben einem Bild trägt die CPU nur auf. Kleine Netze lasten die Karte nicht aus und bremsen das Bild kaum, sie
        // müssen nur vor ihm fertig sein: dahinter wartet das nächste auf sie
        const beside = w.g.drawing and !whole;
        if (w.g.choreTime()) |x| w.pace_gpu.learn(x.meshes, x.triangles, x.ms);
        var left = end - now();
        if (beside) left = @min(left, @max(0.5, w.spare_ms, 0.5 * w.g.picture_ms));
        var first = true; // ein Abschnitt je Aufruf ist immer dabei
        while (w.dirty.items.len > keep and (first or now() + w.pace.cost(4, 0) < end and (!beside or w.pace_gpu.cost(2, 0) < left))) {
            first = false;
            b.clear();
            errdefer for (b.cells.items) |id| {
                const c = w.cells.getPtr(id).?;
                if (c.state == .queued) w.giveNumber(c) catch {};
            };
            errdefer for (b.sections.items) |k| { // auch wer nur mitgenommen wurde, hat sein Netz jetzt verloren
                w.sections[k].picked = false;
                if (!w.sections[k].dirty) w.mark(k) catch {};
            };
            var i = w.dirty.items.len;
            var meshes: usize = 0;
            while (i > keep and b.cells.items.len < 4096 and b.flat.len() < batch_triangles) {
                const from = b.sections.items.len;
                while (i > keep) : (i -= 1) if (!try w.pick(w.dirty.items[i - 1], from)) break;
                const list = b.sections.items[from..];
                for (w.drafts[0..list.len], list) |*d, index| d.index = index;
                w.g.crew.run(w, Draft.some, list.len, 1);
                var k: usize = 0;
                while (k < list.len) {
                    const n = w.together(list[k..]);
                    try w.collectGroup(list[k..][0..n], w.drafts[k..][0..n]);
                    k += n;
                    for (b.counts.items[b.counts.items.len - 2 ..]) |c| meshes += @intFromBool(c != 0);
                }
                if (!whole and (w.hurry.load(.monotonic) or now() + w.pace.cost(meshes + b.cells.items.len, b.flat.len()) > end)) break;
                if (beside and w.pace_gpu.cost(meshes + b.cells.items.len + 2, b.flat.len()) > left) break;
            }
            const start = now();
            const triangles = b.flat.len();
            if (beside) w.g.startChore(meshes + b.cells.items.len, triangles);
            try w.buildBatch();
            if (beside) {
                try w.g.endChore();
                const cost = w.pace_gpu.cost(meshes + b.cells.items.len, triangles);
                left -= cost;
                w.spare_ms -= cost;
            }
            if (!whole) w.pace.learn(meshes + b.cells.items.len, triangles, now() - start);
            for (b.sections.items) |s| {
                try w.placeSection(s);
                w.sections[s].picked = false;
                w.sections[s].dirty = false;
                w.sections[s].urgent = false;
                w.sections[s].edited = false;
                w.note(s);
            }
            w.dirty.shrinkRetainingCapacity(i);
        }
    }

    const Early = enum(u8) { unknown, no, yes };
    /// Ob neben der Gruppe eines Abschnitts noch Inhalt erwartet wird: dann entstünde sein Netz gleich noch einmal
    fn isEarly(w: *World, index: u32) bool {
        if (w.sections[index].edited) return false;
        const n = w.sections_size;
        const at = w.groupAt(index);
        const memo = &w.early[at[0] + n[0] * (at[1] + n[1] * at[2])];
        if (memo.* == .unknown) memo.* = search: {
            // über den Rand des Ausschnitts hinweg gezählt: das hält höchstens eine Gruppe unnötig auf
            for (0..group[2] + 2) |z| for (0..group[1] + 2) |y| for (0..group[0] + 2) |x| {
                const q = [3]usize{ (at[0] + n[0] - 1 + x) % n[0], (at[1] + n[1] - 1 + y) % n[1], (at[2] + n[2] - 1 + z) % n[2] };
                if (w.coming[q[0] + n[0] * (q[1] + n[1] * q[2])]) break :search .yes;
            };
            break :search .no;
        };
        return memo.* == .yes;
    }
    /// Zieht der Ausschnitt schneller weiter, als er voll wird? Dann ist keine Kachel darin je fertig, zu sehen bleibt
    /// überall das Feld, und jedes Netz wäre umsonst
    fn vain(w: *const World) bool {
        const left: f32 = @floatFromInt(w.dirty.items.len + w.near_queue.items.len);
        const half: f32 = @floatFromInt(@min(w.size[0], w.size[2]) / 2);
        const q = &w.mesh_pace;
        return left * q.speed > half * q.rate or q.speed > 0.7 * q.futile;
    }
    /// Wie schnell Netze um die Kamera entstehen und wie schnell sie unterwegs ist
    const MeshPace = struct {
        rate: f32 = 1, // Abschnitte je ms, solange welche warten
        speed: f32 = 0, // Voxelzellen je ms, waagerecht
        built: f64 = std.math.inf(f64),
        moved: f64 = 0,
        way: f32 = 0, // so weit ging es, seit zuletzt eine Kachel fertig war
        futile: f32 = std.math.inf(f32), // bei dieser Geschwindigkeit wurde keine fertig

        fn note(q: *MeshPace, at: f64, count: usize, more: bool) void {
            const ms: f32 = @floatCast(at - q.built);
            q.built = at;
            // nur, was ohne Pause aufeinander folgt
            if (more and ms > 0 and ms < 100) q.rate = @max(0.01, q.rate + (@as(f32, @floatFromInt(count)) - q.rate * ms) * 0.002);
        }
        fn travel(q: *MeshPace, from: [3]f32, to: [3]f32, half: f32) void {
            const at = now();
            const ms: f32 = @floatCast(at - q.moved);
            q.moved = at;
            const d = @sqrt((to[0] - from[0]) * (to[0] - from[0]) + (to[2] - from[2]) * (to[2] - from[2]));
            if (!(ms > 0) or d > 64) return; // ein Sprung ist keine Geschwindigkeit
            // lange nicht versucht: das Maß gilt immer weniger
            if (at - q.built > 1000) q.rate = @min(4, q.rate * @exp(ms / 5000));
            q.speed += (d / ms - q.speed) * (1 - @exp(-ms / 300));
            q.way += d;
            if (q.way < half) return;
            q.way = 0;
            q.futile = @min(q.futile, q.speed);
        }
    };
    /// Holt das Geänderte und dann das Nächste ans Ende von `dirty`: dort fängt `rebuild` an. Ergebnis: so viele am Anfang
    /// sollen noch liegen bleiben
    fn nearestLast(w: *World) usize {
        @memset(w.early, .unknown);
        var keep: usize = 0;
        for (w.dirty.items, 0..) |i, k| if (w.isEarly(i)) {
            std.mem.swap(u32, &w.dirty.items[k], &w.dirty.items[keep]);
            keep += 1;
        };
        // voll, und so käme nichts Neues mehr nach
        if (keep == w.dirty.items.len and keep >= ahead) keep = 0;
        w.sortNearest(w.dirty.items[keep..]);
        return keep;
    }
    fn sortNearest(w: *const World, list: []u32) void {
        const chunk = 256; // mehr schafft kein Aufruf neben einem Bild
        if (list.len < 2) return;
        var count: [64]u32 = @splat(0);
        for (list) |i| count[w.nearness(i)] += 1;
        var limit: usize = 0;
        var sum: usize = count[0];
        while (sum < @min(chunk, list.len)) {
            limit += 1;
            sum += count[limit];
        }
        var n = list.len;
        var k = list.len;
        while (k > 0) {
            k -= 1;
            if (w.nearness(list[k]) > limit) continue;
            n -= 1;
            std.mem.swap(u32, &list[k], &list[n]);
        }
        std.mem.sort(u32, list[n..], @as(*const World, w), struct {
            fn more(q: *const World, a: u32, b: u32) bool {
                return q.nearness(a) > q.nearness(b);
            }
        }.more);
    }
    /// 0: eben geändert, sonst wächst es mit dem Abstand zur Kamera.
    fn nearness(w: *const World, index: u32) u6 {
        if (w.sections[index].edited) return 0;
        const o = w.originOf(index);
        return @intFromFloat(@min(63, 1 + w.tileDistance(.{ o[0] >> 4, o[1] >> 4, o[2] >> 4 }) / 8));
    }
    /// Waagerechter Abstand der Kachel des Felds, in der ein Abschnitt liegt. Erst wenn alle Netze
    /// einer Kachel da sind, weicht das Feld dort: deshalb wird eine nach der anderen fertig.
    fn tileDistance(w: *const World, s: [3]i32) f32 {
        var d: f32 = 0;
        for ([2]usize{ 0, 2 }) |a| {
            const n: i32 = @intCast(fieldm.wide[a] * 16);
            const from = if (w.field) |*f| f.origin[a] else 0;
            const middle = from + @divFloor(s[a] * 16 - from, n) * n + @divExact(n, 2);
            const x = @as(f32, @floatFromInt(middle)) - w.near_eye[a];
            d += x * x;
        }
        return @sqrt(d);
    }

    /// Räumt den alten Stand eines Abschnitts ab, vernetzt seine vollen Zellen und merkt
    /// neue Zelleninhalte vor.
    /// Was ein Abschnitt an Dreiecken braucht. Das zu rechnen ändert nichts an der Welt: mehrere entstehen nebeneinander.
    const Draft = struct {
        const SmallUse = struct { use: Use, hidden: [2]u8 };
        index: u32 = 0,
        mesh: mesher.Mesh = .{}, // Flächen voller und kleiner Zellen, erst die deckenden
        middle: u32 = 0, // so viele davon
        shared: std.ArrayList(Use) = .empty, // Zellen mit eigenem Netz
        small: std.ArrayList(SmallUse) = .empty,
        unsized: std.ArrayList(u32) = .empty, // noch ungemessene Zellen: ohne ihr Maß steht das Netz nicht fest
        glass: bool = false,
        failed: bool = false,

        fn deinit(d: *Draft, gpa: Allocator) void {
            d.mesh.deinit(gpa);
            inline for (.{ "shared", "small", "unsized" }) |f| @field(d, f).deinit(gpa);
        }
        fn run(d: *Draft, w: *const World, index: u32) void {
            d.index = index;
            d.mesh.clear();
            d.middle = 0;
            inline for (.{ "shared", "small", "unsized" }) |f| @field(d, f).clearRetainingCapacity();
            d.glass = false;
            d.failed = false;
            d.make(w, index) catch {
                d.failed = true;
            };
        }
        fn some(w: *World, from: usize, to: usize) void {
            for (w.drafts[from..to]) |*d| d.run(w, d.index);
        }
        fn make(d: *Draft, w: *const World, index: u32) Error!void {
            const gpa = w.gpa;
            var ids: [18 * 18 * 18]u32 = undefined;
            if (!w.gather(w.originOf(index), &ids)) return;
            var solid: mesher.Grid = undefined;
            var clear: mesher.Grid = undefined;
            var filled: mesher.Grid = undefined;
            var cover: mesher.Cover = undefined; // was undurchsichtige Flächen verdeckt
            var wet: mesher.Cover = undefined; // und was durchsichtige
            var last: u32 = 0;
            var kind: ?@FieldType(Cell, "kind") = null;
            var mixed = false;
            var water = false;
            var sides: u8 = 0;
            var wets: u8 = 0;
            for (&solid, &clear, &filled, &cover, &wet, ids) |*a, *c, *f, *q, *o, id| {
                if (id != last) {
                    last = id;
                    const cell_: ?Cell = if (id == 0) null else w.cells.get(id).?;
                    kind = if (cell_) |x| x.kind else null;
                    sides = if (cell_) |x| x.sides else 0;
                    wets = if (cell_) |x| x.wet else 0;
                    if (cell_) |x| d.glass = d.glass or x.glass;
                }
                a.* = kind == .solid;
                c.* = kind == .clear;
                f.* = a.* or c.*;
                q.* = sides;
                o.* = wets;
                mixed = mixed or kind == .mixed;
                water = water or c.*;
            }
            if (mixed) for (0..16) |z| for (0..16) |y| for (0..16) |x| {
                const at = mesher.gridIndex(x + 1, y + 1, z + 1);
                const id = ids[at];
                if (id == 0 or filled[at]) continue;
                var hides = [2]u8{ 0, 0 }; // für Deckendes und Durchsichtiges
                for (&hides, [2]*const mesher.Cover{ &cover, &wet }) |*h, by| for (mesher.stride, 0..) |step, a| {
                    h.* |= (by[at - step] >> @intCast(2 * a + 1) & 1) << @intCast(2 * a);
                    h.* |= (by[at + step] >> @intCast(2 * a) & 1) << @intCast(2 * a + 1);
                };
                if (hides[0] == mesher.covered) continue; // rundum verdeckt: kein Strahl kommt hierher
                const use = Use{ .id = id, .at = @intCast(x + 16 * (y + 16 * z)) };
                const c = w.cells.getPtr(id).?;
                if (!c.sized) {
                    try d.unsized.append(gpa, id);
                    continue;
                }
                if (c.small) |list| if (c.solid < list.len) for (mesher.stride, 0..) |step, a| for ([2]usize{ at - step, at + step }, 0..) |n, up| {
                    const k = 2 * a + up;
                    if (c.rims[k] == 0 or ids[n] == 0 or hides[1] >> @intCast(k) & 1 != 0) continue;
                    if (w.cells.getPtr(ids[n]).?.rims[k ^ 1] == c.rims[k]) hides[1] |= @as(u8, 1) << @intCast(k);
                };
                if (c.small == null) try d.shared.append(gpa, use) else try d.small.append(gpa, .{ .use = use, .hidden = hides });
            };
            if (d.unsized.items.len != 0) return;
            try mesher.surface(&d.mesh, gpa, &solid, &cover, 1, .{ 0, 0, 0 }, std.math.maxInt(usize));
            try d.addSmall(w, 0);
            d.middle = @intCast(d.mesh.len());
            if (water) try mesher.surface(&d.mesh, gpa, &clear, &wet, 1, .{ 0, 0, 0 }, std.math.maxInt(usize));
            try d.addSmall(w, 1);
        }

        /// Hängt die deckenden (0) oder durchsichtigen (1) Dreiecke der kleinen Zellen an.
        fn addSmall(d: *Draft, w: *const World, part: usize) Error!void {
            const m = &d.mesh;
            for (d.small.items) |q| {
                const c = w.cells.getPtr(q.use.id).?;
                const list = if (part == 0) c.small.?[0..c.solid] else c.small.?[c.solid..];
                const o = [3]f32{ @floatFromInt(q.use.at & 15), @floatFromInt(q.use.at >> 4 & 15), @floatFromInt(q.use.at >> 8) };
                for (list) |x| {
                    if (@as(u32, q.hidden[part]) >> @intCast(x.side) & 1 != 0) continue;
                    var t = x.triangle;
                    for (&t) |*corner| for (corner, o) |*v, by| {
                        v.* += by;
                    };
                    try m.triangles.append(w.gpa, t);
                    try m.attributes.append(w.gpa, x.attribute);
                }
            }
        }
    };

    /// Wo im Ausschnitt die Gruppe beginnt, in der `index` liegt
    fn groupAt(w: *const World, index: u32) [3]u32 {
        const n = w.sections_size;
        var at = [3]u32{ index % n[0], index / n[0] % n[1], index / (n[0] * n[1]) };
        for (&at, group) |*a, g| a.* -= a.* % g;
        return at;
    }
    /// Ihr `k`ter Abschnitt; null: so weit reicht der Ausschnitt nicht
    fn mate(w: *const World, index: u32, k: usize) ?u32 {
        const n = w.sections_size;
        const q: u32 = @intCast(k);
        var at = w.groupAt(index);
        for (&at, [3]u32{ q % group[0], q / group[0] % group[1], q / (group[0] * group[1]) }, n) |*a, o, l| {
            a.* += o;
            if (a.* >= l) return null;
        }
        return at[0] + n[0] * (at[1] + n[1] * at[2]);
    }
    /// Nimmt einen Abschnitt in den Stapel auf, mit allen vorgemerkten seiner Gruppe und denen, die sich mit einem davon ein Netz
    /// teilen: viele kleine Netze kosten die Karte ein Vielfaches von wenigen größeren. `false`: das passt nicht mehr hinein
    fn pick(w: *World, index: u32, from: usize) Error!bool {
        const first = &w.sections[index];
        if (!first.dirty or first.picked) return true; // war schon mit einem anderen dran
        var want: u32 = first.mates;
        for (0..group_len) |k| if (w.mate(index, k)) |i| {
            if (w.sections[i].dirty) want |= @as(u32, 1) << @intCast(k);
        };
        // jeder gehört zu höchstens einer Gruppe, und wer eine andere mitbringt, war selbst gemeint
        for (0..group_len) |k| if (want >> @intCast(k) & 1 != 0) {
            want |= w.sections[w.mate(index, k).?].mates;
        };
        const list = &w.batch.sections;
        if (list.items.len - from + @popCount(want) > w.drafts.len) return false;
        try list.ensureUnusedCapacity(w.gpa, group_len);
        for (0..group_len) |k| if (want >> @intCast(k) & 1 != 0) {
            const i = w.mate(index, k).?;
            w.sections[i].picked = true;
            list.appendAssumeCapacity(i);
        };
        return true;
    }
    /// So viele am Anfang der Liste liegen in einer Gruppe und noch nebeneinander: der Ausschnitt kann mitten durch sie gehen
    fn together(w: *const World, list: []const u32) usize {
        const org = w.originOf(list[0]);
        for (list[1..], 1..) |i, n| {
            // der Ring kann eine Gruppe zerschneiden, und zwei Hälften können sich hier treffen
            if (!std.meta.eql(w.groupAt(i), w.groupAt(list[0]))) return n;
            const at = w.originOf(i);
            for (at, org, group) |a, b, g| if (@divFloor(a, @as(i32, @intCast(16 * g))) != @divFloor(b, @as(i32, @intCast(16 * g)))) return n;
        }
        return list.len;
    }
    /// Holt neue Netze einer Gruppe in den Stapel, erst das Deckende aller, dann das Durchsichtige
    fn collectGroup(w: *World, list: []const u32, drafts: []Draft) Error!void {
        const b = &w.batch;
        var glass = false;
        for (list, drafts) |i, *d| {
            try w.collectSection(i, d);
            glass = glass or d.glass;
        }
        var mates: u32 = 0;
        for (list) |i| for (0..group_len) |k| if (w.mate(i, k) == i) {
            mates |= @as(u32, 1) << @intCast(k);
        };
        const base = w.originOf(list[0]);
        for (0..2) |side| {
            const before = b.flat.len();
            for (list, drafts) |i, *d| {
                const from: usize = if (side == 0) 0 else d.middle;
                const to: usize = if (side == 0) d.middle else d.mesh.len();
                var off: [3]f32 = undefined;
                for (&off, w.originOf(i), base) |*o, a, c| o.* = @floatFromInt(a - c);
                try b.flat.triangles.ensureUnusedCapacity(w.gpa, to - from);
                try b.flat.attributes.ensureUnusedCapacity(w.gpa, to - from);
                for (d.mesh.triangles.items[from..to], d.mesh.attributes.items[from..to]) |t, x| {
                    var moved = t;
                    for (&moved) |*v| for (v, off) |*a, o| {
                        a.* += o;
                    };
                    b.flat.triangles.appendAssumeCapacity(moved);
                    var y = x;
                    if (x.material == 0) y.index = @intCast(node_section | (i + 1));
                    b.flat.attributes.appendAssumeCapacity(y);
                }
            }
            try b.counts.append(w.gpa, @intCast(b.flat.len() - before));
        }
        try b.leads.append(w.gpa, list[0]);
        for (list) |i| w.sections[i].mates = mates;
        w.sections[list[0]].glass = glass;
    }
    fn collectSection(w: *World, index: u32, d: *Draft) Error!void {
        const gpa = w.gpa;
        const s = &w.sections[index];
        for (&s.geometry) |*x| {
            if (x.accel.handle != 0) try w.retired.append(w.gpa, x.*); // noch in der sichtbaren Szene
            x.* = .{};
        }
        for (s.shared) |u| {
            const c = w.cells.getPtr(u.id).?;
            c.refs -= 1;
            if (c.refs == 0) w.mayFree(u.id);
        }
        gpa.free(s.shared);
        s.shared = &.{};

        const b = &w.batch;
        const org = w.originOf(index);
        const node = wrap(org);
        try w.setNode(index + 1, w.dag.nodeAt(node[0], node[1], node[2], 2));
        while (true) {
            if (d.failed) return error.OutOfMemory;
            if (d.unsized.items.len == 0) break;
            // Zellen, die hier zum ersten Mal vorkommen: das Maß bleibt, gerechnet wird noch einmal
            for (d.unsized.items) |id| {
                const c = w.cells.getPtr(id).?;
                if (!c.sized) try w.measure(c, id);
            }
            d.run(w, index);
        }
        s.glass = d.glass;
        if (d.shared.items.len == 0) return;
        try b.cells.ensureUnusedCapacity(gpa, d.shared.items.len);
        s.shared = try gpa.dupe(Use, d.shared.items);
        for (s.shared) |u| {
            const c = w.cells.getPtr(u.id).?;
            c.refs += 1;
            if (c.state == .bare) {
                try w.takeNumber(c, u.id);
                c.state = .queued;
                b.cells.appendAssumeCapacity(u.id);
            }
        }
    }

    /// Entscheidet, ob eine Zelle klein genug für das Netz des Abschnitts ist.
    fn measure(w: *World, c: *Cell, id: u32) Error!void {
        const m = &w.mesh;
        m.clear();
        const middle = try w.addCell(m, id, small_limit);
        const sways = c.sway[0] != 0 or c.sway[1] != 0;
        const round = c.shape != 0 and w.shapes.items[c.shape - 1].mesh.points.items.len != 0;
        if (!round and !sways and m.len() <= small_limit) {
            const list = try w.gpa.alloc(Small, m.len());
            for (list, m.triangles.items, m.attributes.items) |*x, t, a| {
                x.* = .{ .triangle = t, .attribute = a, .side = 6 };
                for (0..3) |k| for ([2]f32{ 0, 1 }, 0..) |v, up| {
                    if (t[0][k] == v and t[1][k] == v and t[2][k] == v) x.side = @intCast(2 * k + up);
                };
            }
            c.small = list;
            c.solid = @intCast(middle);
        }
        c.sized = true;
    }

    /// Vernetzt einen Teil der vorgemerkten Zellen; mehrere davon laufen nebeneinander.
    const Worker = struct {
        w: *const World,
        ids: []const u32,
        counts: []u32, // zwei je Zelle
        mesh: mesher.Mesh = .{},
        failed: bool = false,

        fn run(k: *Worker) void {
            for (k.ids, 0..) |id, i| {
                const start = k.mesh.len();
                const middle = k.w.addCell(&k.mesh, id, std.math.maxInt(usize)) catch {
                    k.failed = true;
                    return;
                };
                const c = k.w.cells.get(id).?;
                if (c.shape == 0) for (k.mesh.attributes.items[start..]) |*x| {
                    x.index = @intCast(c.number);
                };
                if (c.sway[0] != 0 or c.sway[1] != 0) for (k.mesh.attributes.items[start..]) |*x| {
                    x.material |= mesher.sways;
                };
                k.counts[2 * i] = @intCast(middle - start);
                k.counts[2 * i + 1] = @intCast(k.mesh.len() - middle);
            }
        }
    };

    fn buildBatch(w: *World) Error!void {
        const gpa = w.gpa;
        const b = &w.batch;
        const flat_counts = b.counts.items.len;
        const cells = b.cells.items;
        const counts = blk: {
            _ = try b.counts.addManyAsSlice(gpa, cells.len * 2);
            break :blk b.counts.items;
        };
        errdefer for (cells) |id| for (&w.cells.getPtr(id).?.shared) |*x| w.drop(x) catch {};
        for (cells) |id| {
            const c = w.cells.getPtr(id).?;
            if (c.shape == 0) continue;
            const m = &w.shapes.items[c.shape - 1].mesh;
            if (m.points.items.len != 0) c.shared[0] = try w.upload(m);
        }
        // je 24 Zellen ein Kern, sonst kostet das Starten mehr als es bringt
        var workers: [12]Worker = undefined;
        var threads: [workers.len]?std.Thread = @splat(null);
        const n = @min(@min(workers.len, cells.len / 24 + 1), std.Thread.getCpuCount() catch 1);
        const share = (cells.len + n - 1) / n;
        for (workers[0..n], 0..) |*k, i| {
            const from = @min(i * share, cells.len);
            const to = @min(from + share, cells.len);
            k.* = .{ .w = w, .ids = cells[from..to], .counts = counts[flat_counts + 2 * from .. flat_counts + 2 * to] };
        }
        defer for (workers[0..n]) |*k| k.mesh.deinit(gpa);
        for (threads[1..n], workers[1..n]) |*t, *k| t.* = std.Thread.spawn(.{}, Worker.run, .{k}) catch blk: {
            k.run();
            break :blk null;
        };
        workers[0].run();
        for (threads[1..n]) |t| if (t) |x| x.join();
        var parts: [workers.len + 1]Part = undefined;
        parts[0] = .{ .mesh = &b.flat, .to = b.flat.len() };
        for (parts[1..][0..n], workers[0..n]) |*q, *k| {
            if (k.failed) return error.OutOfMemory;
            q.* = .{ .mesh = &k.mesh, .to = k.mesh.len() };
        }
        const out = try gpa.alloc(Geometry, counts.len);
        defer gpa.free(out);
        try w.create(parts[0 .. n + 1], counts, out);
        for (out, 0..) |x, i| {
            if (x.accel.handle == 0) continue;
            if (i < flat_counts) {
                w.sections[b.leads.items[i / 2]].geometry[i % 2] = x;
            } else w.cells.getPtr(cells[(i - flat_counts) / 2]).?.shared[i % 2] = x;
        }
        for (cells) |id| w.cells.getPtr(id).?.state = .built;
    }

    /// Legt Netze auf der GPU an: `parts` hintereinander enthalten je `counts[i]` Dreiecke.
    const Part = struct { mesh: *const mesher.Mesh, from: usize = 0, to: usize };
    fn create(w: *World, parts: []const Part, counts: []const u32, out: []Geometry) Error!void {
        @memset(out, .{});
        var total: usize = 0;
        for (parts) |q| total += q.to - q.from;
        if (total == 0) return;
        if (w.attributes.used + total >= max_triangles) return invalid("mehr als 2^28 Dreiecke", .{});
        const size = @sizeOf(mesher.Triangle);
        try w.g.upload.reserve(w.g, total * size);
        // Kleine Netze liegen am Stück, das spart Aufträge; große füllen einzeln die Lücken
        const apart = total > counts.len * 1024;
        const whole = if (apart) Ranges.Range{} else w.attributes.take(@intCast(total));
        errdefer for (out) |*x| {
            w.attributes.give(w.gpa, x.attributes) catch {};
            x.* = .{};
        };
        var start = whole.start;
        for (counts, out) |c, *x| if (c != 0) {
            x.attributes = if (apart) w.attributes.take(c) else .{ .start = start, .len = c };
            start += c;
        };
        if (w.attributes.end >= max_triangles) return invalid("mehr als 2^28 Dreiecke", .{});
        try w.attributes_gpu.grow(w.g, @as(usize, w.attributes.end) * 8);
        var at: u64 = 0;
        for (parts) |q| {
            try w.g.writeSide(w.g.upload.ptr + at * size, std.mem.sliceAsBytes(q.mesh.triangles.items[q.from..q.to]));
            at += q.to - q.from;
        }
        var part: usize = 0;
        var done: usize = 0; // Dreiecke aus `parts[part]`
        for (out) |x| {
            var to = x.attributes.start;
            const end = to + x.attributes.len;
            while (to != end) {
                const q = &parts[part];
                const from = q.from + done;
                const n = @min(end - to, q.to - from);
                try w.g.write(w.attributes_gpu.ptr + @as(u64, to) * 8, std.mem.sliceAsBytes(q.mesh.attributes.items[from..][0..n]));
                to += @intCast(n);
                done += n;
                if (q.from + done == q.to) {
                    part += 1;
                    done = 0;
                }
            }
        }
        const accels = &w.batch.accels;
        try accels.resize(w.gpa, counts.len);
        @memset(accels.items, .{});
        errdefer for (accels.items) |*a| w.g.freeAccel(a);
        try w.g.buildMeshes(w.g.upload.ptr, counts, accels.items);
        for (accels.items, out) |a, *x| x.accel = a;
    }

    // ------------------------------------------------------------ Ferne

    /// Zerlegt `size` Würfel samt Rand in Flächen; auch neben allem anderen her.
    pub fn makeBlock(w: *const World, size: [3]u32, grid: [*]const u16, heights: [2]f32) Error!*Block {
        for (heights) |h| if (!(h > 0 and h <= 1)) return invalid("Höhe im Würfel: über 0 bis 1", .{});
        for (size) |n| if (n == 0 or n > 512) return invalid("Fernabschnitt: 1 bis 512 Würfel je Achse", .{});
        const cubes = grid[0 .. @as(usize, size[0] + 2) * (size[1] + 2) * (size[2] + 2)];
        var glass = false;
        for (cubes) |m| {
            const q = m & ~mesher.layer;
            glass = glass or (q <= dagm.max_material and w.isGlass(q));
            if (q > dagm.max_material or (q != m and (q == 0 or w.clear[q]))) return invalid("Material {d} geht hier nicht", .{m});
        }
        const b = try w.gpa.create(Block);
        b.* = .{ .size = size, .glass = glass };
        errdefer w.freeBlock(b);
        try mesher.blocks(&b.mesh, w.gpa, size, cubes, &w.clear, &w.flat, false, heights);
        b.middle = @intCast(b.mesh.len());
        try mesher.blocks(&b.mesh, w.gpa, size, cubes, &w.clear, &w.flat, true, heights);
        return b;
    }
    /// Dasselbe als glatte Fläche, siehe `mesher.net`
    pub fn makeSmooth(w: *const World, size: [3]u32, grid: [*]const u16, fill: [*]const u8, looks: []const detail.Look) Error!*Block {
        for (size) |n| if (n == 0 or n > 512) return invalid("Fernabschnitt: 1 bis 512 Würfel je Achse", .{});
        const count = @as(usize, size[0] + 2) * (size[1] + 2) * (size[2] + 2);
        for (grid[0..count]) |m| if (m >= looks.len or m > dagm.max_material) return invalid("Material {d} ohne Aussehen", .{m});
        const b = try w.gpa.create(Block);
        b.* = .{ .size = size };
        errdefer w.freeBlock(b);
        try mesher.net(&b.mesh, w.gpa, size, grid[0..count], fill[0..count], looks, &w.clear, false);
        b.middle = @intCast(b.mesh.len());
        try mesher.net(&b.mesh, w.gpa, size, grid[0..count], fill[0..count], looks, &w.clear, true);
        return b;
    }
    /// Einzelne deckende Dreiecke dazu, in Würfeln
    pub fn addToBlock(w: *const World, b: *Block, facets: []const detail.Facet) Error!void {
        const old = b.mesh.len();
        errdefer {
            b.mesh.triangles.shrinkRetainingCapacity(old);
            b.mesh.attributes.shrinkRetainingCapacity(old);
        }
        for (facets) |f| {
            if (f.material > dagm.max_material) return invalid("Material {d} > {d}", .{ f.material, dagm.max_material });
            const n = b.mesh.len();
            try b.mesh.add(w.gpa, f.position, @intCast(f.material));
            if (b.mesh.len() == n or f.material != 0) continue;
            const a = &b.mesh.attributes.items[n];
            a.material = mesher.own_color;
            a.index = mesher.packColor(f.color);
        }
        // Durchsichtiges bleibt hinten
        const more = b.mesh.len() - old;
        std.mem.rotate(mesher.Triangle, b.mesh.triangles.items[b.middle..], old - b.middle);
        std.mem.rotate(mesher.Attribute, b.mesh.attributes.items[b.middle..], old - b.middle);
        b.middle += @intCast(more);
    }
    pub fn freeBlock(w: *const World, b: *Block) void {
        b.mesh.deinit(w.gpa);
        w.gpa.destroy(b);
    }

    /// Setzt oder entfernt einen Fernabschnitt mit der Ecke `at` in Würfeln seiner Stufe.
    /// Nach Erfolg gehört `block` der Welt.
    pub fn setDistant(w: *World, level: u32, at: [3]i32, block: ?*Block) Error!void {
        if (level > max_level) return invalid("Stufe {d} > {d}", .{ level, max_level });
        for (at) |a| if (@abs(a) > 1 << 24) return invalid("Fernabschnitt liegt zu weit draußen", .{});
        const key = DistantKey{ .level = level, .at = at };
        if (block) |b| if (b.mesh.len() != 0) {
            // nicht alles bis zum Übernehmen im Speicher halten; wer in Scheiben übernimmt, will hier nicht warten
            if (!w.sliced and w.distant_triangles > 4 * batch_triangles) try w.buildDistant(std.math.inf(f64));
            try w.distant_queue.ensureUnusedCapacity(w.gpa, 1);
            const e = try w.distant.getOrPut(w.gpa, key);
            w.distant_queue.appendAssumeCapacity(.{ .key = key, .block = b });
            w.distant_triangles += b.mesh.len();
            if (!e.found_existing) e.value_ptr.* = .{};
            e.value_ptr.pending = @intCast(w.distant_queue.items.len);
            return;
        };
        if (w.distant.fetchRemove(key)) |old| { // ohne Flächen: wie entfernt
            try w.giveSlots(old.value.slots);
            w.live -= old.value.live;
            for (old.value.geometry) |x| if (x.accel.handle != 0) try w.retired.append(w.gpa, x);
        }
        if (block) |b| w.freeBlock(b);
    }

    /// Bringt die vorgemerkten Fernabschnitte auf die GPU und trägt ihre Instanzen ein.
    fn buildDistant(w: *World, end: f64) Error!void {
        if (now() > end) return;
        var alone = true;
        while (w.distant_done < w.distant_queue.items.len) {
            const start = now();
            const list = w.distant_queue.items[w.distant_done..];
            var parts: [64]Part = undefined;
            var counts: [2 * parts.len]u32 = undefined;
            var out: [2 * parts.len]Geometry = undefined;
            var n: usize = 0;
            var triangles: usize = 0;
            while (n < @min(list.len, parts.len) and triangles < batch_triangles) : (n += 1) {
                const b = list[n].block;
                if (!(alone and n == 0) and start + w.pace.cost(n + 1, triangles + b.mesh.len()) > end) break;
                parts[n] = .{ .mesh = &b.mesh, .to = b.mesh.len() };
                counts[2 * n ..][0..2].* = .{ b.middle, @intCast(b.mesh.len() - b.middle) };
                triangles += b.mesh.len();
            }
            if (n == 0) return;
            alone = false;
            try w.create(parts[0..n], counts[0 .. 2 * n], out[0 .. 2 * n]);
            if (end != std.math.inf(f64)) w.pace.learn(n, triangles, now() - start);
            const first = w.distant_done;
            w.distant_done += n;
            defer for (list[0..n]) |q| w.freeBlock(q.block);
            try w.placeDistant(first, out[0 .. 2 * n]);
        }
        if (w.distant_done != w.distant_queue.items.len) return;
        w.distant_queue.clearRetainingCapacity();
        w.distant_done = 0;
        w.distant_triangles = 0;
    }

    fn placeDistant(w: *World, first: usize, out: []Geometry) Error!void {
        for (w.distant_queue.items[first..][0 .. out.len / 2], 0..) |q, i| {
            const key = q.key;
            const new: *Pair = out[2 * i ..][0..2];
            const d = w.distant.getPtr(key) orelse {
                for (new) |*x| try w.drop(x); // inzwischen entfernt
                continue;
            };
            if (d.pending != first + i + 1) {
                for (new) |*x| try w.drop(x); // inzwischen ersetzt
                continue;
            }
            d.pending = 0;
            for (d.geometry) |x| if (x.accel.handle != 0) try w.retired.append(w.gpa, x);
            d.geometry = new.*;
            const s: f32 = @floatFromInt(@as(u32, 1) << @intCast(key.level));
            var base: [3]f32 = undefined;
            var middle: [3]f32 = undefined;
            for (&base, &middle, key.at, q.block.size) |*x, *y, a, n| {
                x.* = @as(f32, @floatFromInt(a)) * s;
                y.* = x.* + s * @as(f32, @floatFromInt(n)) / 2;
            }
            var count: u32 = 0;
            for (new) |x| count += @intFromBool(x.accel.handle != 0);
            if (count > d.slots.len) {
                try w.giveSlots(d.slots);
                d.slots = .{};
                d.slots = try w.takeSlots(count, middle);
            } else try w.instances_dirty.append(w.gpa, d.slots);
            w.live = w.live - d.live + count;
            d.live = count;
            var to = w.instances.items[d.slots.start..][0..d.slots.len];
            for (new.*, 0..) |x, side| if (x.accel.handle != 0) {
                to[0] = instance(x, maskOf(side, q.block.glass), base, .{ 0, 0, 0 });
                for ([3]usize{ 0, 5, 10 }) |k| to[0].transform[k] = s;
                to = to[1..];
            };
            for (to) |*x| x.* = w.hidden(middle);
        }
    }

    /// Trägt die Instanzen eines Abschnitts ein.
    fn placeSection(w: *World, index: u32) Error!void {
        const s = &w.sections[index];
        s.hidden = false;
        var count: u32 = 0;
        for (s.geometry) |x| count += @intFromBool(x.accel.handle != 0);
        for (s.shared) |u| for (w.cells.getPtr(u.id).?.shared) |x| {
            count += @intFromBool(x.accel.handle != 0);
        };
        const org = w.originOf(index);
        const base = [3]f32{ @floatFromInt(org[0]), @floatFromInt(org[1]), @floatFromInt(org[2]) };
        const middle = [3]f32{ base[0] + 8, base[1] + 8, base[2] + 8 };
        if (count > s.instances.len or (count == 0 and s.instances.len != 0)) {
            const old = s.instances;
            s.instances = .{};
            w.live -= s.live;
            s.live = 0;
            if (old.len != 0) try w.giveSlots(old);
            if (count != 0) s.instances = try w.takeSlots(count + spare_section, middle);
        } else if (count != 0) try w.instances_dirty.append(w.gpa, s.instances);
        w.live = w.live - s.live + count;
        s.live = count;
        const to = w.instances.items[s.instances.start..][0..s.instances.len];
        var i: usize = 0;
        for (s.geometry, 0..) |x, side| if (x.accel.handle != 0) {
            to[i] = instance(x, maskOf(side, s.glass), base, .{ 0, 0, 0 });
            i += 1;
        };
        for (s.shared) |u| {
            const o = [3]f32{ @floatFromInt(u.at & 15), @floatFromInt(u.at >> 4 & 15), @floatFromInt(u.at >> 8) };
            const c = w.cells.getPtr(u.id).?;
            for (c.shared, 0..) |x, side| if (x.accel.handle != 0) {
                to[i] = instance(x, maskOf(side, c.glass), base, o);
                if (side == 0 or c.sway[1] < 2) to[i].pad = @bitCast(c.sway); // das Wasser um eine Pflanze bleibt, wo es ist
                i += 1;
            };
        }
        @memset(to[i..], w.hidden(middle));
        if (s.queued) try w.conceal(s); // schon wieder veraltet
    }

    fn instance(x: Geometry, mask: u32, base: [3]f32, o: [3]f32) optix.Instance {
        return .{
            .transform = .{ 1, 0, 0, base[0] + o[0], 0, 1, 0, base[1] + o[1], 0, 0, 1, base[2] + o[2] },
            .instanceId = x.attributes.start,
            .sbtOffset = x.hit,
            .visibilityMask = mask,
            .traversableHandle = x.accel.handle,
        };
    }

    /// Hängt das Netz einer Zelle an; ab der zurückgegebenen Stelle ist es durchsichtig.
    /// Bricht ab, sobald es mehr als `most` Dreiecke hat.
    fn addCell(w: *const World, m_out: *mesher.Mesh, id: u32, most: usize) Error!usize {
        const c = w.cells.getPtr(id).?;
        const shape = c.shape;
        if (shape != 0) {
            const s = &w.shapes.items[shape - 1];
            const start = m_out.len();
            if (s.mesh.points.items.len != 0) return start; // baut buildBatch einzeln
            if (s.mesh.len() > most) {
                try m_out.attributes.appendSlice(w.gpa, s.mesh.attributes.items[0 .. most + 1]);
                return start;
            }
            try m_out.triangles.appendSlice(w.gpa, s.mesh.triangles.items);
            try m_out.attributes.appendSlice(w.gpa, s.mesh.attributes.items);
            return start + s.middle;
        }
        var v: dagm.Voxels = undefined;
        w.dag.readCell(id, &v);
        var solid: mesher.Grid = @splat(false);
        var clear: mesher.Grid = @splat(false);
        var cover: mesher.Cover = @splat(0);
        // was mit der Strömung geht, steht mitten in ihr: an den Seiten der Zelle hört sie nicht auf
        var filled: mesher.Cover = @splat(if (c.sway[1] >= 2) mesher.covered else 0);
        var water = false;
        for (0..16) |z| for (0..16) |y| for (0..16) |x| {
            const m = v[dagm.voxelIndex(x, y, z)];
            const at = mesher.gridIndex(x + 1, y + 1, z + 1);
            solid[at] = m != 0 and !w.clear[m];
            clear[at] = w.clear[m];
            cover[at] = if (solid[at]) mesher.covered else 0;
            filled[at] = if (m != 0) mesher.covered else 0;
            water = water or clear[at];
        };
        try mesher.surface(m_out, w.gpa, &solid, &cover, 1.0 / 16.0, .{ 0, 0, 0 }, most);
        const middle = m_out.len();
        if (water) try mesher.surface(m_out, w.gpa, &clear, &filled, 1.0 / 16.0, .{ 0, 0, 0 }, most);
        return middle;
    }

    /// Zellen eines Abschnitts mit einer Zelle Rand; false = Abschnitt leer.
    fn gather(w: *const World, org: [3]i32, ids: *[18 * 18 * 18]u32) bool {
        const q = wrap(org);
        const node = w.dag.nodeAt(q[0], q[1], q[2], 2);
        if (node == 0) return false;
        for (0..18) |z| for (0..18) |y| for (0..18) |x| {
            const inner = x -% 1 < 16 and y -% 1 < 16 and z -% 1 < 16;
            const id = &ids[mesher.gridIndex(x, y, z)];
            if (inner) {
                id.* = w.dag.under(node, 2, @intCast(x - 1), @intCast(y - 1), @intCast(z - 1));
                continue;
            }
            const p = [3]i32{ org[0] + @as(i32, @intCast(x)) - 1, org[1] + @as(i32, @intCast(y)) - 1, org[2] + @as(i32, @intCast(z)) - 1 };
            const c = wrap(p);
            id.* = if (w.inside(p, 1)) w.dag.getCell(c[0], c[1], c[2]) else 0;
        };
        return true;
    }
};
