//! CUDA-Kontext, OptiX-Pipeline, Speicher und Beschleunigungsstrukturen.

const std = @import("std");
const cuda = @import("cuda.zig");
const optix = @import("optix.zig");
pub const Crew = @import("crew.zig").Crew;
pub const Building = enum { once, keep, adapt };
const mesher = @import("mesher.zig");
const clouds = @import("clouds.zig");
const Ranges = @import("ranges.zig").Ranges;

pub const Ptr = cuda.CUdeviceptr;
pub const Error = error{ Gpu, NoDevice, OutOfVideoMemory };

/// So viel Grafikspeicher bleibt immer frei: Desktop und andere Programme
/// teilen sich die Karte, und der Treiber braucht selbst etwas.
const headroom = 256 << 20;
const Store = @import("store.zig").Store;
const Gauge = @import("store.zig").Gauge;
const Supply = @import("store.zig").Supply;

pub threadlocal var message: [2048:0]u8 = @splat(0);
pub fn setMessage(comptime fmt: []const u8, args: anytype) void {
    _ = std.fmt.bufPrintSentinel(&message, fmt, args, 0) catch {
        message[message.len - 1] = 0;
    };
}

/// Startparameter; Reihenfolge wie die P_*-Konstanten in pyrit.ptx.S
pub const Params = extern struct {
    scene: u64 = 0,
    attributes: Ptr = 0,
    dag: Ptr = 0,
    palette: Ptr = 0,
    lights: Ptr = 0,
    light_grid: Ptr = 0,
    guide: Ptr = 0,
    guide_prev: Ptr = 0,
    history: Ptr = 0,
    light: Ptr = 0,
    reservoir: Ptr = 0,
    reservoir_prev: Ptr = 0,
    in: Ptr = 0,
    out: Ptr = 0,
    image: Ptr = 0,
    width: u32 = 0,
    height: u32 = 0,
    frame: u32 = 0,
    bounces: u32 = 0,
    light_samples: u32 = 4,
    flags: u32 = 0,
    root: u32 = 0,
    step: u32 = 1,
    last: u32 = 0,
    max_history: u32 = 48,
    eye: [4]f32 = @splat(0),
    u: [4]f32 = @splat(0),
    v: [4]f32 = @splat(0),
    w: [4]f32 = @splat(0),
    prev_eye: [4]f32 = @splat(0),
    prev_u: [4]f32 = @splat(0),
    prev_v: [4]f32 = @splat(0),
    prev_w: [4]f32 = @splat(0),
    sun: [4]f32 = .{ -0.697, 0.472, 0.540, 0 },
    sun_color: [4]f32 = .{ 3.6, 2.9, 2.0, 0 },
    jitter: [2]f32 = @splat(0),
    accumulation: Ptr = 0,
    instances: Ptr = 0,
    grid: [3]u32 = @splat(1),
    light_count: u32 = 0,
    sky: Ptr = 0,
    sky_low: Ptr = 0,
    sky_size: u32 = 0,
    sky_low_size: u32 = 0,
    noise: Ptr = 0,
    cache: Ptr = 0,
    cache_mask: u32 = 0,
    cache_history: u32 = 64,
    smooth: Ptr = 0,
    time: f32 = 0,
    exposure: f32 = 1,
    glow: f32 = 0,
    sun_radius: f32 = 0.0047,
    fog: [4]f32 = .{ 0, 0, 0, 0 }, // Dichte, Abnahme je Einheit Höhe, Bezugshöhe
    hdr: Ptr = 0,
    glow_image: Ptr = 0,
    glow_width: u32 = 0,
    glow_height: u32 = 0,
    meter: Ptr = 0,
    adapt: f32 = 0,
    sea: u32 = 0, // das Auge ist im Wasser: dessen Material, ab Bit 12 wie viele Sechzehntel darüber es endet, ab Bit 24 wie offen es über ihm ist
    nodes: Ptr = 0,
    shade: Ptr = 0, // Sonne: Sichtbarkeit, n.s, Halbschattenbreite, Bilder
    shade_other: Ptr = 0, // Vorgänger beim Rendern, Ziel beim Filtern
    field_records: Ptr = 0, // das Feld, siehe field.zig
    field_masks: Ptr = 0,
    field_refs: Ptr = 0,
    field_lists: Ptr = 0,
    field_kinds: Ptr = 0,
    field_shapes: Ptr = 0,
    movers: u64 = 0, // nicht 0: es bewegt sich etwas
    mover_base: u64 = 0, // erste Instanz davon
    mover_motion: Ptr = 0, // je Instanz, wo ihre Punkte im vorigen Bild waren (world.Motion)
    mover_pixels: Ptr = 0, // 3 x je Pixel, was sich dort bewegt (Instanz + 1, reihum je Bild), dann 2 x die Orte von vorher
    dust: Ptr = 0, // Teilchen, die nahen zuerst (dust.zig)
    dust_light: Ptr = 0,
    dust_memory: Ptr = 0, // je Kennung das Licht der letzten Bilder
    dust_seen: Ptr = 0, // wie sie auf dem Bild liegen
    dust_tiles: Ptr = 0, // je Kachel ein Bit je Teilchen, dahinter je Kachel Anfang und Länge ihrer Liste
    dust_lists: Ptr = 0, // [0]: wie viel davon belegt ist
    sprites: Ptr = 0,
    dust_count: u32 = 0,
    dust_words: u32 = 0, // Bits je Kachel / 32
    dust_wide: u32 = 0, // Kacheln je Zeile
    dust_room: u32 = 0, // Plätze in `dust_lists`
    dust_front: Ptr = 0, // je Pixel die Tiefe der ersten Fläche: was dahinter schwebt, sehen die gebeugten Strahlen
    veil: Ptr = 0, // Sicht der Sonne auf die Teilchen: je Ebene veil_edge², siehe dust.zig
    dust_scene: u64 = 0, // die größeren als Kugeln, für Spiegel und Glas
    dust_index: Ptr = 0, // Kugel -> Teilchen
    glow_count: u32 = 0,
    glow_least: f32 = 0.004, // schwächer beleuchten sie nichts mehr
    sun_a: [4]f32 = @splat(0), // zwei Achsen quer zur Sonne
    sun_b: [4]f32 = @splat(0),
    glows: [4]Glow = @splat(.{}),
    lens: Ptr = 0, // Licht hinter Glaskörpern, siehe caustic.zig
    other_width: u32 = 0, // `resolve`: Größe des fertigen Bildes; danach, `blend`: die der Strahlen
    other_height: u32 = 0,
    ambient: [4]f32 = @splat(0), // Licht, das kein Dach aufhält
    bounce: Ptr = 0, // je Pixel, was auf sein Streulicht wartet, dann Marken, Liste und ihre Länge
    wet: f32 = 0, // was offen unter dem Himmel liegt: 0 trocken, 1 voller Pfützen
    drops: f32 = 0, // wie dicht Regentropfen darauf fallen
    snow: f32 = 0, // so viel davon liegt unter Schnee
    cloud_scale: f32 = 0, // 1 / Bildpunkt der Schattenkarte der Wolken
    cloud_shade: Ptr = 0, // siehe clouds.zig
    cloud_at: [4]f32 = @splat(0), // Mitte der Karte auf Höhe 0, Neigung der Sonnenstrahlen
    flash_at: [4]f32 = @splat(0), // Blitz: Ort, 1; sonst 0
    flash_color: [4]f32 = @splat(0),
    ring_count: u32 = 0,
    foam: f32 = 0,
    flicker: u32 = 0, // es gibt flackernde Lichter
    cloud_shadow: f32 = 0,
    rings: [most_rings][4]f32 = @splat(@splat(0)), // Ort; ganzer Teil: Stärke * 255, Rest: Anteil ihres Lebens
    reach: f32 = 1e6, // so weit sieht die Kamera
    moved: u32 = 0, // so oft rückte der Nullpunkt um 1024 weiter: x, ab Bit 16 z
    wave: [2]f32 = @splat(0), // das den Wellen dazu, deren Muster sich alle 200 pi wiederholt
};
pub const most_rings = 32;
/// Was der Kernel `sway` bekommt
pub const Sway = extern struct { from: Ptr, to: Ptr, count: u32, pixel: f32, eye: [3]f32, strength: [2]f32, direction: [2]f32, box: [4]f32, phase: [3]f32, phase_before: [3]f32, tide: [2]f32, whole: u32 };
comptime {
    std.debug.assert(@sizeOf(Sway) == 104 and @offsetOf(Sway, "eye") == 24 and @offsetOf(Sway, "box") == 52 and @offsetOf(Sway, "phase_before") == 80);
}
/// Licht aus leuchtenden Teilchen, für ein Bild zusammengefasst
pub const Glow = extern struct { position: [3]f32 = @splat(0), radius2: f32 = 0, color: [3]f32 = @splat(0), pad: f32 = 0 };
comptime {
    const at = struct {
        fn f(comptime name: []const u8) usize {
            return @offsetOf(Params, name);
        }
    }.f;
    std.debug.assert(@sizeOf(Params) == 1520 and at("reach") == 1504 and at("moved") == 1508 and at("wave") == 1512 and at("cloud_shade") == 920 and at("flash_at") == 944 and at("rings") == 992 and at("bounce") == 896 and at("ambient") == 880 and at("dust_front") == 664 and at("sun_a") == 704 and at("glows") == 736 and at("dust") == 592 and at("dust_room") == 660);
    std.debug.assert(at("width") == 120 and at("eye") == 160 and at("sun") == 288 and at("jitter") == 320);
    std.debug.assert(at("accumulation") == 328 and at("light_count") == 356 and at("sky") == 360 and at("noise") == 384);
    std.debug.assert(at("smooth") == 408 and at("time") == 416 and at("fog") == 432 and at("hdr") == 448 and at("glow_height") == 468 and at("meter") == 472 and at("shade") == 496 and at("sea") == 484 and at("field_records") == 512);
}
pub const flag_restir = 1;
pub const flag_accumulate = 2;
pub const flag_no_seed = 4; // Historie nicht aus dem Lichtcache vorbelegen
pub const flag_reset = 8;
pub const flag_no_aa = 16;
pub const flag_traits = 64; // Materialien mit Eigenheiten, siehe renderer.Trait
pub const flag_hurry = 32; // mehr Pixel leben ein paar Bilder lang von ihrer Historie

pub const Program = enum(u32) { render, cast, bounce, gather, veil, splat, settle, reach, project, collect, blend, filter, resolve, shrink, blur, meter, finish };
const program_count = @typeInfo(Program).@"enum".field_names.len;
pub const Pass = struct { program: Program, width: u32, height: u32, params: Params };

/// Beschleunigungsstruktur; ihr Speicher ist ein Stück eines Vorrats oder (slab 0) ein eigener
pub const Accel = struct { handle: u64 = 0, memory: Ptr = 0, bytes: usize = 0, slab: u32 = 0 };

/// Die vielen kleinen Netze teilen sich große Stücke: einzelne Anforderungen beim Treiber
/// dauern länger als ihr Bau.
const Slab = struct {
    ptr: Ptr = 0,
    ranges: Ranges = .{},
    const unit = 128; // Ausrichtung der Strukturen
    const size = 16 << 20;
};
const gpa = @import("vault.zig").allocator;

/// Nummer des Trefferprogramms; Dreiecke haben 0
pub const hit_sphere = 1;
pub const hit_segment = 2;
pub const hit_field = 3;
const mesh_flags = optix.build_flag_prefer_fast_trace | optix.build_flag_allow_compaction;

pub const Gpu = struct {
    cu: cuda.Driver,
    ox: optix.Api,
    device: c_int = 0,
    context: cuda.CUcontext = null,
    stream: cuda.CUstream = null,
    optix_context: optix.DeviceContext = null,
    module: optix.Module = null,
    rivals: Rivals = .{},
    round_modules: [2][2]optix.Module = @splat(@splat(null)), // Schnitt mit Kugeln und runden Strecken; ohne, mit Teilchen
    field_modules: [2]optix.Module = @splat(null),
    field_source: []const u8 = @embedFile("field_ptx"),
    groups: [8]optix.ProgramGroup = @splat(null), // Strahlenkernel, Fehlschuss, Treffer je Art
    pipeline: optix.Pipeline = null,
    sbt: optix.ShaderBindingTable = undefined,
    sbt_memory: Ptr = 0,
    kernel: u4 = 0, // Strahlkernel: 1 mit Texturen, 2 mit Bewegtem, 4 mit Glas, 8 mit Teilchen
    image_module: cuda.CUmodule = null,
    kernels: [program_count]cuda.CUfunction = @splat(null), // Bildfilter; [0] und [1] bleiben leer
    sway_kernel: cuda.CUfunction = null,
    pick_kernel: cuda.CUfunction = null,
    sky_kernels: [4]cuda.CUfunction = @splat(null), // clouds.Kernel
    params: Ptr = 0,
    /// Was das nächste Bild nicht braucht, rechnet hier neben dessen Strahlen (`submit` mit `overlap`)
    picture_ms: f64 = 0, // so lange zeichnet die Karte gerade an einem Bild
    late: cuda.CUstream = null,
    late_events: [2]cuda.CUevent = @splat(null), // Ende je Bild, abwechselnd
    pending: ?u1 = null, // Bild, dessen Rest vielleicht noch in `late` läuft
    earlier: ?u1 = null, // dasselbe für das Bild davor, bis das laufende fertig ist
    events: [3]cuda.CUevent = @splat(null),
    /// Neben dem Zeichnen: Netze entstehen in `side`, während `stream` rechnet. Alles, was ein
    /// laufendes Bild liest, wird nur in `stream` geschrieben, also erst nach ihm; freigegeben wird
    /// es erst, wenn das Bild fertig ist. So darf zwischen `submit` und `finish` alles geschehen.
    side: cuda.CUstream = null,
    bench: @import("texture.zig").Bench = .{},
    haul: cuda.CUstream = null, // bringt Daten fürs nächste Bild, während die Karte noch zeichnet
    hauled: cuda.CUevent = null,
    ahead: cuda.CUstream = null, // bereitet das nächste Bild vor, während das laufende noch entsteht
    prepared: cuda.CUevent = null,
    woven: [16]cuda.CUevent = @splat(null), // je ein Schub Netze, die in `side` neben einem Bild entstehen, im Kreis
    sewn: u32 = 0, // so viele Schübe sind aufgetragen
    needed: u32 = 0, // so viele davon braucht das nächste Bild
    held: u32 = 0, // auf so viele hat `stream` schon gewartet
    later: bool = false, // was gerade entsteht, zeigt erst ein späteres Bild: `require` sagt, wann
    queued: cuda.CUevent = null, // was in `stream` vor Nebenarbeit steht
    hauling: bool = false,
    out: cuda.CUstream = null, // holt fertige Bilder ab
    order: [2]cuda.CUevent = @splat(null), // Instanzen liegen bereit; neue Szene fertig
    chore: Chore = .{},
    scene_ms: f64 = 0, // so lange dauerte die letzte Szene, die nebenher entstand
    tiles_events: [2]cuda.CUevent = @splat(null),
    tiles_state: enum { free, open, running } = .free,
    tiles_count: usize = 0,
    chore_events: [2]cuda.CUevent = @splat(null),
    chore_state: enum { free, open, running } = .free,
    tied: bool = false, // im nächsten Bild steckt schon etwas, das in `stream` hinter dem laufenden entsteht
    drawing: bool = false, // zwischen `submit` und `finish`
    busy: bool = false, // in `stream` könnte noch etwas laufen
    picture: u32 = 0,
    crew: Crew = .{},
    ring: ?[*]u8 = null, // Zwischenlager für alles, was hinübergeht, während die GPU rechnet
    ring_head: usize = 0, // fortlaufend
    ring_tail: usize = 0,
    ring_mark: usize = 0, // Stand bei `submit`
    dead: std.ArrayList(struct { ptr: Ptr, picture: u32 }) = .empty,
    store: Store = .{},
    gauge: Gauge = .{},
    supply: Supply = .{},
    rack: @import("texture.zig").Rack = .{},
    dead_accels: std.ArrayList(Accel) = .empty,
    scratch: Buffer = .{},
    side_scratch: Buffer = .{},
    scene_scratch: Buffer = .{},
    ahead_scratch: Buffer = .{},
    upload: Buffer = .{},
    compacted: Ptr = 0,
    slabs: std.ArrayList(Slab) = .empty,
    accel_bytes: usize = 0,
    /// nur für Tests: so viele Belegungen gelingen noch
    fail_in: ?u32 = null,
    /// nur für Tests: hält `late` auf, damit das nächste Bild sicher schon schreibt; so viele Bytes dort
    linger: struct { ptr: Ptr = 0, bytes: usize = 0 } = .{},

    pub const max_launches = 24;
    const batch = 1024; // Netze je Durchgang in buildMeshes
    const ring_size = 64 << 20;

    pub fn check(g: *const Gpu, r: cuda.CUresult) Error!void {
        if (r == 0) return;
        setMessage("CUDA: {s}", .{g.cu.errorString(r)});
        return error.Gpu;
    }
    fn checkOx(g: *const Gpu, r: optix.Result, log: []const u8) Error!void {
        if (r == 0) return;
        setMessage("OptiX: {s}\n{s}", .{ g.ox.errorString(r), std.mem.sliceTo(log, 0) });
        return error.Gpu;
    }

    pub fn init(g: *Gpu) Error!void {
        g.* = .{ .cu = cuda.Driver.load() catch {
            setMessage("libcuda nicht gefunden oder zu alt", .{});
            return error.NoDevice;
        }, .ox = optix.Api.load() catch {
            setMessage("libnvoptix nicht gefunden oder ohne ABI {d}", .{optix.abi_version});
            return error.NoDevice;
        } };
        if (g.cu.cuInit(0) != 0 or g.cu.cuDeviceGet(&g.device, 0) != 0) {
            setMessage("keine CUDA-GPU", .{});
            return error.NoDevice;
        }
        try g.check(g.cu.cuDevicePrimaryCtxRetain(&g.context, g.device));
        errdefer g.deinit();
        try g.push();
        defer g.pop();
        try g.check(g.cu.cuStreamCreate(&g.stream, 0));
        // 1: hält sich nicht mit den Aufträgen auf, die sonst alles abwarten
        for ([_]*cuda.CUstream{ &g.side, &g.out, &g.haul, &g.late, &g.ahead }) |x| try g.check(g.cu.cuStreamCreate(x, 1));
        for (&g.late_events) |*e| try g.check(g.cu.cuEventCreate(e, 0));
        for (&g.events) |*e| try g.check(g.cu.cuEventCreate(e, 0));
        for (&g.order) |*e| try g.check(g.cu.cuEventCreate(e, 0));
        try g.check(g.cu.cuEventCreate(&g.hauled, 0));
        for (&g.woven) |*e| try g.check(g.cu.cuEventCreate(e, 0));
        try g.check(g.cu.cuEventCreate(&g.prepared, 0));
        try g.check(g.cu.cuEventCreate(&g.queued, 0));
        for (&g.chore_events) |*e| try g.check(g.cu.cuEventCreate(e, 0));
        for (&g.tiles_events) |*e| try g.check(g.cu.cuEventCreate(e, 0));
        try g.gauge.ask(g);
        g.supply.start(g);
        var ring: ?*anyopaque = null;
        try g.check(g.cu.cuMemHostAlloc(&ring, ring_size, 0));
        g.ring = @ptrCast(ring);
        g.params = try g.alloc(@sizeOf(Params));
        g.compacted = try g.alloc(8 * batch);
        try g.createPipeline();
        try g.loadKernels();
    }

    pub fn push(g: *Gpu) Error!void {
        try g.check(g.cu.cuCtxPushCurrent_v2(g.context));
    }
    pub fn pop(g: *Gpu) void {
        var c: cuda.CUcontext = null;
        _ = g.cu.cuCtxPopCurrent_v2(&c);
    }

    pub fn deinit(g: *Gpu) void {
        g.supply.stop();
        g.push() catch return;
        for ([_]cuda.CUstream{ g.stream, g.side, g.out, g.haul, g.late, g.ahead }) |x| if (x != null) {
            _ = g.cu.cuStreamSynchronize(x);
        };
        g.busy = false;
        g.bury(true);
        g.dead.deinit(gpa);
        g.dead_accels.deinit(gpa);
        if (g.pipeline != null) _ = g.ox.ft.optixPipelineDestroy(g.pipeline);
        for (g.groups) |p| if (p != null) {
            _ = g.ox.ft.optixProgramGroupDestroy(p);
        };
        for (g.round_modules[0] ++ g.round_modules[1] ++ g.field_modules ++ [1]optix.Module{g.module}) |m| if (m != null) {
            _ = g.ox.ft.optixModuleDestroy(m);
        };
        if (g.optix_context != null) _ = g.ox.ft.optixDeviceContextDestroy(g.optix_context);
        for ([_]*Ptr{ &g.sbt_memory, &g.params, &g.compacted }) |p| g.free(p);
        for (g.slabs.items) |*x| {
            g.free(&x.ptr);
            x.ranges.free.deinit(gpa);
        }
        g.slabs.deinit(gpa);
        for ([_]*Buffer{ &g.scratch, &g.side_scratch, &g.scene_scratch, &g.ahead_scratch, &g.upload }) |b| b.deinit(g);
        g.store.deinit(g);
        g.crew.stop();
        g.bench.close(g);
        g.rack.empty(g);
        if (g.ring) |r| _ = g.cu.cuMemFreeHost(r);
        if (g.image_module != null) _ = g.cu.cuModuleUnload(g.image_module);
        for (g.events ++ g.order ++ g.chore_events ++ g.tiles_events ++ g.late_events ++ g.woven ++ [3]cuda.CUevent{ g.prepared, g.hauled, g.queued }) |e| if (e != null) {
            _ = g.cu.cuEventDestroy_v2(e);
        };
        for ([_]cuda.CUstream{ g.stream, g.side, g.out, g.haul, g.late, g.ahead }) |x| if (x != null) {
            _ = g.cu.cuStreamDestroy_v2(x);
        };
        g.pop();
        _ = g.cu.cuDevicePrimaryCtxRelease_v2(g.device);
        g.context = null;
    }

    /// Prüft, ob der Treiber noch so viel hat; fehlt es, geben die Puffer her, was sie voraushalten
    pub fn room(g: *Gpu, bytes: usize) Error!void {
        const need = bytes +| headroom;
        if (g.gauge.free() >= need) return;
        try g.gauge.ask(g); // vor einem Nein lieber genau
        if (g.gauge.free() >= need) return;
        g.supply.shed(g);
        if (g.gauge.free() < need) return g.noMemory(bytes);
    }
    /// Frei beim Treiber oder vorausgehalten; fragt niemanden
    pub fn freeBytes(g: *Gpu) usize {
        return g.gauge.free() + g.supply.slack.load(.monotonic);
    }

    pub fn alloc(g: *Gpu, bytes: usize) Error!Ptr {
        if (g.fail_in) |*n| {
            if (n.* == 0) return g.noMemory(bytes);
            n.* -= 1;
        }
        return g.store.take(g, roundUp(bytes)) catch |e| {
            if (g.dead.items.len + g.dead_accels.items.len == 0) return e;
            try g.sync(); // was nur noch das laufende Bild braucht, ist gleich frei
            return g.store.take(g, bytes);
        };
    }
    /// Ähnliche Größen werden gleich, damit sie füreinander taugen
    fn roundUp(bytes: usize) usize {
        if (bytes < 256 << 10) return bytes;
        return std.mem.alignForward(usize, bytes, @as(usize, 1) << @intCast(std.math.log2_int(usize, bytes) - 4));
    }
    pub fn noMemory(g: *Gpu, bytes: usize) Error {
        const free_bytes = g.gauge.free();
        const total = g.gauge.total.load(.monotonic);
        setMessage("Grafikspeicher reicht nicht: {d} MB gebraucht, {d} von {d} MB frei, {d} MB bleiben reserviert", .{ (bytes + (1 << 20) - 1) >> 20, free_bytes >> 20, total >> 20, headroom >> 20 });
        return error.OutOfVideoMemory;
    }

    /// Gibt große Arbeitspuffer nach einem Aufbau zurück.
    pub fn trim(g: *Gpu) void {
        for ([_]*Buffer{ &g.scratch, &g.side_scratch, &g.scene_scratch, &g.ahead_scratch, &g.upload }) |b| if (b.capacity > 64 << 20) b.deinit(g);
    }

    pub fn allocZero(g: *Gpu, bytes: usize) Error!Ptr {
        var p = try g.alloc(bytes);
        errdefer g.free(&p);
        try g.check(g.cu.cuMemsetD8_v2(p, 0, @max(bytes, 16)));
        return p;
    }
    pub fn free(g: *Gpu, p: *Ptr) void {
        if (p.* != 0) {
            if (!g.busy) g.store.give(p.*) else g.dead.append(gpa, .{ .ptr = p.*, .picture = g.picture }) catch {
                g.sync() catch {};
                g.store.give(p.*);
            };
        }
        p.* = 0;
    }
    /// Gibt frei, was kein Bild mehr braucht; `all`: die GPU ruht.
    fn bury(g: *Gpu, all: bool) void {
        var kept: usize = 0;
        for (g.dead.items) |x| if (all or x.picture != g.picture) {
            g.store.give(x.ptr);
        } else { // könnte noch in einem Auftrag nach dem Bild stehen
            g.dead.items[kept] = x;
            kept += 1;
        };
        g.dead.shrinkRetainingCapacity(kept);
        const busy = g.busy;
        for (g.dead_accels.items) |*x| g.returnAccel(x);
        g.busy = busy;
        g.dead_accels.clearRetainingCapacity();
    }
    /// Schreibt, sobald alles fertig ist, was bis jetzt aufgetragen ist; `bytes` ist danach frei.
    pub fn write(g: *Gpu, dst: Ptr, bytes: []const u8) Error!void {
        return g.send(g.stream, dst, bytes);
    }
    /// Leert in der Reihenfolge von `write`.
    pub fn clear(g: *Gpu, dst: Ptr, bytes: usize) Error!void {
        return g.fill(dst, 0, bytes);
    }
    pub fn fill(g: *Gpu, dst: Ptr, value: u8, bytes: usize) Error!void {
        return g.check(g.cu.cuMemsetD8Async(dst, value, bytes, g.stream));
    }
    /// Schreibt gleich, auch neben einem Bild: nur für Speicher, den es nicht liest (`upload`).
    pub fn writeSide(g: *Gpu, dst: Ptr, bytes: []const u8) Error!void {
        try g.lineUp();
        return g.send(g.side, dst, bytes);
    }
    /// Zwischen zwei Bildern kommt Nebenarbeit erst nach dem, was schon in `stream` steht: dort warten
    /// vielleicht noch Netze, die neben dem vorigen Bild aufgetragen wurden und aus `upload` lesen.
    fn lineUp(g: *Gpu) Error!void {
        if (g.drawing or !g.busy) return;
        try g.check(g.cu.cuEventRecord(g.queued, g.stream));
        try g.check(g.cu.cuStreamWaitEvent(g.side, g.queued, 0));
    }
    pub fn send(g: *Gpu, stream: cuda.CUstream, dst: Ptr, all: []const u8) Error!void {
        var to = dst;
        var bytes = all;
        while (bytes.len != 0) {
            if (!g.busy) return g.check(g.cu.cuMemcpyHtoD_v2(to, bytes.ptr, bytes.len));
            const at = g.ring_head % ring_size;
            const n = @min(bytes.len, ring_size - at);
            if (g.ring_head + n - g.ring_tail > ring_size) {
                try g.sync();
                continue;
            }
            const from = g.ring.? + at;
            g.crew.copy(from[0..n], bytes[0..n]);
            try g.check(g.cu.cuMemcpyHtoDAsync_v2(to, from, n, stream));
            g.ring_head += std.mem.alignForward(usize, n, 64);
            to += n;
            bytes = bytes[n..];
        }
    }
    /// Ein Stück des Rings zum Hineinschreiben, danach `launch`: spart den Umweg über eigenen
    /// Speicher. null: so viel passt nicht hinein
    pub fn stage(g: *Gpu, bytes: usize) Error!?[]align(64) u8 {
        if (g.ring == null or bytes > ring_size / 2) return null;
        const at = g.ring_head % ring_size;
        if (at + bytes > ring_size) g.ring_head += ring_size - at;
        if (g.ring_head + bytes - g.ring_tail > ring_size) {
            try g.sync();
        }
        const from: [*]align(64) u8 = @alignCast(g.ring.? + g.ring_head % ring_size);
        return from[0..bytes];
    }
    /// Schickt Teile von `staged` los: jeder ab `at` nach `to`. Läuft neben dem Bild her, das gerade
    /// entsteht; `receive` lässt das nächste darauf warten.
    pub fn launch(g: *Gpu, staged: []align(64) const u8, parts: []const struct { at: usize, bytes: usize, to: Ptr }) Error!void {
        g.busy = true;
        g.ring_head += std.mem.alignForward(usize, staged.len, 64);
        if (g.earlier) |k| try g.check(g.cu.cuStreamWaitEvent(g.haul, g.late_events[k], 0)); // liest es vielleicht noch
        for (parts) |x| try g.check(g.cu.cuMemcpyHtoDAsync_v2(x.to, staged.ptr + x.at, x.bytes, g.haul));
        try g.check(g.cu.cuEventRecord(g.hauled, g.haul));
        g.hauling = true;
    }
    /// Der letzte Schub, den das nächste Bild braucht. Ist sein Platz schon neu vergeben, wartet man nur etwas länger
    fn wovenLast(g: *const Gpu) cuda.CUevent {
        return g.woven[g.needed % g.woven.len];
    }
    /// Das nächste Bild zeigt alles, was aufgetragen ist
    pub fn require(g: *Gpu) void {
        g.needed = g.sewn;
    }
    /// Sind alle aufgetragenen Netze fertig? Fragt nur
    pub fn sewnAll(g: *Gpu) bool {
        return g.cu.cuEventQuery(g.woven[g.sewn % g.woven.len]) == 0;
    }
    /// Was danach in `stream` kommt, darf die Netze benutzen, die `buildLoose` aufgetragen hat
    fn weave(g: *Gpu) Error!void {
        if (g.held == g.needed) return;
        g.held = g.needed;
        try g.check(g.cu.cuStreamWaitEvent(g.stream, g.wovenLast(), 0));
    }
    /// Strom für die Vorbereitung des nächsten Bilds neben dem laufenden. Sie darf lesen, was `haul` und `side` schon
    /// aufgetragen haben, und beschreiben, was zuletzt das vorige Bild las: das hat höchstens noch späte Durchläufe.
    /// Nach `arrive` wartet `stream` auf sie.
    pub fn leave(g: *Gpu) Error!cuda.CUstream {
        try g.check(g.cu.cuStreamWaitEvent(g.ahead, g.events[0], 0)); // was vor dem laufenden Bild noch in `stream` stand
        // immer: `held` und `hauling` sagen nur, ob `stream` schon wartet
        try g.check(g.cu.cuStreamWaitEvent(g.ahead, g.hauled, 0));
        try g.check(g.cu.cuStreamWaitEvent(g.ahead, g.wovenLast(), 0));
        if (g.earlier) |k| try g.check(g.cu.cuStreamWaitEvent(g.ahead, g.late_events[k], 0));
        return g.ahead;
    }
    pub fn arrive(g: *Gpu, stream: cuda.CUstream) Error!void {
        if (stream != g.ahead) return;
        try g.check(g.cu.cuEventRecord(g.prepared, g.ahead));
        try g.check(g.cu.cuStreamWaitEvent(g.stream, g.prepared, 0));
    }
    pub fn receive(g: *Gpu) Error!void {
        if (!g.hauling) return;
        g.hauling = false;
        try g.check(g.cu.cuStreamWaitEvent(g.stream, g.hauled, 0));
    }
    pub fn read(g: *Gpu, dst: []u8, src: Ptr) Error!void {
        if (dst.len != 0) try g.check(g.cu.cuMemcpyDtoH_v2(dst.ptr, src, dst.len));
    }
    /// Liest, was mit dem letzten Bild fertig wurde, ohne auf Späteres zu warten.
    pub fn readPicture(g: *Gpu, dst: []u8, src: Ptr) Error!void {
        if (g.drawing) try g.check(g.cu.cuEventSynchronize(g.events[2]));
        if (g.pending) |k| try g.check(g.cu.cuEventSynchronize(g.late_events[k]));
        try g.check(g.cu.cuMemcpyDtoHAsync_v2(dst.ptr, src, dst.len, g.out));
        try g.check(g.cu.cuStreamSynchronize(g.out));
    }
    /// Wartet auf alles.
    pub fn sync(g: *Gpu) Error!void {
        try g.check(g.cu.cuStreamSynchronize(g.stream));
        try g.check(g.cu.cuStreamSynchronize(g.side));
        try g.check(g.cu.cuStreamSynchronize(g.haul));
        try g.check(g.cu.cuStreamSynchronize(g.late));
        g.ring_tail = g.ring_head;
        g.busy = false;
        g.bury(true);
    }

    fn createPipeline(g: *Gpu) Error!void {
        try g.checkOx(g.ox.ft.optixDeviceContextCreate(g.context, &.{}, &g.optix_context), "");
        try g.build(ray_kernels[0], false, 0);
    }

    const ray_kernels = blk: {
        var all: [16][]const u8 = undefined;
        for (&all, 0..) |*x, i| x.* = @embedFile(std.fmt.comptimePrint("rays{d}_ptx", .{i}));
        break :blk all;
    };
    /// Wechselt auf einen Strahlkernel, der auch `what` kann (1 Texturen, 2 Bewegtes, 4 Glas, 8 Teilchen); wer es nicht
    /// braucht, bleibt beim schnelleren.
    pub fn enable(g: *Gpu, what: u4) Error!void {
        const kernel = g.kernel | what;
        if (g.kernel == kernel) return;
        try g.sync();
        var old = .{ g.pipeline, g.groups, g.module, g.sbt_memory, g.sbt };
        g.pipeline = null;
        g.groups = @splat(null);
        g.module = null;
        g.sbt_memory = 0;
        defer {
            if (old[0] != null) _ = g.ox.ft.optixPipelineDestroy(old[0]);
            for (old[1]) |p| if (p != null) {
                _ = g.ox.ft.optixProgramGroupDestroy(p);
            };
            if (old[2] != null) _ = g.ox.ft.optixModuleDestroy(old[2]);
            g.free(&old[3]);
        }
        errdefer { // das alte bleibt, das halbe neue geht
            std.mem.swap(optix.Pipeline, &g.pipeline, &old[0]);
            std.mem.swap(@TypeOf(g.groups), &g.groups, &old[1]);
            std.mem.swap(optix.Module, &g.module, &old[2]);
            std.mem.swap(Ptr, &g.sbt_memory, &old[3]);
            g.sbt = old[4];
        }
        try g.build(ray_kernels[kernel], kernel & 8 != 0, 0);
        g.kernel = kernel;
        g.rivals.load(g);
    }

    /// `registers`: höchstens so viele je Strahl, 0 überlässt es OptiX (128)
    fn build(g: *Gpu, source: []const u8, dusty: bool, registers: u16) Error!void {
        const ptx = exact(source) catch return noRoom();
        defer gpa.free(ptx);
        var log: [4096]u8 = @splat(0);
        var n: usize = log.len;
        const ft = &g.ox.ft;
        const po = optix.PipelineCompileOptions{
            .traversableGraphFlags = optix.traversable_graph_flag_allow_single_level_instancing, // tiefer verschachtelt: +60 % Bildzeit
            .numPayloadValues = if (dusty) 2 else 0, // wo `DUSTRAY` sammelt
            .numAttributeValues = 2,
            .pipelineLaunchParamsVariableName = "params",
            .pipelineLaunchParamsSizeInBytes = @sizeOf(Params),
            .usesPrimitiveTypeFlags = optix.primitive_type_flags_custom | optix.primitive_type_flags_triangle | optix.primitive_type_flags_sphere | optix.primitive_type_flags_round_linear,
        };
        try g.checkOx(ft.optixModuleCreate(g.optix_context, &.{ .maxRegisterCount = registers }, &po, ptx.ptr, ptx.len, &log, &n, &g.module), &log);
        const round = &g.round_modules[@intFromBool(dusty)];
        const field_module = &g.field_modules[@intFromBool(dusty)];
        if (field_module.* == null) {
            const field = exact(g.field_source) catch return noRoom();
            defer gpa.free(field);
            n = log.len;
            try g.checkOx(ft.optixModuleCreate(g.optix_context, &.{}, &po, field.ptr, field.len, &log, &n, field_module), &log);
        }
        for (round, [2]c_uint{ optix.primitive_type_sphere, optix.primitive_type_round_linear }) |*m, t| if (m.* == null)
            try g.checkOx(ft.optixBuiltinISModuleGet(g.optix_context, &.{}, &po, &.{ .builtinISModuleType = t, .buildFlags = mesh_flags }, m), "");
        var desc = [8]optix.ProgramGroupDesc{
            .{ .kind = optix.program_group_kind_raygen, .u = .{ .raygen = .{ .module = g.module, .entryFunctionName = "__raygen__render" } } },
            .{ .kind = optix.program_group_kind_miss, .u = .{ .miss = .{ .module = g.module, .entryFunctionName = "__miss__ms" } } },
            undefined,
            undefined,
            undefined,
            undefined,
            .{ .kind = optix.program_group_kind_raygen, .u = .{ .raygen = .{ .module = g.module, .entryFunctionName = "__raygen__cast" } } },
            .{ .kind = optix.program_group_kind_raygen, .u = .{ .raygen = .{ .module = g.module, .entryFunctionName = "__raygen__bounce" } } },
        };
        for (desc[2..6], [4]optix.Module{ null, round[0], round[1], field_module.* }) |*d, m|
            d.* = .{ .kind = optix.program_group_kind_hitgroup, .u = .{ .hitgroup = .{ .moduleCH = g.module, .entryFunctionNameCH = "__closesthit__ch", .moduleIS = m } } };
        desc[5].u.hitgroup.entryFunctionNameIS = "__intersection__field";
        if (dusty) {
            desc[3].u.hitgroup.moduleAH = g.module;
            desc[3].u.hitgroup.entryFunctionNameAH = "__anyhit__dust";
        }
        n = log.len;
        try g.checkOx(ft.optixProgramGroupCreate(g.optix_context, &desc, desc.len, &.{}, &log, &n, &g.groups), &log);
        n = log.len;
        try g.checkOx(ft.optixPipelineCreate(g.optix_context, &po, &.{ .maxTraceDepth = 1, .maxTraversableGraphDepth = 2 }, &g.groups, g.groups.len, &log, &n, &g.pipeline), &log);
        var css: c_uint = 0;
        var sub: c_uint = 0;
        var records: [8][32]u8 align(16) = undefined;
        for (g.groups, &records) |p, *r| {
            var s = optix.StackSizes{};
            try g.checkOx(ft.optixProgramGroupGetStackSize(p, &s, g.pipeline), "");
            css = @max(css, s.cssRG);
            sub = @max(sub, @max(s.cssMS, @max(s.cssCH, s.cssIS + s.cssAH)));
            try g.checkOx(ft.optixSbtRecordPackHeader(p, r), "");
        }
        try g.checkOx(ft.optixPipelineSetStackSize(g.pipeline, 0, 0, css + sub, 2), "");
        g.sbt_memory = try g.alloc(@sizeOf(@TypeOf(records)));
        try g.write(g.sbt_memory, std.mem.asBytes(&records));
        g.sbt = .{
            .raygenRecord = g.sbt_memory,
            .missRecordBase = g.sbt_memory + 32,
            .missRecordStrideInBytes = 32,
            .missRecordCount = 1,
            .hitgroupRecordBase = g.sbt_memory + 64,
            .hitgroupRecordStrideInBytes = 32,
            .hitgroupRecordCount = 4,
        };
    }

    /// Vergleicht Kernel im laufenden Betrieb: PYRIT_COMPARE nennt Ordner (mit : getrennt) mit anderen
    /// Fassungen von raysN.ptx, field.ptx und image.ptx, Ordner@96 mit höchstens 96 Registern. Jedes Bild verfolgt dabei gleich viele Strahlen. Alle 16 Bilder kommt die nächste dran, so trifft Takt, Wärme und
    /// Inhalt alle gleich; nach je 700 Bildern stehen die Mittel auf stderr.
    const Rivals = struct {
        const most = 6;
        const Fields = struct { optix.Pipeline, [8]optix.ProgramGroup, optix.Module, Ptr, optix.ShaderBindingTable };
        rays: [most]?Fields = @splat(null),
        images: [most]?[program_count]cuda.CUfunction = @splat(null),
        count: usize = 0,
        seen: usize = 0,
        direct: [2][most]?struct { cuda.CUfunction, u64 } = @splat(@splat(null)), // bench/direct: erster Durchlauf, Streulicht
        sums: [most + 1][3]f64 = @splat(@splat(0)),

        fn fetch(folder: []const u8, name: []const u8) ?[]u8 {
            var path: [512]u8 = undefined;
            const f = std.c.fopen((std.fmt.bufPrintSentinel(&path, "{s}/{s}", .{ folder, name }, 0) catch return null).ptr, "rb") orelse return null;
            defer _ = std.c.fclose(f);
            const out = gpa.alloc(u8, 8 << 20) catch return null;
            const n = std.c.fread(out.ptr, 1, out.len, f);
            return gpa.realloc(out, n) catch out;
        }
        fn load(v: *Rivals, g: *Gpu) void {
            const list = std.mem.span(std.c.getenv("PYRIT_COMPARE") orelse return);
            v.* = .{};
            var it = std.mem.splitScalar(u8, list, ':');
            while (it.next()) |entry| {
                if (v.count == most) break;
                const at = std.mem.indexOfScalar(u8, entry, '@') orelse entry.len;
                const folder = entry[0..at];
                const registers = if (at < entry.len) std.fmt.parseInt(u16, entry[at + 1 ..], 10) catch 0 else 0;
                var name: [32]u8 = undefined;
                if (fetch(folder, std.fmt.bufPrint(&name, "rays{d}.ptx", .{g.kernel}) catch unreachable)) |source| {
                    const mine = Fields{ g.pipeline, g.groups, g.module, g.sbt_memory, g.sbt };
                    // ein eigenes Schnittprogramm nur, wo der Ordner eines hat
                    const field = &g.field_modules[@intFromBool(g.kernel & 8 != 0)];
                    const usual = .{ field.*, g.field_source };
                    if (fetch(folder, "field.ptx")) |x| field.*, g.field_source = .{ null, x };
                    defer field.*, g.field_source = usual;
                    if (g.build(source, g.kernel & 8 != 0, registers)) v.rays[v.count] = .{ g.pipeline, g.groups, g.module, g.sbt_memory, g.sbt } else |_| std.debug.print("Vergleich: {s}: {s}\n", .{ folder, std.mem.sliceTo(&message, 0) });
                    g.pipeline, g.groups, g.module, g.sbt_memory, g.sbt = mine;
                }
                for ([_][]const u8{ "render.cubin", "bounce.cubin" }, &v.direct) |file, *slot| if (fetch(folder, file)) |source| {
                    var m: cuda.CUmodule = undefined;
                    var f: cuda.CUfunction = undefined;
                    var at_: u64 = 0;
                    var n_: usize = 0;
                    var e = g.cu.cuModuleLoadDataEx(&m, source.ptr, 0, undefined, undefined);
                    if (e == 0) e = g.cu.cuModuleGetFunction(&f, m, "render");
                    if (e == 0) e = g.cu.cuModuleGetGlobal_v2(&at_, &n_, m, "params");
                    if (e == 0) slot[v.count] = .{ f, at_ };
                    std.debug.print("Direkt: {s}: {s} {d}\n", .{ folder, g.cu.errorString(e), n_ });
                };
                if (fetch(folder, "image.ptx")) |source| {
                    const mine = .{ g.image_module, g.kernels };
                    if (g.loadImage(source, registers)) v.images[v.count] = g.kernels else |_| std.debug.print("Vergleich: {s}: {s}\n", .{ folder, std.mem.sliceTo(&message, 0) });
                    g.image_module, g.kernels = mine;
                }
                v.count += 1;
            }
            std.debug.print("Vergleich: {d} Fassungen für Kernel {d}\n", .{ v.count, g.kernel });
        }
        fn turn(v: *const Rivals, picture: usize) usize {
            return picture / 16 % (v.count + 1);
        }
        fn note(v: *Rivals, picture: usize, t: [2]f32) void {
            if (v.count == 0 or picture % 16 < 3) return;
            const x = &v.sums[v.turn(picture)];
            x.* = .{ x[0] + t[0], x[1] + t[1], x[2] + 1 };
            v.seen += 1;
            if (v.seen < 700) return;
            v.seen = 0;
            for (v.sums[0 .. v.count + 1], 0..) |a, i| std.debug.print("Vergleich {d}: Strahlen {d:.3} ms, Bild {d:.3} ms\n", .{ i, a[0] / a[2], a[1] / a[2] });
            v.sums = @splat(@splat(0));
        }
    };

    /// Durchläufe ohne Strahlen sind gewöhnliche CUDA-Kernel
    fn loadKernels(g: *Gpu) Error!void {
        try g.loadImage(@embedFile("image_ptx"), 0);
    }
    fn loadImage(g: *Gpu, source: []const u8, registers: u16) Error!void {
        const ptx = exact(source) catch return noRoom();
        defer gpa.free(ptx);
        var log: [4096]u8 = @splat(0);
        const options = [_]c_int{ cuda.jit_error_log_buffer, cuda.jit_error_log_buffer_size, cuda.jit_max_registers };
        const values = [_]?*anyopaque{ &log, @ptrFromInt(log.len), @ptrFromInt(registers) };
        const e = g.cu.cuModuleLoadDataEx(&g.image_module, ptx.ptr, if (registers == 0) 2 else options.len, &options, &values);
        if (e != 0) {
            setMessage("CUDA: {s}\n{s}", .{ g.cu.errorString(e), std.mem.sliceTo(&log, 0) });
            return error.Gpu;
        }
        inline for (@typeInfo(Program).@"enum".field_names[3..], g.kernels[3..]) |name, *k| try g.check(g.cu.cuModuleGetFunction(k, g.image_module, name));
        try g.check(g.cu.cuModuleGetFunction(&g.sway_kernel, g.image_module, "sway"));
        try g.check(g.cu.cuModuleGetFunction(&g.pick_kernel, g.image_module, "pick_seen"));
        inline for (@typeInfo(clouds.Kernel).@"enum".field_names, &g.sky_kernels) |name, *k| try g.check(g.cu.cuModuleGetFunction(k, g.image_module, name));
    }

    /// Schreibt die Instanzen von `from`, die `list` nennt, dicht an dicht nach `to`
    pub fn pick(g: *Gpu, stream: cuda.CUstream, from: Ptr, list: Ptr, to: Ptr, count: u32) Error!void {
        const a: extern struct { from: Ptr, list: Ptr, to: Ptr, count: u32 } = .{ .from = from, .list = list, .to = to, .count = count };
        const args = [_]*const anyopaque{&a};
        g.busy = true;
        try g.check(g.cu.cuLaunchKernel(g.pick_kernel, (count + 127) / 128, 1, 1, 128, 1, 1, 0, stream, &args, null));
    }

    /// Biegt die Instanzen, die im Wind stehen, und schreibt sie von `from` nach `to`
    pub fn sway(g: *Gpu, stream: cuda.CUstream, w: *const Sway) Error!void {
        const args = [_]*const anyopaque{w};
        try g.check(g.cu.cuLaunchKernel(g.sway_kernel, (w.count + 127) / 128, 1, 1, 128, 1, 1, 0, stream, &args, null));
    }

    pub fn heaven(g: *Gpu, kernel: clouds.Kernel, a: *const clouds.Arguments) Error!void {
        const args = [_]*const anyopaque{a};
        g.busy = true;
        try g.check(g.cu.cuLaunchKernel(g.sky_kernels[@backingInt(kernel)], (a.launch[0] + 7) / 8, (a.launch[1] + 7) / 8, 1, 8, 8, 1, 0, g.stream, &args, null));
    }

    /// Trägt alle Durchläufe auf, ohne zu warten. Mit `overlap` läuft alles nach dem ersten Filter in
    /// `late` neben den Strahlen des nächsten Bildes: die warten meist auf Speicher und lassen den
    /// Kernen Platz. `finish` wartet nicht darauf, `follow` und `readPicture` schon. Wer so zeichnet,
    /// darf in den frühen Durchläufen nichts beschreiben, was die späten des vorigen Bildes lesen.
    pub fn submit(g: *Gpu, passes: []const Pass, overlap: bool) Error!void {
        std.debug.assert(!g.drawing);
        try g.weave();
        g.picture +%= 1;
        g.ring_mark = g.ring_head;
        g.busy = true;
        try g.check(g.cu.cuEventRecord(g.events[0], g.stream));
        g.tied = false;
        const before = g.pending;
        g.earlier = before;
        const k: u1 = @intCast(g.picture & 1);
        var stream = g.stream;
        var filters: usize = 0;
        const turn = g.rivals.turn(g.picture);
        const rival = if (turn != 0) g.rivals.rays[turn - 1] else null;
        const kernels = if (turn != 0) g.rivals.images[turn - 1] orelse g.kernels else g.kernels;
        for (passes) |p| {
            if (p.program == .filter) {
                // ab hier beschreibt dieses Bild, was der Rest des vorigen noch liest
                if (filters == 0) if (before) |x| try g.check(g.cu.cuStreamWaitEvent(stream, g.late_events[x], 0));
                if (filters == 1 and overlap) {
                    try g.check(g.cu.cuEventRecord(g.events[2], g.stream));
                    stream = g.late;
                    try g.check(g.cu.cuStreamWaitEvent(stream, g.events[2], 0));
                    if (g.linger.ptr != 0) for (0..30) |_| try g.check(g.cu.cuMemsetD8Async(g.linger.ptr, 0, g.linger.bytes, stream));
                }
                filters += 1;
            }
            if (p.program == .gather) try g.check(g.cu.cuMemsetD8Async(p.params.bounce + @as(u64, p.width) * p.height * 40, 0, 8, g.stream));
            const direct = if (turn == 0) null else switch (p.program) {
                .render => g.rivals.direct[0][turn - 1],
                .bounce => g.rivals.direct[1][turn - 1],
                else => null,
            };
            if (direct) |f| {
                const n = if (std.c.getenv("PYRIT_WARPS")) |x| std.fmt.parseInt(c_uint, std.mem.span(x), 10) catch 1024 else 1024;
                if (p.program == .render) try g.check(g.cu.cuMemsetD8Async(p.params.bounce + @as(u64, p.width) * p.height * 40 + 8, 0, 4, g.stream));
                try g.write(f[1], std.mem.asBytes(&p.params));
                try g.check(g.cu.cuLaunchKernel(f[0], n, 1, 1, 32, 1, 1, 0, g.stream, &.{}, null));
            } else if (p.program == .render) {
                try g.write(g.params, std.mem.asBytes(&p.params));
                try g.checkOx(g.ox.ft.optixLaunch(if (rival) |x| x[0] else g.pipeline, g.stream, g.params, @sizeOf(Params), if (rival) |*x| &x[4] else &g.sbt, p.width, p.height, 1), "");
            } else if (p.program == .bounce) {
                var sbt = if (rival) |x| x[4] else g.sbt;
                sbt.raygenRecord += 7 * 32;
                try g.write(g.params, std.mem.asBytes(&p.params));
                try g.checkOx(g.ox.ft.optixLaunch(if (rival) |x| x[0] else g.pipeline, g.stream, g.params, @sizeOf(Params), &sbt, p.width, p.height, 1), "");
            } else if (p.program == .cast) {
                try g.write(g.params, std.mem.asBytes(&p.params));
                var sbt = g.sbt;
                sbt.raygenRecord = g.sbt_memory + 6 * 32;
                try g.checkOx(g.ox.ft.optixLaunch(g.pipeline, g.stream, g.params, @sizeOf(Params), &sbt, p.width, p.height, 1), "");
            } else {
                const Arguments = extern struct { params: Params align(16), size: [4]u32 };
                const arguments = Arguments{ .params = p.params, .size = .{ p.width, p.height, 0, 0 } };
                try g.check(g.cu.cuLaunchKernel(kernels[@backingInt(p.program)], (p.width + 7) / 8, (p.height + 7) / 8, 1, 8, 8, 1, 0, stream, &.{&arguments}, null));
            }
            if (p.program == .render or p.program == .bounce) try g.check(g.cu.cuEventRecord(g.events[1], g.stream));
        }
        if (stream == g.late) {
            try g.check(g.cu.cuEventRecord(g.late_events[k], stream));
            g.pending = k;
        } else {
            try g.check(g.cu.cuEventRecord(g.events[2], stream));
            g.pending = null;
        }
        g.drawing = true;
    }
    /// Alles, was danach in `other` kommt, wartet auf der Karte auf das laufende Bild
    pub fn follow(g: *Gpu, other: cuda.CUstream) Error!void {
        if (g.drawing) try g.check(g.cu.cuStreamWaitEvent(other, g.events[2], 0));
        if (g.pending) |k| try g.check(g.cu.cuStreamWaitEvent(other, g.late_events[k], 0));
    }
    /// Was danach in `stream` kommt, darf auch beschreiben, was die späten Durchläufe lesen
    pub fn settle(g: *Gpu) Error!void {
        if (g.pending) |k| try g.check(g.cu.cuStreamWaitEvent(g.stream, g.late_events[k], 0));
    }
    /// Müsste `finish` nicht mehr warten? Fragt nur die Karte, auch neben anderer Arbeit am Kontext
    pub fn drawn(g: *Gpu) bool {
        return g.cu.cuEventQuery(g.events[2]) != cuda.error_not_ready;
    }
    /// Wartet, bis das nächste Bild anfangen kann. Zeiten: erster Durchlauf, alle weiteren bis dahin.
    pub fn finish(g: *Gpu) Error![2]f32 {
        if (!g.drawing) return .{ 0, 0 };
        g.drawing = false;
        try g.check(g.cu.cuEventSynchronize(g.events[2]));
        g.earlier = null;
        g.ring_tail = @max(g.ring_tail, g.ring_mark);
        // Oft ist auch sonst nichts mehr zu tun; dann geht alles wieder ohne Umweg
        if (g.cu.cuStreamQuery(g.stream) == 0 and g.cu.cuStreamQuery(g.side) == 0 and g.cu.cuStreamQuery(g.haul) == 0 and g.cu.cuStreamQuery(g.late) == 0) {
            g.ring_tail = g.ring_head;
            g.busy = false;
        }
        g.bury(!g.busy);
        var t: [2]f32 = undefined;
        for (&t, 0..) |*x, i| try g.check(g.cu.cuEventElapsedTime(x, g.events[i], g.events[i + 1]));
        g.rivals.note(g.picture, t);
        return t;
    }

    /// Baut viele Netze auf einmal: erst alle in einen gemeinsamen Zwischenspeicher, dann
    /// jedes verdichtet an seinen Platz. `counts`: Dreiecke je Netz, sie liegen ab
    /// `vertices` hintereinander. Bei Fehlern steht in `out`, was schon fertig ist.
    pub fn buildMeshes(g: *Gpu, vertices: Ptr, counts: []const u32, out: []Accel) Error!void {
        return g.buildMany(false, vertices, counts, out);
    }
    /// Dasselbe für Quader (kleinste, größte Ecke) des Felds
    pub fn buildBoxes(g: *Gpu, boxes: Ptr, counts: []const u32, out: []Accel) Error!void {
        return g.buildMany(true, boxes, counts, out);
    }
    fn input(comptime boxes: bool, at: *const [1]Ptr, count: u32, flags: *const [1]c_uint) optix.BuildInput {
        return if (boxes) .boxes(.{ .aabbBuffers = at, .numPrimitives = count, .flags = flags }) else .triangles(.{ .vertexBuffers = at, .numVertices = count * 3, .flags = flags });
    }
    fn buildMany(g: *Gpu, comptime boxes: bool, vertices: Ptr, counts: []const u32, out: []Accel) Error!void {
        const ft = &g.ox.ft;
        const opt = optix.AccelBuildOptions{ .buildFlags = mesh_flags };
        const flags = [1]c_uint{optix.geometry_flag_disable_anyhit};
        @memset(out, .{});
        var first: usize = 0;
        var at = vertices;
        if (g.drawing) return g.buildLoose(boxes, vertices, counts, out);
        try g.lineUp();
        while (first < counts.len) {
            var size: [batch]optix.AccelBufferSizes = undefined;
            var temp: usize = 0;
            var big: usize = 0;
            var n: usize = 0;
            while (n < batch and first + n < counts.len) : (n += 1) {
                size[n] = .{};
                if (counts[first + n] == 0) continue; // leeres Netz bleibt leer
                const v = [1]Ptr{at};
                const in = [1]optix.BuildInput{input(boxes, &v, counts[first + n], &flags)};
                try g.checkOx(ft.optixAccelComputeMemoryUsage(g.optix_context, &opt, &in, 1, &size[n]), "");
                const more_temp = std.mem.alignForward(usize, size[n].tempSizeInBytes, 128);
                const more_big = std.mem.alignForward(usize, size[n].outputSizeInBytes, 128);
                if (n > 0 and temp + big + more_temp + more_big > 96 << 20) break;
                temp += more_temp;
                big += more_big;
            }
            try g.side_scratch.reserve(g, temp + big);
            var handles: [batch]u64 = undefined;
            var t = g.side_scratch.ptr;
            var b = g.side_scratch.ptr + temp;
            for (size[0..n], handles[0..n], counts[first..][0..n], 0..) |s, *h, c, k| {
                const v = [1]Ptr{at};
                const in = [1]optix.BuildInput{input(boxes, &v, c, &flags)};
                const emit = [1]optix.AccelEmitDesc{.{ .result = g.compacted + 8 * k, .type = optix.property_type_compacted_size }};
                if (c == 0) continue;
                try g.checkOx(ft.optixAccelBuild(g.optix_context, g.side, &opt, &in, 1, t, s.tempSizeInBytes, b, s.outputSizeInBytes, h, &emit, 1), "");
                t += std.mem.alignForward(usize, s.tempSizeInBytes, 128);
                b += std.mem.alignForward(usize, s.outputSizeInBytes, 128);
                at += @as(u64, c) * @as(u64, if (boxes) 24 else @sizeOf(mesher.Triangle));
            }
            var small: [batch]u64 = undefined;
            try g.check(g.cu.cuMemcpyDtoHAsync_v2(&small, g.compacted, n * 8, g.side));
            try g.check(g.cu.cuStreamSynchronize(g.side));
            for (small[0..n], handles[0..n], out[first..][0..n], counts[first..][0..n]) |bytes, h, *a, c| {
                if (c == 0) continue;
                a.* = try g.takeAccel(bytes);
                try g.checkOx(ft.optixAccelCompact(g.optix_context, g.side, h, a.memory, bytes, &a.handle), "");
            }
            try g.check(g.cu.cuStreamSynchronize(g.side));
            first += n;
        }
    }

    /// Dasselbe, ohne auf die GPU zu warten, neben den Strahlen des laufenden Bilds: die Netze bleiben unverdichtet, denn wie klein sie
    /// werden könnten, wüsste man erst nach dem Bau.
    fn buildLoose(g: *Gpu, comptime boxes: bool, vertices: Ptr, counts: []const u32, out: []Accel) Error!void {
        const ft = &g.ox.ft;
        const opt = optix.AccelBuildOptions{ .buildFlags = optix.build_flag_prefer_fast_trace };
        const flags = [1]c_uint{optix.geometry_flag_disable_anyhit};
        const each: u64 = if (boxes) 24 else @sizeOf(mesher.Triangle);
        // gemessen wird die Karte, nicht wie lange die CPU vorher an den Dreiecken saß
        if (g.chore_state == .open) try g.check(g.cu.cuEventRecord(g.chore_events[0], g.side));
        var at = vertices;
        for (counts, out) |c, *a| {
            if (c == 0) continue;
            const v = [1]Ptr{at};
            const in = [1]optix.BuildInput{input(boxes, &v, c, &flags)};
            var size = optix.AccelBufferSizes{};
            try g.checkOx(ft.optixAccelComputeMemoryUsage(g.optix_context, &opt, &in, 1, &size), "");
            try g.side_scratch.reserve(g, size.tempSizeInBytes);
            a.* = try g.takeAccel(size.outputSizeInBytes);
            try g.checkOx(ft.optixAccelBuild(g.optix_context, g.side, &opt, &in, 1, g.side_scratch.ptr, g.side_scratch.capacity, a.memory, size.outputSizeInBytes, &a.handle, null, 0), "");
            at += c * each;
        }
        g.sewn +%= 1;
        try g.check(g.cu.cuEventRecord(g.woven[g.sewn % g.woven.len], g.side));
        if (!g.later) g.needed = g.sewn;
    }
    /// Wie lange die GPU an einem Stapel Netze sitzt, der neben einem Bild entsteht: es wird
    /// immer nur einer zugleich gemessen, und gewartet wird darauf nie.
    pub const Chore = struct { meshes: usize = 0, triangles: usize = 0, ms: f64 = 0 };
    /// Dasselbe für die Kacheln des Felds
    pub const Tiles = struct { count: usize = 0, ms: f64 = 0 };
    pub fn startTiles(g: *Gpu, count: usize) void {
        if (g.tiles_state != .free or count == 0) return;
        if (g.cu.cuEventRecord(g.tiles_events[0], g.side) != 0) return;
        g.tiles_count = count;
        g.tiles_state = .open;
    }
    pub fn endTiles(g: *Gpu) Error!void {
        if (g.tiles_state != .open) return;
        try g.check(g.cu.cuEventRecord(g.tiles_events[1], g.side));
        g.tiles_state = .running;
    }
    pub fn tilesTime(g: *Gpu) ?Tiles {
        if (g.tiles_state != .running or g.cu.cuEventQuery(g.tiles_events[1]) != 0) return null;
        g.tiles_state = .free;
        var ms: f32 = 0;
        if (g.cu.cuEventElapsedTime(&ms, g.tiles_events[0], g.tiles_events[1]) != 0) return null;
        return .{ .count = g.tiles_count, .ms = ms };
    }
    pub fn startChore(g: *Gpu, meshes: usize, triangles: usize) void {
        if (g.chore_state != .free or meshes == 0) return;
        if (g.cu.cuEventRecord(g.chore_events[0], g.side) != 0) return;
        g.chore = .{ .meshes = meshes, .triangles = triangles };
        g.chore_state = .open;
    }
    pub fn endChore(g: *Gpu) Error!void {
        if (g.chore_state != .open) return;
        try g.check(g.cu.cuEventRecord(g.chore_events[1], g.side));
        g.chore_state = .running;
    }
    pub fn choreTime(g: *Gpu) ?Chore {
        if (g.chore_state != .running or g.cu.cuEventQuery(g.chore_events[1]) != 0) return null;
        g.chore_state = .free;
        var ms: f32 = 0;
        if (g.cu.cuEventElapsedTime(&ms, g.chore_events[0], g.chore_events[1]) != 0) return null;
        g.chore.ms = ms;
        return g.chore;
    }

    pub fn buildTriangles(g: *Gpu, triangles: []const mesher.Triangle) Error!Accel {
        try g.upload.reserve(g, triangles.len * @sizeOf(mesher.Triangle));
        var a = [1]Accel{.{}};
        errdefer g.freeAccel(&a[0]);
        if (g.busy and triangles.len <= 4096) { // zu klein, um darauf zu warten
            try g.writeSide(g.upload.ptr, std.mem.sliceAsBytes(triangles));
            try g.buildLoose(false, g.upload.ptr, &.{@intCast(triangles.len)}, &a);
            return a[0];
        }
        try g.writeSide(g.upload.ptr, std.mem.sliceAsBytes(triangles));
        try g.buildMeshes(g.upload.ptr, &.{@intCast(triangles.len)}, &a);
        return a[0];
    }

    /// Kugeln (Mitte, Radius) oder, mit `segments`, runde Strecken von Punkt i zu i + 1
    pub fn buildRound(g: *Gpu, points: []const [4]f32, segments: []const u32) Error!Accel {
        const ft = &g.ox.ft;
        const bytes = points.len * 16;
        try g.sync();
        try g.upload.reserve(g, bytes + segments.len * 4);
        try g.write(g.upload.ptr, std.mem.sliceAsBytes(points));
        const middle = [1]Ptr{g.upload.ptr};
        const radius = [1]Ptr{g.upload.ptr + 12};
        const flags = [1]c_uint{optix.geometry_flag_disable_anyhit};
        var in = [1]optix.BuildInput{undefined};
        if (segments.len == 0) {
            in[0] = .spheres(.{ .vertexBuffers = &middle, .numVertices = @intCast(points.len), .radiusBuffers = &radius, .flags = &flags });
        } else {
            try g.write(g.upload.ptr + bytes, std.mem.sliceAsBytes(segments));
            in[0] = .curves(.{ .vertexBuffers = &middle, .numVertices = @intCast(points.len), .widthBuffers = &radius, .numPrimitives = @intCast(segments.len), .indexBuffer = g.upload.ptr + bytes, .flag = flags[0] });
        }
        const opt = optix.AccelBuildOptions{ .buildFlags = mesh_flags };
        var size = optix.AccelBufferSizes{};
        try g.checkOx(ft.optixAccelComputeMemoryUsage(g.optix_context, &opt, &in, 1, &size), "");
        const temp = std.mem.alignForward(usize, size.tempSizeInBytes, 128);
        try g.scratch.reserve(g, temp + size.outputSizeInBytes);
        var big: u64 = 0;
        const emit = [1]optix.AccelEmitDesc{.{ .result = g.compacted, .type = optix.property_type_compacted_size }};
        g.tied = true;
        try g.checkOx(ft.optixAccelBuild(g.optix_context, g.stream, &opt, &in, 1, g.scratch.ptr, temp, g.scratch.ptr + temp, size.outputSizeInBytes, &big, &emit, 1), "");
        try g.sync();
        var small: u64 = 0;
        try g.read(std.mem.asBytes(&small), g.compacted);
        var a = try g.takeAccel(small);
        errdefer g.freeAccel(&a);
        try g.checkOx(ft.optixAccelCompact(g.optix_context, g.stream, big, a.memory, small, &a.handle), "");
        try g.sync();
        return a;
    }

    /// Struktur über Instanzen, die bei `memory` liegen. `refit` passt die vorhandene nur
    /// an (gleiche Anzahl, keine leeren Verweise): etwa zehnmal schneller als ein Neubau.
    /// Nach Fehlern ist `a` leer. Mit `beside` entsteht sie neben dem Zeichnen, siehe `sceneDone`;
    /// bis dahin bleibt `memory` belegt.
    pub fn buildInstances(g: *Gpu, a: *Accel, memory: Ptr, count: usize, refit: bool, beside: bool) Error!void {
        try g.weave();
        const ft = &g.ox.ft;
        errdefer g.freeAccel(a);
        const opt = optix.AccelBuildOptions{
            .buildFlags = optix.build_flag_prefer_fast_trace | optix.build_flag_allow_update,
            .operation = if (refit) optix.build_operation_update else optix.build_operation_build,
        };
        const in = [1]optix.BuildInput{optix.BuildInput.instances(.{ .instances = memory, .numInstances = @intCast(count) })};
        var size = optix.AccelBufferSizes{};
        try g.checkOx(ft.optixAccelComputeMemoryUsage(g.optix_context, &opt, &in, 1, &size), "");
        if (!refit) {
            g.freeAccel(a); // nie alt und neu zugleich
            a.* = .{ .memory = try g.alloc(size.outputSizeInBytes), .bytes = size.outputSizeInBytes };
            g.accel_bytes += a.bytes;
        }
        const scratch = if (beside) &g.scene_scratch else &g.scratch;
        try scratch.reserve(g, if (refit) size.tempUpdateSizeInBytes else size.tempSizeInBytes);
        if (beside) { // die Instanzen selbst kommen noch über `stream`
            try g.check(g.cu.cuEventRecord(g.order[0], g.stream));
            try g.check(g.cu.cuStreamWaitEvent(g.side, g.order[0], 0));
        }
        try g.checkOx(ft.optixAccelBuild(g.optix_context, if (beside) g.side else g.stream, &opt, &in, 1, scratch.ptr, scratch.capacity, a.memory, a.bytes, &a.handle, null, 0), "");
        if (beside) try g.check(g.cu.cuEventRecord(g.order[1], g.side));
        if (!g.busy and !beside) try g.sync();
        g.busy = g.busy or beside;
    }
    /// Ist die Szene fertig, die nebenher entsteht?
    pub fn sceneDone(g: *Gpu) bool {
        return g.cu.cuEventQuery(g.order[1]) == 0;
    }
    /// Merkt sich, wie lange sie gebraucht hat, wenn sie schon fertig ist.
    pub fn sceneTime(g: *Gpu) void {
        var ms: f32 = 0;
        if (g.sceneDone() and g.cu.cuEventElapsedTime(&ms, g.order[0], g.order[1]) == 0) g.scene_ms = ms;
    }
    /// Das nächste Bild wartet auf sie, die CPU nicht.
    pub fn awaitScene(g: *Gpu) Error!void {
        try g.check(g.cu.cuStreamWaitEvent(g.stream, g.order[1], 0));
    }

    /// Kugeln (Mitte, Radius) für ein Bild, als Szene aus einer Instanz. Wartet nicht.
    pub fn buildSpheres(g: *Gpu, out: *Buffer, scene: *Buffer, points: Ptr, count: usize, instance: Ptr) Error!u64 {
        const ft = &g.ox.ft;
        const middle = [1]Ptr{points};
        const radius = [1]Ptr{points + 12};
        const flags = [1]c_uint{optix.geometry_flag_single_anyhit};
        const opt = optix.AccelBuildOptions{ .buildFlags = mesh_flags }; // wie das eingebaute Schnittprogramm
        const in = [1]optix.BuildInput{.spheres(.{ .vertexBuffers = &middle, .numVertices = @intCast(count), .radiusBuffers = &radius, .flags = &flags })};
        var size = optix.AccelBufferSizes{};
        try g.checkOx(ft.optixAccelComputeMemoryUsage(g.optix_context, &opt, &in, 1, &size), "");
        try out.reserve(g, size.outputSizeInBytes);
        try g.scratch.reserve(g, size.tempSizeInBytes);
        var handle: u64 = 0;
        try g.checkOx(ft.optixAccelBuild(g.optix_context, g.stream, &opt, &in, 1, g.scratch.ptr, g.scratch.capacity, out.ptr, out.capacity, &handle, null, 0), "");
        const one = optix.Instance{ .transform = .{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 }, .instanceId = 0, .sbtOffset = hit_sphere, .visibilityMask = 1, .traversableHandle = handle };
        try g.write(instance, std.mem.asBytes(&one));
        return g.buildFast(scene, instance, 1, .once, 0, false);
    }
    /// Szene für ein Bild; wartet nicht. `keep` lässt zu, sie beim nächsten Mal nur anzupassen
    /// (`adapt`, `old` ist die vorige): dann dürfen sich nur Lage und Nummern der Instanzen
    /// geändert haben, nicht ihre Zahl und nicht ihre Netze.
    pub fn buildFast(g: *Gpu, out: *Buffer, memory: Ptr, count: usize, how: Building, old: u64, beside: bool) Error!u64 {
        if (!beside) try g.weave();
        const scratch = if (beside) &g.ahead_scratch else &g.scratch;
        const ft = &g.ox.ft;
        var opt = optix.AccelBuildOptions{ .buildFlags = optix.build_flag_prefer_fast_build };
        if (how != .once) opt.buildFlags |= optix.build_flag_allow_update;
        const in = [1]optix.BuildInput{optix.BuildInput.instances(.{ .instances = memory, .numInstances = @intCast(count) })};
        var size = optix.AccelBufferSizes{};
        try g.checkOx(ft.optixAccelComputeMemoryUsage(g.optix_context, &opt, &in, 1, &size), "");
        var handle = old;
        if (how == .adapt) {
            opt.operation = optix.build_operation_update;
            try scratch.reserve(g, size.tempUpdateSizeInBytes);
        } else {
            try out.reserve(g, size.outputSizeInBytes);
            try scratch.reserve(g, size.tempSizeInBytes);
        }
        try g.checkOx(ft.optixAccelBuild(g.optix_context, if (beside) g.ahead else g.stream, &opt, &in, 1, scratch.ptr, scratch.capacity, out.ptr, out.capacity, &handle, null, 0), "");
        return handle;
    }

    pub fn freeAccel(g: *Gpu, a: *Accel) void {
        if (a.memory == 0) {
            a.* = .{};
            return;
        }
        g.accel_bytes -= a.bytes;
        if (g.busy) if (g.dead_accels.append(gpa, a.*)) {
            a.* = .{};
            return;
        } else |_| g.sync() catch {};
        g.returnAccel(a);
    }
    fn returnAccel(g: *Gpu, a: *Accel) void {
        if (a.slab == 0) g.free(&a.memory) else {
            const s = &g.slabs.items[a.slab - 1];
            // Schlägt das Merken fehl, bleibt das Stück nur ungenutzt
            s.ranges.give(gpa, .{ .start = @intCast((a.memory - s.ptr) / Slab.unit), .len = units(a.bytes) }) catch {};
            if (s.ranges.used == 0) {
                g.free(&s.ptr);
                s.ranges.free.deinit(gpa);
                s.* = .{};
            }
        }
        a.* = .{};
    }

    fn units(bytes: usize) u32 {
        return @intCast((bytes + Slab.unit - 1) / Slab.unit);
    }
    fn takeAccel(g: *Gpu, bytes: usize) Error!Accel {
        if (bytes > Slab.size / 8) {
            const p = try g.alloc(bytes);
            g.accel_bytes += bytes;
            return .{ .memory = p, .bytes = bytes };
        }
        const n = units(bytes);
        var empty: ?usize = null;
        var i: usize = 0; // immer von vorn, damit hinten ganze Stücke frei werden
        while (true) : (i += 1) {
            if (i == g.slabs.items.len) {
                i = empty orelse i;
                const p = try g.alloc(Slab.size);
                if (i == g.slabs.items.len) g.slabs.append(gpa, .{}) catch {
                    var q = p;
                    g.free(&q);
                    return g.noMemory(bytes);
                };
                g.slabs.items[i].ptr = p;
            }
            const s = &g.slabs.items[i];
            if (s.ptr == 0) {
                empty = empty orelse i;
                continue;
            }
            if (s.ranges.used + n > Slab.size / Slab.unit) continue;
            const r = s.ranges.take(n);
            if (@as(usize, r.start + r.len) * Slab.unit <= Slab.size) {
                g.accel_bytes += bytes;
                return .{ .memory = s.ptr + @as(u64, r.start) * Slab.unit, .bytes = bytes, .slab = @intCast(i + 1) };
            }
            s.ranges.give(gpa, r) catch {}; // hing am Ende über: verkürzt nur wieder
        }
    }
};

/// GPU-Puffer; `reserve` verwirft den Inhalt und gibt den alten Speicher vor dem neuen Belegen
/// frei.
pub const Buffer = struct {
    ptr: Ptr = 0,
    capacity: usize = 0,

    /// Reserve zum Wachsen: die Hälfte, höchstens 64 MB
    fn roomy(bytes: usize) usize {
        return bytes + @min(bytes / 2, 64 << 20);
    }
    fn allocate(g: *Gpu, bytes: usize) Error!Buffer {
        if (g.alloc(roomy(bytes))) |p| return .{ .ptr = p, .capacity = roomy(bytes) } else |_| {}
        return .{ .ptr = try g.alloc(bytes), .capacity = bytes }; // knapp: ohne Reserve
    }
    pub fn reserve(b: *Buffer, g: *Gpu, bytes: usize) Error!void {
        if (bytes <= b.capacity) return;
        b.deinit(g);
        b.* = try allocate(g, bytes);
    }
    pub fn deinit(b: *Buffer, g: *Gpu) void {
        g.free(&b.ptr);
        b.capacity = 0;
    }
};

/// Puffer, der wächst und seinen Inhalt behält: der Adressbereich steht von Anfang an fest,
/// Speicher kommt hinten dazu. Nichts wird kopiert und nichts liegt vorübergehend doppelt.
pub const Growing = struct {
    ptr: Ptr = 0,
    capacity: std.atomic.Value(usize) = .init(0),
    most: usize, // Größe des Adressbereichs
    parts: [1024]u16 = undefined, // Größen der angehängten Stücke in `unit`
    count: usize = 0,
    used: std.atomic.Value(usize) = .init(0), // so viel war zuletzt verlangt
    lock: @import("system.zig").Mutex = .{}, // wer gerade anhängt oder abnimmt

    const unit = 2 << 20;

    pub fn grow(b: *Growing, g: *Gpu, bytes: usize) Error!void {
        if (bytes > b.capacity.load(.acquire)) if (g.fail_in) |*n| {
            if (n.* == 0) return g.noMemory(bytes);
            n.* -= 1;
        };
        return b.extend(g, bytes);
    }
    pub fn extend(b: *Growing, g: *Gpu, bytes: usize) Error!void {
        b.used.store(bytes, .seq_cst); // erst sagen, dann nachsehen: `shrink` macht es umgekehrt
        if (bytes <= b.capacity.load(.seq_cst)) return;
        if (b.ptr == 0) {
            b.lock.lock();
            defer b.lock.unlock();
            if (bytes > b.most) return g.noMemory(bytes);
            try g.check(g.cu.cuMemAddressReserve(&b.ptr, b.most, 0, 0, 0));
        }
        if (g.supply.join(b)) {} else |_| {} // ohne Platz in der Liste wächst es nur hier
        try g.room(std.mem.alignForward(usize, bytes -| b.capacity.load(.monotonic), unit)); // räumt vielleicht auf, darum noch ohne `lock`
        b.lock.lock();
        defer b.lock.unlock();
        const had = b.capacity.load(.monotonic);
        if (bytes <= had) return; // inzwischen kam es von nebenan
        if (bytes > b.most or b.count == b.parts.len) return g.noMemory(bytes - had);
        const least = std.mem.alignForward(usize, bytes - had, unit);
        const roomy = @min(least + b.step(g) * @as(usize, if (had == 0) 2 else 1), b.most - had);
        if (g.gauge.free() >= roomy +| 3 * headroom) if (b.append(g, roomy)) return else |_| {};
        try b.append(g, least); // knapp: ohne Reserve
    }
    /// Jedes Anhängen kann den ganzen Treiber lange aufhalten, darum selten und in großen Stücken: im
    /// Verhältnis zur Karte und zu dem, was der Puffer höchstens werden kann
    fn step(b: *const Growing, g: *Gpu) usize {
        return std.mem.alignForward(usize, @min(g.gauge.total.load(.monotonic) / 32, b.most / 16), unit);
    }
    /// Aus dem Faden daneben: hängt an, bevor es fehlt, solange reichlich da ist
    pub fn foresee(b: *Growing, g: *Gpu) void {
        const more = b.step(g);
        if (b.slack() >= more / 3 or g.gauge.free() < more +| 3 * headroom) return;
        b.lock.lock();
        defer b.lock.unlock();
        if (b.ptr == 0 or b.count == b.parts.len or more > b.most - b.capacity.load(.monotonic)) return;
        b.append(g, more) catch {};
    }
    pub fn slack(b: *const Growing) usize {
        return b.capacity.load(.monotonic) -| b.used.load(.monotonic);
    }
    /// `lock` gehört dem Rufer
    fn append(b: *Growing, g: *Gpu, bytes: usize) Error!void {
        const had = b.capacity.load(.monotonic);
        const here = cuda.Location{ .id = g.device };
        var memory: u64 = 0;
        const r = g.cu.cuMemCreate(&memory, bytes, &.{ .location = here }, 0);
        if (r == cuda.error_out_of_memory) return g.noMemory(bytes);
        try g.check(r);
        defer _ = g.cu.cuMemRelease(memory); // lebt weiter, solange es eingeblendet ist
        const at = b.ptr + had;
        try g.check(g.cu.cuMemMap(at, bytes, 0, memory, 0));
        errdefer _ = g.cu.cuMemUnmap(at, bytes);
        try g.check(g.cu.cuMemSetAccess(at, bytes, &.{ .location = here }, 1));
        b.parts[b.count] = @intCast(bytes / unit);
        b.count += 1;
        g.gauge.took(bytes);
        b.capacity.store(had + bytes, .release);
    }
    /// Gibt am Ende zurück, was nicht verlangt ist, auch neben dem Besitzer her; die Karte muss damit fertig sein
    pub fn shrink(b: *Growing, g: *Gpu) void {
        b.lock.lock();
        defer b.lock.unlock();
        while (b.count != 0) {
            const last = @as(usize, b.parts[b.count - 1]) * unit;
            const had = b.capacity.load(.monotonic);
            b.capacity.store(had - last, .seq_cst);
            if (b.used.load(.seq_cst) > had - last) return b.capacity.store(had, .seq_cst);
            b.count -= 1;
            _ = g.cu.cuMemUnmap(b.ptr + had - last, last);
            g.gauge.gave(last);
        }
    }
    pub fn deinit(b: *Growing, g: *Gpu) void {
        g.supply.leave(b);
        b.used.store(0, .seq_cst);
        b.shrink(g);
        if (b.ptr != 0) _ = g.cu.cuMemAddressFree(b.ptr, b.most);
        b.* = .{ .most = b.most };
    }
};

pub fn noRoom() Error {
    setMessage("Arbeitsspeicher reicht nicht", .{});
    return error.Gpu;
}
/// PTX mit allen Kommazahlen als Bitmuster (0.5 -> 0f3F000000). Der Treiber liest sie sonst mit dem
/// Dezimalzeichen des Prozesses: Wo jemand `setlocale` gerufen hat (Java tut es) und ein Komma gilt, wird aus 0.5
/// stillschweigend 0, und das Ergebnis landet auch noch im Cache für alle anderen Programme.
fn exact(source: []const u8) error{OutOfMemory}![:0]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, source.len + source.len / 4);
    var i: usize = 0;
    while (i < source.len) {
        const c = source[i];
        if (std.mem.startsWith(u8, source[i..], ".version")) { // ist keine Zahl, sondern eine Fassung
            const end = std.mem.indexOfScalarPos(u8, source, i, '\n') orelse source.len;
            try out.appendSlice(gpa, source[i..end]);
            i = end;
            continue;
        }
        if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '$' and c != '%') {
            try out.append(gpa, c);
            i += 1;
            continue;
        }
        var end = i;
        var float = false;
        const digit = std.ascii.isDigit(c);
        while (end < source.len) : (end += 1) {
            const x = source[end];
            if (digit and (x == '.' or ((x == '-' or x == '+') and float and source[end - 1] == 'e') or (x == 'e' and !std.mem.startsWith(u8, source[i..], "0x") and !std.mem.startsWith(u8, source[i..], "0f")))) {
                float = true;
            } else if (!std.ascii.isAlphanumeric(x) and x != '_' and x != '$') break;
        }
        end = @max(end, i + 1);
        const word = source[i..end];
        if (float) {
            if (std.fmt.parseFloat(f32, word)) |v| {
                const minus = std.mem.endsWith(u8, out.items, "-");
                if (minus) out.items.len -= 1;
                try out.print(gpa, "0f{X:0>8}", .{@as(u32, @bitCast(if (minus) -v else v))});
            } else |_| try out.appendSlice(gpa, word);
        } else try out.appendSlice(gpa, word);
        i = end;
    }
    return out.toOwnedSliceSentinel(gpa, 0);
}
test "Kommazahlen im PTX werden Bitmuster" {
    const got = try exact(".version 8.0\n mov.f32 a1e5, -0.5;  add.f32 r1, r1, 1e5;  mul.f32 x, 2.5e-3, 0f3F800000;  and.b32 y, y, 0x1e;  ld.global.v4.f32 {a, b}, [c+16];  L1: bra L1;");
    defer gpa.free(got);
    try std.testing.expectEqualStrings(".version 8.0\n mov.f32 a1e5, 0fBF000000;  add.f32 r1, r1, 0f47C35000;  mul.f32 x, 0f3B23D70A, 0f3F800000;  and.b32 y, y, 0x1e;  ld.global.v4.f32 {a, b}, [c+16];  L1: bra L1;", got);
}
