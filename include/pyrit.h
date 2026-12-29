/* Pyrit: path tracer for voxel worlds and free meshes on NVIDIA RT cores.
 *
 * One scene holds both: a voxel world stored as a HashDAG and any number of
 * triangle meshes. There is no fixed notion of a "block": the unit is a voxel.
 * 16^3 voxels form a cell, the unit of deduplication; 1 cell = 1.0 world unit.
 *
 * Usage: pyr_create -> fill world -> pyr_commit -> pyr_render ... Changes at any
 * time, visible after the next pyr_commit. A context is not thread-safe.
 * Functions return 0 on success; pyr_error() describes the last failure.
 */
#ifndef PYRIT_H
#define PYRIT_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct PyrContext PyrContext;

enum { PYR_OK = 0, PYR_NO_DEVICE = 1, PYR_INVALID = 2, PYR_GPU = 3, PYR_MEMORY = 4 };

typedef struct {
    uint32_t cells[3];        /* world size in cells, each 1..1024 */
    uint32_t width, height;   /* image size in pixels */
} PyrInfo;

typedef struct {
    float color[3];           /* linear albedo; for PYR_WATER the colour of deep water,
                                 for PYR_GLASS what is left of white light after one unit */
    float emission;           /* PYR_MATTE: visible glow (light itself: pyr_set_lights) */
    uint32_t kind;            /* PYR_WATER and PYR_GLASS must be set before any cell or mesh uses it */
    float ior;                /* PYR_GLASS: index of refraction, 1..4; 0 = 1.5 (ice 1.31, diamond 2.42) */
} PyrMaterial;
enum {
    PYR_MATTE = 0,
    PYR_WATER = 1,            /* clear: mirror image, refraction, moving waves on top faces */
    PYR_METAL = 2,            /* tinted mirror */
    PYR_GLASS = 3             /* solid clear body: bends light on the way in and out, mirrors it inside
                                 at flat angles, colours it by the length of the way and so also the
                                 sunlight behind it, which curved meshes gather. Meshes: closed, corners
                                 counterclockwise from outside, best with normals. Not for spheres and
                                 segments, not in movers.
                                 The alpha of its texture is not height but how much it covers:
                                 from one half on it is seen as a surface, the rest shines through */
};

/* Mean appearance of a material where it is too small for its texture; linear, 0..1 */
typedef struct { float side[3], top[3]; uint32_t kind; float emission; } PyrLook;
/* A triangle with a colour of its own; material != 0 is used instead of it. material + PYR_OWN_COLOR: its own
 * colour, but the glow and the traits (pyr_set_trait) of that material */
#define PYR_OWN_COLOR 4096u
typedef struct { float position[3][3], color[3]; uint32_t material; } PyrFacet;
typedef struct { int32_t x, y, z; uint32_t material; } PyrVoxel;   /* material 0 = air */
typedef struct {
    float position[3], intensity, color[3];  /* reach: 14 units */
    float flicker;            /* 0: steady, 1: as restless as an open fire */
} PyrLight;

typedef struct {
    int32_t voxel[3];         /* voxel hit */
    int32_t normal[3];        /* side it was entered from (0,0,0 if inside) */
    float t;                  /* distance in world units */
    uint32_t material;
} PyrHit;

typedef struct {
    float eye[3], forward[3], up[3];
    float fov_y;              /* full vertical angle in radians */
} PyrCamera;

typedef struct {
    uint32_t bounces;         /* pyr_render_reference only: indirect bounces, 0..16.
                                 pyr_render follows light without a limit, spread over time */
    uint32_t light_samples;   /* light candidates per pixel, 1..64 */
    uint32_t history;         /* temporal accumulation in frames, 1..1024 */
    uint32_t filter_passes;   /* denoiser passes, 2..6 */
    uint32_t flags;
    float exposure;           /* 1 = neutral */
    float glow;               /* share of light scattered around bright spots, 0 = none (sharp) */
    float adapt;              /* 0..1: how far the exposure follows the brightness of the image */
    float time;               /* seconds, moves the waves */
    float budget_ms;          /* 0: none. While drawing takes longer than this, fewer pixels per frame ask for
                                 new indirect light and more live on their history: about 12 % faster */
    float reach;              /* the camera sees no further than this, measured level (across x and z): what lies
                                 straight below is always there. 0: no end. Shadows, reflections and light still
                                 come from everything */
} PyrSettings;
enum {
    PYR_NO_RESTIR = 1,        /* no temporal reuse of light samples */
    PYR_RESET = 2,            /* forget the history (camera cut) */
    PYR_NO_AA = 4,            /* no anti-aliasing: exact pixel centres */
    PYR_OVERLAP = 8           /* pyr_finish_render returns once the next picture may start: the last passes of this
                                 one run beside its rays, about 6 % more pictures per second. Fetch the picture with
                                 pyr_follow_render or pyr_read_image, both wait for it. Only with 2 filter passes. */
};

typedef struct { float trace_ms, filter_ms; } PyrRenderStats;
typedef struct {
    uint32_t sections;        /* world sections (16^3 cells) rebuilt */
    uint32_t instances;       /* instances in the scene */
    uint64_t triangles;       /* triangles, spheres and segments on the GPU, shared ones once */
    uint64_t dag_bytes;       /* size of the voxel DAG */
    uint64_t gpu_bytes;       /* acceleration structures */
    float ms;                 /* wall time of the commit */
    uint32_t waiting;         /* pyr_commit_within: sections left to build */
} PyrCommitStats;

const char *pyr_error(void);
int pyr_create(const PyrInfo *info, PyrContext **out);
void pyr_destroy(PyrContext *ctx);
int pyr_resize(PyrContext *ctx, uint32_t width, uint32_t height);
/* Rays for a picture of scale x scale the size (1/4 to 1, 1 after pyr_create); the finished one has the
 * full size and gathers its detail over the frames. Drops the history. */
int pyr_set_scale(PyrContext *ctx, float scale);
/* Graphics memory in bytes, as the driver reports it. A triangle takes about 30. */
int pyr_memory(PyrContext *ctx, uint64_t *free, uint64_t *total);

/* index 1..4095 */
int pyr_set_material(PyrContext *ctx, uint32_t index, const PyrMaterial *material);

/* What a material does beyond its colour, all 0 to 1. */
typedef struct {
    float through;            /* share of the sunlight that shines through: leaves, grass, wax, honey, ice, skin */
    float depth;              /* solid bodies: how deep half of it gets, in units. Loose foliage: what is behind
                                 the hit casts its shadow from this distance on */
    uint32_t loose;           /* != 0: thin sheets such as leaves, brightest against the sun */
    float film;               /* thin film: its colours turn with the angle of view */
    float shimmer;            /* bands of light in the colour `stain` that run over it; not with film */
    float flicker;            /* how restless its emission is, in time with PyrLight.flicker in the same cell */
    float stain[3];           /* what comes through is multiplied by this, 0..3.98; 1, 1, 1 = colour of the surface */
} PyrTrait;
int pyr_set_trait(PyrContext *ctx, uint32_t material, const PyrTrait *trait);

/* Texture for a material, after pyr_set_material; one tile per world unit. faces: 1 sides,
 * 2 top, 4 bottom, added up. size: power of two, 4..4096. color: sRGB; its mean
 * becomes the colour of the material. Alpha is the height as in LabPBR: 255 on the surface, 0 a
 * quarter unit below; seen from near, the relief shows depth and shades itself. surface may be NULL: normal x, normal y (128 = flat, y
 * pointing down the image), roughness, reflectance (below 230: at right angles, 255 = 1; from
 * 230: metal). Smooth surfaces and metals mirror their surroundings, rough ones blurred. Stored as BC7 with mipmaps:
 * 1.33 bytes per pixel and image. */
int pyr_set_texture(PyrContext *ctx, uint32_t material, uint32_t faces, uint32_t size,
                    const uint8_t *color, const uint8_t *surface);
/* The same in two steps, to compress on many threads or keep the result on disk. The first needs
 * no context and may run anywhere; `out` has room for pyr_texture_bytes(). */
size_t pyr_texture_bytes(uint32_t size, int has_surface);
int pyr_compress_texture(uint32_t size, const uint8_t *color, const uint8_t *surface, void *out);
int pyr_set_compressed_texture(PyrContext *ctx, uint32_t material, uint32_t faces, const void *data, size_t bytes);
/* A texture of its own, id from 1, for pictures that take turns: pyr_use_texture shows it at once and
 * costs next to nothing. Lives as long as the context. */
int pyr_add_texture(PyrContext *ctx, const void *data, size_t bytes, uint32_t *id);
/* Creating textures waits for the driver. To keep that out of the frame, prepare them on another thread, even while
 * a frame renders; the context must outlive the call. Setting or adding takes the texture over if it succeeds. */
typedef struct PyrPreparedTexture PyrPreparedTexture;
/* Allocates empty textures of one size up front, on any thread, limited to a small share of the free memory. Later
 * textures of that size take them instead of asking the driver, which can stall everything for 100 ms. */
int pyr_stock_textures(PyrContext *ctx, uint32_t size, uint32_t count);
int pyr_prepare_texture(PyrContext *ctx, const void *data, size_t bytes, PyrPreparedTexture **out);
void pyr_free_prepared_texture(PyrContext *ctx, PyrPreparedTexture *texture);
int pyr_set_prepared_texture(PyrContext *ctx, uint32_t material, uint32_t faces, PyrPreparedTexture *texture);
int pyr_add_prepared_texture(PyrContext *ctx, PyrPreparedTexture *texture, uint32_t *id);
int pyr_use_texture(PyrContext *ctx, uint32_t material, uint32_t faces, uint32_t id);
/* Uses the texture that from_face (1, 2 or 4) of another material has, without storing it again. */
int pyr_share_texture(PyrContext *ctx, uint32_t material, uint32_t faces, uint32_t from_material, uint32_t from_face);

/* Registers 16^3 voxels (x + 16*(y + 16*z)); equal content yields equal storage. Handle 0 = empty cell. */
int pyr_create_cell(PyrContext *ctx, const uint16_t voxels[4096], uint32_t *cell);
/* A cell of any shape: a triangle mesh inside 0..1 on each axis, arguments as in
 * pyr_create_mesh. The handle works like one from pyr_create_cell: each shape is stored
 * once and instanced wherever pyr_set_cells puts it. Voxel functions, and fields far away, see
 * `voxels`, or if that is NULL the triangles rounded to 16^3. Transparent and other
 * materials may be mixed here; pyr_set_voxels inside such a cell turns that cell into voxels. */
int pyr_create_shape(PyrContext *ctx, const float *positions, uint32_t vertex_count,
                     const uint32_t *indices, const float *normals, uint32_t triangle_count, const uint16_t *materials, const uint16_t *voxels, uint32_t *cell);
/* Writes a box of cells, handles in x + size[0]*(y + size[1]*z) order. */
int pyr_set_cells(PyrContext *ctx, const int32_t origin[3], const int32_t size[3], const uint32_t *cells);
/* Endless worlds: the world of pyr_create is a window that can move. origin: its first cell,
 * multiples of 16, may be negative; all coordinates stay absolute. What leaves the window is
 * forgotten, what enters it is empty and wants to be filled. Give all lights again, too. */
int pyr_set_window(PyrContext *ctx, const int32_t origin[3]);
/* What lies beyond the window, in blocks of coarse cubes. cubes: size[0]*size[1]*size[2]
 * materials (up to 512 along an axis) with a rim of one cube around them,
 * x + (size[0]+2)*(y + (size[1]+2)*z); the rim only hides faces, so make it 0 towards another
 * level. A material | PYR_LAYER is a thin opaque layer on the floor of its cube.
 * heights: of transparent cubes with nothing above them, and of layers, in cubes, up to 1.
 * pyr_make_distant may run in other threads beside everything but pyr_set_material. */
typedef struct PyrDistant PyrDistant;
#define PYR_LAYER 0x8000
int pyr_make_distant(const PyrContext *ctx, const uint32_t size[3], const uint16_t *cubes, const float heights[2],
                     PyrDistant **out);
/* The same as a smooth surface instead of steps, meant for cubes of a pixel or two. fill: how
 * much of each cube is taken, 255 = all; the surface runs where it is one half, between the
 * centres of the cubes. Here the rim is needed on all sides, also towards another level.
 * looks: indexed by material. Every triangle gets the mean colour of the cubes around it; what
 * glows or is transparent keeps its material. */
int pyr_make_distant_smooth(const PyrContext *ctx, const uint32_t size[3], const uint16_t *cubes, const uint8_t *fill,
                            const PyrLook *looks, uint32_t look_count, PyrDistant **out);
/* Adds opaque triangles to a block before it is set, in cubes from its first corner. */
int pyr_add_distant(const PyrContext *ctx, PyrDistant *block, const PyrFacet *facets, uint32_t count);
uint32_t pyr_count_distant(const PyrDistant *block); /* triangles */
void pyr_free_distant(const PyrContext *ctx, PyrDistant *block); /* only if never set */
/* Shows a block with its first corner at at[] * 2^level and edges of 2^level units per cube,
 * level 0..10, and takes it over. The same level and corner again replaces it, NULL removes it.
 * Where it overlaps the window, both are visible. */
int pyr_set_distant(PyrContext *ctx, uint32_t level, const int32_t at[3], PyrDistant *block);

/* Field: a grid of cells of any size that lies on the GPU as a whole, down to single voxels.
 * Nothing is loaded when the camera moves. Origin and size in units, multiples of 16; cells: the
 * handles that sections name by their place in it, counted from 1 (0: empty). One per context. */
int pyr_open_field(PyrContext *ctx, const int32_t origin[3], const uint32_t size[3], const uint32_t *cells, uint32_t count);
/* What number `index` (1..count) means from now on. A field may be opened with zeros in `cells` and learn
 * each cell when it is first needed; for numbers that no section names yet this never shows. */
int pyr_set_field_cell(PyrContext *ctx, uint32_t index, uint32_t cell);
#define PYR_UNSEEN 0xffffu       /* a cell nobody can see, whatever it is */
#define PYR_INNER 0x8000u        /* added to a number: not to be seen, but its content counts, as inside water */
#define PYR_SECTION_BYTES 27632ull  /* what pyr_pack_section needs at most */
/* Packs 16^3 cells, x + 16*(y + 16*z). parts[k]: cell k has opaque (1) and transparent (2) voxels,
 * for k from 0 (empty) to count. Needs no context, runs in any thread. out is aligned to 8 bytes.
 * Returns the length, 0 if there is nothing to see. */
size_t pyr_pack_section(const uint8_t *parts, uint32_t count, const uint16_t cells[4096], void *out);
/* The numbers of a packed section again, with PYR_UNSEEN and PYR_INNER. Runs in any thread. */
void pyr_unpack_section(const void *section, uint16_t cells[4096]);
/* Sets sections, at in units of 16 from the origin of the field; NULL empties one. The packed data
 * stays yours and must stay readable until it is replaced. hidden: only what nobody can see changes,
 * so nothing is in a hurry. Visible after a commit. */
int pyr_set_sections(PyrContext *ctx, const uint32_t (*at)[3], const void *const *packs, uint32_t count, int hidden);
/* How many milliseconds of the GPU each frame may go to building what is in no hurry (default 2.5): give what
 * your frame time leaves over. */
int pyr_set_side_work(PyrContext *ctx, float ms);
/* The only call that may come from another thread while the context is in use: while on, a running
   pyr_follow stops at its next step. What is left waits for the next call. */
void pyr_hurry(PyrContext *ctx, int on);
/* While frames render, a commit builds only as much of the field as fits into a frame, oldest first; what changes
 * something already on show always comes at once. Read `given` after setting sections: they are on show as soon
 * as a commit has brought `shown` up to it. Until then keep what stands in for them. */
void pyr_field_progress(const PyrContext *ctx, uint64_t *given, uint64_t *shown);
/* The field now begins at origin, a multiple of 128 units away from where it began. What stays inside is
 * left alone and shown on; sections that leave have to be emptied first. Places of sections count
 * from the new origin. */
int pyr_slide_field(PyrContext *ctx, const int32_t origin[3]);
/* The zero point of the scene moves by a multiple of 1024 units in x and z (y: 0), so that coordinates stay
 * small and exact however far the camera travels. Nothing moves in the picture and nothing is
 * forgotten; every coordinate given from now on counts from the new point. Set lights, movers, particles and
 * the like again before the next picture. Includes a commit. Only with a field. */
int pyr_move_origin(PyrContext *ctx, const int32_t by[3]);
/* Rings: more grids around the field for what is further away than it reaches, with cells `cell` units
 * wide that name the same numbers. A ring has tiles x tiles tiles of tile x 32 x tile sections of 16^3 cells.
 * Places of sections and tiles count from a fixed point of the world, in sections or tiles of that ring, and may be
 * negative; a tile takes the seat of the one `tiles` further on, which has to be emptied first. So a
 * ring follows the camera while everything that stays is left alone. pyr_place_rings tells where in
 * the scene that point lies (0 at first), pyr_show_ring_tile hides a tile without forgetting it. What
 * overlaps is visible together. Take cells no larger than a pixel where they begin (pyr_detail_distance). */
int pyr_open_ring(PyrContext *ctx, uint32_t cell, uint32_t tile, uint32_t tiles, uint32_t *ring);
int pyr_set_ring_sections(PyrContext *ctx, uint32_t ring, const int32_t (*at)[3], const void *const *packs, uint32_t count);
int pyr_show_ring_tile(PyrContext *ctx, uint32_t ring, const int32_t tile[2], int on);
int pyr_place_rings(PyrContext *ctx, const int64_t to[3]);
/* Keeps the window around eye, for about ms milliseconds per call: there the field exists as
 * triangles, too, which RT cores hit without a program. It changes the time a picture takes, not what
 * it shows. The window then belongs to this function. done (may be NULL): 1 when nothing is left. */
int pyr_follow(PyrContext *ctx, const float eye[3], float ms, int *done);

/* Choosing detail by what the image can show. These need no context and run in any thread.
 * pyr_detail_distance: how far away something of the given size covers so many pixels of an
 * image that is height pixels high. Cubes of size s look the same as finer ones from
 * pyr_detail_distance(fov_y, height, s, 1) on. */
float pyr_detail_distance(float fov_y, uint32_t height, float size, float pixels);
/* Joins 2x2x2 cubes into one. size: of the input, even, without a rim, x + size[0]*(y + size[1]*z).
 * The result has the material seen most from above and the mean fill. */
void pyr_reduce_cubes(const uint32_t size[3], const uint16_t *cubes, const uint8_t *fill, const PyrLook *looks,
                      uint16_t *out_cubes, uint8_t *out_fill);
/* Raises the fill of thin things that stand alone, such as poles and walls, so that
 * pyr_make_distant_smooth keeps them. For the final use of a level, not for reducing it further. */
void pyr_keep_thin(const uint32_t size[3], const uint8_t *fill, uint8_t *out);
/* A cell as at most room (12 or more) triangles, in units from its corner, for a distance at which a pixel
 * covers pixel units. Solid shapes get coarser, of many loose parts some remain that cover
 * the same area. Transparent voxels are left out. Returns the number of triangles. */
uint32_t pyr_reduce_cell(const uint16_t voxels[4096], const PyrLook *looks, float pixel, PyrFacet *facets, uint32_t room);
/* Writes single voxels anywhere, independent of cells. */
int pyr_set_voxels(PyrContext *ctx, const PyrVoxel *voxels, size_t count);
int pyr_get_voxel(PyrContext *ctx, int32_t x, int32_t y, int32_t z, uint32_t *material);
/* First voxel along a ray (CPU, voxels only). *found is 0 or 1. */
int pyr_raycast(PyrContext *ctx, const float origin[3], const float direction[3], float max_t, PyrHit *hit, int *found);

/* Any triangle mesh. materials: one per triangle. indices may be NULL (triangle
 * soup). normals: one per vertex for smooth shading, or NULL for flat triangles. */
int pyr_create_mesh(PyrContext *ctx, const float *positions, uint32_t vertex_count,
                    const uint32_t *indices, const float *normals, uint32_t triangle_count, const uint16_t *materials, uint32_t *mesh);
/* Round shapes without triangles. points: centre and radius. segments NULL: every point is a
 * sphere (count = point_count). Otherwise segment i joins point segments[i] and the one after
 * it, round ends included, the radius changing evenly: hair, wires, branches, spikes. One
 * material per sphere or segment, no water or glass. RTX 50 cards intersect both in hardware. */
int pyr_create_round_mesh(PyrContext *ctx, const float *points, uint32_t point_count, const uint32_t *segments,
                          uint32_t count, const uint16_t *materials, uint32_t *mesh);
/* The same as a cell of the grid, inside 0..1 on each axis but for a rim of 1/4, so
 * that rods can run on into the next cell; see pyr_create_shape. */
int pyr_create_round_shape(PyrContext *ctx, const float *points, uint32_t point_count, const uint32_t *segments,
                           uint32_t count, const uint16_t *materials, uint32_t *cell);
/* Fails while instances of the mesh exist. */
int pyr_destroy_mesh(PyrContext *ctx, uint32_t mesh);
/* transform: row-major 3x4, any invertible matrix */
int pyr_add_instance(PyrContext *ctx, uint32_t mesh, const float transform[12], uint32_t *instance);
int pyr_move_instance(PyrContext *ctx, uint32_t instance, const float transform[12]);
int pyr_remove_instance(PyrContext *ctx, uint32_t instance);

/* A mesh whose triangles carry their colour themselves (material 0) or a material, for
 * example a body in one pose. */
int pyr_create_facet_mesh(PyrContext *ctx, const PyrFacet *facets, uint32_t count, uint32_t *mesh);

/* Everything that moves, tens of thousands of bodies: the whole list for the next picture, no
 * pyr_commit needed. Pyrit recognises a body by its id (below 2^24, best small numbers): from
 * where it was in the previous list it knows how each point moved, so that nothing smears.
 * An animation is one mesh per pose; if both poses are facet meshes with the same number of
 * triangles, each triangle goes its own way. Only triangle meshes, no water or glass. They cannot be
 * destroyed while this list or the one before it uses them. count 0: nothing moves. */
typedef struct {
    uint32_t mesh;
    uint32_t id;
    float transform[12];      /* 3 x 4, rows, mesh to world */
} PyrMover;
/* Added to `id`: only seen straight from the eye. It throws no shadow, no mirror shows it, and the
 * rays of everything else need not ask for it: for what the viewer carries. */
#define PYR_DIRECT 0x80000000u
int pyr_set_movers(PyrContext *ctx, const PyrMover *movers, uint32_t count);

/* Particles: smoke, sparks, rain, snow, dust, splinters. Up to 262144, the whole list for the next
 * picture, in any order. They are lit by sun, sky, lamps and what surrounds them, lie in the fog, and are
 * drawn sharp however fast they move. They cast shadows of the sun, on each other too; the brightest
 * clouds of glowing ones light up what is around them; mirrors, water and glass show those of at least
 * 0.05 in size, up to the 32768 nearest. count 0: none. The first call with any builds their kernel, 2 s
 * once on a new driver (it keeps the result), so make it while loading. */
typedef struct {
    float position[3];        /* centre */
    float size;               /* width */
    float axis[3];            /* 0: always faces the eye. Else stretched along this vector, by its length:
                                 velocity x exposure time for sparks and rain */
    float angle;              /* turn in the picture, radians; only without axis */
    float color[3];           /* linear; multiplies the sprite */
    float opacity;            /* 0..1; 0 with emission: only adds light, like fire */
    float emission;           /* own light, times colour */
    float softness;           /* 0..1: how far the edge fades out, also into what it touches */
    uint32_t sprite;          /* 0: a ball, shaded as such; else an image of pyr_set_sprite */
    uint32_t id;              /* the same from picture to picture, not 0: its light settles over a few
                                 pictures instead of flickering */
} PyrParticle;
int pyr_set_particles(PyrContext *ctx, const PyrParticle *particles, uint32_t count);
/* Image for particles, index 1..1023: size x size RGBA, 8 bit, sRGB colours, alpha = opacity; a power
 * of two from 4 to 4096. Under transparent parts the colour should go on. */
int pyr_set_sprite(PyrContext *ctx, uint32_t index, uint32_t size, const void *color);

/* Point lights. Each 16^3-cell region uses at most 31 of the lights that reach it. */
int pyr_set_lights(PyrContext *ctx, const PyrLight *lights, uint32_t count);
int pyr_set_sun(PyrContext *ctx, const float direction[3], const float color[3]);

/* Sky as an octahedral map of size x size pixels (multiple of 64), up = +y in the
 * centre: x/s and z/s with s = |x|+|y|+|z|, lower half folded outwards. 4 floats per
 * pixel: radiance without the sun disc, and how much of the sun disc shines through. */
int pyr_set_environment(PyrContext *ctx, uint32_t size, const float *rgba);
/* The same in two steps, so that only the upload happens between frames: pack on any
 * thread, without a context, into pyr_environment_bytes(size) bytes (0: bad size). */
size_t pyr_environment_bytes(uint32_t size);
int pyr_pack_environment(uint32_t size, const float *rgba, void *out);
int pyr_set_packed_environment(PyrContext *ctx, uint32_t size, const void *packed);
/* Wet weather, both 0 to 1. wet: textured surfaces with nothing above them get darker and smoother, and puddles grow in the hollows.
 * drops: how densely drops make rings in puddles and water. */
int pyr_set_wet(PyrContext *ctx, float wet, float drops);
/* Snow, 0 to 1: grows from patches to a closed blanket on textured surfaces that face up and have nothing above them;
 * loose foliage (`PyrTrait.loose`) carries it along its upper edges and in clumps on its sides, too. */
int pyr_set_snow(PyrContext *ctx, float amount);
/* Clouds that drift over the world and throw shadows; the environment then holds the clear sky. They have the
 * colour of the sun and of the environment at its zenith. Seen from below. Call it before each picture with new drift; NULL: none. */
typedef struct {
    float low, high;          /* height of their base and top, in units */
    float size;               /* width of one cloud, in units */
    float cover;              /* 0: fair weather, 1: overcast, below 0 fewer */
    double drift[2];          /* how far the wind has carried them (x, z) */
    float change;             /* how far their shape has changed: grows slowly with time */
    float shadow;             /* 0..1: how dark their shadows are on the ground */
} PyrClouds;
int pyr_set_clouds(PyrContext *ctx, const PyrClouds *clouds);
/* A rainbow opposite the sun and northern lights, how strong each is; 0: none. */
int pyr_set_heavens(PyrContext *ctx, float rainbow, float aurora);
/* A flash of lightning: `color` arrives from `position` wherever nothing is in between, undimmed by distance,
 * with hard shadows and without afterglow, and lights up the sky around it. Holds until the next call; 0, 0, 0: none. */
int pyr_set_flash(PyrContext *ctx, const float position[3], const float color[3]);
/* Foam on water where something stands in it and where it falls, 0 to 1. ripples: rings that bodies left
 * behind on it, new list for each picture, the nearest 32 count; many in a row make a wake. */
typedef struct {
    float position[3];        /* where it began, at the height of the water */
    float age;                /* 0 to 1, about 2.5 seconds */
    float strength;           /* 0 to 1 */
} PyrRipple;
int pyr_set_foam(PyrContext *ctx, float foam, const PyrRipple *ripples, uint32_t count);
/* Cells that sway in the wind: at strength 1 it carries their foot by about `low` and their top by about `high` units
 * (0 to 1, at most 0.45 in effect). Both alike: the cell sways as a whole, else it bends; for cells on top of
 * each other `low` of the upper one should be `high` of the lower. Not for full cells and round shapes, and only
 * before the cell is first shown near the eye. */
int pyr_set_sway(PyrContext *ctx, uint32_t cell, float low, float high);
/* The same for what grows in water: a slow current carries it, whatever the strength of the wind. Runs with the time of
 * pyr_set_wind. Cells on top of each other hang together if `low` and `high` are alike. The liquid in such a cell
 * has no surface at the sides of the cell: it goes on around it. */
int pyr_set_current(PyrContext *ctx, uint32_t cell, float low, float high);
/* Direction (x, z), strength (0: none, 1: fresh, up to 4) and time in seconds. Call it before each picture; the wind depends on
 * nothing else, so it can stand still, run slowly or backwards. */
int pyr_set_wind(PyrContext *ctx, const float direction[2], float strength, double time);
/* Haze: optical density per unit at base_height (as a power of 2), halving every
 * half_height units above. Takes its colour from the sky at the horizon. */
int pyr_set_fog(PyrContext *ctx, float density, float base_height, float half_height);
/* Light that reaches every visible surface whatever covers it, a little more from above;
 * for closed worlds the sky cannot light. 0, 0, 0: none (default). */
int pyr_set_ambient(PyrContext *ctx, const float radiance[3]);

/* Makes all changes visible. stats may be NULL. PYR_MEMORY: not enough GPU memory
 * (256 MB always stay free for the desktop). Nothing can be rendered then, but the
 * content is kept: remove something and commit again. */
int pyr_commit(PyrContext *ctx, PyrCommitStats *stats);
/* The same in slices beside rendering: works for about `ms` milliseconds, latest changes first.
 * The old scene stays visible until stats->waiting is 0, or with show != 0 (after an edit by
 * the player) switches to whatever is ready, in this call or the next one; sections still
 * waiting then look as before. Call it again until nothing waits. */
int pyr_commit_within(PyrContext *ctx, float ms, int show, PyrCommitStats *stats);
int pyr_render(PyrContext *ctx, const PyrCamera *camera, const PyrSettings *settings,
               PyrRenderStats *stats);                                  /* settings, stats may be NULL */
/* The same in two steps, so that the CPU works while the GPU draws. Between them everything else may
 * be called: edits, commits, pyr_follow, pyr_set_movers, pyr_set_particles. The picture shows the state at
 * pyr_begin_render, all that follows counts from the next one. pyr_begin_render finishes a picture
 * that nobody has waited for. */
int pyr_begin_render(PyrContext *ctx, const PyrCamera *camera, const PyrSettings *settings);
/* Optional, while the picture before is still being drawn: queues what the next one needs from the world, so
 * that the GPU does not stand still between them. Then pyr_finish_render and pyr_begin_render with the same
 * camera; whatever changes the world in between only makes it start over. */
int pyr_ready_render(PyrContext *ctx, const PyrCamera *camera);
int pyr_finish_render(PyrContext *ctx, PyrRenderStats *stats);
/* 1: pyr_finish_render would not wait. May be asked while another thread uses the context. */
int pyr_render_done(PyrContext *ctx);
/* Everything that comes later in `stream` (CUstream of the same context) waits on the GPU for the picture of
 * pyr_begin_render: so it can be copied or shown without the CPU waiting. pyr_image_pointer alternates between
 * two buffers, ask for it after every pyr_begin_render; the last one is overwritten by the next picture but one. */
int pyr_follow_render(PyrContext *ctx, void *stream);
/* Unfiltered average of `frames` independent frames, for checking the renderer. */
int pyr_render_reference(PyrContext *ctx, const PyrCamera *camera, const PyrSettings *settings, uint32_t frames);
/* Light on visible surfaces, without albedo and direct sun: 3 floats per pixel. */
int pyr_read_light(PyrContext *ctx, int reference, float *rgb, size_t floats);
int pyr_read_image(PyrContext *ctx, void *bgra8, size_t bytes);
uint64_t pyr_image_pointer(PyrContext *ctx);                            /* CUdeviceptr, BGRA8 */

#ifdef __cplusplus
}
#endif
#endif
