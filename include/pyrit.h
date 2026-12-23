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
    float color[3];           /* linear albedo; for PYR_WATER the colour of deep water */
    float emission;           /* PYR_MATTE: visible glow (light itself: pyr_set_lights) */
    uint32_t kind;            /* PYR_WATER must be set before any cell or mesh uses it */
} PyrMaterial;
enum {
    PYR_MATTE = 0,
    PYR_WATER = 1,            /* clear: mirror image, refraction, moving waves on top faces */
    PYR_METAL = 2             /* tinted mirror */
};

typedef struct { int32_t x, y, z; uint32_t material; } PyrVoxel;   /* material 0 = air */
typedef struct { float position[3], intensity, color[3]; } PyrLight; /* reach: 14 units */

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
} PyrSettings;
enum {
    PYR_NO_RESTIR = 1,        /* no temporal reuse of light samples */
    PYR_RESET = 2,            /* forget the history (camera cut) */
    PYR_NO_AA = 4             /* no anti-aliasing: exact pixel centres */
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

/* index 1..4095 */
int pyr_set_material(PyrContext *ctx, uint32_t index, const PyrMaterial *material);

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
/* Uses the texture that from_face (1, 2 or 4) of another material has, without storing it again. */
int pyr_share_texture(PyrContext *ctx, uint32_t material, uint32_t faces, uint32_t from_material, uint32_t from_face);

/* Registers 16^3 voxels (x + 16*(y + 16*z)); equal content yields equal storage. Handle 0 = empty cell. */
int pyr_create_cell(PyrContext *ctx, const uint16_t voxels[4096], uint32_t *cell);
/* A cell of any shape: a triangle mesh inside 0..1 on each axis, arguments as in
 * pyr_create_mesh. The handle works like one from pyr_create_cell: each shape is stored
 * once and instanced wherever pyr_set_cells puts it. Voxel functions see it rounded to
 * 16^3 voxels; pyr_set_voxels inside such a cell turns that cell into voxels. */
int pyr_create_shape(PyrContext *ctx, const float *positions, uint32_t vertex_count,
                     const uint32_t *indices, const float *normals, uint32_t triangle_count, const uint16_t *materials, uint32_t *cell);
/* Writes a box of cells, handles in x + size[0]*(y + size[1]*z) order. */
int pyr_set_cells(PyrContext *ctx, const int32_t origin[3], const int32_t size[3], const uint32_t *cells);
/* Endless worlds: the world of pyr_create is a window that can move. origin: its first cell,
 * multiples of 16, may be negative; all coordinates stay absolute. What leaves the window is
 * forgotten, what enters it is empty and wants to be filled. Give all lights again, too. */
int pyr_set_window(PyrContext *ctx, const int32_t origin[3]);
/* The land beyond the window, in blocks of coarse cubes. cubes: size[0]*size[1]*size[2]
 * materials (up to 512 along an axis) with a rim of one cube around them,
 * x + (size[0]+2)*(y + (size[1]+2)*z); the rim only hides faces, so make it 0 towards another
 * level. pyr_make_distant may run in other threads beside everything but pyr_set_material. */
typedef struct PyrDistant PyrDistant;
int pyr_make_distant(const PyrContext *ctx, const uint32_t size[3], const uint16_t *cubes, PyrDistant **out);
void pyr_free_distant(const PyrContext *ctx, PyrDistant *block); /* only if never set */
/* Shows a block with its first corner at at[] * 2^level and edges of 2^level units per cube,
 * level 0..10, and takes it over. The same level and corner again replaces it, NULL removes it.
 * Where it overlaps the window, both are visible. */
int pyr_set_distant(PyrContext *ctx, uint32_t level, const int32_t at[3], PyrDistant *block);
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
 * material per sphere or segment, no water. RTX 50 cards intersect both in hardware. */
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

/* Point lights. Each 16^3-cell region uses at most 31 of the lights that reach it. */
int pyr_set_lights(PyrContext *ctx, const PyrLight *lights, uint32_t count);
int pyr_set_sun(PyrContext *ctx, const float direction[3], const float color[3]);

/* Sky as an octahedral map of size x size pixels (multiple of 64), up = +y in the
 * centre: x/s and z/s with s = |x|+|y|+|z|, lower half folded outwards. 4 floats per
 * pixel: radiance without the sun disc, and how much of the sun disc shines through. */
int pyr_set_environment(PyrContext *ctx, uint32_t size, const float *rgba);
/* Haze: optical density per unit at base_height (as a power of 2), halving every
 * half_height units above. Takes its colour from the sky at the horizon. */
int pyr_set_fog(PyrContext *ctx, float density, float base_height, float half_height);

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
