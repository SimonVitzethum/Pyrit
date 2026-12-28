//! Dynamisch geladene CUDA-Treiber-API: nur, was Pyrit benutzt.

const std = @import("std");
const builtin = @import("builtin");
const system = @import("system.zig");

pub const CUresult = c_int;
pub const error_not_ready: CUresult = 600;
pub const error_out_of_memory: CUresult = 2;
pub const CUdeviceptr = u64;
pub const CUcontext = ?*opaque {};
pub const CUstream = ?*opaque {};
pub const CUevent = ?*opaque {};
pub const CUmodule = ?*opaque {};
pub const CUfunction = ?*opaque {};
pub const jit_error_log_buffer: c_int = 5;
pub const jit_max_registers: c_int = 0;
pub const jit_error_log_buffer_size: c_int = 6;

/// Feldnamen = exportierte Symbolnamen
pub const CUarray = ?*opaque {};
pub const CUmipmappedArray = ?*opaque {};
pub const ArrayDescriptor = extern struct { width: usize, height: usize, depth: usize = 0, format: c_int, channels: c_uint, flags: c_uint = 0 };
pub const format_bc7: c_int = 0x9d;
pub const format_bc7_srgb: c_int = 0x9e;
/// Speicherarten: 1 Host, 3 Array
pub const Copy2D = extern struct {
    src_x: usize = 0,
    src_y: usize = 0,
    src_type: c_int,
    src_host: ?*const anyopaque = null,
    src_device: CUdeviceptr = 0,
    src_array: CUarray = null,
    src_pitch: usize = 0,
    dst_x: usize = 0,
    dst_y: usize = 0,
    dst_type: c_int,
    dst_host: ?*anyopaque = null,
    dst_device: CUdeviceptr = 0,
    dst_array: CUarray = null,
    dst_pitch: usize = 0,
    width_bytes: usize,
    height: usize,
};
pub const Copy3D = extern struct {
    src: [4]usize = @splat(0),
    src_type: c_int,
    src_host: ?*const anyopaque = null,
    src_device: CUdeviceptr = 0,
    src_array: CUarray = null,
    reserved0: usize = 0,
    src_pitch: usize = 0,
    src_height: usize = 0,
    dst: [4]usize = @splat(0),
    dst_type: c_int,
    dst_host: ?*anyopaque = null,
    dst_device: CUdeviceptr = 0,
    dst_array: CUarray = null,
    reserved1: usize = 0,
    dst_pitch: usize = 0,
    dst_height: usize = 0,
    width_bytes: usize,
    height: usize,
    depth: usize,
};
pub const format_float: c_int = 0x20;
pub const ResourceDescriptor = extern struct { kind: c_int = 1, array: CUmipmappedArray, reserved: [30]c_int = @splat(0), flags: c_uint = 0 };
/// Kacheln, linear zwischen Pixeln und Stufen
pub const TextureDescriptor = extern struct {
    address: [3]c_int = .{ 0, 0, 0 },
    filter: c_int = 1,
    flags: c_uint,
    anisotropy: c_uint = 8,
    mip_filter: c_int = 1,
    bias: f32 = 0,
    min_level: f32 = 0,
    max_level: f32,
    border: [4]f32 = @splat(0),
    reserved: [12]c_int = @splat(0),
};
pub const texture_normalized: c_uint = 2;
pub const texture_srgb: c_uint = 0x10;
comptime {
    @import("std").debug.assert(@sizeOf(ResourceDescriptor) == 144 and @sizeOf(TextureDescriptor) == 104 and @sizeOf(Copy2D) == 128 and @sizeOf(Copy3D) == 200 and @sizeOf(ArrayDescriptor) == 40);
}

pub const Driver = struct {
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *?[*:0]const u8) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*c_int, c_int) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*CUcontext, c_int) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease_v2: *const fn (c_int) callconv(.c) CUresult,
    cuCtxPushCurrent_v2: *const fn (CUcontext) callconv(.c) CUresult,
    cuCtxPopCurrent_v2: *const fn (*CUcontext) callconv(.c) CUresult,
    cuMemAlloc_v2: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemGetInfo_v2: *const fn (*usize, *usize) callconv(.c) CUresult,
    cuMemFree_v2: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemcpyHtoD_v2: *const fn (CUdeviceptr, *const anyopaque, usize) callconv(.c) CUresult,
    cuMemcpyDtoH_v2: *const fn (*anyopaque, CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemcpyDtoDAsync_v2: *const fn (CUdeviceptr, CUdeviceptr, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyHtoDAsync_v2: *const fn (CUdeviceptr, *const anyopaque, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyDtoHAsync_v2: *const fn (*anyopaque, CUdeviceptr, usize, CUstream) callconv(.c) CUresult,
    cuMemHostAlloc: *const fn (*?*anyopaque, usize, c_uint) callconv(.c) CUresult,
    cuMemFreeHost: *const fn (*anyopaque) callconv(.c) CUresult,
    cuStreamWaitEvent: *const fn (CUstream, CUevent, c_uint) callconv(.c) CUresult,
    cuEventQuery: *const fn (CUevent) callconv(.c) CUresult,
    cuMemAddressReserve: *const fn (*CUdeviceptr, usize, usize, CUdeviceptr, u64) callconv(.c) CUresult,
    cuMemAddressFree: *const fn (CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemCreate: *const fn (*u64, usize, *const Allocation, u64) callconv(.c) CUresult,
    cuMemRelease: *const fn (u64) callconv(.c) CUresult,
    cuMemMap: *const fn (CUdeviceptr, usize, usize, u64, u64) callconv(.c) CUresult,
    cuMemUnmap: *const fn (CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemSetAccess: *const fn (CUdeviceptr, usize, *const Access, usize) callconv(.c) CUresult,
    cuMemsetD8Async: *const fn (CUdeviceptr, u8, usize, CUstream) callconv(.c) CUresult,
    cuMemsetD8_v2: *const fn (CUdeviceptr, u8, usize) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy_v2: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuCtxSynchronize: *const fn () callconv(.c) CUresult,
    cuStreamQuery: *const fn (CUstream) callconv(.c) CUresult,
    cuEventCreate: *const fn (*CUevent, c_uint) callconv(.c) CUresult,
    cuEventDestroy_v2: *const fn (CUevent) callconv(.c) CUresult,
    cuEventRecord: *const fn (CUevent, CUstream) callconv(.c) CUresult,
    cuEventSynchronize: *const fn (CUevent) callconv(.c) CUresult,
    cuEventElapsedTime: *const fn (*f32, CUevent, CUevent) callconv(.c) CUresult,
    cuMipmappedArrayCreate: *const fn (*CUmipmappedArray, *const ArrayDescriptor, c_uint) callconv(.c) CUresult,
    cuMipmappedArrayGetLevel: *const fn (*CUarray, CUmipmappedArray, c_uint) callconv(.c) CUresult,
    cuMipmappedArrayDestroy: *const fn (CUmipmappedArray) callconv(.c) CUresult,
    cuMemcpy2D_v2: *const fn (*const Copy2D) callconv(.c) CUresult,
    cuMemcpy2DAsync_v2: *const fn (*const Copy2D, CUstream) callconv(.c) CUresult,
    cuMemcpy3D_v2: *const fn (*const Copy3D) callconv(.c) CUresult,
    cuTexObjectCreate: *const fn (*u64, *const ResourceDescriptor, *const TextureDescriptor, ?*const anyopaque) callconv(.c) CUresult,
    cuTexObjectDestroy: *const fn (u64) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*CUmodule, [*]const u8, c_uint, [*]const c_int, [*]const ?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuModuleGetGlobal_v2: *const fn (*CUdeviceptr, *usize, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]const *const anyopaque, ?*const anyopaque) callconv(.c) CUresult,

    pub fn load() error{NotFound}!Driver {
        var lib = try system.Library.open(if (builtin.os.tag == .windows) &.{"nvcuda.dll"} else &.{ "libcuda.so.1", "libcuda.so" });
        var out: Driver = undefined;
        const info = @typeInfo(Driver).@"struct";
        inline for (info.field_names, info.field_types) |name, T| @field(out, name) = lib.lookup(T, name) orelse return error.NotFound;
        return out;
    }

    pub fn errorString(self: *const Driver, r: CUresult) []const u8 {
        var s: ?[*:0]const u8 = null;
        if (self.cuGetErrorString(r, &s) != 0 or s == null) return "unbekannter CUDA-Fehler";
        return std.mem.span(s.?);
    }
};

/// CUmemAllocationProp: fester Speicher auf der Grafikkarte
pub const Allocation = extern struct { type: c_int = 1, handles: c_int = 0, location: Location, meta: ?*anyopaque = null, flags: [8]u8 = @splat(0) };
/// CUmemAccessDesc
pub const Access = extern struct { location: Location, flags: c_int = 3 };
pub const Location = extern struct { type: c_int = 1, id: c_int };
