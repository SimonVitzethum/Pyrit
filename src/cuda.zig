//! Dynamisch geladene CUDA-Treiber-API: nur, was Pyrit benutzt.

const std = @import("std");
const builtin = @import("builtin");

pub const CUresult = c_int;
pub const error_out_of_memory: CUresult = 2;
pub const CUdeviceptr = u64;
pub const CUcontext = ?*opaque {};
pub const CUstream = ?*opaque {};
pub const CUevent = ?*opaque {};
pub const CUmodule = ?*opaque {};
pub const CUfunction = ?*opaque {};
pub const jit_error_log_buffer: c_int = 5;
pub const jit_error_log_buffer_size: c_int = 6;

/// Feldnamen = exportierte Symbolnamen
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
    cuMemcpyDtoD_v2: *const fn (CUdeviceptr, CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemsetD8_v2: *const fn (CUdeviceptr, u8, usize) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy_v2: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuEventCreate: *const fn (*CUevent, c_uint) callconv(.c) CUresult,
    cuEventDestroy_v2: *const fn (CUevent) callconv(.c) CUresult,
    cuEventRecord: *const fn (CUevent, CUstream) callconv(.c) CUresult,
    cuEventSynchronize: *const fn (CUevent) callconv(.c) CUresult,
    cuEventElapsedTime: *const fn (*f32, CUevent, CUevent) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*CUmodule, [*]const u8, c_uint, [*]const c_int, [*]const ?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]const *const anyopaque, ?*const anyopaque) callconv(.c) CUresult,

    pub fn load() error{NotFound}!Driver {
        const names: []const []const u8 = if (builtin.os.tag == .windows) &.{"nvcuda.dll"} else &.{ "libcuda.so.1", "libcuda.so" };
        var lib = for (names) |n| {
            if (std.DynLib.open(n)) |l| break l else |_| {}
        } else return error.NotFound;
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
