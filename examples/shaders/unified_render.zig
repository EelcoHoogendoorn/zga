//! Pass 2 (GPU Rendering): Native Zig SPIR-V compute kernel raytracing the live VRAM state.

const std = @import("std");
const demo = @import("examples").unified;

const PixelBuffer = extern struct {
    data: [480 * 360]u32,
};

const state = @extern(*const addrspace(.storage_buffer) demo.UnifiedState, .{
    .name = "state",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 0 } },
});

const out_pixels = @extern(*addrspace(.storage_buffer) PixelBuffer, .{
    .name = "out_pixels",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 1 } },
});

export fn main() callconv(.{ .spirv_kernel = .{ .x = 8, .y = 8, .z = 1 } }) void {
    const gid = std.spirv.global_invocation_id;
    const px = gid[0];
    const py = gid[1];
    if (px >= state.width or py >= state.height) return;
    out_pixels.data[py * state.width + px] = demo.renderPixel(state, px, py);
}
