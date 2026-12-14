//! Native Zig SPIR-V compute shader for the ellipsoids, analytical shadows, and mirror demo.

const std = @import("std");
const demo = @import("examples").splats;

const PixelBuffer = extern struct {
    data: [480 * 360]u32,
};

const uniforms = @extern(*const addrspace(.storage_buffer) demo.SplatUniforms, .{
    .name = "uniforms",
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
    if (px >= uniforms.width or py >= uniforms.height) return;
    out_pixels.data[py * uniforms.width + px] = demo.tracePixel(uniforms, px, py);
}
