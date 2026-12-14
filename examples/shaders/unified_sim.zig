//! Pass 1 (GPU Physics): Native Zig SPIR-V compute kernel stepping 6-DOF PGA rigid-body
//! dynamics and updating derived render maps, shadow conics, and screen bounds in VRAM.

const demo = @import("examples").unified;

const state = @extern(*addrspace(.storage_buffer) demo.UnifiedState, .{
    .name = "state",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 0 } },
});

export fn main() callconv(.{ .spirv_kernel = .{ .x = 1, .y = 1, .z = 1 } }) void {
    demo.stepPhysicsFrame(state);
}
