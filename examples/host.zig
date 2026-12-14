//! Host generator producing binary `extern struct` uniform buffers and CPU reference
//! frames for all five demos (`splats`, `unified`, `portals`, `physics`, `scene`).

const std = @import("std");
const scene = @import("scene.zig");
const trace = @import("trace.zig");
const splats = @import("splats.zig");
const portals = @import("portals.zig");
const physics = @import("physics.zig");
const unified = @import("unified.zig");

pub const width: u32 = 480;
pub const height: u32 = 360;

fn writeCpuRef(io: std.Io, cwd: std.Io.Dir, alloc: std.mem.Allocator, path: []const u8, u: anytype, comptime traceFn: anytype) !void {
    const pixels = try alloc.alloc(u32, width * height);
    defer alloc.free(pixels);
    for (0..height) |py| {
        for (0..width) |px| {
            pixels[py * width + px] = traceFn(u, @intCast(px), @intCast(py));
        }
    }
    var file = try cwd.createFile(io, path, .{});
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var writer = file.writer(io, &buf);
    try writer.interface.writeAll(std.mem.sliceAsBytes(pixels));
    try writer.interface.flush();
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = init.gpa;
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, "zig-out/data");

    // 1. Ellipsoids/splats + moving light analytical shadows + mirror (60 frames)
    {
        var file = try cwd.createFile(io, "zig-out/data/splats_frames.bin", .{});
        defer file.close(io);
        var buf: [4096]u8 = undefined;
        var writer = file.writer(io, &buf);
        for (0..60) |fi| {
            const t: f32 = @as(f32, @floatFromInt(fi)) / 60.0;
            const u = splats.buildFrameUniforms(width, height, t);
            try writer.interface.writeAll(std.mem.asBytes(&u));
        }
        try writer.interface.flush();
        const f0 = splats.buildFrameUniforms(width, height, 0.0);
        try writeCpuRef(io, cwd, alloc, "zig-out/data/splats_cpu0.rgba", &f0, splats.tracePixel);
    }

    // 2. Unified GPU 6-DOF rigid-body physics + GPU rendering (single t = 0 VRAM state + CPU frame-120 ref)
    {
        var s = unified.initState(width, height);
        {
            var file = try cwd.createFile(io, "zig-out/data/unified_init.bin", .{});
            defer file.close(io);
            var buf: [4096]u8 = undefined;
            var writer = file.writer(io, &buf);
            try writer.interface.writeAll(std.mem.asBytes(&s));
            try writer.interface.flush();
        }
        for (0..120) |_| unified.stepPhysicsFrame(&s);
        try writeCpuRef(io, cwd, alloc, "zig-out/data/unified_cpu120.rgba", &s, unified.renderPixel);
    }

    // 3. Linked non-axis-aligned portals + mirror + adjugate clip planes (60 frames)
    {
        var file = try cwd.createFile(io, "zig-out/data/portals_frames.bin", .{});
        defer file.close(io);
        var buf: [4096]u8 = undefined;
        var writer = file.writer(io, &buf);
        for (0..60) |fi| {
            const t: f32 = @as(f32, @floatFromInt(fi)) / 60.0;
            const u = portals.buildFrameUniforms(width, height, t);
            try writer.interface.writeAll(std.mem.asBytes(&u));
        }
        try writer.interface.flush();
        const f0 = portals.buildFrameUniforms(width, height, 0.0);
        try writeCpuRef(io, cwd, alloc, "zig-out/data/portals_cpu0.rgba", &f0, portals.tracePixel);
    }

    // 4. 6-DOF Dzhanibekov flip + off-center spring platform (120 frames, 4.8 s)
    {
        var handle = physics.initDzhanibekovHandle();
        var rig = physics.initSpringRig();
        var file = try cwd.createFile(io, "zig-out/data/physics_frames.bin", .{});
        defer file.close(io);
        var buf: [4096]u8 = undefined;
        var writer = file.writer(io, &buf);

        const f0 = physics.buildUniformsFromState(width, height, &handle, &rig);
        try writeCpuRef(io, cwd, alloc, "zig-out/data/physics_cpu0.rgba", &f0, physics.tracePixel);

        const substeps: usize = 10;
        const dt: f32 = 0.04 / @as(f32, @floatFromInt(substeps));
        for (0..120) |_| {
            const u = physics.buildUniformsFromState(width, height, &handle, &rig);
            try writer.interface.writeAll(std.mem.asBytes(&u));
            for (0..substeps) |_| {
                handle.stepFree(dt);
                rig.step(dt);
            }
        }
        try writer.interface.flush();
    }

    // 5. Articulated robot arm + sheared crystal (60 frames)
    {
        var file = try cwd.createFile(io, "zig-out/data/scene_frames.bin", .{});
        defer file.close(io);
        var buf: [4096]u8 = undefined;
        var writer = file.writer(io, &buf);
        for (0..60) |fi| {
            const t: f32 = @as(f32, @floatFromInt(fi)) / 60.0;
            const u = scene.buildFrameUniforms(width, height, t);
            try writer.interface.writeAll(std.mem.asBytes(&u));
        }
        try writer.interface.flush();
        const f0 = scene.buildFrameUniforms(width, height, 0.0);
        try writeCpuRef(io, cwd, alloc, "zig-out/data/scene_cpu0.rgba", &f0, trace.tracePixel);
    }
}
