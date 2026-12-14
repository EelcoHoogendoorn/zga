//! Shared pure-GA raytracing and camera utilities used across CPU demos and native Zig SPIR-V shaders.

const ga = @import("zga");
pub const pga = ga.Pga3d(f32);

pub const Rgb = struct { r: f32, g: f32, b: f32 };

pub const CameraFrame = struct {
    eye: pga.Point,
    forward: pga.Point,
    right: pga.Point,
    up: pga.Point,
};

/// Build an orthonormal camera frame in 3D PGA from `eye` and `target` points.
pub fn buildCameraFrame(eye: pga.Point, target: pga.Point) CameraFrame {
    const fwd = target.sub(eye);
    const forward = fwd.divScalar(fwd.antinorm());

    const world_up = pga.direction(0.0, 0.0, 1.0);
    const horiz_plane = eye.vee(target).vee(eye.add(world_up));
    const right_raw = pga.direction(horiz_plane.data[0], horiz_plane.data[1], horiz_plane.data[2]);
    const right = right_raw.divScalar(right_raw.antinorm());

    const cam_plane = eye.vee(eye.add(right)).vee(eye.add(forward));
    const up_raw = pga.direction(cam_plane.data[0], cam_plane.data[1], cam_plane.data[2]);
    const up = up_raw.divScalar(up_raw.antinorm());

    return .{ .eye = eye, .forward = forward, .right = right, .up = up };
}

/// Projective camera map `Point- <- Point-` (`[16]f32`) sending world points directly to
/// homogeneous screen coordinates `(ndc_x * z_cam, ndc_y * z_cam, 1, z_cam)`.
/// Pushing a world dual quadric through this map (`pga.pushQuadric(cam, world_ell)`) gives
/// the perspective 2D screen-space silhouette ellipse with no Jacobian approximation.
pub fn buildCameraProjection(cam: CameraFrame, fov_scale: f32) pga.PointMap {
    const P = pga.id.Point;
    const cam_to_world = cam.right.mul(pga.e.x.vee(P))
        .add(cam.up.mul(pga.e.y.vee(P)))
        .add(cam.forward.mul(pga.e.z.vee(P)))
        .add(cam.eye.mul(pga.e.w.vee(P)));
    const world_to_cam = pga.invertPointMap(cam_to_world);

    const inv_fov = 1.0 / fov_scale;
    const pinhole = pga.e.x.dual().scale(inv_fov).mul(pga.e.x.vee(P))
        .add(pga.e.y.dual().scale(inv_fov).mul(pga.e.y.vee(P)))
        .add(pga.e.z.dual().mul(pga.e.w.vee(P)))
        .add(pga.e.w.dual().mul(pga.e.z.vee(P)));

    return pinhole.of(world_to_cam);
}

/// SPIR-V-safe elementwise load of an Extensor field from `addrspace(.storage_buffer)` or CPU pointer.
pub inline fn loadField(comptime T: type, u: anytype, comptime field: []const u8) T {
    var out: T = undefined;
    inline for (0..T.count) |i| out.data[i] = @field(u, field).data[i];
    return out;
}

pub inline fn loadIndexed(comptime T: type, u: anytype, comptime field: []const u8, idx: u32) T {
    var out: T = undefined;
    inline for (0..T.count) |i| out.data[i] = @field(u, field)[idx].data[i];
    return out;
}

pub inline fn clamp01(x: f32) f32 {
    if (x < 0.0) return 0.0;
    if (x > 1.0) return 1.0;
    return x;
}

pub inline fn packRgba8(r: f32, g: f32, b: f32) u32 {
    const ri: u32 = @intFromFloat(clamp01(r) * 255.0 + 0.5);
    const gi: u32 = @intFromFloat(clamp01(g) * 255.0 + 0.5);
    const bi: u32 = @intFromFloat(clamp01(b) * 255.0 + 0.5);
    return ri | (gi << 8) | (bi << 16) | (@as(u32, 255) << 24);
}
