//! Articulated 5-link robot arm, sheared crystal, and compound two-lens camera in 3D PGA.
//!
//! Shared verbatim between CPU host/tests and the SPIR-V GPU compute shader (`examples/shaders/scene.zig`).

const ray = @import("ray.zig");

pub const pga = ray.pga;

pub const SceneUniforms = extern struct {
    width: u32,
    height: u32,
    body_count: u32,
    _pad: u32 = 0,

    eye: pga.Point,
    forward: pga.Point,
    right: pga.Point,
    up: pga.Point,
    light_dir: pga.Point,

    world_from_local: [8]pga.PointMap,
    local_from_world: [8]pga.PointMap,
    surface_to_world: [8]pga.SurfaceMap,
    colors: [8][4]f32,
};

/// Five-link articulated robot arm: each link combines a rigid pose motor with anisotropic scale.
pub fn buildRobotArmMaps(angles: [4]f32) [5]pga.PointMap {
    const theta_base = angles[0];
    const theta_shoulder = angles[1];
    const theta_elbow = angles[2];
    const theta_wrist = angles[3];

    const pedestal_pose = pga.exp(pga.e.zw.scale(0.125 / 2.0));
    const pivot_turret = pga.exp(pga.e.zw.scale(0.25 / 2.0)).mul(pga.exp(pga.e.xy.scale(theta_base / 2.0)));
    const pivot_shoulder = pivot_turret.mul(pga.exp(pga.e.zw.scale(0.35 / 2.0))).mul(pga.exp(pga.e.zx.scale(theta_shoulder / 2.0)));
    const pivot_elbow = pivot_shoulder.mul(pga.exp(pga.e.zw.scale(1.2 / 2.0))).mul(pga.exp(pga.e.zx.scale(theta_elbow / 2.0)));
    const pivot_wrist = pivot_elbow.mul(pga.exp(pga.e.zw.scale(1.0 / 2.0))).mul(pga.exp(pga.e.zx.scale(theta_wrist / 2.0)));

    const poses = [5]pga.Motor{
        pedestal_pose,
        pivot_turret.mul(pga.exp(pga.e.zw.scale(0.175 / 2.0))),
        pivot_shoulder.mul(pga.exp(pga.e.zw.scale(0.6 / 2.0))),
        pivot_elbow.mul(pga.exp(pga.e.zw.scale(0.5 / 2.0))),
        pivot_wrist.mul(pga.exp(pga.e.zw.scale(0.15 / 2.0))),
    };
    const scales = [5]pga.PointMap{
        pga.anisotropicScale(0.9, 0.9, 0.25),
        pga.anisotropicScale(0.5, 0.5, 0.35),
        pga.anisotropicScale(0.24, 0.24, 1.2),
        pga.anisotropicScale(0.18, 0.18, 1.0),
        pga.anisotropicScale(0.28, 0.14, 0.3),
    };

    var bodies: [5]pga.PointMap = undefined;
    for (0..5) |i| {
        bodies[i] = poses[i].transform(scales[i]);
    }
    return bodies;
}

/// Compound two-lens camera map `Point- <- Point-`: composes camera pose, pupil ray join,
/// two thin lenses (`Line- <- Line-`), and sensor meet into one `[16]f32` map.
pub fn buildCompoundCamera(
    camera_pose: pga.Motor,
    focal_front: f32,
    focal_rear: f32,
    rear_gap: f32,
    sensor_plane: pga.Plane,
) pga.PointMap {
    const Point = pga.id.Point;
    const Line = pga.id.Line;
    const front_plane = pga.e.z.neg().as(pga.Plane);
    const front_lens = pga.thinLens(pga.origin(), front_plane, focal_front);

    const rear_placement = pga.exp(pga.e.zw.scale(rear_gap / 2.0));
    const base_rear = pga.thinLens(pga.origin(), front_plane, focal_rear);
    const rear_lens = rear_placement.transform(base_rear.of(rear_placement.reverseTransform(Line)));

    const incoming_rays = camera_pose.reverseTransform(Point).vee(pga.origin());
    return rear_lens.of(front_lens.of(incoming_rays)).wedge(sensor_plane);
}

pub fn buildFrameUniforms(width: u32, height: u32, t: f32) SceneUniforms {
    const tau = 2.0 * 3.14159265358979323846;
    const phase = t * tau;

    const angles = [4]f32{
        0.55 * @sin(phase),
        -0.35 + 0.25 * @cos(phase),
        0.85 + 0.35 * @sin(phase * 2.0),
        -0.45 * @cos(phase),
    };
    const arm = buildRobotArmMaps(angles);

    const shear_k = 0.75 * @sin(phase);
    const squash = 0.55 + 0.30 * @cos(phase);
    const crystal_pose = pga.translate(1.40, 0.25, 0.95)
        .mul(pga.exp(pga.e.xy.scale(phase / 2.0)))
        .mul(pga.exp(pga.e.zx.scale(0.35 / 2.0)));
    const crystal_deform = pga.shearXY(shear_k).of(pga.anisotropicScale(0.68, 0.52, squash));
    const crystal_map = crystal_pose.transform(crystal_deform);

    const floor_map = pga.exp(pga.e.zw.scale(-0.05 / 2.0)).transform(pga.anisotropicScale(6.0, 6.0, 0.10));

    const cam = ray.buildCameraFrame(pga.point(3.15, -3.35, 2.05), pga.point(0.40, 0.05, 1.15));
    const lraw = pga.direction(0.55, -0.45, 0.85);

    var u: SceneUniforms = undefined;
    u.width = width;
    u.height = height;
    u.body_count = 7;
    u._pad = 0;
    u.eye = cam.eye;
    u.forward = cam.forward;
    u.right = cam.right;
    u.up = cam.up;
    u.light_dir = lraw.divScalar(lraw.antinorm());

    const all_maps = [7]pga.PointMap{
        arm[0], arm[1], arm[2], arm[3], arm[4], crystal_map, floor_map,
    };
    const palette = [7][4]f32{
        .{ 0.25, 0.30, 0.36, 1.0 },
        .{ 0.32, 0.45, 0.58, 1.0 },
        .{ 0.86, 0.44, 0.18, 1.0 },
        .{ 0.92, 0.68, 0.20, 1.0 },
        .{ 0.22, 0.72, 0.64, 1.0 },
        .{ 0.76, 0.30, 0.62, 1.0 },
        .{ 0.14, 0.16, 0.19, 1.0 },
    };

    for (0..8) |i| {
        if (i < 7) {
            u.world_from_local[i] = all_maps[i];
            u.local_from_world[i] = pga.invertPointMap(all_maps[i]);
            u.surface_to_world[i] = all_maps[i].outermorphism(pga.Surface);
            u.colors[i] = palette[i];
        } else {
            u.world_from_local[i] = pga.id.Point;
            u.local_from_world[i] = pga.id.Point;
            u.surface_to_world[i] = pga.id.Surface;
            u.colors[i] = .{ 0, 0, 0, 0 };
        }
    }
    return u;
}
