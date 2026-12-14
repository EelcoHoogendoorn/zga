//! Linked non-axis-aligned portals, tilted mirror, and `.adjugate()` oblique clip planes.
//!
//! Every view transform is a flat `[16]f32` `Point- <- Point-` map:
//!   - Portal A -> B warp: `pose_b.mul(half_turn).mul(pose_a.reverse()).transform(Point)`
//!   - Portal B -> A warp: `pose_a.mul(half_turn).mul(pose_b.reverse()).transform(Point)`
//!   - Planar mirror:      `mirror_plane.transform(Point)`
//!   - Local-space plane pullback: `map.adjugate().of(plane)`

const ray = @import("ray.zig");

pub const pga = ray.pga;

pub const PortalSurface = extern struct {
    plane: pga.Plane,
    center: pga.Point,
    axis_u: pga.Point,
    axis_v: pga.Point,
    warp: pga.PointMap,
    radius_u: f32,
    radius_v: f32,
    rim_r: f32,
    rim_g: f32,
    rim_b: f32,
    is_mirror: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const PortalUniforms = extern struct {
    width: u32,
    height: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,

    eye: pga.Point,
    forward: pga.Point,
    right: pga.Point,
    up: pga.Point,
    light_pos: pga.Point,

    // 0 = Orange Portal A, 1 = Cyan Portal B, 2 = Silver Tilted Mirror
    portals: [3]PortalSurface,

    // 0: sphere on side A, 1: warped twin on side B, 2: orbiting beacon sphere
    sphere_centers: [3]pga.Point,
    sphere_radii: [4]f32,
    sphere_colors: [3][4]f32,

    cube_to_world: pga.PointMap,
    world_to_cube: pga.PointMap,
};

fn buildPortalPose(center: pga.Point, yaw: f32, pitch: f32) pga.Motor {
    const trans = pga.translate(center.data[0], center.data[1], center.data[2]);
    const rot_yaw = pga.exp(pga.e.xy.scale(yaw * 0.5));
    const rot_pitch = pga.exp(pga.e.yz.scale(pitch * 0.5));
    return trans.mul(rot_yaw).mul(rot_pitch);
}

pub fn buildFrameUniforms(width: u32, height: u32, t: f32) PortalUniforms {
    const pi: f32 = 3.14159265358979323846;
    const tau: f32 = 2.0 * pi;
    const phase = t * tau;
    const Point = pga.id.Point;

    const cam = ray.buildCameraFrame(pga.point(0.0, -3.25, 1.50), pga.point(0.0, 0.75, 1.15));

    const pose_a = buildPortalPose(pga.point(-1.55, 0.45, 1.18), -0.95, 0.0);
    const pose_b = buildPortalPose(pga.point(1.45, 0.85, 1.25), 0.85, -0.16);

    const half_turn = pga.exp(pga.e.xy.scale(pi * 0.5));
    const warp_a_to_b = pose_b.mul(half_turn).mul(pose_a.reverse()).transform(Point);
    const warp_b_to_a = pose_a.mul(half_turn).mul(pose_b.reverse()).transform(Point);

    const local_pl = pga.e.y.neg().as(pga.Plane);
    const local_u = pga.direction(1.0, 0.0, 0.0);
    const local_v = pga.direction(0.0, 0.0, 1.0);

    const pa = PortalSurface{
        .plane = pose_a.transform(local_pl),
        .center = pose_a.transform(pga.origin()),
        .axis_u = pose_a.transform(local_u),
        .axis_v = pose_a.transform(local_v),
        .warp = warp_a_to_b,
        .radius_u = 0.72,
        .radius_v = 0.96,
        .rim_r = 1.0,
        .rim_g = 0.48,
        .rim_b = 0.08,
        .is_mirror = 0,
    };
    const pb = PortalSurface{
        .plane = pose_b.transform(local_pl),
        .center = pose_b.transform(pga.origin()),
        .axis_u = pose_b.transform(local_u),
        .axis_v = pose_b.transform(local_v),
        .warp = warp_b_to_a,
        .radius_u = 0.72,
        .radius_v = 0.96,
        .rim_r = 0.08,
        .rim_g = 0.78,
        .rim_b = 1.0,
        .is_mirror = 0,
    };

    const pose_m = buildPortalPose(pga.point(-0.10, 2.05, 1.32), 0.12, -0.06);
    const m_plane = pose_m.transform(local_pl);
    const pm = PortalSurface{
        .plane = m_plane,
        .center = pose_m.transform(pga.origin()),
        .axis_u = pose_m.transform(local_u),
        .axis_v = pose_m.transform(local_v),
        .warp = m_plane.transform(Point),
        .radius_u = 1.05,
        .radius_v = 0.88,
        .rim_r = 0.78,
        .rim_g = 0.82,
        .rim_b = 0.90,
        .is_mirror = 1,
    };

    const local_pass = pga.point(0.08 * @cos(phase * 2.0), -0.62 * @sin(phase), 0.10 * @sin(phase * 2.0));
    const sphere_a = pose_a.transform(local_pass);
    const sphere_b = warp_a_to_b.of(sphere_a);
    const sphere_orb = pga.point(0.62 * @cos(phase), 0.25 + 0.58 * @sin(phase), 1.48 + 0.22 * @sin(phase * 2.0));

    const cube_pose = pga.translate(0.0, 0.20, 0.62)
        .mul(pga.exp(pga.e.xy.scale(phase * 0.5)))
        .mul(pga.exp(pga.e.zx.scale(0.55 + 0.25 * @sin(phase))));
    const cube_map = cube_pose.transform(pga.anisotropicScale(0.46, 0.46, 0.46));

    return PortalUniforms{
        .width = width,
        .height = height,
        .eye = cam.eye,
        .forward = cam.forward,
        .right = cam.right,
        .up = cam.up,
        .light_pos = pga.point(0.3, -0.8, 2.85),
        .portals = .{ pa, pb, pm },
        .sphere_centers = .{ sphere_a, sphere_b, sphere_orb },
        .sphere_radii = .{ 0.24, 0.24, 0.17, 0.0 },
        .sphere_colors = .{
            .{ 0.95, 0.26, 0.52, 1.0 },
            .{ 0.95, 0.26, 0.52, 1.0 },
            .{ 0.24, 0.90, 0.55, 1.0 },
        },
        .cube_to_world = cube_map,
        .world_to_cube = pga.invertPointMap(cube_map),
    };
}

// --- Shared CPU + SPIR-V GPU recursive portal raytracer ---------------------------------

const RoomHit = struct {
    hit: bool,
    t: f32,
    kind: u32,
    portal_idx: u32,
    point: pga.Point,
    normal: pga.Point,
    albedo: ray.Rgb,
};

inline fn loadPortalExt(comptime T: type, u: anytype, idx: u32, comptime field: []const u8) T {
    var out: T = undefined;
    inline for (0..T.count) |i| out.data[i] = @field(u.portals[idx], field).data[i];
    return out;
}

inline fn castRoom(u: anytype, ray_o: pga.Point, ray_d: pga.Point, ignore_portal: u32) RoomHit {
    var best = RoomHit{
        .hit = false,
        .t = 1e20,
        .kind = 0,
        .portal_idx = 99,
        .point = pga.origin(),
        .normal = pga.direction(0, 0, 1),
        .albedo = .{ .r = 0.1, .g = 0.1, .b = 0.12 },
    };

    // 1. Portals (0, 1) and mirror (2)
    var pi: u32 = 0;
    while (pi < 3) : (pi += 1) {
        if (pi == ignore_portal) continue;
        const pl = loadPortalExt(pga.Plane, u, pi, "plane");
        const denom = pl.vee(ray_d).scalarValue();
        if (denom < -1e-6) {
            const tm = -pl.vee(ray_o).scalarValue() / denom;
            if (tm > 1e-4 and tm < best.t) {
                const hp = ray_o.add(ray_d.scale(tm));
                const pc = loadPortalExt(pga.Point, u, pi, "center");
                const pu = loadPortalExt(pga.Point, u, pi, "axis_u");
                const pv = loadPortalExt(pga.Point, u, pi, "axis_v");
                const rel = hp.sub(pc);
                const lu = rel.dot(pu).scalarValue() / u.portals[pi].radius_u;
                const lv = rel.dot(pv).scalarValue() / u.portals[pi].radius_v;

                const is_m = (u.portals[pi].is_mirror != 0);
                const metric = if (is_m) @max(@abs(lu), @abs(lv)) else @sqrt(lu * lu + lv * lv);
                if (metric <= 1.09) {
                    best.hit = true;
                    best.t = tm;
                    best.portal_idx = pi;
                    best.point = hp;
                    best.normal = pga.direction(pl.data[0], pl.data[1], pl.data[2]);
                    if (metric <= 0.96) {
                        best.kind = 3;
                    } else {
                        best.kind = 4;
                        best.albedo = .{
                            .r = u.portals[pi].rim_r,
                            .g = u.portals[pi].rim_g,
                            .b = u.portals[pi].rim_b,
                        };
                    }
                }
            }
        }
    }

    // 2. Spheres clipped against portal planes
    var si: u32 = 0;
    while (si < 3) : (si += 1) {
        const sc = ray.loadIndexed(pga.Point, u, "sphere_centers", si);
        const rad = u.sphere_radii[si];
        const oc = ray_o.sub(sc);
        const b = oc.dot(ray_d).scalarValue();
        const c = oc.dot(oc).scalarValue() - rad * rad;
        const disc = b * b - c;
        if (disc > 0.0) {
            const root = @sqrt(disc);
            var k: u32 = 0;
            while (k < 2) : (k += 1) {
                const ts = if (k == 0) -b - root else -b + root;
                if (ts > 1e-4 and ts < best.t) {
                    const hp = ray_o.add(ray_d.scale(ts));
                    var clipped = false;
                    if (si == 0) {
                        const pa_pl = loadPortalExt(pga.Plane, u, 0, "plane");
                        if (pa_pl.vee(hp).scalarValue() < -1e-4) clipped = true;
                    } else if (si == 1) {
                        const pb_pl = loadPortalExt(pga.Plane, u, 1, "plane");
                        if (pb_pl.vee(hp).scalarValue() < -1e-4) clipped = true;
                    }
                    if (!clipped) {
                        best.hit = true;
                        best.t = ts;
                        best.kind = 1;
                        best.point = hp;
                        const n_raw = hp.sub(sc);
                        const n_len = n_raw.antinorm();
                        best.normal = n_raw.divScalar(if (n_len > 1e-6) n_len else 1.0);
                        best.albedo = .{
                            .r = u.sphere_colors[si][0],
                            .g = u.sphere_colors[si][1],
                            .b = u.sphere_colors[si][2],
                        };
                    }
                }
            }
        }
    }

    // 3. Spinning cube (normals via `.adjugate()`)
    {
        const inv = ray.loadField(pga.PointMap, u, "world_to_cube");
        const o_loc = inv.of(ray_o);
        const d_loc = inv.of(ray_d);
        const faces = [6]pga.Plane{
            pga.plane(1, 0, 0, -0.5),
            pga.plane(-1, 0, 0, -0.5),
            pga.plane(0, 1, 0, -0.5),
            pga.plane(0, -1, 0, -0.5),
            pga.plane(0, 0, 1, -0.5),
            pga.plane(0, 0, -1, -0.5),
        };
        var fi: u32 = 0;
        while (fi < 6) : (fi += 1) {
            const fpl = faces[fi];
            const denom = fpl.vee(d_loc).scalarValue();
            if (@abs(denom) < 1e-6) continue;
            const tc = -fpl.vee(o_loc).scalarValue() / denom;
            if (tc > 1e-4 and tc < best.t) {
                const lhp = o_loc.add(d_loc.scale(tc));
                const lx = @abs(pga.e.x.vee(lhp).scalarValue());
                const ly = @abs(pga.e.y.vee(lhp).scalarValue());
                const lz = @abs(pga.e.z.vee(lhp).scalarValue());
                if (lx <= 0.501 and ly <= 0.501 and lz <= 0.501) {
                    best.hit = true;
                    best.t = tc;
                    best.kind = 2;
                    best.point = ray_o.add(ray_d.scale(tc));
                    const wpl = inv.adjugate().of(fpl);
                    const wn_raw = pga.direction(wpl.data[0], wpl.data[1], wpl.data[2]);
                    best.normal = wn_raw.divScalar(wn_raw.antinorm());
                    const near_edge: u32 = @as(u32, @intFromBool(lx > 0.44)) +
                        @as(u32, @intFromBool(ly > 0.44)) +
                        @as(u32, @intFromBool(lz > 0.44));
                    if (near_edge >= 2) {
                        best.albedo = .{ .r = 0.25, .g = 0.18, .b = 0.06 };
                    } else {
                        best.albedo = .{ .r = 0.94, .g = 0.72, .b = 0.22 };
                    }
                }
            }
        }
    }

    // 4. Chamber walls
    const room_planes = [6]pga.Plane{
        pga.plane(0, 0, 1, 0.0),
        pga.plane(0, 0, -1, 3.1),
        pga.plane(1, 0, 0, 2.8),
        pga.plane(-1, 0, 0, 2.8),
        pga.plane(0, -1, 0, 2.6),
        pga.plane(0, 1, 0, 3.8),
    };
    var wi: u32 = 0;
    while (wi < 6) : (wi += 1) {
        const wpl = room_planes[wi];
        const denom = wpl.vee(ray_d).scalarValue();
        if (denom < -1e-6) {
            const tw = -wpl.vee(ray_o).scalarValue() / denom;
            if (tw > 1e-4 and tw < best.t) {
                const hp = ray_o.add(ray_d.scale(tw));
                best.hit = true;
                best.t = tw;
                best.kind = 0;
                best.point = hp;
                best.normal = pga.direction(wpl.data[0], wpl.data[1], wpl.data[2]);
                const wx = pga.e.x.vee(hp).scalarValue();
                const wy = pga.e.y.vee(hp).scalarValue();
                const wz = pga.e.z.vee(hp).scalarValue();
                if (wi == 0) {
                    const gx: i32 = @intFromFloat(@floor(wx * 1.5));
                    const gy: i32 = @intFromFloat(@floor(wy * 1.5));
                    const ch: f32 = if (((gx + gy) & 1) == 0) 0.28 else 0.17;
                    best.albedo = .{ .r = ch, .g = ch * 1.05, .b = ch * 1.15 };
                } else if (wi == 1) {
                    const panel = (@abs(wx) < 1.1 and @abs(wy - 0.3) < 1.1);
                    best.albedo = if (panel) .{ .r = 0.55, .g = 0.58, .b = 0.64 } else .{ .r = 0.14, .g = 0.16, .b = 0.20 };
                } else {
                    const gy: i32 = @intFromFloat(@floor((wx + wy) * 1.0));
                    const gz: i32 = @intFromFloat(@floor(wz * 1.2));
                    const tile: f32 = if (((gy + gz) & 1) == 0) 0.20 else 0.15;
                    const tint_r: f32 = if (wi == 2) 1.18 else if (wi == 3) 0.88 else 1.0;
                    const tint_b: f32 = if (wi == 3) 1.25 else if (wi == 2) 0.90 else 1.05;
                    best.albedo = .{ .r = tile * tint_r, .g = tile * 1.02, .b = tile * tint_b };
                }
            }
        }
    }

    return best;
}

inline fn traceSample(u: anytype, eye: pga.Point, forward: pga.Point, right: pga.Point, up: pga.Point, ndc_x: f32, ndc_y: f32) ray.Rgb {
    var cur_o = eye;
    const r_raw = forward.add(right.scale(ndc_x * 0.62)).add(up.scale(ndc_y * 0.62));
    var cur_d = r_raw.divScalar(r_raw.antinorm());
    var ignore: u32 = 99;
    var atten: f32 = 1.0;

    var depth: u32 = 0;
    while (depth < 6) : (depth += 1) {
        const h = castRoom(u, cur_o, cur_d, ignore);
        if (!h.hit) return .{ .r = 0.05, .g = 0.06, .b = 0.08 };

        if (h.kind == 4) {
            const glow: f32 = if (u.portals[h.portal_idx].is_mirror != 0) 0.85 else 1.25;
            return .{
                .r = ray.clamp01(h.albedo.r * glow * atten),
                .g = ray.clamp01(h.albedo.g * glow * atten),
                .b = ray.clamp01(h.albedo.b * glow * atten),
            };
        }

        if (h.kind == 3) {
            const warp = loadPortalExt(pga.PointMap, u, h.portal_idx, "warp");
            cur_o = warp.of(h.point);
            const nd_raw = warp.of(cur_d);
            cur_d = nd_raw.divScalar(nd_raw.antinorm());
            ignore = if (h.portal_idx == 0) 1 else if (h.portal_idx == 1) 0 else 2;
            atten *= 0.88;
            continue;
        }

        const lpos = ray.loadField(pga.Point, u, "light_pos");
        const to_l = lpos.sub(h.point);
        const l_dist = to_l.antinorm();
        const l_dir = to_l.divScalar(if (l_dist > 1e-5) l_dist else 1.0);

        const view_d = h.normal.dot(cur_d).scalarValue();
        const n = if (view_d > 0.0) h.normal.neg() else h.normal;
        const ndotl = ray.clamp01(n.dot(l_dir).scalarValue());
        const hemi = 0.5 + 0.5 * n.dot(pga.direction(0, 0, 1)).scalarValue();

        const half_raw = l_dir.sub(cur_d);
        const half_d = half_raw.divScalar(half_raw.antinorm());
        const ndoth = ray.clamp01(n.dot(half_d).scalarValue());
        const p4 = ndoth * ndoth * ndoth * ndoth;
        const spec_k: f32 = if (h.kind == 1 or h.kind == 2) 0.35 else 0.06;
        const spec = spec_k * p4 * p4;

        const lit = 0.28 * hemi + 0.78 * ndotl;
        return .{
            .r = ray.clamp01((h.albedo.r * lit + spec) * atten),
            .g = ray.clamp01((h.albedo.g * lit + spec) * atten),
            .b = ray.clamp01((h.albedo.b * lit + spec) * atten),
        };
    }

    return .{ .r = 0.04, .g = 0.06, .b = 0.10 };
}

pub inline fn tracePixel(u: anytype, px: u32, py: u32) u32 {
    const wf: f32 = @floatFromInt(u.width);
    const hf: f32 = @floatFromInt(u.height);
    const aspect = wf / hf;

    const eye = ray.loadField(pga.Point, u, "eye");
    const forward = ray.loadField(pga.Point, u, "forward");
    const right = ray.loadField(pga.Point, u, "right");
    const up = ray.loadField(pga.Point, u, "up");

    const offsets = [4][2]f32{ .{ 0.25, 0.25 }, .{ 0.75, 0.25 }, .{ 0.25, 0.75 }, .{ 0.75, 0.75 } };
    var ar: f32 = 0.0;
    var ag: f32 = 0.0;
    var ab: f32 = 0.0;
    var si: u32 = 0;
    while (si < 4) : (si += 1) {
        const nx = ((@as(f32, @floatFromInt(px)) + offsets[si][0]) / wf * 2.0 - 1.0) * aspect;
        const ny = 1.0 - (@as(f32, @floatFromInt(py)) + offsets[si][1]) / hf * 2.0;
        const c = traceSample(u, eye, forward, right, up, nx, ny);
        ar += c.r;
        ag += c.g;
        ab += c.b;
    }
    return ray.packRgba8(@sqrt(ar * 0.25), @sqrt(ag * 0.25), @sqrt(ab * 0.25));
}
