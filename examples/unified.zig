//! Unified GPU physics and GPU rendering sharing one `extern struct UnifiedState` in VRAM.
//!
//! Pass 1 (`examples/shaders/unified_sim.zig`) steps two 6-DOF rigid bodies on SE(3)
//! (a free-floating Dzhanibekov T-handle and a 3-spring asymmetric ellipsoid pendulum),
//! then pushes the ellipsoid's dual quadric through the floor shadow projection (`det == 0`)
//! and camera projection.
//!
//! Pass 2 (`examples/shaders/unified_render.zig`) raytraces the live VRAM state with an
//! angled planar mirror, `q.of(hit)` ellipsoid normals, and `.adjugate()` box normals.

const ray = @import("ray.zig");
const splats = @import("splats.zig");

pub const pga = ray.pga;

pub const UnifiedState = extern struct {
    width: u32,
    height: u32,
    substeps: u32,
    _pad0: u32 = 0,

    dt: f32,
    fov_scale: f32,
    gravity: f32,
    damping: f32,

    eye: pga.Point,
    forward: pga.Point,
    right: pga.Point,
    up: pga.Point,
    cam_proj: pga.PointMap,

    light_pos: pga.Point,
    shadow_floor: pga.PointMap,

    mirror_plane: pga.Plane,
    mirror_map: pga.PointMap,
    mirror_center: pga.Point,
    mirror_u: pga.Point,
    mirror_v: pga.Point,

    // Rigid Body 0: Free-floating Dzhanibekov T-handle (`Forque- <- Twist+`)
    handle_inertia: pga.InertiaMap,
    handle_inv_inertia: pga.InverseInertiaMap,
    handle_pose: pga.Motor,
    handle_rate: pga.Twist,

    // Rigid Body 1: Off-center spring-suspended ellipsoid pendulum
    pend_inertia: pga.InertiaMap,
    pend_inv_inertia: pga.InverseInertiaMap,
    pend_pose: pga.Motor,
    pend_rate: pga.Twist,
    pend_mass_pts: [4]pga.Point,
    pend_mass_vals: [4]f32,
    spring_anchor: [3]pga.Point,
    spring_attach: [3]pga.Point,
    spring_stiffness: [4]f32,
    spring_rest_len: [4]f32,
    pend_scale: pga.PointMap,
    pend_inv_scale: pga.PointMap,

    // GPU-derived live render state written by `stepPhysicsFrame` and read by `renderPixel`
    box_inv_maps: [5]pga.PointMap,
    box_colors: [5][4]f32,
    pend_quadric: pga.Quadric,
    pend_floor_shadow: pga.Quadric,
    pend_screen_bounds: [4]f32,
    spring_world_b: [3]pga.Point,
};

fn buildInertia(pts: []const pga.Point, ms: []const f32) pga.InertiaMap {
    const Twist = pga.id.Twist;
    var inertia = pga.InertiaMap.zero();
    for (pts, ms) |pt, m| {
        inertia = inertia.add(pt.vee(pt.commutator(Twist)).scale(m));
    }
    return inertia;
}

/// Initialize the full GPU VRAM state once on the host at `t = 0`.
pub fn initState(width: u32, height: u32) UnifiedState {
    const Point = pga.id.Point;
    const fov_scale: f32 = 0.50;
    const cam = ray.buildCameraFrame(pga.point(0.10, -4.45, 1.85), pga.point(0.05, 0.25, 1.28));
    const cam_proj = ray.buildCameraProjection(cam, fov_scale);

    const light = pga.point(0.85, -1.35, 3.65);
    const floor_plane = pga.e.z.as(pga.Plane);
    const shadow_floor = light.vee(Point).wedge(floor_plane);

    const mn_x: f32 = -0.14;
    const mn_y: f32 = -0.9901515;
    const mc = pga.point(0.05, 1.85, 1.38);
    const md = -(mn_x * mc.data[0] + mn_y * mc.data[1]);
    const mirror_plane = pga.plane(mn_x, mn_y, 0.0, md).normalized();
    const mirror_map = mirror_plane.transform(Point);
    const mirror_u = pga.direction(-mn_y, mn_x, 0.0);
    const mirror_v = pga.direction(0.0, 0.0, 1.0);

    const h_pts = [_]pga.Point{
        pga.point(0.0, 0.0, 0.60),
        pga.point(0.0, 0.0, -0.60),
        pga.point(0.50, 0.0, 0.0),
        pga.point(-0.20, 0.0, 0.0),
    };
    const h_ms = [_]f32{ 1.20, 1.20, 0.70, 1.75 };
    const h_inertia = buildInertia(&h_pts, &h_ms);
    const h_pose = pga.translate(-1.05, 0.15, 1.32);
    const h_rate = pga.e.yz.scale(9.6).add(pga.e.xy.scale(0.36)).as(pga.Twist);

    const p_pts = [4]pga.Point{
        pga.point(-0.52, -0.20, 0.0),
        pga.point(0.55, -0.18, 0.0),
        pga.point(0.20, 0.30, 0.05),
        pga.point(-0.22, 0.26, -0.05),
    };
    const p_ms = [4]f32{ 0.50, 1.15, 0.70, 0.45 };
    const p_inertia = buildInertia(&p_pts, &p_ms);
    const p_pose = pga.translate(1.08, 0.05, 1.32)
        .mul(pga.exp(pga.e.zx.scale(0.36 * 0.5)))
        .mul(pga.exp(pga.e.yz.scale(-0.26 * 0.5)))
        .mul(pga.exp(pga.e.xy.scale(0.32 * 0.5)));
    const p_rate = pga.e.xy.scale(1.6).add(pga.e.wz.scale(-0.55)).as(pga.Twist);

    const pend_scale = pga.anisotropicScale(0.62, 0.36, 0.24);
    const pend_inv_scale = pga.anisotropicScale(1.0 / 0.62, 1.0 / 0.36, 1.0 / 0.24);

    const gantry = pga.translate(1.08, 0.08, 2.60).transform(pga.anisotropicScale(1.42, 0.84, 0.10));
    const floor = pga.translate(0.0, 0.0, -0.05).transform(pga.anisotropicScale(7.5, 5.5, 0.10));

    var s: UnifiedState = undefined;
    s.width = width;
    s.height = height;
    s.substeps = 10;
    s._pad0 = 0;
    s.dt = 0.004;
    s.fov_scale = fov_scale;
    s.gravity = 6.5;
    s.damping = 0.03;

    s.eye = cam.eye;
    s.forward = cam.forward;
    s.right = cam.right;
    s.up = cam.up;
    s.cam_proj = cam_proj;
    s.light_pos = light;
    s.shadow_floor = shadow_floor;

    s.mirror_plane = mirror_plane;
    s.mirror_map = mirror_map;
    s.mirror_center = mc;
    s.mirror_u = mirror_u;
    s.mirror_v = mirror_v;

    s.handle_inertia = h_inertia;
    s.handle_inv_inertia = pga.invertInertia(h_inertia);
    s.handle_pose = h_pose;
    s.handle_rate = h_rate;

    s.pend_inertia = p_inertia;
    s.pend_inv_inertia = pga.invertInertia(p_inertia);
    s.pend_pose = p_pose;
    s.pend_rate = p_rate;
    s.pend_mass_pts = p_pts;
    s.pend_mass_vals = p_ms;
    s.spring_anchor = .{
        pga.point(0.54, -0.22, 2.54),
        pga.point(1.64, -0.18, 2.54),
        pga.point(1.10, 0.44, 2.54),
    };
    s.spring_attach = .{
        pga.point(-0.54, -0.14, 0.08),
        pga.point(0.54, -0.14, 0.08),
        pga.point(0.02, 0.30, 0.08),
    };
    s.spring_stiffness = .{ 38.0, 48.0, 34.0, 0.0 };
    s.spring_rest_len = .{ 0.94, 0.88, 1.00, 0.0 };
    s.pend_scale = pend_scale;
    s.pend_inv_scale = pend_inv_scale;

    s.box_inv_maps = .{ pga.id.Point, pga.id.Point, pga.id.Point, pga.invertPointMap(gantry), pga.invertPointMap(floor) };
    s.box_colors = .{
        .{ 0.90, 0.28, 0.24, 1.0 },
        .{ 0.18, 0.78, 0.84, 1.0 },
        .{ 0.96, 0.78, 0.20, 1.0 },
        .{ 0.26, 0.30, 0.36, 1.0 },
        .{ 0.15, 0.17, 0.21, 1.0 },
    };

    syncDerivedRenderMaps(&s);
    return s;
}

inline fn storeField(comptime T: type, s: anytype, comptime field: []const u8, val: T) void {
    inline for (0..T.count) |i| @field(s, field).data[i] = val.data[i];
}

inline fn storeIndexed(comptime T: type, s: anytype, comptime field: []const u8, idx: u32, val: T) void {
    inline for (0..T.count) |i| @field(s, field)[idx].data[i] = val.data[i];
}

/// Update derived rendering maps, floor shadow conic, screen bounds, and spring endpoints in VRAM.
pub inline fn syncDerivedRenderMaps(s: anytype) void {
    const Point = pga.id.Point;
    const h_pose = ray.loadField(pga.Motor, s, "handle_pose");
    const p_pose = ray.loadField(pga.Motor, s, "pend_pose");

    const h_inv = h_pose.reverseTransform(Point);
    storeIndexed(pga.PointMap, s, "box_inv_maps", 0, pga.anisotropicScale(1.0 / 0.16, 1.0 / 0.16, 1.0 / 1.28).of(h_inv));
    storeIndexed(pga.PointMap, s, "box_inv_maps", 1, pga.anisotropicScale(1.0 / 0.76, 1.0 / 0.15, 1.0 / 0.15).of(pga.translate(-0.18, 0.0, 0.0).transform(h_inv)));
    storeIndexed(pga.PointMap, s, "box_inv_maps", 2, pga.anisotropicScale(1.0 / 0.16, 1.0 / 0.22, 1.0 / 0.22).of(pga.translate(-0.56, 0.0, 0.0).transform(h_inv)));

    const pend_scale = ray.loadField(pga.PointMap, s, "pend_scale");
    const pend_inv_scale = ray.loadField(pga.PointMap, s, "pend_inv_scale");
    const pend_map = p_pose.transform(pend_scale);
    const pend_inv = pend_inv_scale.of(p_pose.reverseTransform(Point));

    storeField(pga.Quadric, s, "pend_quadric", pga.pullQuadric(pend_inv, pga.unitSphere()));

    const world_dual = pga.pushQuadric(pend_map, pga.unitSphereDual());
    const shadow_floor = ray.loadField(pga.PointMap, s, "shadow_floor");
    const shadow_dual = pga.pushQuadric(shadow_floor, world_dual);
    storeField(pga.Quadric, s, "pend_floor_shadow", splats.dualFloorShadowToPrimal(shadow_dual));

    const cam_proj = ray.loadField(pga.PointMap, s, "cam_proj");
    const scr_dual = pga.pushQuadric(cam_proj, world_dual);
    const bounds = splats.screenBoundsFromDualQuadric(scr_dual);
    inline for (0..4) |i| s.pend_screen_bounds[i] = bounds[i];

    var k: u32 = 0;
    while (k < 3) : (k += 1) {
        const att = ray.loadIndexed(pga.Point, s, "spring_attach", k);
        storeIndexed(pga.Point, s, "spring_world_b", k, p_pose.transform(att));
    }
}

// --- PASS 1: 6-DOF Rigid-Body Physics ---------------------------------------------------

const PendParams = struct {
    inertia: pga.InertiaMap,
    inv_inertia: pga.InverseInertiaMap,
    mass_pts: [4]pga.Point,
    mass_vals: [4]f32,
    anchor: [3]pga.Point,
    attach: [3]pga.Point,
    stiffness: [3]f32,
    rest_len: [3]f32,
    gravity: f32,
    damping: f32,
};

fn handleAccel(inertia: pga.InertiaMap, inv_inertia: pga.InverseInertiaMap, rate: pga.Twist) pga.Twist {
    const gyro = inertia.of(rate).commutator(rate);
    return inv_inertia.of(gyro.neg());
}

fn stepMotorExp(pose: pga.Motor, rate: pga.Twist, half_dt: f32) pga.Motor {
    return pga.normalizeMotor(pose.mul(pga.exp(rate.scale(-half_dt))));
}

fn pendAccel(p: PendParams, pose: pga.Motor, rate: pga.Twist) pga.Twist {
    var world_f = pga.Forque.zero();
    var mi: u32 = 0;
    while (mi < 4) : (mi += 1) {
        const pw = pose.transform(p.mass_pts[mi]);
        world_f = world_f.add(pw.vee(pga.direction(0.0, 0.0, -p.mass_vals[mi] * p.gravity)));
    }
    var si: u32 = 0;
    while (si < 3) : (si += 1) {
        const pw = pose.transform(p.attach[si]);
        const dist = p.anchor[si].sub(pw).antinorm();
        if (dist > 1e-5) {
            const stretch = dist - p.rest_len[si];
            world_f = world_f.add(pw.vee(p.anchor[si]).scale(p.stiffness[si] * stretch / dist));
        }
    }
    const body_f = pose.reverseTransform(world_f).sub(p.inertia.of(rate).scale(p.damping));
    const gyro = p.inertia.of(rate).commutator(rate);
    return p.inv_inertia.of(body_f.sub(gyro));
}

pub inline fn stepPhysicsFrame(s: anytype) void {
    const dt = s.dt;
    const h_I = ray.loadField(pga.InertiaMap, s, "handle_inertia");
    const h_invI = ray.loadField(pga.InverseInertiaMap, s, "handle_inv_inertia");
    var h_pose = ray.loadField(pga.Motor, s, "handle_pose");
    var h_rate = ray.loadField(pga.Twist, s, "handle_rate");

    var pp: PendParams = undefined;
    pp.inertia = ray.loadField(pga.InertiaMap, s, "pend_inertia");
    pp.inv_inertia = ray.loadField(pga.InverseInertiaMap, s, "pend_inv_inertia");
    inline for (0..4) |i| {
        pp.mass_pts[i] = ray.loadIndexed(pga.Point, s, "pend_mass_pts", i);
        pp.mass_vals[i] = s.pend_mass_vals[i];
    }
    inline for (0..3) |i| {
        pp.anchor[i] = ray.loadIndexed(pga.Point, s, "spring_anchor", i);
        pp.attach[i] = ray.loadIndexed(pga.Point, s, "spring_attach", i);
        pp.stiffness[i] = s.spring_stiffness[i];
        pp.rest_len[i] = s.spring_rest_len[i];
    }
    pp.gravity = s.gravity;
    pp.damping = s.damping;

    var p_pose = ray.loadField(pga.Motor, s, "pend_pose");
    var p_rate = ray.loadField(pga.Twist, s, "pend_rate");

    var step: u32 = 0;
    while (step < s.substeps) : (step += 1) {
        {
            const k1 = handleAccel(h_I, h_invI, h_rate);
            const r2 = h_rate.add(k1.scale(0.5 * dt));
            const k2 = handleAccel(h_I, h_invI, r2);
            const r3 = h_rate.add(k2.scale(0.5 * dt));
            const k3 = handleAccel(h_I, h_invI, r3);
            const r4 = h_rate.add(k3.scale(dt));
            const k4 = handleAccel(h_I, h_invI, r4);

            const r_mid = h_rate.add(k1.add(k2).scale(0.25 * dt));
            h_pose = stepMotorExp(h_pose, r_mid, 0.5 * dt);
            h_rate = h_rate.add(k1.add(k2.scale(2.0)).add(k3.scale(2.0)).add(k4).scale(dt / 6.0));
        }

        {
            const dr1 = pendAccel(pp, p_pose, p_rate);
            const p1 = stepMotorExp(p_pose, p_rate, 0.25 * dt);
            const r1 = p_rate.add(dr1.scale(0.5 * dt));

            const dr2 = pendAccel(pp, p1, r1);
            const p2 = stepMotorExp(p_pose, r1, 0.25 * dt);
            const r2 = p_rate.add(dr2.scale(0.5 * dt));

            const dr3 = pendAccel(pp, p2, r2);
            const p3 = stepMotorExp(p_pose, r2, 0.5 * dt);
            const r3 = p_rate.add(dr3.scale(dt));

            const dr4 = pendAccel(pp, p3, r3);
            const r_avg = p_rate.add(r1.scale(2.0)).add(r2.scale(2.0)).add(r3).scale(1.0 / 6.0);
            p_pose = stepMotorExp(p_pose, r_avg, 0.5 * dt);
            p_rate = p_rate.add(dr1.add(dr2.scale(2.0)).add(dr3.scale(2.0)).add(dr4).scale(dt / 6.0));
        }
    }

    storeField(pga.Motor, s, "handle_pose", h_pose);
    storeField(pga.Twist, s, "handle_rate", h_rate);
    storeField(pga.Motor, s, "pend_pose", p_pose);
    storeField(pga.Twist, s, "pend_rate", p_rate);
    syncDerivedRenderMaps(s);
}

// --- PASS 2: Raytracer reading live VRAM state ------------------------------------------

const Hit = struct {
    hit: bool,
    t: f32,
    kind: u32,
    idx: u32,
    point: pga.Point,
    normal: pga.Point,
    albedo: ray.Rgb,
};

inline fn castUnified(s: anytype, ray_o: pga.Point, ray_d: pga.Point, skip_kind: u32, skip_idx: u32, allow_mirror: bool) Hit {
    var best = Hit{
        .hit = false,
        .t = 1e20,
        .kind = 0,
        .idx = 99,
        .point = pga.origin(),
        .normal = pga.direction(0, 0, 1),
        .albedo = .{ .r = 0, .g = 0, .b = 0 },
    };

    if (!(skip_kind == 1)) {
        const q = ray.loadField(pga.Quadric, s, "pend_quadric");
        const qd = q.of(ray_d);
        const qo = q.of(ray_o);
        const a = qd.vee(ray_d).scalarValue();
        const b = qo.vee(ray_d).scalarValue();
        const c = qo.vee(ray_o).scalarValue();
        const disc = b * b - a * c;
        if (disc > 0.0 and @abs(a) > 1e-7) {
            const te = (-b - @sqrt(disc)) / a;
            if (te > 1e-4 and te < best.t) {
                const hp = ray_o.add(ray_d.scale(te));
                const npl = q.of(hp);
                const n_raw = pga.direction(npl.data[0], npl.data[1], npl.data[2]);
                const n_len = n_raw.antinorm();
                best.hit = true;
                best.t = te;
                best.kind = 1;
                best.idx = 0;
                best.point = hp;
                best.normal = n_raw.divScalar(if (n_len > 1e-6) n_len else 1.0);
                best.albedo = .{ .r = 0.94, .g = 0.42, .b = 0.72 };
            }
        }
    }

    const faces = [6]pga.Plane{
        pga.plane(1, 0, 0, -0.5), pga.plane(-1, 0, 0, -0.5),
        pga.plane(0, 1, 0, -0.5), pga.plane(0, -1, 0, -0.5),
        pga.plane(0, 0, 1, -0.5), pga.plane(0, 0, -1, -0.5),
    };
    var bi: u32 = 0;
    while (bi < 5) : (bi += 1) {
        if (skip_kind == 0 and bi == skip_idx) continue;
        const inv = ray.loadIndexed(pga.PointMap, s, "box_inv_maps", bi);
        const o_loc = inv.of(ray_o);
        const d_loc = inv.of(ray_d);

        var fi: u32 = 0;
        while (fi < 6) : (fi += 1) {
            const fpl = faces[fi];
            const denom = fpl.vee(d_loc).scalarValue();
            if (@abs(denom) < 1e-6) continue;
            const tb = -fpl.vee(o_loc).scalarValue() / denom;
            if (tb > 1e-4 and tb < best.t) {
                const lhp = o_loc.add(d_loc.scale(tb));
                const lx = @abs(pga.e.x.vee(lhp).scalarValue());
                const ly = @abs(pga.e.y.vee(lhp).scalarValue());
                const lz = @abs(pga.e.z.vee(lhp).scalarValue());
                if (lx <= 0.501 and ly <= 0.501 and lz <= 0.501) {
                    best.hit = true;
                    best.t = tb;
                    best.kind = 0;
                    best.idx = bi;
                    const wp = ray_o.add(ray_d.scale(tb));
                    best.point = wp;
                    const wpl = inv.adjugate().of(fpl);
                    const wn = pga.direction(wpl.data[0], wpl.data[1], wpl.data[2]);
                    best.normal = wn.divScalar(wn.antinorm());

                    var cr = s.box_colors[bi][0];
                    var cg = s.box_colors[bi][1];
                    var cb = s.box_colors[bi][2];
                    if (bi == 4) {
                        const wx = pga.e.x.vee(wp).scalarValue();
                        const wy = pga.e.y.vee(wp).scalarValue();
                        const gx: i32 = @intFromFloat(@floor(wx * 1.5));
                        const gy: i32 = @intFromFloat(@floor(wy * 1.5));
                        const boost: f32 = if (((gx + gy) & 1) == 0) 1.32 else 0.78;
                        cr *= boost;
                        cg *= boost;
                        cb *= boost;
                    } else {
                        const edge: u32 = @as(u32, @intFromBool(lx > 0.44)) +
                            @as(u32, @intFromBool(ly > 0.44)) +
                            @as(u32, @intFromBool(lz > 0.44));
                        if (edge >= 2) {
                            cr *= 0.45;
                            cg *= 0.45;
                            cb *= 0.45;
                        }
                    }
                    best.albedo = .{ .r = cr, .g = cg, .b = cb };
                }
            }
        }
    }

    if (!(skip_kind == 2)) {
        var si: u32 = 0;
        while (si < 3) : (si += 1) {
            const pa = ray.loadIndexed(pga.Point, s, "spring_anchor", si);
            const pb = ray.loadIndexed(pga.Point, s, "spring_world_b", si);
            const ab = pb.sub(pa);
            const ab_len = ab.antinorm();
            if (ab_len < 1e-4) continue;
            const axis = ab.divScalar(ab_len);

            const oc = ray_o.sub(pa);
            const d_perp = ray_d.sub(axis.scale(ray_d.dot(axis).scalarValue()));
            const oc_perp = oc.sub(axis.scale(oc.dot(axis).scalarValue()));
            const rad: f32 = 0.025;
            const qa = d_perp.dot(d_perp).scalarValue();
            const qb = oc_perp.dot(d_perp).scalarValue();
            const qc = oc_perp.dot(oc_perp).scalarValue() - rad * rad;
            const disc = qb * qb - qa * qc;
            if (disc > 0.0 and qa > 1e-7) {
                const ts = (-qb - @sqrt(disc)) / qa;
                if (ts > 1e-4 and ts < best.t) {
                    const hp = ray_o.add(ray_d.scale(ts));
                    const proj = hp.sub(pa).dot(axis).scalarValue();
                    if (proj >= 0.0 and proj <= ab_len) {
                        best.hit = true;
                        best.t = ts;
                        best.kind = 2;
                        best.idx = si;
                        best.point = hp;
                        const n_raw = hp.sub(pa.add(axis.scale(proj)));
                        const n_len = n_raw.antinorm();
                        best.normal = n_raw.divScalar(if (n_len > 1e-6) n_len else 1.0);
                        const shade: f32 = if (@sin(proj * 46.0) > 0.0) 0.90 else 0.34;
                        best.albedo = .{ .r = 0.34 * shade, .g = 0.94 * shade, .b = 0.78 * shade };
                    }
                }
            }
        }
    }

    if (allow_mirror) {
        const mpl = ray.loadField(pga.Plane, s, "mirror_plane");
        const denom = mpl.vee(ray_d).scalarValue();
        if (denom < -1e-6) {
            const tm = -mpl.vee(ray_o).scalarValue() / denom;
            if (tm > 1e-4 and tm < best.t) {
                const mp = ray_o.add(ray_d.scale(tm));
                const mc = ray.loadField(pga.Point, s, "mirror_center");
                const mu = ray.loadField(pga.Point, s, "mirror_u");
                const mv = ray.loadField(pga.Point, s, "mirror_v");
                const rel = mp.sub(mc);
                const lu = rel.dot(mu).scalarValue();
                const lv = rel.dot(mv).scalarValue();
                if (@abs(lu) <= 2.35 and @abs(lv) <= 1.25) {
                    const is_frame = (@abs(lu) > 2.25 or @abs(lv) > 1.15);
                    best.hit = true;
                    best.t = tm;
                    best.kind = if (is_frame) 4 else 3;
                    best.point = mp;
                    best.normal = pga.direction(mpl.data[0], mpl.data[1], mpl.data[2]);
                    best.albedo = .{ .r = 0.68, .g = 0.74, .b = 0.82 };
                }
            }
        }
    }

    return best;
}

inline fn shadeHit(s: anytype, h: Hit, ray_d: pga.Point) ray.Rgb {
    const lpos = ray.loadField(pga.Point, s, "light_pos");
    const to_l = lpos.sub(h.point);
    const l_dist = to_l.antinorm();
    const l_dir = to_l.divScalar(if (l_dist > 1e-5) l_dist else 1.0);

    const view_d = h.normal.dot(ray_d).scalarValue();
    const n = if (view_d > 0.0) h.normal.neg() else h.normal;
    const ndotl = ray.clamp01(n.dot(l_dir).scalarValue());
    const hemi = 0.5 + 0.5 * n.dot(pga.direction(0, 0, 1)).scalarValue();

    var vis: f32 = 1.0;
    if (h.kind == 0 and h.idx == 4) {
        const sc = ray.loadField(pga.Quadric, s, "pend_floor_shadow");
        if (sc.of(h.point).vee(h.point).scalarValue() <= 0.0) {
            vis = 0.28;
        } else {
            const sh = castUnified(s, h.point, l_dir, 0, 4, false);
            if (sh.hit and sh.t < l_dist) vis = 0.28;
        }
    }

    const half_raw = l_dir.sub(ray_d);
    const half_d = half_raw.divScalar(half_raw.antinorm());
    const ndoth = ray.clamp01(n.dot(half_d).scalarValue());
    const p4 = ndoth * ndoth * ndoth * ndoth;
    const spec_k: f32 = if (h.kind == 1) 0.42 else 0.16;
    const spec = vis * spec_k * p4 * p4;

    const lit = 0.24 * hemi + vis * 0.82 * ndotl;
    return .{
        .r = ray.clamp01(h.albedo.r * lit + spec),
        .g = ray.clamp01(h.albedo.g * lit + spec),
        .b = ray.clamp01(h.albedo.b * lit + spec),
    };
}

inline fn traceSample(s: anytype, eye: pga.Point, forward: pga.Point, right: pga.Point, up: pga.Point, ndc_x: f32, ndc_y: f32) ray.Rgb {
    const r_raw = forward.add(right.scale(ndc_x * s.fov_scale)).add(up.scale(ndc_y * s.fov_scale));
    const r_dir = r_raw.divScalar(r_raw.antinorm());

    const h = castUnified(s, eye, r_dir, 99, 99, true);
    if (!h.hit) {
        const bg = ray.clamp01(0.5 * (ndc_y + 1.0));
        return .{ .r = 0.05 + 0.05 * bg, .g = 0.06 + 0.06 * bg, .b = 0.09 + 0.08 * bg };
    }

    if (h.kind == 3) {
        const mmap = ray.loadField(pga.PointMap, s, "mirror_map");
        const ro = mmap.of(h.point);
        const rd_raw = mmap.of(r_dir);
        const rd = rd_raw.divScalar(rd_raw.antinorm());
        const rh = castUnified(s, ro, rd, 99, 99, false);
        if (!rh.hit) return .{ .r = 0.08, .g = 0.10, .b = 0.14 };
        const rc = shadeHit(s, rh, rd);
        return .{ .r = rc.r * 0.84 + 0.03, .g = rc.g * 0.89 + 0.04, .b = rc.b * 0.94 + 0.06 };
    }

    return shadeHit(s, h, r_dir);
}

pub inline fn renderPixel(s: anytype, px: u32, py: u32) u32 {
    const wf: f32 = @floatFromInt(s.width);
    const hf: f32 = @floatFromInt(s.height);
    const aspect = wf / hf;

    const eye = ray.loadField(pga.Point, s, "eye");
    const forward = ray.loadField(pga.Point, s, "forward");
    const right = ray.loadField(pga.Point, s, "right");
    const up = ray.loadField(pga.Point, s, "up");

    const offsets = [4][2]f32{ .{ 0.25, 0.25 }, .{ 0.75, 0.25 }, .{ 0.25, 0.75 }, .{ 0.75, 0.75 } };
    var ar: f32 = 0.0;
    var ag: f32 = 0.0;
    var ab: f32 = 0.0;
    var si: u32 = 0;
    while (si < 4) : (si += 1) {
        const nx = ((@as(f32, @floatFromInt(px)) + offsets[si][0]) / wf * 2.0 - 1.0) * aspect;
        const ny = 1.0 - (@as(f32, @floatFromInt(py)) + offsets[si][1]) / hf * 2.0;
        const c = traceSample(s, eye, forward, right, up, nx, ny);
        ar += c.r;
        ag += c.g;
        ab += c.b;
    }

    var r = @sqrt(ar * 0.25);
    var g = @sqrt(ag * 0.25);
    var b = @sqrt(ab * 0.25);

    const cx = ((@as(f32, @floatFromInt(px)) + 0.5) / wf * 2.0 - 1.0) * aspect;
    const cy = 1.0 - (@as(f32, @floatFromInt(py)) + 0.5) / hf * 2.0;
    const dx_px = 2.0 * aspect / wf;
    const dy_px = 2.0 / hf;
    const u_min = s.pend_screen_bounds[0];
    const u_max = s.pend_screen_bounds[1];
    const v_min = s.pend_screen_bounds[2];
    const v_max = s.pend_screen_bounds[3];
    const on_v = (cy >= v_min - dy_px and cy <= v_max + dy_px) and
        (@abs(cx - u_min) <= dx_px * 0.85 or @abs(cx - u_max) <= dx_px * 0.85);
    const on_h = (cx >= u_min - dx_px and cx <= u_max + dx_px) and
        (@abs(cy - v_min) <= dy_px * 0.85 or @abs(cy - v_max) <= dy_px * 0.85);
    if (on_v or on_h) {
        r = r * 0.25 + 0.98 * 0.75;
        g = g * 0.25 + 0.76 * 0.75;
        b = b * 0.25 + 0.90 * 0.75;
    }

    return ray.packRgba8(r, g, b);
}
