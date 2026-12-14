//! Perspective ellipsoids with moving-light analytical shadows, planar mirror, and tight screen bounds.
//!
//! Each deformed ellipsoid is represented as:
//!   - A `[16]f32` primal quadric (`Plane+ <- Point-`) for ray intersection and surface normals (`q.of(hit)`).
//!   - A `[16]f32` dual quadric (`Point- <- Plane+`) pushed through any `PointMap` by `m.of(q_dual.of(m.adjugate()))`.
//!
//! The shadow projection `light.vee(Point).wedge(floor)` loses a dimension (`det == 0`), yet pushing
//! each ellipsoid's dual quadric through it yields the shadow ellipse on the floor with no matrix inverse.
//! Pushing the same dual quadric through the camera projection gives tight perspective screen bounds.

const ray = @import("ray.zig");

pub const pga = ray.pga;
pub const N_ELLIPSOIDS: usize = 4;

pub const SplatUniforms = extern struct {
    width: u32,
    height: u32,
    ellipsoid_count: u32,
    _pad: u32 = 0,

    fov_scale: f32,
    _pad1: [3]f32 = .{ 0, 0, 0 },

    eye: pga.Point,
    forward: pga.Point,
    right: pga.Point,
    up: pga.Point,
    light_pos: pga.Point,

    // Angled planar mirror: plane, reflection map `mirror_plane.transform(Point)`, center and axes
    mirror_plane: pga.Plane,
    mirror_map: pga.PointMap,
    mirror_center: pga.Point,
    mirror_u: pga.Point,
    mirror_v: pga.Point,

    // Primal quadrics (`Plane+ <- Point-`) for ray intersection and `q.of(hit)` surface normals
    quadrics: [4]pga.Quadric,
    // Analytical floor shadow conics (`Plane+ <- Point-`, from `shadow_map.of(q_dual.of(shadow_map.adjugate()))`)
    floor_shadows: [4]pga.Quadric,
    // Exact wide-FOV screen-space bounding boxes `[u_min, u_max, v_min, v_max]` in NDC
    screen_bounds: [4][4]f32,
    colors: [4][4]f32,
};

/// Extract tight NDC screen bounds `[u_min, u_max, v_min, v_max]` from a projected
/// dual quadric `scr_ell = cam.of(world_ell.of(cam.adjugate()))` by solving the tangent
/// line equations `(e.x - u * e.w) vee scr_ell(e.x - u * e.w) == 0` and `(e.y - v * e.w) vee ... == 0`.
pub fn screenBoundsFromDualQuadric(scr: pga.DualQuadric) [4]f32 {
    const a_c = scr.data[3 * 4 + 3];
    const b_u = -scr.data[0 * 4 + 3];
    const c_u = scr.data[0 * 4 + 0];
    const disc_u = @max(@as(f32, 0.0), b_u * b_u - a_c * c_u);
    const root_u = @sqrt(disc_u);
    const ua = (-b_u - root_u) / a_c;
    const ub = (-b_u + root_u) / a_c;

    const b_v = -scr.data[1 * 4 + 3];
    const c_v = scr.data[1 * 4 + 1];
    const disc_v = @max(@as(f32, 0.0), b_v * b_v - a_c * c_v);
    const root_v = @sqrt(disc_v);
    const va = (-b_v - root_v) / a_c;
    const vb = (-b_v + root_v) / a_c;

    return .{ @min(ua, ub), @max(ua, ub), @min(va, vb), @max(va, vb) };
}

/// Convert a planar dual conic on `z = 0` (`shadow_ell = shadow_map.of(world_ell.of(shadow_map.adjugate()))`)
/// into its primal floor quadric (`Plane+ <- Point-`, row/col 2 = 0) by inverting the 3x3 `(x, y, w)` minor.
/// A floor point `p` lies inside the shadow iff `conic.of(p).vee(p) <= 0`.
pub fn dualFloorShadowToPrimal(s_dual: pga.DualQuadric) pga.Quadric {
    const idx = [3]usize{ 0, 1, 3 };
    var d: [3][3]f32 = undefined;
    for (0..3) |r| {
        for (0..3) |c| d[r][c] = s_dual.data[idx[r] * 4 + idx[c]];
    }
    const c00 = d[1][1] * d[2][2] - d[1][2] * d[2][1];
    const c01 = -(d[1][0] * d[2][2] - d[1][2] * d[2][0]);
    const c02 = d[1][0] * d[2][1] - d[1][1] * d[2][0];
    const c10 = -(d[0][1] * d[2][2] - d[0][2] * d[2][1]);
    const c11 = d[0][0] * d[2][2] - d[0][2] * d[2][0];
    const c12 = -(d[0][0] * d[2][1] - d[0][1] * d[2][0]);
    const c20 = d[0][1] * d[1][2] - d[0][2] * d[1][1];
    const c21 = -(d[0][0] * d[1][2] - d[0][2] * d[1][0]);
    const c22 = d[0][0] * d[1][1] - d[0][1] * d[1][0];

    const det = d[0][0] * c00 + d[0][1] * c01 + d[0][2] * c02;
    const inv_det = if (@abs(det) > 1e-12) 1.0 / det else 0.0;

    // Normalize sign so the `x^2 + y^2` trace is positive (interior < 0).
    const sign: f32 = if ((c00 + c11) * inv_det >= 0.0) 1.0 else -1.0;
    const sc = sign * inv_det;
    const inv3 = [3][3]f32{
        .{ c00 * sc, c10 * sc, c20 * sc },
        .{ c01 * sc, c11 * sc, c21 * sc },
        .{ c02 * sc, c12 * sc, c22 * sc },
    };

    var out = pga.Quadric.zero();
    for (0..3) |r| {
        for (0..3) |c| out.data[idx[r] * 4 + idx[c]] = inv3[r][c];
    }
    return out;
}

pub fn buildFrameUniforms(width: u32, height: u32, t: f32) SplatUniforms {
    const tau = 2.0 * 3.14159265358979323846;
    const phase = t * tau;
    const Point = pga.id.Point;

    const fov_scale: f32 = 0.72;
    const cam = ray.buildCameraFrame(pga.point(0.85, -3.55, 1.85), pga.point(-0.15, 0.35, 0.85));
    const cam_proj = ray.buildCameraProjection(cam, fov_scale);

    // Orbiting overhead point light sweeping perspective shadows across the floor.
    const light = pga.point(1.4 * @cos(phase) + 0.6, -0.6 + 0.9 * @sin(phase), 3.35);

    // Floor plane `z = 0` and rank-3 shadow projection map `light.vee(Point).wedge(floor)` (`det == 0`).
    const floor_plane = pga.e.z.as(pga.Plane);
    const shadow_floor = light.vee(Point).wedge(floor_plane);

    // Angled planar mirror on the left side of the stage.
    const mn_x: f32 = 0.82;
    const mn_y: f32 = -0.5723635;
    const mc = pga.point(-1.95, 0.55, 1.15);
    const md = -(mn_x * mc.data[0] + mn_y * mc.data[1]);
    const mirror_plane = pga.plane(mn_x, mn_y, 0.0, md).normalized();
    const mirror_map = mirror_plane.transform(Point);
    const mirror_u = pga.direction(mn_y, -mn_x, 0.0);
    const mirror_v = pga.direction(0.0, 0.0, 1.0);

    const sphere = pga.unitSphere();
    const sphere_dual = pga.unitSphereDual();

    const maps = [4]pga.PointMap{
        pga.translate(1.25, -0.35, 0.95 + 0.16 * @sin(phase))
            .mul(pga.exp(pga.e.xy.scale(phase * 0.5)))
            .mul(pga.exp(pga.e.zx.scale(0.45 * @cos(phase))))
            .transform(pga.shearXY(0.75 * @sin(phase)).of(pga.anisotropicScale(0.70, 0.34, 0.42))),
        pga.translate(-0.75, 0.30, 1.05 + 0.18 * @cos(phase))
            .mul(pga.exp(pga.e.yz.scale(phase * 0.5)))
            .mul(pga.exp(pga.e.xy.scale(0.4)))
            .transform(pga.anisotropicScale(0.30, 0.62, 0.34)),
        pga.translate(-0.15 + 0.30 * @cos(phase), -0.95 + 0.25 * @sin(phase), 0.52)
            .mul(pga.exp(pga.e.xy.scale(-phase * 0.5)))
            .transform(pga.shearXY(0.50 * @cos(phase)).of(pga.anisotropicScale(0.46, 0.30, 0.34 + 0.10 * @sin(phase * 2.0)))),
        pga.translate(0.55, 1.15, 1.15 + 0.12 * @sin(phase + 1.2))
            .mul(pga.exp(pga.e.zx.scale(phase * 0.5)))
            .transform(pga.anisotropicScale(0.28, 0.32, 0.72)),
    };

    const palette = [4][4]f32{
        .{ 0.92, 0.36, 0.28, 1.0 },
        .{ 0.18, 0.78, 0.72, 1.0 },
        .{ 0.95, 0.72, 0.20, 1.0 },
        .{ 0.68, 0.36, 0.88, 1.0 },
    };

    var u: SplatUniforms = undefined;
    u.width = width;
    u.height = height;
    u.ellipsoid_count = N_ELLIPSOIDS;
    u._pad = 0;
    u.fov_scale = fov_scale;
    u._pad1 = .{ 0, 0, 0 };
    u.eye = cam.eye;
    u.forward = cam.forward;
    u.right = cam.right;
    u.up = cam.up;
    u.light_pos = light;
    u.mirror_plane = mirror_plane;
    u.mirror_map = mirror_map;
    u.mirror_center = mc;
    u.mirror_u = mirror_u;
    u.mirror_v = mirror_v;

    for (0..N_ELLIPSOIDS) |i| {
        const inv = pga.invertPointMap(maps[i]);
        u.quadrics[i] = pga.pullQuadric(inv, sphere);
        const world_dual = pga.pushQuadric(maps[i], sphere_dual);
        const shadow_dual = pga.pushQuadric(shadow_floor, world_dual);
        u.floor_shadows[i] = dualFloorShadowToPrimal(shadow_dual);
        const scr_dual = pga.pushQuadric(cam_proj, world_dual);
        u.screen_bounds[i] = screenBoundsFromDualQuadric(scr_dual);
        u.colors[i] = palette[i];
    }
    return u;
}

// --- Shared CPU + SPIR-V GPU raytracer --------------------------------------------------

const Hit = struct {
    hit: bool,
    t: f32,
    kind: u32, // 0 = ellipsoid, 1 = floor, 2 = mirror, 3 = light bulb, 4 = mirror frame
    idx: u32,
    point: pga.Point,
    normal_plane: pga.Plane,
    albedo: ray.Rgb,
};

inline fn castScene(u: anytype, ray_o: pga.Point, ray_d: pga.Point, allow_mirror: bool) Hit {
    var best = Hit{
        .hit = false,
        .t = 1e20,
        .kind = 0,
        .idx = 0,
        .point = pga.origin(),
        .normal_plane = pga.e.z.as(pga.Plane),
        .albedo = .{ .r = 0, .g = 0, .b = 0 },
    };

    // 1. Ray-ellipsoid intersection via Quadric pairings:
    //    a = Q(d) vee d,  b = Q(o) vee d,  c = Q(o) vee o,  normal = Q(hit).
    const n_ell = u.ellipsoid_count;
    var ei: u32 = 0;
    while (ei < n_ell) : (ei += 1) {
        const q = ray.loadIndexed(pga.Quadric, u, "quadrics", ei);
        const qd = q.of(ray_d);
        const qo = q.of(ray_o);
        const a = qd.vee(ray_d).scalarValue();
        const b = qo.vee(ray_d).scalarValue();
        const c = qo.vee(ray_o).scalarValue();
        const disc = b * b - a * c;
        if (disc > 0.0 and @abs(a) > 1e-7) {
            const t = (-b - @sqrt(disc)) / a;
            if (t > 1e-4 and t < best.t) {
                const hit_pt = ray_o.add(ray_d.scale(t));
                best.hit = true;
                best.t = t;
                best.kind = 0;
                best.idx = ei;
                best.point = hit_pt;
                best.normal_plane = q.of(hit_pt);
                best.albedo = .{
                    .r = u.colors[ei][0],
                    .g = u.colors[ei][1],
                    .b = u.colors[ei][2],
                };
            }
        }
    }

    // 2. Floor plane `z = 0` bounded to `[-3.4, 3.4]^2`.
    const dz = pga.e.z.vee(ray_d).scalarValue();
    if (@abs(dz) > 1e-6) {
        const oz = pga.e.z.vee(ray_o).scalarValue();
        const t_floor = -oz / dz;
        if (t_floor > 1e-4 and t_floor < best.t) {
            const fp = ray_o.add(ray_d.scale(t_floor));
            const fx = pga.e.x.vee(fp).scalarValue();
            const fy = pga.e.y.vee(fp).scalarValue();
            if (@abs(fx) <= 3.4 and @abs(fy) <= 3.4) {
                best.hit = true;
                best.t = t_floor;
                best.kind = 1;
                best.point = fp;
                best.normal_plane = pga.e.z.as(pga.Plane);
                const gx: i32 = @intFromFloat(@floor(fx * 1.5));
                const gy: i32 = @intFromFloat(@floor(fy * 1.5));
                const bright: f32 = if (((gx + gy) & 1) == 0) 0.30 else 0.21;
                best.albedo = .{ .r = bright, .g = bright * 1.03, .b = bright * 1.10 };
            }
        }
    }

    // 3. Angled framed planar mirror on the left wall.
    if (allow_mirror) {
        const mpl = ray.loadField(pga.Plane, u, "mirror_plane");
        const denom = mpl.vee(ray_d).scalarValue();
        if (@abs(denom) > 1e-6) {
            const tm = -mpl.vee(ray_o).scalarValue() / denom;
            if (tm > 1e-4 and tm < best.t) {
                const mp = ray_o.add(ray_d.scale(tm));
                const mc = ray.loadField(pga.Point, u, "mirror_center");
                const mu = ray.loadField(pga.Point, u, "mirror_u");
                const mv = ray.loadField(pga.Point, u, "mirror_v");
                const rel = mp.sub(mc);
                const lu = rel.dot(mu).scalarValue();
                const lv = rel.dot(mv).scalarValue();
                if (@abs(lu) <= 1.45 and @abs(lv) <= 1.12) {
                    const is_frame = (@abs(lu) > 1.35 or @abs(lv) > 1.02);
                    best.hit = true;
                    best.t = tm;
                    best.kind = if (is_frame) 4 else 2;
                    best.point = mp;
                    best.normal_plane = mpl;
                    best.albedo = .{ .r = 0.72, .g = 0.76, .b = 0.82 };
                }
            }
        }
    }

    // 4. Marker sphere at the moving point light position.
    const lpos = ray.loadField(pga.Point, u, "light_pos");
    const oc = ray_o.sub(lpos);
    const lb = oc.dot(ray_d).scalarValue();
    const lc = oc.dot(oc).scalarValue() - 0.012;
    const ldisc = lb * lb - lc;
    if (ldisc > 0.0) {
        const lt = -lb - @sqrt(ldisc);
        if (lt > 1e-4 and lt < best.t) {
            best.hit = true;
            best.t = lt;
            best.kind = 3;
            best.point = ray_o.add(ray_d.scale(lt));
        }
    }

    return best;
}

inline fn shadeHit(u: anytype, h: Hit, ray_d: pga.Point) ray.Rgb {
    if (h.kind == 3) return .{ .r = 1.0, .g = 0.96, .b = 0.80 };

    const lpos = ray.loadField(pga.Point, u, "light_pos");
    const to_light = lpos.sub(h.point);
    const l_dist = to_light.antinorm();
    const l_dir = to_light.divScalar(if (l_dist > 1e-5) l_dist else 1.0);

    const n_len = h.normal_plane.norm();
    const unit_n = h.normal_plane.divScalar(if (n_len > 1e-6) n_len else 1.0);
    const view_dot = unit_n.vee(ray_d).scalarValue();
    const n_pl = if (view_dot > 0.0) unit_n.neg() else unit_n;

    const ndotl = ray.clamp01(n_pl.vee(l_dir).scalarValue());
    const hemi = 0.5 + 0.5 * n_pl.vee(pga.direction(0.0, 0.0, 1.0)).scalarValue();

    // Evaluate analytical projected shadow conics on the floor with no shadow rays.
    var shadow_vis: f32 = 1.0;
    if (h.kind == 1) {
        var si: u32 = 0;
        while (si < u.ellipsoid_count) : (si += 1) {
            const sc = ray.loadIndexed(pga.Quadric, u, "floor_shadows", si);
            const val = sc.of(h.point).vee(h.point).scalarValue();
            if (val <= 0.0) {
                shadow_vis = 0.25;
            }
        }
    }

    const half_raw = l_dir.sub(ray_d);
    const half_len = half_raw.antinorm();
    const half_dir = half_raw.divScalar(if (half_len > 1e-6) half_len else 1.0);
    const ndoth = ray.clamp01(n_pl.vee(half_dir).scalarValue());
    const p2 = ndoth * ndoth;
    const p4 = p2 * p2;
    const spec_k: f32 = if (h.kind == 0) 0.42 else 0.12;
    const spec = shadow_vis * spec_k * (p4 * p4 * p4);

    const lit = 0.22 * hemi + shadow_vis * 0.85 * ndotl;
    return .{
        .r = ray.clamp01(h.albedo.r * lit + spec),
        .g = ray.clamp01(h.albedo.g * lit + spec),
        .b = ray.clamp01(h.albedo.b * lit + spec),
    };
}

inline fn traceSample(u: anytype, eye: pga.Point, forward: pga.Point, right: pga.Point, up: pga.Point, ndc_x: f32, ndc_y: f32) ray.Rgb {
    const ray_raw = forward
        .add(right.scale(ndc_x * u.fov_scale))
        .add(up.scale(ndc_y * u.fov_scale));
    const ray_d = ray_raw.divScalar(ray_raw.antinorm());

    const h = castScene(u, eye, ray_d, true);
    if (!h.hit) {
        const bg = ray.clamp01(0.5 * (ndc_y + 1.0));
        return .{ .r = 0.05 + 0.05 * bg, .g = 0.06 + 0.06 * bg, .b = 0.09 + 0.08 * bg };
    }

    if (h.kind == 2) {
        const mmap = ray.loadField(pga.PointMap, u, "mirror_map");
        const refl_o = mmap.of(h.point);
        const refl_d_raw = mmap.of(ray_d);
        const refl_d = refl_d_raw.divScalar(refl_d_raw.antinorm());
        const rh = castScene(u, refl_o, refl_d, false);
        if (!rh.hit) {
            return .{ .r = 0.08, .g = 0.10, .b = 0.14 };
        }
        const rc = shadeHit(u, rh, refl_d);
        return .{
            .r = rc.r * 0.84 + 0.03,
            .g = rc.g * 0.89 + 0.04,
            .b = rc.b * 0.94 + 0.06,
        };
    }

    return shadeHit(u, h, ray_d);
}

pub inline fn tracePixel(u: anytype, px: u32, py: u32) u32 {
    const wf: f32 = @floatFromInt(u.width);
    const hf: f32 = @floatFromInt(u.height);
    const aspect = wf / hf;

    const eye = ray.loadField(pga.Point, u, "eye");
    const forward = ray.loadField(pga.Point, u, "forward");
    const right = ray.loadField(pga.Point, u, "right");
    const up = ray.loadField(pga.Point, u, "up");

    const offsets = [4][2]f32{
        .{ 0.25, 0.25 },
        .{ 0.75, 0.25 },
        .{ 0.25, 0.75 },
        .{ 0.75, 0.75 },
    };
    var acc_r: f32 = 0.0;
    var acc_g: f32 = 0.0;
    var acc_b: f32 = 0.0;
    var si: u32 = 0;
    while (si < 4) : (si += 1) {
        const off = offsets[si];
        const nx = ((@as(f32, @floatFromInt(px)) + off[0]) / wf * 2.0 - 1.0) * aspect;
        const ny = 1.0 - (@as(f32, @floatFromInt(py)) + off[1]) / hf * 2.0;
        const c = traceSample(u, eye, forward, right, up, nx, ny);
        acc_r += c.r;
        acc_g += c.g;
        acc_b += c.b;
    }

    var r = @sqrt(acc_r * 0.25);
    var g = @sqrt(acc_g * 0.25);
    var b = @sqrt(acc_b * 0.25);

    // Overlay tight wide-FOV screen-space bounding boxes computed from `cam.of(world_ell.of(cam.adjugate()))`.
    const cx = ((@as(f32, @floatFromInt(px)) + 0.5) / wf * 2.0 - 1.0) * aspect;
    const cy = 1.0 - (@as(f32, @floatFromInt(py)) + 0.5) / hf * 2.0;
    const dx_px = 2.0 * aspect / wf;
    const dy_px = 2.0 / hf;

    var bi: u32 = 0;
    while (bi < u.ellipsoid_count) : (bi += 1) {
        const u_min = u.screen_bounds[bi][0];
        const u_max = u.screen_bounds[bi][1];
        const v_min = u.screen_bounds[bi][2];
        const v_max = u.screen_bounds[bi][3];

        const on_v_edge = (cy >= v_min - dy_px and cy <= v_max + dy_px) and
            (@abs(cx - u_min) <= dx_px * 0.85 or @abs(cx - u_max) <= dx_px * 0.85);
        const on_h_edge = (cx >= u_min - dx_px and cx <= u_max + dx_px) and
            (@abs(cy - v_min) <= dy_px * 0.85 or @abs(cy - v_max) <= dy_px * 0.85);
        if (on_v_edge or on_h_edge) {
            const cr = @sqrt(u.colors[bi][0]);
            const cg = @sqrt(u.colors[bi][1]);
            const cb = @sqrt(u.colors[bi][2]);
            r = r * 0.25 + (cr * 0.65 + 0.35) * 0.75;
            g = g * 0.25 + (cg * 0.65 + 0.35) * 0.75;
            b = b * 0.25 + (cb * 0.65 + 0.35) * 0.75;
        }
    }

    return ray.packRgba8(r, g, b);
}
