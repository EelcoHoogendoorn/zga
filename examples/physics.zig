//! Origin-free 6-DOF rigid-body dynamics (`Forque- <- Twist+`, `[36]f32`).
//!
//! Two rigid-body systems integrated on SE(3) in 3D PGA:
//!   - Left: a free-floating T-handle spinning near its unstable intermediate axis
//!     (Dzhanibekov flip), conserving kinetic energy and world momentum.
//!   - Right: an asymmetric rigid platform suspended by three off-center springs under gravity.
//!
//! Spatial inertia is assembled directly from point masses:
//!   `inertia = sum(m_i * p_i.vee(p_i.commutator(Twist)))`
//! and stepped by the Euler-Poincare equation:
//!   `rate_dot = inv_inertia.of(external_forque.sub(inertia.of(rate).commutator(rate)))`

const ray = @import("ray.zig");

pub const pga = ray.pga;

pub const MassPoint = struct {
    point: pga.Point,
    mass: f32,
};

pub const RigidBody = struct {
    pose: pga.Motor,
    rate: pga.Twist,
    inertia: pga.InertiaMap,
    inv_inertia: pga.InverseInertiaMap,
    masses: [6]MassPoint,
    mass_count: usize,

    pub fn fromMasses(pose: pga.Motor, rate: pga.Twist, pts: []const MassPoint) RigidBody {
        const Twist = pga.id.Twist;
        var inertia = pga.InertiaMap.zero();
        var buf: [6]MassPoint = undefined;
        for (pts, 0..) |mp, i| {
            buf[i] = mp;
            const vel = mp.point.commutator(Twist);
            inertia = inertia.add(mp.point.vee(vel).scale(mp.mass));
        }
        return .{
            .pose = pga.normalizeMotor(pose),
            .rate = rate,
            .inertia = inertia,
            .inv_inertia = pga.invertInertia(inertia),
            .masses = buf,
            .mass_count = pts.len,
        };
    }

    pub fn kineticEnergy(self: RigidBody) f32 {
        return 0.5 * self.rate.vee(self.inertia.of(self.rate)).scalarValue();
    }

    pub fn worldMomentum(self: RigidBody) pga.Forque {
        return self.pose.transform(self.inertia.of(self.rate));
    }

    /// Torque-free Euler-Poincare RK4 step on SE(3).
    pub fn stepFree(self: *RigidBody, dt: f32) void {
        const accel = struct {
            fn f(b: *const RigidBody, r: pga.Twist) pga.Twist {
                const gyro = b.inertia.of(r).commutator(r);
                return b.inv_inertia.of(gyro.neg());
            }
        }.f;

        const k1 = accel(self, self.rate);
        const r2 = self.rate.add(k1.scale(0.5 * dt));
        const k2 = accel(self, r2);
        const r3 = self.rate.add(k2.scale(0.5 * dt));
        const k3 = accel(self, r3);
        const r4 = self.rate.add(k3.scale(dt));
        const k4 = accel(self, r4);

        const r_mid = self.rate.add(k1.add(k2).scale(0.25 * dt));
        const next_rate = self.rate.add(k1.add(k2.scale(2.0)).add(k3.scale(2.0)).add(k4).scale(dt / 6.0));
        const next_pose = pga.normalizeMotor(self.pose.mul(pga.exp(r_mid.scale(-0.5 * dt))));

        self.pose = next_pose;
        self.rate = next_rate;
    }
};

pub const Spring = struct {
    anchor_world: pga.Point,
    attach_body: pga.Point,
    stiffness: f32,
    rest_length: f32,
};

pub const SpringRig = struct {
    body: RigidBody,
    springs: [3]Spring,
    gravity: f32,
    damping: f32,

    /// Net body-frame external forque from three off-center springs, gravity, and damping.
    fn externalBodyForque(self: *const SpringRig, pose: pga.Motor, rate: pga.Twist) pga.Forque {
        var world_f = pga.Forque.zero();

        for (0..self.body.mass_count) |i| {
            const mp = self.body.masses[i];
            const pw = pose.transform(mp.point);
            world_f = world_f.add(pw.vee(pga.direction(0.0, 0.0, -mp.mass * self.gravity)));
        }

        for (self.springs) |sp| {
            const pw = pose.transform(sp.attach_body);
            const delta = sp.anchor_world.sub(pw);
            const dist = delta.antinorm();
            if (dist > 1e-5) {
                const stretch = dist - sp.rest_length;
                const line = pw.vee(sp.anchor_world);
                world_f = world_f.add(line.scale(sp.stiffness * stretch / dist));
            }
        }

        const body_f = pose.reverseTransform(world_f);
        return body_f.sub(self.body.inertia.of(rate).scale(self.damping));
    }

    /// Coupled 6-DOF RK4 step on `(pose, rate)` in SE(3).
    pub fn step(self: *SpringRig, dt: f32) void {
        const deriv = struct {
            fn eval(rig: *const SpringRig, pose: pga.Motor, rate: pga.Twist) pga.Twist {
                const ext_f = rig.externalBodyForque(pose, rate);
                const gyro = rig.body.inertia.of(rate).commutator(rate);
                return rig.body.inv_inertia.of(ext_f.sub(gyro));
            }
        }.eval;

        const p0 = self.body.pose;
        const r0 = self.body.rate;

        const dr1 = deriv(self, p0, r0);
        const p1 = pga.normalizeMotor(p0.mul(pga.exp(r0.scale(-0.5 * dt * 0.5))));
        const r1 = r0.add(dr1.scale(0.5 * dt));

        const dr2 = deriv(self, p1, r1);
        const p2 = pga.normalizeMotor(p0.mul(pga.exp(r1.scale(-0.5 * dt * 0.5))));
        const r2 = r0.add(dr2.scale(0.5 * dt));

        const dr3 = deriv(self, p2, r2);
        const p3 = pga.normalizeMotor(p0.mul(pga.exp(r2.scale(-0.5 * dt))));
        const r3 = r0.add(dr3.scale(dt));

        const dr4 = deriv(self, p3, r3);

        const r_avg = r0.add(r1.scale(2.0)).add(r2.scale(2.0)).add(r3).scale(1.0 / 6.0);
        self.body.pose = pga.normalizeMotor(p0.mul(pga.exp(r_avg.scale(-0.5 * dt))));
        self.body.rate = r0.add(dr1.add(dr2.scale(2.0)).add(dr3.scale(2.0)).add(dr4).scale(dt / 6.0));
    }
};

pub fn initDzhanibekovHandle() RigidBody {
    const masses = [_]MassPoint{
        .{ .point = pga.point(0.0, 0.0, 0.60), .mass = 1.20 },
        .{ .point = pga.point(0.0, 0.0, -0.60), .mass = 1.20 },
        .{ .point = pga.point(0.50, 0.0, 0.0), .mass = 0.70 },
        .{ .point = pga.point(-0.20, 0.0, 0.0), .mass = 1.75 },
    };
    const init_pose = pga.translate(-1.12, 0.15, 1.38);
    const init_rate = pga.e.yz.scale(9.2).add(pga.e.xy.scale(0.32)).as(pga.Twist);
    return RigidBody.fromMasses(init_pose, init_rate, &masses);
}

pub fn initSpringRig() SpringRig {
    const masses = [_]MassPoint{
        .{ .point = pga.point(-0.52, -0.25, 0.0), .mass = 0.55 },
        .{ .point = pga.point(0.55, -0.22, 0.0), .mass = 1.15 },
        .{ .point = pga.point(0.45, 0.28, 0.0), .mass = 0.75 },
        .{ .point = pga.point(-0.42, 0.26, 0.0), .mass = 0.45 },
    };
    const init_pose = pga.translate(1.18, 0.10, 1.38)
        .mul(pga.exp(pga.e.zx.scale(0.32 * 0.5)))
        .mul(pga.exp(pga.e.yz.scale(-0.24 * 0.5)))
        .mul(pga.exp(pga.e.xy.scale(0.30 * 0.5)));
    const init_rate = pga.e.xy.scale(1.4).add(pga.e.wz.scale(-0.6)).as(pga.Twist);

    return .{
        .body = RigidBody.fromMasses(init_pose, init_rate, &masses),
        .springs = .{
            .{
                .anchor_world = pga.point(0.62, -0.22, 2.58),
                .attach_body = pga.point(-0.56, -0.26, 0.06),
                .stiffness = 38.0,
                .rest_length = 0.96,
            },
            .{
                .anchor_world = pga.point(1.74, -0.18, 2.58),
                .attach_body = pga.point(0.56, -0.26, 0.06),
                .stiffness = 46.0,
                .rest_length = 0.90,
            },
            .{
                .anchor_world = pga.point(1.20, 0.48, 2.58),
                .attach_body = pga.point(0.02, 0.30, 0.06),
                .stiffness = 34.0,
                .rest_length = 1.02,
            },
        },
        .gravity = 6.5,
        .damping = 0.04,
    };
}

// --- Shared CPU + SPIR-V GPU uniform struct & raytracer ---------------------------------

pub const PhysicsUniforms = extern struct {
    width: u32,
    height: u32,
    box_count: u32,
    spring_count: u32,

    eye: pga.Point,
    forward: pga.Point,
    right: pga.Point,
    up: pga.Point,
    light_dir: pga.Point,

    world_from_local: [8]pga.PointMap,
    local_from_world: [8]pga.PointMap,
    colors: [8][4]f32,

    spring_a: [3]pga.Point,
    spring_b: [3]pga.Point,
};

pub fn buildUniformsFromState(width: u32, height: u32, handle: *const RigidBody, rig: *const SpringRig) PhysicsUniforms {
    const cam = ray.buildCameraFrame(pga.point(0.05, -4.35, 1.95), pga.point(0.05, 0.10, 1.25));
    const lraw = pga.direction(0.45, -0.55, 0.85);
    const ldir = lraw.divScalar(lraw.antinorm());

    const h_crossbar = handle.pose.transform(pga.anisotropicScale(0.16, 0.16, 1.28));
    const h_stem = handle.pose.transform(pga.translate(0.18, 0.0, 0.0).transform(pga.anisotropicScale(0.76, 0.15, 0.15)));
    const h_tip = handle.pose.transform(pga.translate(0.56, 0.0, 0.0).transform(pga.anisotropicScale(0.16, 0.22, 0.22)));

    const plat = rig.body.pose.transform(pga.anisotropicScale(1.24, 0.66, 0.12));
    const weight = rig.body.pose.transform(pga.translate(0.42, -0.02, 0.16).transform(pga.anisotropicScale(0.32, 0.42, 0.22)));
    const gantry = pga.translate(1.18, 0.10, 2.64).transform(pga.anisotropicScale(1.48, 0.88, 0.10));
    const floor = pga.translate(0.0, 0.0, -0.05).transform(pga.anisotropicScale(7.5, 5.5, 0.10));

    const maps = [7]pga.PointMap{ h_crossbar, h_stem, h_tip, plat, weight, gantry, floor };
    const cols = [7][4]f32{
        .{ 0.90, 0.30, 0.24, 1.0 },
        .{ 0.20, 0.76, 0.82, 1.0 },
        .{ 0.96, 0.78, 0.22, 1.0 },
        .{ 0.90, 0.62, 0.20, 1.0 },
        .{ 0.30, 0.42, 0.56, 1.0 },
        .{ 0.28, 0.32, 0.38, 1.0 },
        .{ 0.15, 0.17, 0.20, 1.0 },
    };

    var u: PhysicsUniforms = undefined;
    u.width = width;
    u.height = height;
    u.box_count = 7;
    u.spring_count = 3;
    u.eye = cam.eye;
    u.forward = cam.forward;
    u.right = cam.right;
    u.up = cam.up;
    u.light_dir = ldir;

    for (0..8) |i| {
        if (i < 7) {
            u.world_from_local[i] = maps[i];
            u.local_from_world[i] = pga.invertPointMap(maps[i]);
            u.colors[i] = cols[i];
        } else {
            u.world_from_local[i] = pga.id.Point;
            u.local_from_world[i] = pga.id.Point;
            u.colors[i] = .{ 0, 0, 0, 0 };
        }
    }

    for (0..3) |k| {
        u.spring_a[k] = rig.springs[k].anchor_world;
        u.spring_b[k] = rig.body.pose.transform(rig.springs[k].attach_body);
    }
    return u;
}

const PhysHit = struct {
    hit: bool,
    t: f32,
    body: u32,
    point: pga.Point,
    normal: pga.Point,
    albedo: ray.Rgb,
};

inline fn castScene(u: anytype, ray_o: pga.Point, ray_d: pga.Point, skip_body: u32) PhysHit {
    var best = PhysHit{
        .hit = false,
        .t = 1e20,
        .body = 999,
        .point = pga.origin(),
        .normal = pga.direction(0, 0, 1),
        .albedo = .{ .r = 0, .g = 0, .b = 0 },
    };

    const faces = [6]pga.Plane{
        pga.plane(1, 0, 0, -0.5),
        pga.plane(-1, 0, 0, -0.5),
        pga.plane(0, 1, 0, -0.5),
        pga.plane(0, -1, 0, -0.5),
        pga.plane(0, 0, 1, -0.5),
        pga.plane(0, 0, -1, -0.5),
    };

    var bi: u32 = 0;
    while (bi < u.box_count) : (bi += 1) {
        if (bi == skip_body) continue;
        const inv = ray.loadIndexed(pga.PointMap, u, "local_from_world", bi);
        const o_loc = inv.of(ray_o);
        const d_loc = inv.of(ray_d);

        var fi: u32 = 0;
        while (fi < 6) : (fi += 1) {
            const fpl = faces[fi];
            const denom = fpl.vee(d_loc).scalarValue();
            if (@abs(denom) < 1e-6) continue;
            const t = -fpl.vee(o_loc).scalarValue() / denom;
            if (t > 1e-4 and t < best.t) {
                const lhp = o_loc.add(d_loc.scale(t));
                const lx = @abs(pga.e.x.vee(lhp).scalarValue());
                const ly = @abs(pga.e.y.vee(lhp).scalarValue());
                const lz = @abs(pga.e.z.vee(lhp).scalarValue());
                if (lx <= 0.501 and ly <= 0.501 and lz <= 0.501) {
                    best.hit = true;
                    best.t = t;
                    best.body = bi;
                    const wp = ray_o.add(ray_d.scale(t));
                    best.point = wp;
                    const wpl = inv.adjugate().of(fpl);
                    const wn = pga.direction(wpl.data[0], wpl.data[1], wpl.data[2]);
                    best.normal = wn.divScalar(wn.antinorm());

                    var cr = u.colors[bi][0];
                    var cg = u.colors[bi][1];
                    var cb = u.colors[bi][2];
                    if (bi == 6) {
                        const wx = pga.e.x.vee(wp).scalarValue();
                        const wy = pga.e.y.vee(wp).scalarValue();
                        const gx: i32 = @intFromFloat(@floor(wx * 1.6));
                        const gy: i32 = @intFromFloat(@floor(wy * 1.6));
                        const boost: f32 = if (((gx + gy) & 1) == 0) 1.28 else 0.78;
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

    if (skip_body != 100) {
        var si: u32 = 0;
        while (si < u.spring_count) : (si += 1) {
            const pa = ray.loadIndexed(pga.Point, u, "spring_a", si);
            const pb = ray.loadIndexed(pga.Point, u, "spring_b", si);
            const ab = pb.sub(pa);
            const ab_len = ab.antinorm();
            if (ab_len < 1e-4) continue;
            const axis = ab.divScalar(ab_len);

            const oc = ray_o.sub(pa);
            const d_dot_a = ray_d.dot(axis).scalarValue();
            const oc_dot_a = oc.dot(axis).scalarValue();
            const d_perp = ray_d.sub(axis.scale(d_dot_a));
            const oc_perp = oc.sub(axis.scale(oc_dot_a));

            const rad: f32 = 0.026;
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
                        best.body = 100;
                        best.point = hp;
                        const n_raw = hp.sub(pa.add(axis.scale(proj)));
                        const n_len = n_raw.antinorm();
                        best.normal = n_raw.divScalar(if (n_len > 1e-6) n_len else 1.0);
                        const coil = @sin(proj * 48.0);
                        const shade: f32 = if (coil > 0.0) 0.85 else 0.32;
                        best.albedo = .{ .r = 0.35 * shade, .g = 0.92 * shade, .b = 0.78 * shade };
                    }
                }
            }
        }
    }

    return best;
}

inline fn traceSample(u: anytype, eye: pga.Point, forward: pga.Point, right: pga.Point, up: pga.Point, ldir: pga.Point, ndc_x: f32, ndc_y: f32) ray.Rgb {
    const r_raw = forward.add(right.scale(ndc_x * 0.45)).add(up.scale(ndc_y * 0.45));
    const r_dir = r_raw.divScalar(r_raw.antinorm());

    const h = castScene(u, eye, r_dir, 999);
    if (!h.hit) {
        const bg = ray.clamp01(0.5 * (ndc_y + 1.0));
        return .{ .r = 0.05 + 0.05 * bg, .g = 0.06 + 0.06 * bg, .b = 0.09 + 0.08 * bg };
    }

    const view_d = h.normal.dot(r_dir).scalarValue();
    const n = if (view_d > 0.0) h.normal.neg() else h.normal;
    const ndotl = ray.clamp01(n.dot(ldir).scalarValue());
    const hemi = 0.5 + 0.5 * n.dot(pga.direction(0, 0, 1)).scalarValue();

    const sh = castScene(u, h.point, ldir, h.body);
    const vis: f32 = if (sh.hit) 0.30 else 1.0;

    const half_raw = ldir.sub(r_dir);
    const half_d = half_raw.divScalar(half_raw.antinorm());
    const ndoth = ray.clamp01(n.dot(half_d).scalarValue());
    const p4 = ndoth * ndoth * ndoth * ndoth;
    const spec = vis * 0.22 * p4 * p4;

    const lit = 0.25 * hemi + vis * 0.80 * ndotl;
    return .{
        .r = ray.clamp01(h.albedo.r * lit + spec),
        .g = ray.clamp01(h.albedo.g * lit + spec),
        .b = ray.clamp01(h.albedo.b * lit + spec),
    };
}

pub inline fn tracePixel(u: anytype, px: u32, py: u32) u32 {
    const wf: f32 = @floatFromInt(u.width);
    const hf: f32 = @floatFromInt(u.height);
    const aspect = wf / hf;

    const eye = ray.loadField(pga.Point, u, "eye");
    const forward = ray.loadField(pga.Point, u, "forward");
    const right = ray.loadField(pga.Point, u, "right");
    const up = ray.loadField(pga.Point, u, "up");
    const ldir = ray.loadField(pga.Point, u, "light_dir");

    const offsets = [4][2]f32{ .{ 0.25, 0.25 }, .{ 0.75, 0.25 }, .{ 0.25, 0.75 }, .{ 0.75, 0.75 } };
    var ar: f32 = 0.0;
    var ag: f32 = 0.0;
    var ab: f32 = 0.0;
    var si: u32 = 0;
    while (si < 4) : (si += 1) {
        const nx = ((@as(f32, @floatFromInt(px)) + offsets[si][0]) / wf * 2.0 - 1.0) * aspect;
        const ny = 1.0 - (@as(f32, @floatFromInt(py)) + offsets[si][1]) / hf * 2.0;
        const c = traceSample(u, eye, forward, right, up, ldir, nx, ny);
        ar += c.r;
        ag += c.g;
        ab += c.b;
    }
    return ray.packRgba8(@sqrt(ar * 0.25), @sqrt(ag * 0.25), @sqrt(ab * 0.25));
}
