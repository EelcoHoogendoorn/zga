const std = @import("std");
const testing = std.testing;
const ga = @import("zga");
const examples = @import("examples");

const pga = ga.Pga3d(f32);
const pga64 = ga.Pga3d(f64);
const pga4 = ga.Pga3d(@Vector(4, f32));

const scene = examples.scene;
const splats = examples.splats;
const portals = examples.portals;
const physics = examples.physics;
const unified = examples.unified;

fn expectSliceApprox(actual: []const f32, expected: []const f32, tol: f32) !void {
    try testing.expectEqual(expected.len, actual.len);
    for (actual, expected) |a, e| {
        try testing.expectApproxEqAbs(e, a, tol);
    }
}

fn expectSliceApprox64(actual: []const f64, expected: []const f64, tol: f64) !void {
    try testing.expectEqual(expected.len, actual.len);
    for (actual, expected) |a, e| {
        try testing.expectApproxEqAbs(e, a, tol);
    }
}

test "PGA3D point, plane, pairing, and motor exp match Python numga" {
    const p = pga.point(2.0, 3.0, 5.0);
    try expectSliceApprox(&p.data, &.{ 2.0, 3.0, 5.0, 1.0 }, 1e-6);

    // Coordinate planes pair to +1 with point coordinates via the regressive product `.vee()`.
    try testing.expectApproxEqAbs(@as(f32, 2.0), pga.e.x.vee(p).scalarValue(), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 3.0), pga.e.y.vee(p).scalarValue(), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 5.0), pga.e.z.vee(p).scalarValue(), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), pga.e.w.vee(p).scalarValue(), 1e-6);

    // General screw bivector exponential verified against numga to f64 precision.
    const B = pga64.Bivector.fromArray(.{ 0.3, -0.4, 0.5, 0.2, 0.7, -0.6 });
    const M = pga64.exp(B);
    try expectSliceApprox64(&M.data, &.{
        0.7602445970756302,
        0.2756176109596704,
        -0.3674901479462273,
        0.4593626849327841,
        0.2331910750835743,
        0.5771797574252835,
        -0.4688252200685731,
        -0.4777371923300954,
    }, 1e-12);

    // Translation motor moves point (2, 3, 5) by (1, 2, 3) -> (3, 5, 8).
    const t = pga.translate(1.0, 2.0, 3.0);
    const moved = t.transform(p);
    try expectSliceApprox(&moved.data, &.{ 3.0, 5.0, 8.0, 1.0 }, 1e-6);
}

test "moving shadow map matches direct join-and-meet and hand-written projection matrix" {
    const Point = pga.id.Point;
    const light = pga.point(1.5, -2.0, 4.0);
    const floor = pga.plane(0.1, -0.2, 0.97, -0.3);
    const vertex = pga.point(0.5, 1.0, 1.5);

    const shadow = light.vee(Point).wedge(floor);
    const projected = shadow.of(vertex);
    const direct = light.vee(vertex).wedge(floor);

    try expectSliceApprox(&projected.data, &direct.data, 1e-5);
    // Projected point must lie on the floor plane (`floor vee projected == 0`).
    try testing.expectApproxEqAbs(@as(f32, 0.0), floor.vee(projected).scalarValue(), 1e-5);
    // Shadow map drops a dimension so its determinant vanishes.
    try testing.expectApproxEqAbs(@as(f32, 0.0), shadow.det(), 1e-5);

    // Compare against the textbook hand-written planar shadow matrix (up to overall projective sign).
    const dot = light.data[0] * floor.data[0] + light.data[1] * floor.data[1] +
        light.data[2] * floor.data[2] + light.data[3] * floor.data[3];
    const hand = [16]f32{
        light.data[0] * floor.data[0] - dot, light.data[0] * floor.data[1],       light.data[0] * floor.data[2],       light.data[0] * floor.data[3],
        light.data[1] * floor.data[0],       light.data[1] * floor.data[1] - dot, light.data[1] * floor.data[2],       light.data[1] * floor.data[3],
        light.data[2] * floor.data[0],       light.data[2] * floor.data[1],       light.data[2] * floor.data[2] - dot, light.data[2] * floor.data[3],
        light.data[3] * floor.data[0],       light.data[3] * floor.data[1],       light.data[3] * floor.data[2],       light.data[3] * floor.data[3] - dot,
    };
    const sign: f32 = if (shadow.data[0] * hand[0] >= 0.0) 1.0 else -1.0;
    for (0..16) |i| {
        try testing.expectApproxEqAbs(sign * hand[i], shadow.data[i], 1e-5);
    }
}

test "zero-cost RaylibMatrix layout interop" {
    const t = pga.translate(1.0, 2.0, 3.0);
    const s = pga.anisotropicScale(2.0, 3.0, 4.0);
    const k = pga.shearXY(0.5);
    const map: pga.PointMap = t.transform(k.of(s));

    const rl: pga.RaylibMatrix = pga.toRaylibMatrix(map);
    try testing.expectEqual(@as(usize, 64), @sizeOf(pga.PointMap));
    try testing.expectEqual(@as(usize, 64), @sizeOf(pga.RaylibMatrix));

    try testing.expectApproxEqAbs(@as(f32, 2.0), rl.m0, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.5), rl.m4, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), rl.m12, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 3.0), rl.m5, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 2.0), rl.m13, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 4.0), rl.m10, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 3.0), rl.m14, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), rl.m15, 1e-6);

    const back = pga.fromRaylibMatrix(rl);
    const p = pga.point(1.0, 2.0, 3.0);
    const out = back.of(p);
    try expectSliceApprox(&out.data, &.{ 6.0, 8.0, 15.0, 1.0 }, 1e-6);
}

test "outermorphism(Surface) transforms normals through scale, shear, and det == 0 collapse" {
    const s = pga.anisotropicScale(2.0, 3.0, 4.0);
    const p1 = pga.point(1.0, 0.0, 0.0);
    const p2 = pga.point(0.0, 1.0, 0.0);
    const p3 = pga.point(0.0, 0.0, 1.0);
    const face: pga.Surface = p1.vee(p2).vee(p3);

    const direct = s.of(p1).vee(s.of(p2)).vee(s.of(p3));
    const mapped = s.outermorphism(pga.Surface).of(face);
    try expectSliceApprox(&mapped.data, &direct.data, 1e-5);
    try expectSliceApprox(&mapped.data, &.{ 12.0, 8.0, 6.0, -24.0 }, 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 24.0), s.det(), 1e-5);

    const flat = pga.anisotropicScale(2.0, 3.0, 0.0);
    try testing.expectApproxEqAbs(@as(f32, 0.0), flat.det(), 1e-6);
    const flat_face = flat.outermorphism(pga.Surface).of(face);
    const flat_direct = flat.of(p1).vee(flat.of(p2)).vee(flat.of(p3));
    try expectSliceApprox(&flat_face.data, &flat_direct.data, 1e-5);
    try expectSliceApprox(&flat_face.data, &.{ 0.0, 0.0, 6.0, 0.0 }, 1e-5);
}

test "adjugate pullback and algebraic 4x4 inverse" {
    const pose = pga.translate(1.2, -0.7, 0.5).mul(pga.exp(pga.e.xy.scale(0.3))).mul(pga.exp(pga.e.zx.scale(-0.2)));
    const m = pose.transform(pga.shearXY(0.35).of(pga.anisotropicScale(1.5, 0.8, 2.2)));

    const pl = pga.plane(0.3, -1.1, 0.7, 0.4);
    const pt = pga.point(-0.5, 2.0, 1.3);
    const lhs = m.adjugate().of(pl).vee(pt).scalarValue();
    const rhs = pl.vee(m.of(pt)).scalarValue();
    try testing.expectApproxEqAbs(rhs, lhs, 1e-5);

    try expectSliceApprox(&m.adjugate().adjugate().data, &m.data, 1e-6);

    const inv = pga.invertPointMap(m);
    const prod = m.of(inv);
    try expectSliceApprox(&prod.data, &pga.id.Point.data, 1e-5);
    const round_trip = inv.of(m.of(pt));
    try expectSliceApprox(&round_trip.data, &pt.data, 1e-5);
}

test "robot arm and compound two-lens camera match Python numga" {
    const bodies = scene.buildRobotArmMaps(.{ 0.4, -0.3, 0.7, -0.5 });
    try expectSliceApprox(&bodies[2].data, &.{
        0.21118156,  0.09346040,  0.32663056, 0.16331528,
        -0.08928613, 0.22105464, -0.13809719, -0.06904859,
        -0.07092485, 0.0,         1.14640379, 1.17320189,
        0.0,         0.0,         0.0,        1.0,
    }, 1e-4);

    const cam_pose = pga.aimMotor(pga.point(4.0, -3.5, 2.5), pga.point(0.0, 0.0, 1.2));
    const sensor_plane = pga.e.z.neg().add(pga.e.w.scale(1.4)).as(pga.Plane);
    const cam = scene.buildCompoundCamera(cam_pose, 1.2, 0.9, 0.6, sensor_plane);

    const projected = cam.of(bodies[2]).of(pga.origin());
    try expectSliceApprox(&projected.data, &.{ -0.02531991, 0.16493599, 7.44038042, 5.31455744 }, 1e-3);
}

test "4-wide @Vector(4, f32) SIMD batching runs identical extensor code" {
    const xs: @Vector(4, f32) = .{ 1.0, 2.0, -1.0, 0.5 };
    const ys: @Vector(4, f32) = .{ 0.0, 3.0, 4.0, -2.0 };
    const zs: @Vector(4, f32) = .{ 2.0, -1.0, 0.5, 3.0 };
    const angles: @Vector(4, f32) = .{ 0.0, 0.5, 1.0, -0.7 };

    const pts4 = pga4.point(xs, ys, zs);
    const motors4 = pga4.translate(xs, ys, zs).mul(pga4.rotateXY(angles));
    const maps4 = motors4.transform(pga4.id.Point);
    const out4 = maps4.of(pts4);

    for (0..4) |lane| {
        const pt_s = pga.point(xs[lane], ys[lane], zs[lane]);
        const m_s = pga.translate(xs[lane], ys[lane], zs[lane]).mul(pga.rotateXY(angles[lane]));
        const out_s = m_s.transform(pga.id.Point).of(pt_s);
        for (0..4) |c| {
            try testing.expectApproxEqAbs(out_s.data[c], out4.data[c][lane], 1e-5);
        }
    }
}

test "higher-arity extensor: 6-DOF rigid-body inertia map and bilinear kinetic energy" {
    const Twist = pga.id.Twist;
    const corners = [_]pga.Point{
        pga.point(1.0, 0.0, 0.0),
        pga.point(-1.0, 0.0, 0.0),
        pga.point(0.0, 2.0, 0.0),
        pga.point(0.0, -2.0, 0.0),
    };
    var inertia = pga.InertiaMap.zero();
    for (corners) |pt| {
        const vel = pt.commutator(Twist);
        inertia = inertia.add(pt.vee(vel));
    }

    const kinetic: pga.EnergyForm = Twist.vee(inertia.of(Twist));
    const spin_z = pga.e.xy.as(pga.Twist);
    const energy = 0.5 * kinetic.of(spin_z).of(spin_z).scalarValue();
    try testing.expectApproxEqAbs(@as(f32, 5.0), energy, 1e-5);

    const trans_x = pga.e.xw.as(pga.Twist);
    const trans_energy = 0.5 * kinetic.of(trans_x).of(trans_x).scalarValue();
    try testing.expectApproxEqAbs(@as(f32, 2.0), trans_energy, 1e-5);
}

test "splats example: dual quadric pushforward for stretch, mirror, singular shadows, and screen bounds" {
    const Point = pga.id.Point;
    const sphere_dual = pga.unitSphereDual();

    const m = pga.translate(1.0, 0.0, 0.0).transform(pga.anisotropicScale(2.0, 3.0, 4.0));
    const ell = pga.pushQuadric(m, sphere_dual);
    const pl_right = pga.plane(1.0, 0.0, 0.0, -3.0);
    try testing.expectApproxEqAbs(@as(f32, 0.0), pl_right.vee(ell.of(pl_right)).scalarValue(), 1e-5);

    const light = pga.point(0.0, 0.0, 10.0);
    const shadow_map = light.vee(Point).wedge(pga.e.z).as(pga.PointMap);
    try testing.expectApproxEqAbs(@as(f32, 0.0), shadow_map.det(), 1e-6);
    const shadow_ell = pga.pushQuadric(shadow_map, ell);
    const bounds = splats.screenBoundsFromDualQuadric(shadow_ell);
    try testing.expectApproxEqAbs(@as(f32, -1.0430551), bounds[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 3.4240075), bounds[1], 1e-4);

    const floor_conic = splats.dualFloorShadowToPrimal(shadow_ell);
    const inside = pga.point(1.0, 0.0, 0.0);
    const outside = pga.point(4.0, 0.0, 0.0);
    try testing.expect(floor_conic.of(inside).vee(inside).scalarValue() < 0.0);
    try testing.expect(floor_conic.of(outside).vee(outside).scalarValue() > 0.0);

    const u = splats.buildFrameUniforms(480, 360, 0.25);
    const mm = u.mirror_map.of(u.mirror_map);
    try expectSliceApprox(&mm.data, &Point.data, 1e-5);
}

test "portals example: linked portal round-trip, mirror involution, and adjugate plane pullback" {
    const u = portals.buildFrameUniforms(480, 360, 0.25);
    const Point = pga.id.Point;

    const round_trip = u.portals[1].warp.of(u.portals[0].warp);
    try expectSliceApprox(&round_trip.data, &Point.data, 1e-5);

    const mirror_sq = u.portals[2].warp.of(u.portals[2].warp);
    try expectSliceApprox(&mirror_sq.data, &Point.data, 1e-5);

    const clip_world = u.portals[0].plane;
    const local_pt = pga.point(0.2, -0.3, 0.4);
    const via_world = clip_world.vee(u.cube_to_world.of(local_pt)).scalarValue();
    const via_adjugate = u.cube_to_world.adjugate().of(clip_world).vee(local_pt).scalarValue();
    try testing.expectApproxEqAbs(via_world, via_adjugate, 1e-5);
}

test "physics example: 6-DOF Dzhanibekov flip conserves energy and momentum and flips 180 deg" {
    var handle = physics.initDzhanibekovHandle();
    const e0 = handle.kineticEnergy();
    const l0 = handle.worldMomentum();
    const l0_norm = @sqrt(l0.dot(l0).scalarValue());

    const stem_dir = pga.direction(1.0, 0.0, 0.0);
    const init_x = pga.e.x.vee(handle.pose.transform(stem_dir)).scalarValue();
    try testing.expectApproxEqAbs(@as(f32, 1.0), init_x, 1e-5);

    var min_stem_x: f32 = 1.0;
    for (0..400) |_| {
        handle.stepFree(0.01);
        const cur_x = pga.e.x.vee(handle.pose.transform(stem_dir)).scalarValue();
        if (cur_x < min_stem_x) min_stem_x = cur_x;
    }

    try testing.expect(min_stem_x < -0.9);
    const com_final = handle.pose.transform(pga.origin());
    try expectSliceApprox(&com_final.data, &.{ -1.12, 0.15, 1.38, 1.0 }, 1e-4);

    const bad = pga.Motor.fromArray(.{ 2.0, 0.3, -0.5, 0.4, 0.7, -0.2, 0.8, 0.9 });
    const norm_m = pga.normalizeMotor(bad);
    const unit = norm_m.mul(norm_m.reverse());
    try expectSliceApprox(&unit.data, &.{ 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }, 1e-5);

    const e1 = handle.kineticEnergy();
    try testing.expectApproxEqAbs(e0, e1, e0 * 5e-4);

    const l1 = handle.worldMomentum();
    const l_err = @sqrt(l1.sub(l0).dot(l1.sub(l0)).scalarValue()) / l0_norm;
    try testing.expect(l_err < 5e-4);

    var rig = physics.initSpringRig();
    const z0 = rig.body.pose.transform(pga.origin()).data[2];
    for (0..200) |_| rig.step(0.005);
    const z1 = rig.body.pose.transform(pga.origin()).data[2];
    try testing.expect(z1 > 0.2 and z1 < 2.2);
    try testing.expect(@abs(z1 - z0) > 0.02);
}

test "unified example: state steps cleanly and updates shadow conic and screen bounds" {
    var s = unified.initState(480, 360);
    const b0 = s.pend_screen_bounds;
    try testing.expect(b0[0] < b0[1] and b0[2] < b0[3]);
    unified.stepPhysicsFrame(&s);
    const b1 = s.pend_screen_bounds;
    try testing.expect(b1[0] < b1[1] and b1[2] < b1[3]);
    try testing.expect(@abs(b1[0] - b0[0]) + @abs(b1[2] - b0[2]) > 1e-4);
}
