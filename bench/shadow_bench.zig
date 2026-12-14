//! ReleaseFast benchmark comparing `zga` shadow projection (`light.vee(Point).wedge(floor)`)
//! against a hand-written 4x4 planar shadow matrix, measuring map construction with a moving
//! light separately from batch vertex projection (scalar `f32` and 4-wide `@Vector(4, f32)`).

const std = @import("std");
const ga = @import("zga");

const pga = ga.Pga3d(f32);
const pga4 = ga.Pga3d(@Vector(4, f32));

const Mat4 = [16]f32;
const Vec4 = [4]f32;
const Vec4x4 = [4]@Vector(4, f32);

noinline fn buildShadowExtensor(light: pga.Point, floor: pga.Plane) pga.PointMap {
    const Point = pga.id.Point;
    return light.vee(Point).wedge(floor);
}

noinline fn buildShadowHandwritten(light: Vec4, floor: Vec4) Mat4 {
    @setFloatMode(.optimized);
    const lx = light[0];
    const ly = light[1];
    const lz = light[2];
    const lw = light[3];
    const fx = floor[0];
    const fy = floor[1];
    const fz = floor[2];
    const fw = floor[3];
    const dot = lx * fx + ly * fy + lz * fz + lw * fw;
    return .{
        lx * fx - dot, lx * fy,       lx * fz,       lx * fw,
        ly * fx,       ly * fy - dot, ly * fz,       ly * fw,
        lz * fx,       lz * fy,       lz * fz - dot, lz * fw,
        lw * fx,       lw * fy,       lw * fz,       lw * fw - dot,
    };
}

noinline fn projectBatchExtensor(map: pga.PointMap, src: []const pga.Point, dst: []pga.Point) void {
    for (src, dst) |v, *out| {
        out.* = map.of(v);
    }
}

noinline fn projectBatchHandwritten(m: Mat4, src: []const Vec4, dst: []Vec4) void {
    @setFloatMode(.optimized);
    for (src, dst) |v, *out| {
        out.* = .{
            m[0] * v[0] + m[1] * v[1] + m[2] * v[2] + m[3] * v[3],
            m[4] * v[0] + m[5] * v[1] + m[6] * v[2] + m[7] * v[3],
            m[8] * v[0] + m[9] * v[1] + m[10] * v[2] + m[11] * v[3],
            m[12] * v[0] + m[13] * v[1] + m[14] * v[2] + m[15] * v[3],
        };
    }
}

noinline fn projectBatchExtensorSimd4(map: pga4.PointMap, src: []const pga4.Point, dst: []pga4.Point) void {
    for (src, dst) |v, *out| {
        out.* = map.of(v);
    }
}

noinline fn projectBatchHandwrittenSimd4(m: [16]@Vector(4, f32), src: []const Vec4x4, dst: []Vec4x4) void {
    @setFloatMode(.optimized);
    for (src, dst) |v, *out| {
        out.* = .{
            m[0] * v[0] + m[1] * v[1] + m[2] * v[2] + m[3] * v[3],
            m[4] * v[0] + m[5] * v[1] + m[6] * v[2] + m[7] * v[3],
            m[8] * v[0] + m[9] * v[1] + m[10] * v[2] + m[11] * v[3],
            m[12] * v[0] + m[13] * v[1] + m[14] * v[2] + m[15] * v[3],
        };
    }
}

fn splatMap4(m: pga.PointMap) pga4.PointMap {
    var out: pga4.PointMap = undefined;
    inline for (0..16) |i| out.set(i, @splat(m.data[i]));
    return out;
}

fn splatMat4(m: Mat4) [16]@Vector(4, f32) {
    var out: [16]@Vector(4, f32) = undefined;
    inline for (0..16) |i| out[i] = @splat(m[i]);
    return out;
}

fn nowNs(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).nanoseconds;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = init.gpa;

    const floor = pga.plane(0.12, -0.08, 0.99, -0.25);
    const sample_light = pga.point(1.8, -1.2, 4.5);

    // 1. Verify exact numerical agreement (up to overall projective sign).
    const m_ext = buildShadowExtensor(sample_light, floor);
    const m_hand = buildShadowHandwritten(sample_light.data, floor.data);
    // Determine relative sign (+1 or -1) on first non-zero entry so any orientation sign is clear.
    const sign: f32 = if (m_ext.data[0] * m_hand[0] >= 0.0) 1.0 else -1.0;
    var max_diff: f32 = 0.0;
    for (0..16) |i| {
        const d = @abs(m_ext.data[i] - sign * m_hand[i]);
        if (d > max_diff) max_diff = d;
    }

    var stdout_buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    const out = &stdout.interface;

    try out.print("Shadow map parity: sign={d:.0}, max |ext - sign*hand| = {e:.2}\n\n", .{ sign, max_diff });

    // 2. Benchmark moving-light shadow map construction.
    const n_construct: usize = 5_000_000;
    var sink_ext: f32 = 0.0;
    const t0 = nowNs(io);
    for (0..n_construct) |i| {
        const fi: f32 = @floatFromInt(i & 1023);
        const light = pga.point(1.5 + fi * 1e-3, -0.8 + fi * 5e-4, 3.2);
        const m = buildShadowExtensor(light, floor);
        sink_ext += m.data[0] + m.data[15];
    }
    const t1 = nowNs(io);

    var sink_hand: f32 = 0.0;
    const t2 = nowNs(io);
    for (0..n_construct) |i| {
        const fi: f32 = @floatFromInt(i & 1023);
        const light = Vec4{ 1.5 + fi * 1e-3, -0.8 + fi * 5e-4, 3.2, 1.0 };
        const m = buildShadowHandwritten(light, floor.data);
        sink_hand += m[0] + m[15];
    }
    const t3 = nowNs(io);

    const ext_build_ns = @as(f64, @floatFromInt(t1 - t0)) / @as(f64, @floatFromInt(n_construct));
    const hand_build_ns = @as(f64, @floatFromInt(t3 - t2)) / @as(f64, @floatFromInt(n_construct));

    // 3. Benchmark batch vertex projection (scalar f32).
    const n_verts: usize = 65_536;
    const n_iters: usize = 400;
    const src_ext = try alloc.alloc(pga.Point, n_verts);
    defer alloc.free(src_ext);
    const dst_ext = try alloc.alloc(pga.Point, n_verts);
    defer alloc.free(dst_ext);
    const src_hand = try alloc.alloc(Vec4, n_verts);
    defer alloc.free(src_hand);
    const dst_hand = try alloc.alloc(Vec4, n_verts);
    defer alloc.free(dst_hand);

    for (0..n_verts) |i| {
        const f: f32 = @floatFromInt(i);
        const pt = pga.point(@sin(f * 0.01), @cos(f * 0.013), 0.5 + 0.3 * @sin(f * 0.007));
        src_ext[i] = pt;
        src_hand[i] = pt.data;
    }

    // Warm up caches
    projectBatchExtensor(m_ext, src_ext, dst_ext);
    projectBatchHandwritten(m_hand, src_hand, dst_hand);

    const t4 = nowNs(io);
    for (0..n_iters) |_| {
        projectBatchExtensor(m_ext, src_ext, dst_ext);
        std.mem.doNotOptimizeAway(&dst_ext[0]);
    }
    const t5 = nowNs(io);

    const t6 = nowNs(io);
    for (0..n_iters) |_| {
        projectBatchHandwritten(m_hand, src_hand, dst_hand);
        std.mem.doNotOptimizeAway(&dst_hand[0]);
    }
    const t7 = nowNs(io);

    const total_verts = @as(f64, @floatFromInt(n_verts * n_iters));
    const ext_vert_ns = @as(f64, @floatFromInt(t5 - t4)) / total_verts;
    const hand_vert_ns = @as(f64, @floatFromInt(t7 - t6)) / total_verts;

    // 4. Benchmark 4-wide SIMD vertex projection (`@Vector(4, f32)`).
    const n_packs = n_verts / 4;
    const src_ext4 = try alloc.alloc(pga4.Point, n_packs);
    defer alloc.free(src_ext4);
    const dst_ext4 = try alloc.alloc(pga4.Point, n_packs);
    defer alloc.free(dst_ext4);
    const src_hand4 = try alloc.alloc(Vec4x4, n_packs);
    defer alloc.free(src_hand4);
    const dst_hand4 = try alloc.alloc(Vec4x4, n_packs);
    defer alloc.free(dst_hand4);

    for (0..n_packs) |p| {
        var xs: @Vector(4, f32) = undefined;
        var ys: @Vector(4, f32) = undefined;
        var zs: @Vector(4, f32) = undefined;
        inline for (0..4) |lane| {
            const pt = src_ext[p * 4 + lane];
            xs[lane] = pt.data[0];
            ys[lane] = pt.data[1];
            zs[lane] = pt.data[2];
        }
        src_ext4[p] = pga4.point(xs, ys, zs);
        src_hand4[p] = .{ xs, ys, zs, @splat(1.0) };
    }

    const m_ext4 = splatMap4(m_ext);
    const m_hand4 = splatMat4(m_hand);

    projectBatchExtensorSimd4(m_ext4, src_ext4, dst_ext4);
    projectBatchHandwrittenSimd4(m_hand4, src_hand4, dst_hand4);

    const t8 = nowNs(io);
    for (0..n_iters) |_| {
        projectBatchExtensorSimd4(m_ext4, src_ext4, dst_ext4);
        std.mem.doNotOptimizeAway(&dst_ext4[0]);
    }
    const t9 = nowNs(io);

    const t10 = nowNs(io);
    for (0..n_iters) |_| {
        projectBatchHandwrittenSimd4(m_hand4, src_hand4, dst_hand4);
        std.mem.doNotOptimizeAway(&dst_hand4[0]);
    }
    const t11 = nowNs(io);

    const ext_simd_ns = @as(f64, @floatFromInt(t9 - t8)) / total_verts;
    const hand_simd_ns = @as(f64, @floatFromInt(t11 - t10)) / total_verts;

    std.mem.doNotOptimizeAway(sink_ext);
    std.mem.doNotOptimizeAway(sink_hand);

    try out.print("Benchmark                              | zga extensor | hand-written | ratio\n", .{});
    try out.print("---------------------------------------+--------------+--------------+------\n", .{});
    try out.print("Construct shadow map (moving light)    | {d:9.2} ns | {d:9.2} ns | {d:4.2}x\n", .{
        ext_build_ns, hand_build_ns, ext_build_ns / hand_build_ns,
    });
    try out.print("Apply to 65536 vertices (scalar f32)   | {d:9.2} ns | {d:9.2} ns | {d:4.2}x\n", .{
        ext_vert_ns, hand_vert_ns, ext_vert_ns / hand_vert_ns,
    });
    try out.print("Apply to 65536 vertices (SIMD 4xf32)   | {d:9.2} ns | {d:9.2} ns | {d:4.2}x\n", .{
        ext_simd_ns, hand_simd_ns, ext_simd_ns / hand_simd_ns,
    });
    try out.flush();
}
