//! Exported ReleaseFast kernels for comparing `zga` generated machine code against
//! hand-written 4x4 matrix arithmetic (`zig build asm` -> `zig-out/asm/asm_check.s`).

const ga = @import("zga");
const pga = ga.Pga3d(f32);
const pga4 = ga.Pga3d(@Vector(4, f32));

/// Construct a planar shadow projection map from a moving light and arbitrary floor plane
/// using partial application: `light.vee(Point).wedge(floor)`.
export fn shadowMapExtensor(light: *const pga.Point, floor: *const pga.Plane, out: *pga.PointMap) void {
    const Point = pga.id.Point;
    out.* = light.vee(Point).wedge(floor.*);
}

/// Hand-written 4x4 planar shadow projection matrix (`L.dot(F)*I - L * F^T`) matching
/// the exact entries of `light.vee(Point).wedge(floor)`.
export fn shadowMapHandwritten(light: *const [4]f32, floor: *const [4]f32, out: *[16]f32) void {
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
    // Row-major: M[r*4 + c] = L[r]*F[c] - (r == c ? dot : 0)
    out[0] = lx * fx - dot;
    out[1] = lx * fy;
    out[2] = lx * fz;
    out[3] = lx * fw;

    out[4] = ly * fx;
    out[5] = ly * fy - dot;
    out[6] = ly * fz;
    out[7] = ly * fw;

    out[8] = lz * fx;
    out[9] = lz * fy;
    out[10] = lz * fz - dot;
    out[11] = lz * fw;

    out[12] = lw * fx;
    out[13] = lw * fy;
    out[14] = lw * fz;
    out[15] = lw * fw - dot;
}

/// Apply a `PointMap` to one homogeneous point: `map.of(pt)`.
export fn applyPointMap(map: *const pga.PointMap, pt: *const pga.Point, out: *pga.Point) void {
    out.* = map.of(pt.*);
}

/// Hand-written 4x4 row-major matrix-vector multiply.
export fn applyHandwritten(m: *const [16]f32, p: *const [4]f32, out: *[4]f32) void {
    @setFloatMode(.optimized);
    inline for (0..4) |r| {
        out[r] = m[r * 4 + 0] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3] * p[3];
    }
}

/// Apply a 4-wide SIMD `PointMap` to 4 points simultaneously (`@Vector(4, f32)`).
export fn applyPointMapSimd4(map: *const pga4.PointMap, pts: *const pga4.Point, out: *pga4.Point) void {
    out.* = map.of(pts.*);
}

/// Compose two `PointMap`s (`a.of(b)`).
export fn composePointMaps(a: *const pga.PointMap, b: *const pga.PointMap, out: *pga.PointMap) void {
    out.* = a.of(b.*);
}

/// Hand-written 4x4 matrix-matrix multiply.
export fn composeHandwritten(a: *const [16]f32, b: *const [16]f32, out: *[16]f32) void {
    @setFloatMode(.optimized);
    inline for (0..4) |r| {
        inline for (0..4) |c| {
            out[r * 4 + c] = a[r * 4 + 0] * b[0 * 4 + c] +
                a[r * 4 + 1] * b[1 * 4 + c] +
                a[r * 4 + 2] * b[2 * 4 + c] +
                a[r * 4 + 3] * b[3 * 4 + c];
        }
    }
}

/// Apply a rigid PGA3D motor sandwich directly to a point (`m.transform(pt)`).
export fn motorTransformPoint(m: *const pga.Motor, pt: *const pga.Point, out: *pga.Point) void {
    out.* = m.transform(pt.*);
}

/// Zero-copy layout reinterpretation from `PointMap` to `RaylibMatrix`.
export fn bitcastToRaylib(map: *const pga.PointMap, out: *pga.RaylibMatrix) void {
    out.* = pga.toRaylibMatrix(map.*);
}
