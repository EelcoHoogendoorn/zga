//! 3D Projective Geometric Algebra (`w0 x+ y+ z+`) built on `extensor.zig`.
//!
//! Basis layout matches `numga`'s `PGA3D` so that:
//!   - `Point` (`ywz, wxz, xwy, xyz`) stores homogeneous `(x, y, z, 1)` directly.
//!   - `Plane` (`x, y, z, w`) pairs to `+1` with `Point` via `plane.vee(point)`.
//!   - `PointMap` (`Point- <- Point-`) has the 16-float row-major memory layout of
//!     `raylib.Matrix` (`@bitCast` / `@ptrCast` with zero conversion instructions).
//!
//! Instantiate once per scalar type:
//!   const ga = @import("zga");
//!   const pga = ga.Pga3d(f32);             // CPU scalar or SPIR-V GPU shader
//!   const pga4 = ga.Pga3d(@Vector(4, f32)); // 4-wide SIMD batching, same expressions

const ext = @import("extensor.zig");

pub const Orientation = ext.Orientation;

// Generators: w = bit 0 (0), x = bit 1 (+1), y = bit 2 (+1), z = bit 3 (+1).
pub const PGA3D = ext.Algebra(.{
    .metric = &.{ 0, 1, 1, 1 },
    .default_order = &.{
        .{ .mask = 0b0000, .sign = 1 },  // 1
        .{ .mask = 0b0010, .sign = 1 },  // x
        .{ .mask = 0b0100, .sign = 1 },  // y
        .{ .mask = 0b1000, .sign = 1 },  // z
        .{ .mask = 0b0001, .sign = 1 },  // w
        .{ .mask = 0b1100, .sign = 1 },  // yz
        .{ .mask = 0b1010, .sign = -1 }, // zx = -xz
        .{ .mask = 0b0110, .sign = 1 },  // xy
        .{ .mask = 0b0011, .sign = 1 },  // wx
        .{ .mask = 0b0101, .sign = 1 },  // wy
        .{ .mask = 0b1001, .sign = 1 },  // wz
        .{ .mask = 0b1101, .sign = -1 }, // ywz = -wyz
        .{ .mask = 0b1011, .sign = 1 },  // wxz
        .{ .mask = 0b0111, .sign = -1 }, // xwy = -wxy
        .{ .mask = 0b1110, .sign = 1 },  // xyz
        .{ .mask = 0b1111, .sign = 1 },  // wxyz
    },
});

pub fn Pga3d(comptime S: type) type {
    const is_vec = (@typeInfo(S) == .vector);
    const Elem = if (is_vec) @typeInfo(S).vector.child else S;

    const splat = struct {
        inline fn val(x: anytype) S {
            return ext.splatScalar(S, x);
        }
        inline fn select(cond: anytype, a: S, b: S) S {
            if (is_vec) {
                return @select(Elem, cond, a, b);
            } else {
                return if (cond) a else b;
            }
        }
    };

    return struct {
        pub const Alg = PGA3D;
        pub const ScalarT = S;

        // --- Named GATypes --------------------------------------------------------------
        pub const ScalarGA = Alg.ScalarType;
        pub const PlaneGA = Alg.VectorType;                        // Vector+ (x, y, z, w)
        pub const SurfaceGA = PlaneGA.flippedOrientation();        // Vector- (oriented triangle/face)
        pub const BivectorGA = Alg.BivectorType;                   // Bivector+ (twist / rotation-translation rate)
        pub const LineGA = Alg.AntibivectorType;                   // Antibivector- (Plucker line / forque)
        pub const PointGA = Alg.AntivectorType;                    // Antivector- (x, y, z, 1)
        pub const MotorGA = Alg.EvenType;                          // Even+ (1, yz, zx, xy, wx, wy, wz, wxyz)
        pub const PseudoscalarGA = Alg.PseudoscalarType;           // Pseudoscalar+ (wxyz)
        pub const AntiscalarGA = Alg.AntiscalarType;               // Antiscalar- (wxyz)

        // --- First-class Zig Extensor types ---------------------------------------------
        pub const Scalar = Alg.Extensor(S, ScalarGA);              // [1]S
        pub const Plane = Alg.Extensor(S, PlaneGA);                // [4]S
        pub const Surface = Alg.Extensor(S, SurfaceGA);            // [4]S
        pub const Bivector = Alg.Extensor(S, BivectorGA);          // [6]S
        pub const Line = Alg.Extensor(S, LineGA);                  // [6]S
        pub const Point = Alg.Extensor(S, PointGA);                // [4]S
        pub const Motor = Alg.Extensor(S, MotorGA);                // [8]S
        pub const Twist = Bivector;
        pub const Forque = Line;

        // Linear map types (flat [Out * In]S `extern struct`s — no closures)
        pub const PointMap = Alg.Extensor(S, Alg.GAType.map(PointGA, PointGA));           // [16]S  Point- <- Point-
        pub const PlaneMap = Alg.Extensor(S, Alg.GAType.map(PlaneGA, PlaneGA));           // [16]S  Plane+ <- Plane+
        pub const SurfaceMap = Alg.Extensor(S, Alg.GAType.map(SurfaceGA, SurfaceGA));     // [16]S  Surface- <- Surface-
        pub const Quadric = Alg.Extensor(S, Alg.GAType.map(PlaneGA, PointGA));            // [16]S  Plane+ <- Point-  (primal quadric)
        pub const DualQuadric = Alg.Extensor(S, Alg.GAType.map(PointGA, PlaneGA));        // [16]S  Point- <- Plane+  (dual quadric / splat)
        pub const LineMap = Alg.Extensor(S, Alg.GAType.map(LineGA, LineGA));              // [36]S  Line- <- Line-
        pub const RayMap = Alg.Extensor(S, Alg.GAType.map(LineGA, PointGA));              // [24]S  Line- <- Point-
        pub const InertiaMap = Alg.Extensor(S, Alg.GAType.map(LineGA, BivectorGA));       // [36]S  Forque- <- Twist+
        pub const InverseInertiaMap = Alg.Extensor(S, Alg.GAType.map(BivectorGA, LineGA)); // [36]S  Twist+ <- Forque-
        pub const EnergyForm = Alg.Extensor(S, Alg.GAType.form(ScalarGA, BivectorGA, BivectorGA)); // [36]S

        const Backing = if (is_vec) [@typeInfo(S).vector.len]Elem else S;

        // --- Zero-cost C / Raylib Matrix interop (row-major ABI match) ------------------
        /// Memory layout of C `raylib.Matrix` from `raylib.h`:
        ///   row 0: m0, m4, m8,  m12  (x row, m12 = tx)
        ///   row 1: m1, m5, m9,  m13  (y row, m13 = ty)
        ///   row 2: m2, m6, m10, m14  (z row, m14 = tz)
        ///   row 3: m3, m7, m11, m15  (w row: 0, 0, 0, 1)
        pub const RaylibMatrix = extern struct {
            m0: Backing, m4: Backing, m8: Backing, m12: Backing,
            m1: Backing, m5: Backing, m9: Backing, m13: Backing,
            m2: Backing, m6: Backing, m10: Backing, m14: Backing,
            m3: Backing, m7: Backing, m11: Backing, m15: Backing,
        };

        comptime {
            if (@sizeOf(PointMap) != @sizeOf(RaylibMatrix) or @alignOf(PointMap) != @alignOf(RaylibMatrix)) {
                @compileError("PointMap and RaylibMatrix must have identical ABI size and alignment");
            }
        }

        /// Zero-instruction reinterpretation of a `Point- <- Point-` extensor as `raylib.Matrix`.
        /// For passing by pointer straight to C APIs (e.g. Raylib/OpenGL), use `asRaylibMatrixPtr`.
        pub inline fn toRaylibMatrix(map: PointMap) RaylibMatrix {
            return @as(*const RaylibMatrix, @ptrCast(&map)).*;
        }

        /// Zero-copy pointer view of a `PointMap` as `*const RaylibMatrix` (0 bytes copied, 0 FLOPs).
        pub inline fn asRaylibMatrixPtr(map: *const PointMap) *const RaylibMatrix {
            return @ptrCast(map);
        }

        /// Zero-instruction reinterpretation of a `raylib.Matrix` as a typed `Point- <- Point-` map.
        pub inline fn fromRaylibMatrix(mat: RaylibMatrix) PointMap {
            return @as(*const PointMap, @ptrCast(&mat)).*;
        }

        // --- Identity map constants (`Point- <- Point-`, `Line- <- Line-`, etc.) --------
        /// Comptime identity map values, mirroring `Point`, `Line`, `Plane` in Python `numga`.
        /// Bind locally (`const Point = pga.id.Point;`) or pass inline (`pose.transform(pga.id.Point)`).
        pub const id = struct {
            pub const Point: PointMap = Alg.identity(S, PointGA);
            pub const Plane: PlaneMap = Alg.identity(S, PlaneGA);
            pub const Surface: SurfaceMap = Alg.identity(S, SurfaceGA);
            pub const Line: LineMap = Alg.identity(S, LineGA);
            pub const Twist: Alg.Extensor(S, Alg.GAType.map(BivectorGA, BivectorGA)) = Alg.identity(S, BivectorGA);
        };

        // --- Narrow 1-blade basis constants (size = 1 scalar each) ----------------------
        pub fn Blade(comptime mask: u16) type {
            return Alg.Extensor(S, Alg.GAType.nullary(Alg.Subspace.single(mask), .extrinsic));
        }

        pub const e = struct {
            pub const one = Blade(0b0000).fromArray(.{splat.val(1.0)});
            pub const x = Blade(0b0010).fromArray(.{splat.val(1.0)});
            pub const y = Blade(0b0100).fromArray(.{splat.val(1.0)});
            pub const z = Blade(0b1000).fromArray(.{splat.val(1.0)});
            pub const w = Blade(0b0001).fromArray(.{splat.val(1.0)});

            pub const yz = Blade(0b1100).fromArray(.{splat.val(1.0)});
            pub const zx = Blade(0b1010).fromArray(.{splat.val(1.0)});
            pub const xy = Blade(0b0110).fromArray(.{splat.val(1.0)});

            pub const wx = Blade(0b0011).fromArray(.{splat.val(1.0)});
            pub const wy = Blade(0b0101).fromArray(.{splat.val(1.0)});
            pub const wz = Blade(0b1001).fromArray(.{splat.val(1.0)});

            // Reversed-sign aliases matching numga (`mv.xw == -mv.wx`, etc.)
            pub const xw = Blade(0b0011).fromArray(.{splat.val(-1.0)});
            pub const yw = Blade(0b0101).fromArray(.{splat.val(-1.0)});
            pub const zw = Blade(0b1001).fromArray(.{splat.val(-1.0)});

            pub const wxyz = Blade(0b1111).fromArray(.{splat.val(1.0)});
        };

        // --- Geometric constructors -----------------------------------------------------

        pub inline fn point(px: S, py: S, pz: S) Point {
            return Point.fromArray(.{ px, py, pz, splat.val(1.0) });
        }

        pub inline fn direction(dx: S, dy: S, dz: S) Point {
            return Point.fromArray(.{ dx, dy, dz, splat.val(0.0) });
        }

        pub inline fn plane(a: S, b: S, c: S, d: S) Plane {
            return Plane.fromArray(.{ a, b, c, d });
        }

        pub inline fn origin() Point {
            return point(splat.val(0.0), splat.val(0.0), splat.val(0.0));
        }

        pub inline fn opticalAxis() Line {
            return origin().vee(e.z.dual().as(Point)).normalized();
        }

        /// Closed-form PGA3D bivector exponential `exp(B) -> Motor+`.
        /// Handles pure translation, pure rotation, and general screw motions uniformly
        /// across scalar floats and `@Vector` SIMD lanes.
        pub inline fn exp(biv_any: anytype) Motor {
            const biv = biv_any.as(Bivector);
            const b0 = biv.get(0); // yz
            const b1 = biv.get(1); // zx
            const b2 = biv.get(2); // xy
            const b3 = biv.get(3); // wx
            const b4 = biv.get(4); // wy
            const b5 = biv.get(5); // wz

            const a_sq = b0 * b0 + b1 * b1 + b2 * b2;
            const p = b0 * b3 + b1 * b4 + b2 * b5;
            const eps = splat.val(1e-12);
            const small = a_sq < eps;

            const safe_a_sq = splat.select(small, splat.val(1.0), a_sq);
            const a = @sqrt(safe_a_sq);
            const c_raw = @cos(a);
            const s_raw = @sin(a);
            const sinc_raw = s_raw / a;
            const m_raw = (c_raw - sinc_raw) * p / safe_a_sq;

            // Taylor limits as a -> 0: cos(a) -> 1, sin(a)/a -> 1, (cos(a) - sin(a)/a)/a^2 -> -1/3
            const c = splat.select(small, splat.val(1.0), c_raw);
            const sinc = splat.select(small, splat.val(1.0), sinc_raw);
            const m = splat.select(small, p * splat.val(-1.0 / 3.0), m_raw);

            return Motor.fromArray(.{
                c,
                sinc * b0,
                sinc * b1,
                sinc * b2,
                sinc * b3 + m * b0,
                sinc * b4 + m * b1,
                sinc * b5 + m * b2,
                sinc * p,
            });
        }

        /// Pure translation motor by `(dx, dy, dz)`: `exp((dx*xw + dy*yw + dz*zw) / 2)`.
        pub inline fn translate(dx: S, dy: S, dz: S) Motor {
            const half = splat.val(-0.5); // xw = -wx
            return Motor.fromArray(.{
                splat.val(1.0),
                splat.val(0.0), splat.val(0.0), splat.val(0.0),
                dx * half, dy * half, dz * half,
                splat.val(0.0),
            });
        }

        pub inline fn rotateXY(angle: S) Motor {
            return exp(e.xy.scale(angle * splat.val(0.5)));
        }

        pub inline fn rotateYZ(angle: S) Motor {
            return exp(e.yz.scale(angle * splat.val(0.5)));
        }

        pub inline fn rotateZX(angle: S) Motor {
            return exp(e.zx.scale(angle * splat.val(0.5)));
        }

        /// Normalize a PGA3D motor under its exact Study norm (`M * ~M == 1`),
        /// preserving unit rotation and vanishing pseudoscalar drift.
        pub inline fn normalizeMotor(m: Motor) Motor {
            const d0 = m.get(0);
            const d1 = m.get(1);
            const d2 = m.get(2);
            const d3 = m.get(3);
            const d4 = m.get(4);
            const d5 = m.get(5);
            const d6 = m.get(6);
            const d7 = m.get(7);
            const s_sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            const inv_n = splat.val(1.0) / @sqrt(s_sq);
            // M * ~M = s_sq + 2*(d0*d7 - d1*d4 - d2*d5 - d3*d6)*wxyz; multiplying by wxyz sends
            // (1 -> +wxyz, yz -> -wx, zx -> -wy, xy -> -wz).
            const dual_dot = d0 * d7 - (d1 * d4 + d2 * d5 + d3 * d6);
            const k = -dual_dot * inv_n * inv_n * inv_n;
            return Motor.fromArray(.{
                d0 * inv_n,
                d1 * inv_n,
                d2 * inv_n,
                d3 * inv_n,
                d4 * inv_n - d1 * k,
                d5 * inv_n - d2 * k,
                d6 * inv_n - d3 * k,
                d7 * inv_n + d0 * k,
            });
        }

        /// Principal square root of a unit PGA3D motor: `normalizeMotor(1 + m)`.
        pub inline fn motorSqrt(m: Motor) Motor {
            var sum = m;
            sum.set(0, sum.get(0) + splat.val(1.0));
            return normalizeMotor(sum);
        }

        /// Anisotropic scale map `Point- <- Point-`, built algebraically from coordinate planes.
        pub inline fn anisotropicScale(sx: S, sy: S, sz: S) PointMap {
            const P = id.Point;
            const t_x = e.x.dual().scale(sx).mul(e.x.vee(P));
            const t_y = e.y.dual().scale(sy).mul(e.y.vee(P));
            const t_z = e.z.dual().scale(sz).mul(e.z.vee(P));
            const t_w = e.w.dual().mul(e.w.vee(P));
            return t_x.add(t_y).add(t_z).add(t_w);
        }

        /// Non-rigid shear map `Point- <- Point-` (`x' = x + k * y`):
        /// `Point + k * e.x.dual() * (e.y vee Point)`.
        pub inline fn shearXY(k: S) PointMap {
            const P = id.Point;
            return P.add(e.x.dual().scale(k).mul(e.y.vee(P)));
        }

        /// Thin-lens refraction map `Line- <- Line-`:
        /// `Line - (center vee (Line wedge lens_plane)) / focal_length`.
        pub inline fn thinLens(center: Point, lens_plane: Plane, focal_length: S) LineMap {
            const L = id.Line;
            return L.sub(center.vee(L.wedge(lens_plane)).divScalar(focal_length));
        }

        /// Aim camera motor translating `origin` to `eye` and turning `opticalAxis` onto `eye vee target`.
        pub inline fn aimMotor(eye: Point, target: Point) Motor {
            const unit_eye = eye.normalized();
            const translation = motorSqrt(unit_eye.mul(origin().reverse()).as(Motor));
            const sight_line = unit_eye.vee(target).normalized();
            const shifted_axis = translation.transform(opticalAxis());
            const rot = motorSqrt(sight_line.mul(shifted_axis.reverse()).as(Motor));
            return rot.mul(translation);
        }

        // --- Quadrics & Dual Quadrics (ellipsoids, 3D splats, tangent planes) -----------

        /// Primal unit sphere `x^2 + y^2 + z^2 - w^2 = 0` as a polarity `Plane+ <- Point-`.
        /// Evaluating `Q.of(hit)` yields the tangent plane (surface normal) at `hit`.
        pub inline fn unitSphere() Quadric {
            const P = id.Point;
            const t_x = e.x.mul(e.x.vee(P));
            const t_y = e.y.mul(e.y.vee(P));
            const t_z = e.z.mul(e.z.vee(P));
            const t_w = e.w.neg().mul(e.w.vee(P));
            return t_x.add(t_y).add(t_z).add(t_w);
        }

        /// Dual unit sphere `Point- <- Plane+`: a plane `P` is tangent to the sphere iff `P vee Q*(P) == 0`.
        pub inline fn unitSphereDual() DualQuadric {
            const Pl = id.Plane;
            const t_x = e.x.dual().mul(Pl.vee(e.x.dual()));
            const t_y = e.y.dual().mul(Pl.vee(e.y.dual()));
            const t_z = e.z.dual().mul(Pl.vee(e.z.dual()));
            const t_w = e.w.dual().neg().mul(Pl.vee(e.w.dual()));
            return t_x.add(t_y).add(t_z).add(t_w);
        }

        /// Push a dual quadric (`Point- <- Plane+`) forward through any `Point- <- Point-` map `m`
        /// (rigid pose, stretch, shear, mirror, perspective camera, or singular shadow projection `det == 0`).
        /// Requires no matrix inversion: `m.of(q_dual.of(m.adjugate()))`.
        pub inline fn pushQuadric(m: PointMap, q_dual: DualQuadric) DualQuadric {
            return m.of(q_dual.of(m.adjugate()));
        }

        /// Pull a primal quadric (`Plane+ <- Point-`) back through `inv` (`local <- world`):
        /// `inv.adjugate().of(q.of(inv))`.
        pub inline fn pullQuadric(inv: PointMap, q: Quadric) Quadric {
            return inv.adjugate().of(q.of(inv));
        }

        /// Exact 4x4 projective inverse of any invertible `Point- <- Point-` map via Cramer's rule
        /// in GA: `outermorphism(Surface).adjugate() / det`, conjugated by unit `antipseudoscalar`.
        pub inline fn invertPointMap(m: PointMap) PointMap {
            const det_val = m.det();
            const cofactor_plus = m.outermorphism(Surface).adjugate().divScalar(det_val);
            const ap = Alg.Extensor(S, Alg.AntiPseudoscalarType).fromArray(.{splat.val(1.0)});
            return ap.mul(cofactor_plus.of(ap.mul(id.Point)));
        }

        /// Contained numeric helper: invert a 6x6 `InertiaMap` (`Forque- <- Twist+`) to
        /// `InverseInertiaMap` (`Twist+ <- Forque-`) via Gauss-Jordan elimination with partial pivoting.
        pub fn invertInertia(inertia: InertiaMap) InverseInertiaMap {
            if (is_vec) @compileError("invertInertia expects a scalar float type");
            var aug: [6][12]S = undefined;
            for (0..6) |r| {
                for (0..6) |c| {
                    aug[r][c] = inertia.data[r * 6 + c];
                    aug[r][6 + c] = if (r == c) 1.0 else 0.0;
                }
            }
            for (0..6) |col| {
                var pivot = col;
                var max_val = @abs(aug[col][col]);
                for (col + 1..6) |r| {
                    const v = @abs(aug[r][col]);
                    if (v > max_val) {
                        max_val = v;
                        pivot = r;
                    }
                }
                if (pivot != col) {
                    const tmp = aug[col];
                    aug[col] = aug[pivot];
                    aug[pivot] = tmp;
                }
                const inv_p = 1.0 / aug[col][col];
                for (0..12) |c| aug[col][c] *= inv_p;
                for (0..6) |r| {
                    if (r == col) continue;
                    const f = aug[r][col];
                    for (0..12) |c| aug[r][c] -= f * aug[col][c];
                }
            }
            var out: InverseInertiaMap = undefined;
            for (0..6) |r| {
                for (0..6) |c| out.data[r * 6 + c] = aug[r][6 + c];
            }
            return out;
        }
    };
}
