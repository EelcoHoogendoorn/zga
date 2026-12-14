# ZGA guide

This guide documents the compile-time types, product conventions, memory layout, and SPIR-V shader workflow in `zga`. For a conceptual introduction to extensors shared with the Python implementation, see [Extensors through multiple lenses](https://github.com/EelcoHoogendoorn/numga/blob/main/articles/multiple_lenses.md).

## Algebras and subspaces

`ga.Algebra(desc)` constructs a Clifford algebra at compile time from a diagonal metric with entries in `{-1, 0, +1}` and an optional canonical blade ordering. Each blade is represented by a bitmask over the generators, and every product table is evaluated during compilation.

The built-in 3D projective geometric algebra `ga.Pga3d(Scalar)` uses signature `(w: 0, x: +1, y: +1, z: +1)` and matches the blade ordering of Python `numga`:

| Type | Grade | Orientation | Backing layout | Geometric role |
|---|---|---|---|---|
| `pga.Scalar` | 0 | extrinsic `+` | `[1]S` | Scalar quantity |
| `pga.Plane` | 1 | extrinsic `+` | `[4]S` | Plane `(x, y, z, w)` |
| `pga.Surface` | 1 | intrinsic `-` | `[4]S` | Oriented surface patch or triangle |
| `pga.Bivector`, `pga.Twist` | 2 | extrinsic `+` | `[6]S` | Generator of rotation and translation |
| `pga.Line`, `pga.Forque` | 2 | intrinsic `-` | `[6]S` | Plücker line, ray, or force-torque wrench |
| `pga.Point` | 3 | intrinsic `-` | `[4]S` | Homogeneous point `(x, y, z, w)` or direction `(dx, dy, dz, 0)` |
| `pga.Motor` | even | extrinsic `+` | `[8]S` | Rigid motion on SE(3) |

`Scalar` can be a floating-point type such as `f32` or `f64`, or a SIMD vector type such as `@Vector(4, f32)`. Because every `Extensor` backs `@Vector(N, T)` with `[count][N]T`, SIMD extensors remain `extern struct` values with predictable Structure-of-Arrays layout.

## Orientation checks

Every axis of an extensor carries an orientation, either `.extrinsic` (`+`) or `.intrinsic` (`-`). The compiler enforces orientation rules at compile time:

- Addition and subtraction (`add`, `sub`) require matching input axes and matching output orientation.
- Metric inner products (`dot`) require both operands to share an orientation.
- Join pairings (`vee`) pair opposite orientations to a scalar, such as `plane.vee(point)` for signed distance or `twist.vee(forque)` for mechanical power.
- Map application (`map.of(x)`) checks that `x` matches the map's first input orientation and that its blades lie inside the input domain.

## Operations reference

Zig reserves its infix operators for built-in numeric operations, so geometric operations are methods on `Extensor`. For the mathematical background behind these products, see NumGA's [geometric algebra tutorial](https://github.com/EelcoHoogendoorn/numga/blob/main/docs/tutorial/geometric-algebra/00-introduction.md) and [regressive product article](https://github.com/EelcoHoogendoorn/numga/blob/main/articles/regressive_product.md).

| Operation | Method | Geometric role |
|---|---|---|
| Join / pairing `∨` | `a.vee(b)` | Connects points into lines and planes, or pairs complementary elements (also called the regressive product) |
| Meet `∧` | `a.wedge(b)` | Intersects planes and lines (also called the exterior product) |
| Geometric product | `a.mul(b)` | Composes reflections, rotations, and translations |
| Interior product | `a.inner(b)` | Grade-lowering metric contraction |
| Scalar product | `a.scalarProduct(b)` | Grade-0 part of `a.mul(b)` |
| Metric dot product | `a.dot(b)` | Inner product on matching orientations |
| Commutator | `a.commutator(b)` | `(a * b - b * a) / 2` |
| Versor sandwich | `v.transform(x)`, `v.reverseTransform(x)` | Applies a mirror plane or rigid motion `v * x * ~v` and its inverse `~v * x * v` |
| Map application | `f.of(x)` | Evaluates `f` on an element or composes `f` with another map |
| Adjugate | `f.adjugate()` | Pulls planes or measurements back across `f` without inverting it: `f.adjugate().of(c).vee(x) == c.vee(f.of(x))` |
| Outermorphism | `f.outermorphism(Target)` | Metric-free exterior extension to grade `Target` (defined even when `det == 0`) |
| Determinant | `f.det()` | Scalar volume factor from the top exterior power |

## Constructing maps by partial application

Identity maps on standard subspaces live under `pga.id` (`pga.id.Point`, `pga.id.Plane`, `pga.id.Surface`, `pga.id.Line`, `pga.id.Twist`), and any nullary type also provides `T.id()`. Passing an identity map into a geometric product produces a linear map whose coefficients are computed at compile-time sparsity:

```zig
const ga = @import("zga");
const pga = ga.Pga3d(f32);
const Point = pga.id.Point;
const Twist = pga.id.Twist;

// Planar shadow projection (`Point- <- Point-`, det == 0)
const shadow = light.vee(Point).wedge(floor);

// Planar reflection (`Point- <- Point-`)
const reflect = mirror_plane.transform(Point);

// Spatial rigid-body inertia from a point mass (`Forque- <- Twist+`, [36]f32)
const inertia = point.vee(point.commutator(Twist)).scale(mass);
```

Dual quadrics (`Point- <- Plane+`) transform forward through any `PointMap` by `pga.pushQuadric(map, q_dual)`, which computes `map.of(q_dual.of(map.adjugate()))`. Because this formula uses `.adjugate()` instead of an inverse, it works for rigid motions, non-uniform scales, shears, reflections, perspective cameras, and rank-deficient shadow projections alike.

## Memory layout and C interop

A `pga.PointMap` (`Point- <- Point-`) stores 16 scalars in row-major order, matching the memory layout of C `raylib.Matrix` (`m0, m4, m8, m12, m1, m5, m9, m13, ...`). `pga.asRaylibMatrixPtr(&map)` reinterprets a pointer with zero copies and zero instructions, and `pga.toRaylibMatrix(map)` / `pga.fromRaylibMatrix(mat)` convert values in place.

For GPU shaders, any `extern struct` containing `pga.Point`, `pga.Plane`, `pga.PointMap`, `pga.Quadric`, or `pga.InertiaMap` fields has identical byte layout on the CPU host and in a Vulkan or WebGPU `storage_buffer` (`std430`).

## Native SPIR-V shaders and WebGPU (Naga)

`zig build spirv` compiles the six example compute shaders directly to Vulkan 1.2 SPIR-V (`spirv32-vulkan-none`, `-fno-llvm`) using Zig's self-hosted SPIR-V backend, importing the exact same `src/extensor.zig`, `src/pga3d.zig`, and `examples/*.zig` files used on the CPU.

`zig build spirv-naga` automates the post-processing pipeline for WebGPU's Naga front end:

1. Runs `spirv-opt` (full `-O` on single-pass raytracers, and targeted cleanup passes on the larger unified physics and render shaders to stay well below SPIR-V's ID bound).
2. Validates the optimized binary with `spirv-val --target-env vulkan1.2`.
3. Runs `tools/strip_spirv_align.zig` to strip optional `Aligned` memory-access operands from `OpLoad`, `OpStore`, and `OpCopyMemory` instructions so Naga accepts the binary (native Vulkan drivers accept `.opt.spv` directly).
4. Re-validates the `.naga.spv` output with `spirv-val`.

Inside `src/extensor.zig`, contraction methods (`of`, `applyBilinear`, `applyTransform`) remain normal functions rather than forced `inline fn` so the SPIR-V backend emits shared `OpFunction` definitions instead of duplicating code at every call site, while LLVM still inlines and vectorizes them on CPU targets.
