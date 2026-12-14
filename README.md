# zga

Geometric algebra and extensors in Zig for real-time graphics and mechanics.

`zga` lets a program express rigid-body dynamics, projections, reflections, and spatial maps in one algebra of points, lines, and planes, then compile the same Zig code to CPU, SIMD, and Vulkan or WebGPU SPIR-V shaders.

<table>
<tr>
  <td width="50%"><a href="examples/splats.zig" title="Ellipsoids, analytical planar shadows, mirror, and tight perspective bounds"><img src="media/splats.gif" alt="Deformed ellipsoids casting analytical perspective shadows across a floor beside a planar mirror, with tight screen bounding boxes" width="100%"></a></td>
  <td width="50%"><a href="examples/unified.zig" title="Unified GPU rigid-body physics and raytracing in one VRAM buffer"><img src="media/unified.gif" alt="A tumbling T-handle and spring-suspended ellipsoid simulated and raytraced on the GPU in front of a planar mirror" width="100%"></a></td>
</tr>
<tr>
  <td width="50%"><a href="examples/portals.zig" title="Linked non-axis-aligned portals, tilted mirror, and adjugate clip planes"><img src="media/portals.gif" alt="Two linked portals and a tilted mirror showing recursive views and a sphere passing through both portals" width="100%"></a></td>
  <td width="50%"><a href="examples/scene.zig" title="Articulated robot arm and sheared crystal with outermorphism surface normals"><img src="media/scene.gif" alt="A five-link articulated robot arm beside a shearing and scaling crystal" width="100%"></a></td>
</tr>
</table>

Every animation above runs from native Zig SPIR-V compute shaders (`examples/shaders/`) with no WGSL or GLSL transpiler.

## One language from physics to rendering

Most engines split geometry across separate representations for physics and rendering: quaternions and center-of-mass inertia tensors on one side, 4×4 matrices, inverse-transpose normal matrices, and ad hoc projection formulas on the other. In `zga`, geometric objects and linear maps over them live in the same algebra, so the state stepped by a physics pass flows directly into shadows, cameras, mirrors, and shaders with no conversion layer.

The snippet below comes from [examples/unified.zig](examples/unified.zig) (top-right animation), where a GPU compute pass steps a spring-suspended ellipsoid on SE(3) and passes its live state straight into a raytracer:

```zig
const ga = @import("zga");
const pga = ga.Pga3d(f32);
const Point = pga.id.Point;
const Twist = pga.id.Twist;

// 1. Physics: assemble 6-DOF spatial inertia from point masses (no cross products or COM shift)
var inertia = pga.InertiaMap.zero();
for (mass_points, masses) |p, m| {
    inertia = inertia.add(p.vee(p.commutator(Twist)).scale(m));
}

// A spring pulling a body attachment point toward an anchor gives both force and torque at once
const spring = pose.transform(attach).vee(anchor).scale(stiffness * stretch / dist);
const gyro = inertia.of(rate).commutator(rate);
const accel = inv_inertia.of(pose.reverseTransform(spring).sub(gyro));
pose = pga.normalizeMotor(pose.mul(pga.exp(rate.scale(-0.5 * dt))));

// 2. Rendering: carry the exact same `pose` motor into shapes, shadows, camera bounds, and mirrors
const world_shape = pga.pushQuadric(pose.transform(scale), pga.unitSphereDual());

// Join the light to the identity map on points and meet with the floor to get a shadow map
const shadow = light.vee(Point).wedge(floor);
const projected_vertex = shadow.of(vertex);

// Push the whole 3D ellipsoid onto its analytical floor shadow and tight screen ellipse (no inverse)
const floor_shadow = shadow.of(world_shape.of(shadow.adjugate()));
const screen_ellipse = camera.of(world_shape.of(camera.adjugate()));
const mirror = mirror_plane.transform(Point);
```

Replacing a specific point with the identity map `Point` in `light.vee(Point).wedge(floor)` turns a single-vertex join-and-meet into a linear map over the whole scene. The same pattern builds spatial inertia (`p.vee(p.commutator(Twist))`), planar reflections (`mirror_plane.transform(Point)`), linked portal warps (`exit.mul(half_turn).mul(entry.reverse()).transform(Point)`), oblique clip-plane pullbacks (`map.adjugate().of(plane)`), and deformed surface normals (`map.outermorphism(pga.Surface)`). Because maps stay inside the algebra, operations such as `camera.of(shadow)` and `shadow.of(world_shape.of(shadow.adjugate()))` remain valid even when projecting onto a floor drops a dimension (`shadow.det() == 0`).

In 3D projective geometric algebra, `.vee()` (`∨`) joins elements (two points into a line, a line and a point into a plane) and pairs complementary ones (such as a plane with a point for signed distance), while `.wedge()` (`∧`) meets elements (intersecting planes and lines). `.mul()` composes reflections and rigid motions, `.transform()` applies a mirror or motion to any element or map, `.of()` applies or composes maps, and `.adjugate()` pulls planes back across a map without inverting it.

`zga` shares its mathematics and conventions with Python [NumGA](https://github.com/EelcoHoogendoorn/numga). For readers new to geometric algebra or extensors, see NumGA's [geometric algebra tutorial](https://github.com/EelcoHoogendoorn/numga/blob/main/docs/tutorial/geometric-algebra/00-introduction.md), [Extensors through multiple lenses](https://github.com/EelcoHoogendoorn/numga/blob/main/articles/multiple_lenses.md), and the [extensor gallery](https://github.com/EelcoHoogendoorn/numga/blob/main/docs/extensors.md).

## Flat layouts, SIMD, and compiled performance

Zig resolves the algebra, orientations, and sparse blade contractions at compile time while scene data stays runtime. At runtime, every extensor is a flat `extern struct` holding an array of scalars or SIMD vectors, with no closures and no heap allocation.

A `pga.PointMap` occupies 64 bytes in the exact row-major layout of `raylib.Matrix`, so `pga.asRaylibMatrixPtr(&shadow)` passes straight to a C renderer with zero copies. The same `extern struct` types share identical byte layouts between host CPU code and `storage_buffer` (`std430`) inputs in SPIR-V shaders. Switching `ga.Pga3d(f32)` to `ga.Pga3d(@Vector(4, f32))` runs identical expressions across 4-wide SIMD lanes.

On ARM64 (`zig build asm -Dtarget=aarch64-linux`), `map.of(pt)` compiles to 11 NEON instructions, `a.of(b)` compiles to 40 NEON instructions with zero stack spills, and `light.vee(Point).wedge(floor)` compiles to 45 instructions with zero stack spills (compared to 40 for a hand-written 4×4 shadow matrix). [bench/shadow_bench.zig](bench/shadow_bench.zig) compares moving-light construction and 65,536-vertex projection against hand-written 4×4 code under identical settings (Zig `0.17.1`, `ReleaseFast`, Intel Xeon 2.00 GHz, median of three runs, maximum entry difference `4.77e-7`):

| Benchmark | `zga` extensor | Hand-written 4×4 | Ratio |
|---|---:|---:|---:|
| Construct shadow map (moving light) | 9.15 ns | 7.84 ns | 1.17× |
| Apply to 65,536 vertices (scalar `f32`) | 1.85 ns/vertex | 1.66 ns/vertex | 1.11× |
| Apply to 65,536 vertices (`@Vector(4, f32)`) | 1.31 ns/vertex | 1.31 ns/vertex | 1.00× |

## Examples

Each example shares one pure-Zig source file between CPU verification and native SPIR-V GPU execution.

| Example | Source | Demonstrated constructions |
|---|---|---|
| Ellipsoids and shadows | [examples/splats.zig](examples/splats.zig) | Dual quadric pushforward through singular shadows (`det == 0`), planar mirror, tight wide-FOV screen bounds |
| Unified GPU physics | [examples/unified.zig](examples/unified.zig) | Two-pass VRAM simulation and raytracing: 6-DOF rigid bodies on SE(3), projected shadows, mirror |
| Linked portals | [examples/portals.zig](examples/portals.zig) | Recursive portal and mirror maps (`Point- <- Point-`), `.adjugate()` oblique clip planes |
| 6-DOF rigid bodies | [examples/physics.zig](examples/physics.zig) | Origin-free `[36]f32` spatial inertia (`Forque- <- Twist+`), Dzhanibekov flip, off-center springs |
| Robot arm and camera | [examples/scene.zig](examples/scene.zig) | Articulated scenegraph, compound two-lens camera, `.outermorphism(pga.Surface)` normals |

## Installation and build

`zga` targets Zig `0.17.1`. To add it to a Zig project:

```sh
zig fetch --save git+https://github.com/EelcoHoogendoorn/zga.git
```

Then wire the `"zga"` module in `build.zig`:

```zig
const zga = b.dependency("zga", .{
    .target = target,
    .optimize = optimize,
});
exe.root_module.addImport("zga", zga.module("zga"));
```

From a local checkout, all verification, assembly, benchmark, and shader build steps run through `zig build`:

```sh
# Run unit tests (algebra, shadow parity, Raylib layout, SIMD, 6-DOF conservation, examples)
zig build test --summary all

# Inspect ReleaseFast assembly (pass -Dtarget=aarch64-linux or -Dtarget=x86_64-linux to cross-inspect)
zig build asm && cat zig-out/asm/asm_check.s

# Run the moving-light shadow construction and vertex projection benchmark
zig build bench

# Compile all six native Zig SPIR-V compute shaders (Zig 0.17.1 only)
zig build spirv --summary all

# Optimize, validate, and strip `Aligned` operands for WebGPU/Naga (requires spirv-tools)
zig build spirv-naga --summary all

# Generate binary uniform frames and run the WebGPU/wgpu parity and GIF runner (requires Python wgpu, numpy, pillow)
zig build gen-data
python examples/run_wgpu.py
```

## Documentation

- [ZGA guide](docs/guide.md): algebras, orientation checks, operations reference, memory layout, and SPIR-V / Naga notes.
- [NumGA](https://github.com/EelcoHoogendoorn/numga): Python reference implementation, [geometric algebra tutorial](https://github.com/EelcoHoogendoorn/numga/blob/main/docs/tutorial/geometric-algebra/00-introduction.md), [Extensors through multiple lenses](https://github.com/EelcoHoogendoorn/numga/blob/main/articles/multiple_lenses.md), and [extensor gallery](https://github.com/EelcoHoogendoorn/numga/blob/main/docs/extensors.md).
