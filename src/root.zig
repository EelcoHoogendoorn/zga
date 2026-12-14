//! `zga`: Comptime geometric algebra and extensors in Zig.
//!
//! Construct multivectors and linear maps directly from the geometry of a scene,
//! compile the same expressions to scalar CPU code, `@Vector` SIMD code, or native
//! Vulkan/WebGPU SPIR-V shaders, and pass flat 64-byte `PointMap` values straight
//! to existing renderers.
//!
//! Quick start:
//! ```zig
//! const ga = @import("zga");
//! const pga = ga.Pga3d(f32);
//! const Point = pga.id.Point;
//!
//! const shadow = light.vee(Point).wedge(floor);
//! const projected = shadow.of(vertex);
//! ```

pub const extensor = @import("extensor.zig");
pub const pga3d = @import("pga3d.zig");

pub const Orientation = extensor.Orientation;
pub const BladeSpec = extensor.BladeSpec;
pub const AlgebraDesc = extensor.AlgebraDesc;
pub const Algebra = extensor.Algebra;
pub const splatScalar = extensor.splatScalar;

pub const PGA3D = pga3d.PGA3D;
pub const Pga3d = pga3d.Pga3d;
