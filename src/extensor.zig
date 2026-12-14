//! Comptime geometric algebra and extensor library for Zig.
//!
//! Every algebra, subspace, orientation (`extrinsic` / `intrinsic`), and arbitrary-arity
//! extensor type (`Out <- (In0, In1, ...)`) is computed entirely at `comptime`.
//! At runtime an extensor is a flat `extern struct` holding `[count]Scalar` with no
//! closures, no indirection, and sparse `inline for` contractions that compile to
//! straight-line scalar or SIMD arithmetic.
//!
//! The same `extensor.zig` code compiles to native CPU instructions (scalar or
//! `@Vector` SIMD) and directly to Vulkan/WebGPU SPIR-V compute shaders via Zig's
//! native SPIR-V backend.

const std = @import("std");
const builtin = @import("builtin");

const is_spirv = builtin.cpu.arch == .spirv32 or builtin.cpu.arch == .spirv64;

pub const Orientation = enum(u1) {
    extrinsic = 0, // +
    intrinsic = 1, // -

    pub inline fn mul(self: Orientation, other: Orientation) Orientation {
        return if (self == other) .extrinsic else .intrinsic;
    }

    pub inline fn flip(self: Orientation) Orientation {
        return if (self == .extrinsic) .intrinsic else .extrinsic;
    }

    pub inline fn sign(self: Orientation) i8 {
        return if (self == .extrinsic) 1 else -1;
    }

    pub fn name(self: Orientation) []const u8 {
        return if (self == .extrinsic) "extrinsic (+)" else "intrinsic (-)";
    }
};

pub const BladeSpec = struct {
    mask: u16 = 0,
    sign: i8 = 0, // 0 marks an unused slot in canonical fixed arrays
};

pub const AlgebraDesc = struct {
    /// Diagonal metric per generator in order bit 0, bit 1, ... each in {-1, 0, +1}.
    metric: []const i8,
    /// Optional canonical blade order & signs (length must equal 1 << metric.len).
    /// When null, canonical increasing-mask order with +1 signs is used.
    default_order: ?[]const BladeSpec = null,
};

fn scalarElemType(comptime Scalar: type) type {
    return switch (@typeInfo(Scalar)) {
        .float => Scalar,
        .vector => |v| v.child,
        else => @compileError("Extensor Scalar must be a float or @Vector of floats, got " ++ @typeName(Scalar)),
    };
}

pub inline fn splatScalar(comptime Scalar: type, val: anytype) Scalar {
    const E = scalarElemType(Scalar);
    const f: E = switch (@typeInfo(@TypeOf(val))) {
        .int, .comptime_int => @floatFromInt(val),
        .float, .comptime_float => @floatCast(val),
        else => @compileError("splatScalar expects numeric literal, int, or float"),
    };
    return switch (@typeInfo(Scalar)) {
        .float => f,
        .vector => @splat(f),
        else => unreachable,
    };
}

pub fn Algebra(comptime desc: AlgebraDesc) type {
    const dim_val: usize = desc.metric.len;
    if (dim_val == 0 or dim_val > 6) {
        @compileError("Algebra dimension must be between 1 and 6");
    }
    const n_blades_val: usize = @as(usize, 1) << @intCast(dim_val);
    const full_mask_val: u16 = @intCast(n_blades_val - 1);

    const neg_mask_val: u16 = blk: {
        var m: u16 = 0;
        for (desc.metric, 0..) |s, i| {
            if (s == -1) m |= (@as(u16, 1) << @intCast(i));
        }
        break :blk m;
    };

    const zero_mask_val: u16 = blk: {
        var m: u16 = 0;
        for (desc.metric, 0..) |s, i| {
            if (s == 0) m |= (@as(u16, 1) << @intCast(i));
        }
        break :blk m;
    };

    const canonical_order: [n_blades_val]BladeSpec = blk: {
        var arr: [n_blades_val]BladeSpec = undefined;
        if (desc.default_order) |custom| {
            if (custom.len != n_blades_val) {
                @compileError("default_order length must equal 2^dim");
            }
            for (custom, 0..) |b, i| arr[i] = b;
        } else {
            for (0..n_blades_val) |i| {
                arr[i] = .{ .mask = @intCast(i), .sign = 1 };
            }
        }
        break :blk arr;
    };

    return struct {
        pub const Alg = @This();
        pub const dim: usize = dim_val;
        pub const n_blades: usize = n_blades_val;
        pub const full_mask: u16 = full_mask_val;
        pub const neg_mask: u16 = neg_mask_val;
        pub const zero_mask: u16 = zero_mask_val;
        pub const max_arity: usize = 4;
        pub const default_order = canonical_order;

        // --- Bitwise Clifford algebra primitives (all comptime-safe) --------------------

        pub fn grade(mask: u16) usize {
            return @popCount(mask);
        }

        pub fn paritySign(count: usize) i8 {
            return if ((count & 1) == 1) -1 else 1;
        }

        pub fn swapSign(left: u16, right: u16) i8 {
            var swaps: usize = 0;
            var shifted: u16 = right;
            var step: usize = 1;
            while (step < dim) : (step += 1) {
                shifted <<= 1;
                swaps += @popCount(left & shifted);
            }
            return paritySign(swaps);
        }

        pub fn reverseSign(mask: u16) i8 {
            const k = grade(mask);
            return paritySign((k * (k -% 1)) / 2);
        }

        pub fn involuteSign(mask: u16) i8 {
            return paritySign(grade(mask));
        }

        pub const BladeProd = struct {
            mask: u16,
            coeff: i8,
        };

        pub fn geometricProduct(left: u16, right: u16) BladeProd {
            const out_mask = left ^ right;
            const doubles = left & right;
            if ((doubles & zero_mask) != 0) return .{ .mask = out_mask, .coeff = 0 };
            const negs = @popCount(doubles & neg_mask);
            const s = swapSign(left, right) * paritySign(negs);
            return .{ .mask = out_mask, .coeff = s };
        }

        pub fn wedgeProduct(left: u16, right: u16) BladeProd {
            if ((left & right) != 0) return .{ .mask = 0, .coeff = 0 };
            return .{ .mask = left | right, .coeff = swapSign(left, right) };
        }

        pub fn volumeComplement(mask: u16) BladeProd {
            const comp = mask ^ full_mask;
            return .{ .mask = comp, .coeff = swapSign(mask, comp) };
        }

        pub fn volumeComplementInverse(mask: u16) BladeProd {
            const comp = mask ^ full_mask;
            return .{ .mask = comp, .coeff = swapSign(comp, mask) };
        }

        pub fn regressiveProduct(left: u16, right: u16) BladeProd {
            const lc = volumeComplement(left);
            const rc = volumeComplement(right);
            if ((lc.mask & rc.mask) != 0) return .{ .mask = 0, .coeff = 0 };
            const sw = swapSign(lc.mask, rc.mask);
            const out = volumeComplementInverse(lc.mask | rc.mask);
            return .{ .mask = out.mask, .coeff = lc.coeff * rc.coeff * sw * out.coeff };
        }

        pub fn innerProduct(left: u16, right: u16) BladeProd {
            const gp = geometricProduct(left, right);
            if (gp.coeff == 0) return gp;
            const gl = grade(left);
            const gr = grade(right);
            const diff = if (gl >= gr) gl - gr else gr - gl;
            if (grade(gp.mask) != diff) return .{ .mask = 0, .coeff = 0 };
            return gp;
        }

        pub fn scalarProduct(left: u16, right: u16) BladeProd {
            if (left != right) return .{ .mask = 0, .coeff = 0 };
            return geometricProduct(left, right);
        }

        pub fn commutatorProduct(left: u16, right: u16) BladeProd {
            const f = geometricProduct(left, right);
            const r = geometricProduct(right, left);
            return .{ .mask = f.mask, .coeff = @divExact(f.coeff - r.coeff, 2) };
        }

        pub fn rightHodge(mask: u16) BladeProd {
            const comp = mask ^ full_mask;
            const orient = swapSign(mask, comp);
            const neg_s = paritySign(@popCount(mask & neg_mask));
            return .{ .mask = comp, .coeff = orient * neg_s };
        }

        pub fn rightHodgeInverse(mask: u16) BladeProd {
            const comp = mask ^ full_mask;
            return .{ .mask = comp, .coeff = rightHodge(comp).coeff };
        }

        // --- Subspace (fixed-size value struct for structural Zig type equality) --------

        pub const Subspace = struct {
            blades: [n_blades]BladeSpec = @splat(.{}),
            len: usize = 0,

            pub fn fromMaskSet(comptime present: [n_blades]bool) Subspace {
                var s: Subspace = .{};
                for (default_order) |b| {
                    if (present[b.mask]) {
                        s.blades[s.len] = b;
                        s.len += 1;
                    }
                }
                return s;
            }

            pub fn fromBlades(comptime slice: []const BladeSpec) Subspace {
                var present: [n_blades]bool = @splat(false);
                for (slice) |b| present[b.mask] = true;
                return fromMaskSet(present);
            }

            pub fn fromGrade(comptime g: usize) Subspace {
                var present: [n_blades]bool = @splat(false);
                for (0..n_blades) |m| {
                    if (grade(@intCast(m)) == g) present[m] = true;
                }
                return fromMaskSet(present);
            }

            pub fn even() Subspace {
                var present: [n_blades]bool = @splat(false);
                for (0..n_blades) |m| {
                    if ((grade(@intCast(m)) & 1) == 0) present[m] = true;
                }
                return fromMaskSet(present);
            }

            pub fn odd() Subspace {
                var present: [n_blades]bool = @splat(false);
                for (0..n_blades) |m| {
                    if ((grade(@intCast(m)) & 1) == 1) present[m] = true;
                }
                return fromMaskSet(present);
            }

            pub fn single(comptime mask: u16) Subspace {
                var present: [n_blades]bool = @splat(false);
                present[mask] = true;
                return fromMaskSet(present);
            }

            pub fn full() Subspace {
                return fromMaskSet(@splat(true));
            }

            pub fn unionWith(self: Subspace, other: Subspace) Subspace {
                @setEvalBranchQuota(100_000);
                var present: [n_blades]bool = @splat(false);
                for (self.blades[0..self.len]) |b| present[b.mask] = true;
                for (other.blades[0..other.len]) |b| present[b.mask] = true;
                return fromMaskSet(present);
            }

            pub fn complementSpace(self: Subspace) Subspace {
                var present: [n_blades]bool = @splat(false);
                for (self.blades[0..self.len]) |b| present[b.mask ^ full_mask] = true;
                return fromMaskSet(present);
            }

            pub fn indexOfMask(self: Subspace, mask: u16) ?usize {
                for (0..self.len) |i| {
                    if (self.blades[i].mask == mask) return i;
                }
                return null;
            }

            pub fn eql(self: Subspace, other: Subspace) bool {
                if (self.len != other.len) return false;
                for (0..self.len) |i| {
                    if (self.blades[i].mask != other.blades[i].mask or
                        self.blades[i].sign != other.blades[i].sign) return false;
                }
                return true;
            }

            pub fn sameSupport(self: Subspace, other: Subspace) bool {
                if (self.len != other.len) return false;
                for (0..self.len) |i| {
                    if (other.indexOfMask(self.blades[i].mask) == null) return false;
                }
                return true;
            }

            pub fn isSubsetOf(self: Subspace, superset: Subspace) bool {
                for (0..self.len) |i| {
                    if (superset.indexOfMask(self.blades[i].mask) == null) return false;
                }
                return true;
            }

            pub fn uniqueGrade(self: Subspace) ?usize {
                if (self.len == 0) return null;
                const g0 = grade(self.blades[0].mask);
                for (1..self.len) |i| {
                    if (grade(self.blades[i].mask) != g0) return null;
                }
                return g0;
            }
        };

        // --- GAType (output axis + up to max_arity input axes, each with Orientation) ---

        pub const Axis = struct {
            space: Subspace = .{},
            orient: Orientation = .extrinsic,

            pub fn eql(self: Axis, other: Axis) bool {
                return self.orient == other.orient and self.space.eql(other.space);
            }

            pub fn flip(self: Axis) Axis {
                return .{ .space = self.space, .orient = self.orient.flip() };
            }

            pub fn dualAxis(self: Axis) Axis {
                return .{ .space = self.space.complementSpace(), .orient = self.orient.flip() };
            }
        };

        pub const GAType = struct {
            out: Axis = .{},
            inputs: [max_arity]Axis = @splat(.{}),
            arity: usize = 0,

            pub fn nullary(space: Subspace, orient: Orientation) GAType {
                return .{ .out = .{ .space = space, .orient = orient }, .arity = 0 };
            }

            pub fn map(out_t: GAType, in_t: GAType) GAType {
                if (out_t.arity != 0 or in_t.arity != 0) @compileError("map() expects nullary GATypes");
                var t: GAType = .{ .out = out_t.out, .arity = 1 };
                t.inputs[0] = in_t.out;
                return t;
            }

            pub fn form(out_t: GAType, in0: GAType, in1: GAType) GAType {
                if (out_t.arity != 0 or in0.arity != 0 or in1.arity != 0) {
                    @compileError("form() expects nullary GATypes");
                }
                var t: GAType = .{ .out = out_t.out, .arity = 2 };
                t.inputs[0] = in0.out;
                t.inputs[1] = in1.out;
                return t;
            }

            pub fn withInputs(out_axis: Axis, ins: []const Axis) GAType {
                if (ins.len > max_arity) @compileError("extensor arity exceeds max_arity");
                var t: GAType = .{ .out = out_axis, .arity = ins.len };
                for (ins, 0..) |a, i| t.inputs[i] = a;
                return t;
            }

            pub fn flippedOrientation(self: GAType) GAType {
                var t = self;
                t.out.orient = t.out.orient.flip();
                return t;
            }

            pub fn dualType(self: GAType) GAType {
                var t = self;
                t.out = t.out.dualAxis();
                return t;
            }

            pub fn inputCount(self: GAType) usize {
                var prod: usize = 1;
                for (0..self.arity) |i| prod *= self.inputs[i].space.len;
                return prod;
            }

            pub fn totalCount(self: GAType) usize {
                return self.out.space.len * self.inputCount();
            }

            pub fn inputStride(self: GAType, axis_idx: usize) usize {
                var prod: usize = 1;
                var i: usize = axis_idx + 1;
                while (i < self.arity) : (i += 1) {
                    prod *= self.inputs[i].space.len;
                }
                return prod;
            }

            pub fn sameInputs(self: GAType, other: GAType) bool {
                if (self.arity != other.arity) return false;
                for (0..self.arity) |i| {
                    if (!self.inputs[i].eql(other.inputs[i])) return false;
                }
                return true;
            }
        };

        // --- Standard named GATypes for any algebra -------------------------------------

        pub const ScalarType = GAType.nullary(Subspace.fromGrade(0), .extrinsic);
        pub const AntiPseudoscalarType = GAType.nullary(Subspace.fromGrade(0), .intrinsic);
        pub const VectorType = GAType.nullary(Subspace.fromGrade(1), .extrinsic);
        pub const BivectorType = GAType.nullary(Subspace.fromGrade(2), .extrinsic);
        pub const AntivectorType = GAType.nullary(Subspace.fromGrade(dim - 1), .intrinsic);
        pub const AntibivectorType = GAType.nullary(Subspace.fromGrade(dim - 2), .intrinsic);
        pub const PseudoscalarType = GAType.nullary(Subspace.fromGrade(dim), .extrinsic);
        pub const AntiscalarType = GAType.nullary(Subspace.fromGrade(dim), .intrinsic);
        pub const EvenType = GAType.nullary(Subspace.even(), .extrinsic);
        pub const OddType = GAType.nullary(Subspace.odd(), .extrinsic);

        pub const BilinearOp = enum {
            mul,
            wedge,
            vee,
            inner,
            scalar_prod,
            dot,
            commutator,
        };

        fn evalBasisOp(comptime op: BilinearOp, a_mask: u16, b_mask: u16) BladeProd {
            return switch (op) {
                .mul => geometricProduct(a_mask, b_mask),
                .wedge => wedgeProduct(a_mask, b_mask),
                .vee => regressiveProduct(a_mask, b_mask),
                .inner => innerProduct(a_mask, b_mask),
                .scalar_prod => scalarProduct(a_mask, b_mask),
                .commutator => commutatorProduct(a_mask, b_mask),
                .dot => unreachable,
            };
        }

        fn dotBasisOp(comptime orient: Orientation, a_mask: u16, b_mask: u16) BladeProd {
            if (orient == .extrinsic) {
                // scalar_part(a * ~b)
                if (a_mask != b_mask) return .{ .mask = 0, .coeff = 0 };
                const gp = geometricProduct(a_mask, b_mask);
                return .{ .mask = 0, .coeff = gp.coeff * reverseSign(b_mask) };
            } else {
                // a.dual().dot(b.dual())
                const da = rightHodge(a_mask);
                const db = rightHodge(b_mask);
                if (da.mask != db.mask) return .{ .mask = 0, .coeff = 0 };
                const gp = geometricProduct(da.mask, db.mask);
                return .{ .mask = 0, .coeff = da.coeff * db.coeff * gp.coeff * reverseSign(db.mask) };
            }
        }

        fn resultOrientation(comptime op: BilinearOp, a: Orientation, b: Orientation) Orientation {
            return switch (op) {
                .mul, .wedge, .inner, .scalar_prod, .commutator => a.mul(b),
                .vee => a.mul(b).flip(),
                .dot => blk: {
                    if (a != b) {
                        @compileError("dot() requires operands of matching orientation (" ++
                            a.name() ++ " vs " ++ b.name() ++ "); pair opposite orientations with vee()");
                    }
                    break :blk .extrinsic;
                },
            };
        }

        fn concatInputs(comptime ta: GAType, comptime tb: GAType) struct { axes: [max_arity]Axis, len: usize } {
            const total = ta.arity + tb.arity;
            if (total > max_arity) @compileError("combined extensor arity exceeds max_arity");
            var axes: [max_arity]Axis = @splat(.{});
            for (0..ta.arity) |i| axes[i] = ta.inputs[i];
            for (0..tb.arity) |i| axes[ta.arity + i] = tb.inputs[i];
            return .{ .axes = axes, .len = total };
        }

        fn bilinearResultType(comptime op: BilinearOp, comptime ta: GAType, comptime tb: GAType) GAType {
            @setEvalBranchQuota(1_000_000);
            const out_orient = resultOrientation(op, ta.out.orient, tb.out.orient);
            var present: [n_blades]bool = @splat(false);
            for (0..ta.out.space.len) |i| {
                for (0..tb.out.space.len) |j| {
                    const am = ta.out.space.blades[i].mask;
                    const bm = tb.out.space.blades[j].mask;
                    const p = if (op == .dot) dotBasisOp(ta.out.orient, am, bm) else evalBasisOp(op, am, bm);
                    if (p.coeff != 0) present[p.mask] = true;
                }
            }
            const out_space = Subspace.fromMaskSet(present);
            const ins = concatInputs(ta, tb);
            return GAType.withInputs(.{ .space = out_space, .orient = out_orient }, ins.axes[0..ins.len]);
        }

        const BilinearTerm = struct {
            out_i: usize,
            a_i: usize,
            b_i: usize,
            coeff: i8,
        };

        fn bilinearTerms(comptime op: BilinearOp, comptime ta: GAType, comptime tb: GAType, comptime tc: GAType) []const BilinearTerm {
            @setEvalBranchQuota(1_000_000);
            const max_terms = ta.out.space.len * tb.out.space.len;
            var buf: [max_terms]BilinearTerm = undefined;
            var count: usize = 0;
            for (0..ta.out.space.len) |i| {
                const ba = ta.out.space.blades[i];
                for (0..tb.out.space.len) |j| {
                    const bb = tb.out.space.blades[j];
                    const p = if (op == .dot) dotBasisOp(ta.out.orient, ba.mask, bb.mask) else evalBasisOp(op, ba.mask, bb.mask);
                    if (p.coeff == 0) continue;
                    const oi = tc.out.space.indexOfMask(p.mask).?;
                    const bo = tc.out.space.blades[oi];
                    const signed = p.coeff * ba.sign * bb.sign * bo.sign;
                    if (signed != 0) {
                        buf[count] = .{ .out_i = oi, .a_i = i, .b_i = j, .coeff = signed };
                        count += 1;
                    }
                }
            }
            const final = buf[0..count].*;
            return &final;
        }

        const SandwichPair = struct {
            vi: usize,
            vk: usize,
        };

        const SandwichTerm = struct {
            out_i: usize,
            pair_i: usize,
            xj: usize,
            coeff: i8, // integer coefficient (doubled when vi != vk for symmetrized triangle)
        };

        fn sandwichPlan(comptime tv: GAType, comptime tx: GAType, comptime reversed: bool) struct {
            result_type: GAType,
            pairs: []const SandwichPair,
            terms: []const SandwichTerm,
        } {
            @setEvalBranchQuota(200_000);
            if (tv.arity != 0) @compileError("sandwich versor must be a nullary multivector");

            // Check uniform parity of the versor (even or odd, never mixed).
            var has_even = false;
            var has_odd = false;
            for (0..tv.out.space.len) |i| {
                if ((grade(tv.out.space.blades[i].mask) & 1) == 0) has_even = true else has_odd = true;
            }
            if (has_even and has_odd) {
                @compileError("sandwich requires a versor of uniform parity (purely even or purely odd)");
            }
            const odd_versor = has_odd;
            const intr_sign: i8 = if (odd_versor and tx.out.orient == .intrinsic) -1 else 1;

            const nv = tv.out.space.len;
            const nx = tx.out.space.len;

            var present: [n_blades]bool = @splat(false);
            var pair_buf: [nv * nv]SandwichPair = undefined;
            var n_pairs: usize = 0;
            var raw_terms: [nv * nv * nx]struct { mask: u16, pair_i: usize, xj: usize, coeff: i8 } = undefined;
            var n_raw: usize = 0;

            for (0..nv) |vi| {
                const bvi = tv.out.space.blades[vi];
                const rev_i: i8 = if (reversed) reverseSign(bvi.mask) else 1;

                for (vi..nv) |vk| {
                    const bvk = tv.out.space.blades[vk];
                    const rev_k: i8 = if (reversed) 1 else reverseSign(bvk.mask);
                    var pair_idx: ?usize = null;

                    for (0..nx) |xj| {
                        const bx = tx.out.space.blades[xj];
                        const inv_x: i8 = if (odd_versor) involuteSign(bx.mask) else 1;
                        const x_factor: i8 = bx.sign * inv_x * intr_sign;

                        // Forward term: v[vi] * x[xj] * ~v[vk]
                        const p1 = geometricProduct(bvi.mask, bx.mask);
                        const p12 = if (p1.coeff != 0) geometricProduct(p1.mask, bvk.mask) else BladeProd{ .mask = 0, .coeff = 0 };
                        const c_fwd: i16 = @as(i16, p1.coeff) * p12.coeff * bvi.sign * rev_i * x_factor * bvk.sign * rev_k;

                        var total_c: i16 = c_fwd;
                        var out_mask: u16 = p12.mask;

                        if (vi != vk) {
                            // Swapped term: v[vk] * x[xj] * ~v[vi]
                            const rev_k_sw: i8 = if (reversed) reverseSign(bvk.mask) else 1;
                            const rev_i_sw: i8 = if (reversed) 1 else reverseSign(bvi.mask);
                            const q1 = geometricProduct(bvk.mask, bx.mask);
                            const q12 = if (q1.coeff != 0) geometricProduct(q1.mask, bvi.mask) else BladeProd{ .mask = 0, .coeff = 0 };
                            const c_sw: i16 = @as(i16, q1.coeff) * q12.coeff * bvk.sign * rev_k_sw * x_factor * bvi.sign * rev_i_sw;
                            if (c_fwd == 0) out_mask = q12.mask;
                            total_c += c_sw;
                        }

                        if (total_c != 0) {
                            if (pair_idx == null) {
                                pair_idx = n_pairs;
                                pair_buf[n_pairs] = .{ .vi = vi, .vk = vk };
                                n_pairs += 1;
                            }
                            present[out_mask] = true;
                            raw_terms[n_raw] = .{
                                .mask = out_mask,
                                .pair_i = pair_idx.?,
                                .xj = xj,
                                .coeff = @intCast(total_c),
                            };
                            n_raw += 1;
                        }
                    }
                }
            }

            const out_space = Subspace.fromMaskSet(present);
            const res_type = GAType.withInputs(.{ .space = out_space, .orient = tx.out.orient }, tx.inputs[0..tx.arity]);

            var final_buf: [n_raw]SandwichTerm = undefined;
            for (0..n_raw) |idx| {
                const rt = raw_terms[idx];
                const oi = out_space.indexOfMask(rt.mask).?;
                const bo = out_space.blades[oi];
                final_buf[idx] = .{
                    .out_i = oi,
                    .pair_i = rt.pair_i,
                    .xj = rt.xj,
                    .coeff = rt.coeff * bo.sign,
                };
            }
            const final_pairs = pair_buf[0..n_pairs].*;
            const final_terms = final_buf;
            return .{ .result_type = res_type, .pairs = &final_pairs, .terms = &final_terms };
        }

        // --- Identity map helper (the Zig equivalent of using GAType `Point`, `Line` as maps) ---

        pub fn identity(comptime Scalar: type, comptime T: GAType) Extensor(Scalar, GAType.map(T, T)) {
            if (T.arity != 0) @compileError("identity() expects a nullary GAType");
            const M = Extensor(Scalar, GAType.map(T, T));
            const n = T.out.space.len;
            var res = M.zero();
            inline for (0..n) |i| {
                res.set(i * n + i, splatScalar(Scalar, 1.0));
            }
            return res;
        }

        // --- Extensor value type --------------------------------------------------------

        pub fn Extensor(comptime Scalar: type, comptime ga_type: GAType) type {
            const count_val = ga_type.totalCount();
            const out_len = ga_type.out.space.len;
            const in_count = ga_type.inputCount();
            const is_vec = (@typeInfo(Scalar) == .vector);
            // Using `[N]Elem` as backing storage for `@Vector(N, Elem)` keeps every Extensor
            // an `extern struct` with guaranteed C-ABI SoA memory layout and zero-cost SIMD loads.
            const Storage = if (is_vec) [@typeInfo(Scalar).vector.len]@typeInfo(Scalar).vector.child else Scalar;

            return extern struct {
                data: [count_val]Storage,

                pub const Self = @This();
                pub const AlgebraType = Alg;
                pub const ScalarType_ = Scalar;
                pub const ga = ga_type;
                pub const count: usize = count_val;
                pub const out_dim: usize = out_len;
                pub const in_dim: usize = in_count;

                pub inline fn get(self: *const Self, idx: usize) Scalar {
                    return if (is_vec) @bitCast(self.data[idx]) else self.data[idx];
                }

                pub inline fn set(self: *Self, idx: usize, val: Scalar) void {
                    self.data[idx] = if (is_vec) @bitCast(val) else val;
                }

                /// Identity map `Self <- Self` (for nullary multivector types, e.g. `pga.Point.id()`, `pga.Line.id()`).
                pub inline fn id() Extensor(Scalar, GAType.map(ga_type, ga_type)) {
                    return identity(Scalar, ga_type);
                }

                pub inline fn zero() Self {
                    const z: Storage = if (is_vec) @splat(0.0) else 0.0;
                    return .{ .data = @splat(z) };
                }

                pub inline fn fromArray(vals: [count_val]Scalar) Self {
                    var res: Self = undefined;
                    inline for (0..count_val) |i| res.set(i, vals[i]);
                    return res;
                }

                pub inline fn scalarValue(self: Self) Scalar {
                    comptime {
                        if (ga_type.arity != 0 or ga_type.out.space.len != 1 or ga_type.out.space.blades[0].mask != 0) {
                            @compileError("scalarValue() requires a nullary scalar extensor");
                        }
                    }
                    return self.get(0);
                }

                pub inline fn blade(comptime mask: u16, value: Scalar) Self {
                    comptime {
                        if (ga_type.arity != 0) @compileError("blade() requires a nullary extensor type");
                    }
                    var res = zero();
                    const idx = comptime ga_type.out.space.indexOfMask(mask) orelse
                        @compileError("blade mask not present in this subspace");
                    res.set(idx, if (ga_type.out.space.blades[idx].sign > 0) value else -value);
                    return res;
                }

                // --- Linear vector-space operations (compile-time orientation checked) --

                pub inline fn neg(self: Self) Self {
                    var res: Self = undefined;
                    inline for (0..count_val) |i| res.set(i, -self.get(i));
                    return res;
                }

                pub inline fn scale(self: Self, s: Scalar) Self {
                    var res: Self = undefined;
                    inline for (0..count_val) |i| res.set(i, self.get(i) * s);
                    return res;
                }

                pub inline fn divScalar(self: Self, s: Scalar) Self {
                    const inv = splatScalar(Scalar, 1.0) / s;
                    return self.scale(inv);
                }

                fn addSubType(comptime Other: type) type {
                    comptime {
                        if (Other.AlgebraType != Alg) @compileError("cannot add/sub extensors from different algebras");
                        if (Other.ScalarType_ != Scalar) @compileError("scalar type mismatch in add/sub");
                        if (!ga_type.sameInputs(Other.ga)) @compileError("add/sub requires identical input axes and orientations");
                        if (ga_type.out.orient != Other.ga.out.orient) {
                            @compileError("orientation mismatch in add/sub: " ++
                                ga_type.out.orient.name() ++ " vs " ++ Other.ga.out.orient.name());
                        }
                    }
                    const out_space = comptime ga_type.out.space.unionWith(Other.ga.out.space);
                    const res_ga = comptime GAType.withInputs(
                        .{ .space = out_space, .orient = ga_type.out.orient },
                        ga_type.inputs[0..ga_type.arity],
                    );
                    return Extensor(Scalar, res_ga);
                }

                pub fn add(self: Self, other: anytype) addSubType(@TypeOf(other)) {
                    const Other = @TypeOf(other);
                    const Res = addSubType(Other);
                    var res: Res = undefined;
                    comptime var written: [Res.out_dim]bool = @splat(false);
                    inline for (0..ga_type.out.space.len) |i| {
                        const bi = ga_type.out.space.blades[i];
                        const oi = comptime Res.ga.out.space.indexOfMask(bi.mask).?;
                        const s = comptime bi.sign * Res.ga.out.space.blades[oi].sign;
                        inline for (0..in_count) |k| {
                            const v = self.get(i * in_count + k);
                            res.set(oi * in_count + k, if (s > 0) v else -v);
                        }
                        written[oi] = true;
                    }
                    inline for (0..Other.ga.out.space.len) |j| {
                        const bj = Other.ga.out.space.blades[j];
                        const oi = comptime Res.ga.out.space.indexOfMask(bj.mask).?;
                        const s = comptime bj.sign * Res.ga.out.space.blades[oi].sign;
                        inline for (0..in_count) |k| {
                            const v = other.get(j * in_count + k);
                            const dst = oi * in_count + k;
                            if (written[oi]) {
                                res.set(dst, if (s > 0) res.get(dst) + v else res.get(dst) - v);
                            } else {
                                res.set(dst, if (s > 0) v else -v);
                            }
                        }
                        written[oi] = true;
                    }
                    return res;
                }

                pub fn sub(self: Self, other: anytype) addSubType(@TypeOf(other)) {
                    return self.add(other.neg());
                }

                /// Cast/embed into a named Extensor type with matching inputs and orientation
                /// (e.g. widening a 1-blade expression `pga.e.w.dual().as(pga.Point)` to a full 4-float Point).
                pub inline fn as(self: Self, comptime Target: type) Target {
                    comptime {
                        if (Target.AlgebraType != Alg) @compileError("as() algebra mismatch");
                        if (Target.ScalarType_ != Scalar) @compileError("as() scalar type mismatch");
                        if (!ga_type.sameInputs(Target.ga)) @compileError("as() input axes mismatch");
                        if (ga_type.out.orient != Target.ga.out.orient) {
                            @compileError("as() orientation mismatch: " ++
                                ga_type.out.orient.name() ++ " vs " ++ Target.ga.out.orient.name());
                        }
                    }
                    return self.cast(Target.ga.out.space);
                }

                /// Cast/project/embed output support into another Subspace (preserving orientation).
                pub inline fn cast(self: Self, comptime target_space: Subspace) Extensor(Scalar, GAType.withInputs(.{ .space = target_space, .orient = ga_type.out.orient }, ga_type.inputs[0..ga_type.arity])) {
                    const Res = Extensor(Scalar, GAType.withInputs(.{ .space = target_space, .orient = ga_type.out.orient }, ga_type.inputs[0..ga_type.arity]));
                    var res = Res.zero();
                    inline for (0..ga_type.out.space.len) |i| {
                        const bi = ga_type.out.space.blades[i];
                        if (comptime target_space.indexOfMask(bi.mask)) |oi| {
                            const s = comptime bi.sign * target_space.blades[oi].sign;
                            inline for (0..in_count) |k| {
                                const v = self.get(i * in_count + k);
                                res.set(oi * in_count + k, if (s > 0) v else -v);
                            }
                        }
                    }
                    return res;
                }

                // --- Grade involutions and Hodge duals ----------------------------------

                pub inline fn reverse(self: Self) Self {
                    var res: Self = undefined;
                    inline for (0..out_len) |i| {
                        const s = comptime reverseSign(ga_type.out.space.blades[i].mask);
                        inline for (0..in_count) |k| {
                            const v = self.get(i * in_count + k);
                            res.set(i * in_count + k, if (s > 0) v else -v);
                        }
                    }
                    return res;
                }

                pub inline fn involute(self: Self) Self {
                    var res: Self = undefined;
                    inline for (0..out_len) |i| {
                        const s = comptime involuteSign(ga_type.out.space.blades[i].mask);
                        inline for (0..in_count) |k| {
                            const v = self.get(i * in_count + k);
                            res.set(i * in_count + k, if (s > 0) v else -v);
                        }
                    }
                    return res;
                }

                pub inline fn dual(self: Self) Extensor(Scalar, ga_type.dualType()) {
                    const Res = Extensor(Scalar, ga_type.dualType());
                    var res: Res = undefined;
                    inline for (0..out_len) |i| {
                        const bi = ga_type.out.space.blades[i];
                        const h = comptime rightHodge(bi.mask);
                        const oi = comptime Res.ga.out.space.indexOfMask(h.mask).?;
                        const bo = Res.ga.out.space.blades[oi];
                        const s = comptime h.coeff * bi.sign * bo.sign;
                        inline for (0..in_count) |k| {
                            const v = self.get(i * in_count + k);
                            res.set(oi * in_count + k, if (s > 0) v else -v);
                        }
                    }
                    return res;
                }

                pub inline fn dualInverse(self: Self) Extensor(Scalar, ga_type.dualType()) {
                    const Res = Extensor(Scalar, ga_type.dualType());
                    var res: Res = undefined;
                    inline for (0..out_len) |i| {
                        const bi = ga_type.out.space.blades[i];
                        const h = comptime rightHodgeInverse(bi.mask);
                        const oi = comptime Res.ga.out.space.indexOfMask(h.mask).?;
                        const bo = Res.ga.out.space.blades[oi];
                        const s = comptime h.coeff * bi.sign * bo.sign;
                        inline for (0..in_count) |k| {
                            const v = self.get(i * in_count + k);
                            res.set(oi * in_count + k, if (s > 0) v else -v);
                        }
                    }
                    return res;
                }

                // --- Bilinear products (general arity concatenation, zero-overhead) -----

                fn BilinearRes(comptime op: BilinearOp, comptime Other: type) type {
                    comptime {
                        if (Other.AlgebraType != Alg) @compileError("cannot combine extensors from different algebras");
                        if (Other.ScalarType_ != Scalar) @compileError("scalar type mismatch");
                    }
                    return Extensor(Scalar, comptime bilinearResultType(op, ga_type, Other.ga));
                }

                fn applyBilinear(self: Self, comptime op: BilinearOp, other: anytype) BilinearRes(op, @TypeOf(other)) {
                    @setFloatMode(if (is_spirv) .strict else .optimized);
                    const Other = @TypeOf(other);
                    const Res = BilinearRes(op, Other);
                    const terms = comptime bilinearTerms(op, ga_type, Other.ga, Res.ga);
                    const ia_n = in_count;
                    const ib_n = Other.in_dim;
                    const ic_n = ia_n * ib_n;

                    var res: Res = undefined;
                    comptime var initialized: [Res.count]bool = @splat(false);
                    inline for (terms) |t| {
                        inline for (0..ia_n) |ia| {
                            const a_val = self.get(t.a_i * ia_n + ia);
                            inline for (0..ib_n) |ib| {
                                const b_val = other.get(t.b_i * ib_n + ib);
                                const prod = a_val * b_val;
                                const dst = t.out_i * ic_n + ia * ib_n + ib;
                                if (!initialized[dst]) {
                                    if (t.coeff == 1) {
                                        res.set(dst, prod);
                                    } else if (t.coeff == -1) {
                                        res.set(dst, -prod);
                                    } else {
                                        res.set(dst, prod * splatScalar(Scalar, t.coeff));
                                    }
                                    initialized[dst] = true;
                                } else {
                                    if (t.coeff == 1) {
                                        res.set(dst, res.get(dst) + prod);
                                    } else if (t.coeff == -1) {
                                        res.set(dst, res.get(dst) - prod);
                                    } else {
                                        res.set(dst, res.get(dst) + prod * splatScalar(Scalar, t.coeff));
                                    }
                                }
                            }
                        }
                    }
                    inline for (0..Res.count) |i| {
                        if (!initialized[i]) res.set(i, splatScalar(Scalar, 0.0));
                    }
                    return res;
                }

                /// Geometric product.
                pub inline fn mul(self: Self, other: anytype) BilinearRes(.mul, @TypeOf(other)) {
                    return self.applyBilinear(.mul, other);
                }

                /// Exterior (meet) product `∧`.
                pub inline fn wedge(self: Self, other: anytype) BilinearRes(.wedge, @TypeOf(other)) {
                    return self.applyBilinear(.wedge, other);
                }

                /// Regressive (join / pairing) product `∨`.
                pub inline fn vee(self: Self, other: anytype) BilinearRes(.vee, @TypeOf(other)) {
                    return self.applyBilinear(.vee, other);
                }

                /// Interior product.
                pub inline fn inner(self: Self, other: anytype) BilinearRes(.inner, @TypeOf(other)) {
                    return self.applyBilinear(.inner, other);
                }

                /// Scalar part of the geometric product.
                pub inline fn scalarProduct(self: Self, other: anytype) BilinearRes(.scalar_prod, @TypeOf(other)) {
                    return self.applyBilinear(.scalar_prod, other);
                }

                /// Metric inner product on operands of matching orientation.
                pub inline fn dot(self: Self, other: anytype) BilinearRes(.dot, @TypeOf(other)) {
                    return self.applyBilinear(.dot, other);
                }

                /// Antisymmetric commutator product `(a * b - b * a) / 2`.
                pub inline fn commutator(self: Self, other: anytype) BilinearRes(.commutator, @TypeOf(other)) {
                    return self.applyBilinear(.commutator, other);
                }

                // --- Norms & normalization ----------------------------------------------

                /// Reverse norm squared: scalar part of `self * ~self` (weight^2 for PGA points).
                pub inline fn normSq(self: Self) Scalar {
                    comptime {
                        if (ga_type.arity != 0) @compileError("normSq() requires a nullary multivector");
                    }
                    var acc: Scalar = undefined;
                    comptime var any = false;
                    inline for (0..out_len) |i| {
                        const b = ga_type.out.space.blades[i];
                        const gp = comptime geometricProduct(b.mask, b.mask);
                        const s = comptime gp.coeff * reverseSign(b.mask);
                        if (s != 0) {
                            const v = self.get(i);
                            const sq = v * v;
                            if (!any) {
                                acc = if (s == 1) sq else -sq;
                                any = true;
                            } else {
                                acc = if (s == 1) acc + sq else acc - sq;
                            }
                        }
                    }
                    return if (any) acc else splatScalar(Scalar, 0.0);
                }

                pub inline fn norm(self: Self) Scalar {
                    return @sqrt(self.normSq());
                }

                pub inline fn normalized(self: Self) Self {
                    return self.divScalar(self.norm());
                }

                pub inline fn antinormSq(self: Self) Scalar {
                    return self.dot(self).scalarValue();
                }

                pub inline fn antinorm(self: Self) Scalar {
                    return @sqrt(self.antinormSq());
                }

                // --- Versor transform (`v >> x`) and reverseTransform (`v << x`) --------

                fn TransformRes(comptime Passenger: type, comptime reversed: bool) type {
                    comptime {
                        if (Passenger.AlgebraType != Alg) @compileError("transform algebra mismatch");
                        if (Passenger.ScalarType_ != Scalar) @compileError("transform scalar type mismatch");
                    }
                    const plan = comptime sandwichPlan(ga_type, Passenger.ga, reversed);
                    return Extensor(Scalar, plan.result_type);
                }

                fn applyTransform(self: Self, passenger: anytype, comptime reversed: bool) TransformRes(@TypeOf(passenger), reversed) {
                    @setFloatMode(if (is_spirv) .strict else .optimized);
                    const Passenger = @TypeOf(passenger);
                    const plan = comptime sandwichPlan(ga_type, Passenger.ga, reversed);
                    const Res = Extensor(Scalar, plan.result_type);
                    const p_in = Passenger.in_dim;

                    // Precompute each distinct quadratic versor product `v[vi] * v[vk]` once.
                    var vv: [plan.pairs.len]Scalar = undefined;
                    inline for (plan.pairs, 0..) |pair, pi| {
                        vv[pi] = self.get(pair.vi) * self.get(pair.vk);
                    }

                    var res: Res = undefined;
                    if (is_spirv and p_in > 1) {
                        var k: usize = 0;
                        while (k < p_in) : (k += 1) {
                            comptime var init_out: [Res.out_dim]bool = @splat(false);
                            inline for (plan.terms) |t| {
                                const c_vv = switch (t.coeff) {
                                    1 => vv[t.pair_i],
                                    -1 => -vv[t.pair_i],
                                    else => vv[t.pair_i] * splatScalar(Scalar, t.coeff),
                                };
                                const term = c_vv * passenger.get(t.xj * p_in + k);
                                const dst = t.out_i * p_in + k;
                                if (!init_out[t.out_i]) {
                                    res.set(dst, term);
                                    init_out[t.out_i] = true;
                                } else {
                                    res.set(dst, res.get(dst) + term);
                                }
                            }
                            inline for (0..Res.out_dim) |o| {
                                if (!init_out[o]) res.set(o * p_in + k, splatScalar(Scalar, 0.0));
                            }
                        }
                    } else {
                        inline for (0..p_in) |k| {
                            comptime var init_out: [Res.out_dim]bool = @splat(false);
                            inline for (plan.terms) |t| {
                                const c_vv = switch (t.coeff) {
                                    1 => vv[t.pair_i],
                                    -1 => -vv[t.pair_i],
                                    else => vv[t.pair_i] * splatScalar(Scalar, t.coeff),
                                };
                                const term = c_vv * passenger.get(t.xj * p_in + k);
                                const dst = t.out_i * p_in + k;
                                if (!init_out[t.out_i]) {
                                    res.set(dst, term);
                                    init_out[t.out_i] = true;
                                } else {
                                    res.set(dst, res.get(dst) + term);
                                }
                            }
                            inline for (0..Res.out_dim) |o| {
                                if (!init_out[o]) res.set(o * p_in + k, splatScalar(Scalar, 0.0));
                            }
                        }
                    }
                    return res;
                }

                pub inline fn transform(self: Self, passenger: anytype) TransformRes(@TypeOf(passenger), false) {
                    return self.applyTransform(passenger, false);
                }

                pub inline fn reverseTransform(self: Self, passenger: anytype) TransformRes(@TypeOf(passenger), true) {
                    return self.applyTransform(passenger, true);
                }

                /// Promote a versor into an explicit unary linear map `Space <- Space` (`versor.transform(Space.id())`).
                pub inline fn toMap(self: Self, comptime Space: type) TransformRes(Extensor(Scalar, GAType.map(Space.ga, Space.ga)), false) {
                    return self.transform(identity(Scalar, Space.ga));
                }

                // --- Map application & composition: `f.of(x)` ---------------------------

                fn ApplyRes(comptime Arg: type) type {
                    comptime {
                        if (Arg.AlgebraType != Alg) @compileError("of() algebra mismatch");
                        if (Arg.ScalarType_ != Scalar) @compileError("of() scalar type mismatch");
                        if (ga_type.arity == 0) @compileError("cannot call of() on a nullary multivector");
                        const expected = ga_type.inputs[0];
                        if (expected.orient != Arg.ga.out.orient) {
                            @compileError("orientation mismatch in map application: map expects " ++
                                expected.orient.name() ++ " input, got " ++ Arg.ga.out.orient.name());
                        }
                        if (!Arg.ga.out.space.isSubsetOf(expected.space)) {
                            @compileError("subspace mismatch in map application: argument contains blades outside map input domain");
                        }
                    }
                    const new_arity = Arg.ga.arity + (ga_type.arity - 1);
                    if (new_arity > max_arity) @compileError("composed extensor arity exceeds max_arity");
                    var new_ins: [max_arity]Axis = @splat(.{});
                    for (0..Arg.ga.arity) |i| new_ins[i] = Arg.ga.inputs[i];
                    for (1..ga_type.arity) |i| new_ins[Arg.ga.arity + i - 1] = ga_type.inputs[i];
                    return Extensor(Scalar, GAType.withInputs(ga_type.out, new_ins[0..new_arity]));
                }

                inline fn contractColumn(
                    self: *const Self,
                    comptime Arg: type,
                    arg: *const Arg,
                    comptime Res: type,
                    res: *Res,
                    k: usize,
                    r: usize,
                ) void {
                    const arg_in = Arg.in_dim;
                    const rem_in = comptime ga_type.inputStride(0);
                    const res_in = arg_in * rem_in;
                    const expected_space = ga_type.inputs[0].space;

                    inline for (0..out_len) |o| {
                        var acc: Scalar = undefined;
                        if (Arg.out_dim == 0) {
                            acc = splatScalar(Scalar, 0.0);
                        } else {
                            inline for (0..Arg.out_dim) |ax| {
                                const bx = Arg.ga.out.space.blades[ax];
                                const f_in0 = comptime expected_space.indexOfMask(bx.mask).?;
                                const bf = expected_space.blades[f_in0];
                                const sign = comptime bx.sign * bf.sign;
                                const prod = self.get(o * in_count + f_in0 * rem_in + r) * arg.get(ax * arg_in + k);
                                if (ax == 0) {
                                    acc = if (sign > 0) prod else -prod;
                                } else {
                                    if (sign > 0) acc += prod else acc -= prod;
                                }
                            }
                        }
                        res.set(o * res_in + k * rem_in + r, acc);
                    }
                }

                /// Apply this extensor to `arg`, contracting its first input axis against `arg`'s output.
                /// Works identically for map(value) -> value, map(map) -> composed map, and currying multi-input forms.
                pub fn of(self: Self, arg: anytype) ApplyRes(@TypeOf(arg)) {
                    @setFloatMode(if (is_spirv) .strict else .optimized);
                    @setEvalBranchQuota(100_000);
                    const Arg = @TypeOf(arg);
                    const Res = ApplyRes(Arg);
                    const arg_in = Arg.in_dim;
                    const rem_in = comptime ga_type.inputStride(0);

                    var res: Res = undefined;
                    if (is_spirv and (arg_in > 1 or rem_in > 1)) {
                        // Keep SPIR-V modules compact with runtime loops across input columns.
                        var k: usize = 0;
                        while (k < arg_in) : (k += 1) {
                            var r: usize = 0;
                            while (r < rem_in) : (r += 1) {
                                self.contractColumn(Arg, &arg, Res, &res, k, r);
                            }
                        }
                    } else {
                        // Full compile-time unroll on CPU keeps composition in SIMD registers with zero stack spills.
                        inline for (0..arg_in) |k| {
                            inline for (0..rem_in) |r| {
                                self.contractColumn(Arg, &arg, Res, &res, k, r);
                            }
                        }
                    }
                    return res;
                }

                // --- Adjugate (extrinsic-first pullback, 0 runtime FLOPs) ---

                fn AdjugateRes() type {
                    comptime {
                        if (ga_type.arity != 1) @compileError("adjugate() requires a unary map (Out <- In)");
                    }
                    const out_axis = ga_type.inputs[0].dualAxis();
                    const in_axis = ga_type.out.dualAxis();
                    return Extensor(Scalar, GAType.withInputs(out_axis, &.{in_axis}));
                }

                /// Adjugate map `In* <- Out*` satisfying `T.adjugate().of(c).vee(x) == c.vee(T.of(x))` (extrinsic first).
                /// Zero runtime arithmetic: pure comptime-determined signed transpose.
                pub fn adjugate(self: Self) AdjugateRes() {
                    const Res = AdjugateRes();
                    const out_s = ga_type.out.space;
                    const in_s = ga_type.inputs[0].space;
                    const adj_out_s = Res.ga.out.space;
                    const adj_in_s = Res.ga.inputs[0].space;
                    const n_in = in_s.len;
                    const n_adj_in = adj_in_s.len;

                    var res: Res = undefined;
                    inline for (0..adj_in_s.len) |ci| {
                        const bc = adj_in_s.blades[ci];
                        const y_mask = comptime bc.mask ^ full_mask;
                        const yi = comptime out_s.indexOfMask(y_mask).?;
                        const by = out_s.blades[yi];

                        const rhs_raw = comptime if (ga_type.out.orient == .intrinsic)
                            regressiveProduct(bc.mask, by.mask).coeff
                        else
                            regressiveProduct(by.mask, bc.mask).coeff;
                        const rhs_sign = comptime rhs_raw * bc.sign * by.sign;

                        inline for (0..in_s.len) |xi| {
                            const bx = in_s.blades[xi];
                            const u_mask = comptime bx.mask ^ full_mask;
                            const ui = comptime adj_out_s.indexOfMask(u_mask).?;
                            const bu = adj_out_s.blades[ui];

                            const lhs_raw = comptime if (ga_type.inputs[0].orient == .intrinsic)
                                regressiveProduct(bu.mask, bx.mask).coeff
                            else
                                regressiveProduct(bx.mask, bu.mask).coeff;
                            const lhs_sign = comptime lhs_raw * bu.sign * bx.sign;

                            const total_sign = comptime rhs_sign * lhs_sign;
                            const v = self.get(yi * n_in + xi);
                            res.set(ui * n_adj_in + ci, if (total_sign > 0) v else -v);
                        }
                    }
                    return res;
                }

                // --- Outermorphism & Determinant (survives det == 0 collapse) ----------

                fn OutermorphismMeta(comptime Target: GAType) type {
                    comptime {
                        if (ga_type.arity != 1) @compileError("outermorphism() requires a unary map");
                        if (Target.arity != 0) @compileError("outermorphism() target must be a nullary GAType");
                    }
                    const in_g = ga_type.inputs[0].space.uniqueGrade() orelse
                        @compileError("outermorphism() input must be homogeneous grade 1 or n-1");
                    const out_g = ga_type.out.space.uniqueGrade() orelse
                        @compileError("outermorphism() output must be homogeneous grade 1 or n-1");
                    const tgt_g = Target.out.space.uniqueGrade() orelse
                        @compileError("outermorphism() target must be a single homogeneous grade");

                    const use_join_in = (in_g == dim - 1) and !(in_g == 1 and tgt_g > dim - tgt_g);
                    const k_factors: usize = if (use_join_in) dim - tgt_g else tgt_g;
                    if (!use_join_in and in_g != 1) @compileError("outermorphism() input must be grade 1 or n-1");
                    if (out_g != 1 and out_g != dim - 1) @compileError("outermorphism() output must be grade 1 or n-1");

                    const flips_orient = (ga_type.out.orient != ga_type.inputs[0].orient);
                    const use_join_out = if (out_g == in_g)
                        (use_join_in != flips_orient)
                    else
                        (out_g == dim - 1);

                    // Compute exact orientation of k-fold product of input space.
                    const src_orient: Orientation = blk: {
                        var o: Orientation = if (use_join_in) .intrinsic else .extrinsic;
                        for (0..k_factors) |_| {
                            const next = o.mul(ga_type.inputs[0].orient);
                            o = if (use_join_in) next.flip() else next;
                        }
                        break :blk o;
                    };
                    if (src_orient != Target.out.orient) {
                        @compileError("outermorphism() orientation mismatch: " ++
                            "products of input blades are " ++ src_orient.name() ++
                            ", not " ++ Target.out.orient.name());
                    }

                    const img_orient: Orientation = blk: {
                        var o: Orientation = if (use_join_out) .intrinsic else .extrinsic;
                        for (0..k_factors) |_| {
                            const next = o.mul(ga_type.out.orient);
                            o = if (use_join_out) next.flip() else next;
                        }
                        break :blk o;
                    };
                    const img_g: usize = if (use_join_out) dim - k_factors else k_factors;
                    const img_space = Subspace.fromGrade(img_g);
                    const res_ga = GAType.withInputs(
                        .{ .space = img_space, .orient = img_orient },
                        &.{Target.out},
                    );
                    return struct {
                        pub const k = k_factors;
                        pub const join_in = use_join_in;
                        pub const join_out = use_join_out;
                        pub const Result = Extensor(Scalar, res_ga);
                    };
                }

                fn combProduct(comptime use_join: bool, comptime space: Subspace, comptime indices: []const usize) BladeProd {
                    var acc_mask: u16 = if (use_join) full_mask else 0;
                    var acc_sign: i8 = 1;
                    for (indices) |idx| {
                        const b = space.blades[idx];
                        const p = if (use_join) regressiveProduct(acc_mask, b.mask) else wedgeProduct(acc_mask, b.mask);
                        acc_mask = p.mask;
                        acc_sign *= p.coeff * b.sign;
                    }
                    return .{ .mask = acc_mask, .coeff = acc_sign };
                }

                fn genCombinations(comptime n: usize, comptime k: usize) []const [k]usize {
                    @setEvalBranchQuota(100_000);
                    const count_c = comptime blk: {
                        var num: usize = 1;
                        var den: usize = 1;
                        for (0..k) |i| {
                            num *= (n - i);
                            den *= (i + 1);
                        }
                        break :blk num / den;
                    };
                    var out: [count_c][k]usize = undefined;
                    if (k == 0) {
                        out[0] = .{};
                        const res = out;
                        return &res;
                    }
                    var cur: [k]usize = undefined;
                    for (0..k) |i| cur[i] = i;
                    var idx: usize = 0;
                    while (true) {
                        out[idx] = cur;
                        idx += 1;
                        var pos: isize = @intCast(k - 1);
                        while (pos >= 0 and cur[@intCast(pos)] == n - k + @as(usize, @intCast(pos))) {
                            pos -= 1;
                        }
                        if (pos < 0) break;
                        const p: usize = @intCast(pos);
                        cur[p] += 1;
                        for (p + 1..k) |j| cur[j] = cur[j - 1] + 1;
                    }
                    const res = out;
                    return &res;
                }

                fn PermItem(comptime k: usize) type {
                    return struct { perm: [k]usize, sign: i8 };
                }

                fn genPermutations(comptime k: usize) []const PermItem(k) {
                    @setEvalBranchQuota(100_000);
                    const Item = PermItem(k);
                    const fact = comptime blk: {
                        var f: usize = 1;
                        for (1..k + 1) |i| f *= i;
                        break :blk f;
                    };
                    var out: [fact]Item = undefined;
                    if (k == 0) {
                        out[0] = .{ .perm = .{}, .sign = 1 };
                        const res = out;
                        return &res;
                    }
                    // Heap's algorithm at comptime.
                    var a: [k]usize = undefined;
                    for (0..k) |i| a[i] = i;
                    var c: [k]usize = @splat(0);
                    var count_p: usize = 0;
                    var parity: i8 = 1;
                    out[count_p] = .{ .perm = a, .sign = parity };
                    count_p += 1;
                    var i: usize = 0;
                    while (i < k) {
                        if (c[i] < i) {
                            const swap_idx = if ((i & 1) == 0) 0 else c[i];
                            const tmp = a[swap_idx];
                            a[swap_idx] = a[i];
                            a[i] = tmp;
                            parity = -parity;
                            out[count_p] = .{ .perm = a, .sign = parity };
                            count_p += 1;
                            c[i] += 1;
                            i = 0;
                        } else {
                            c[i] = 0;
                            i += 1;
                        }
                    }
                    const res = out;
                    return &res;
                }

                /// Metric-free exterior extension of a vector/antivector map to `TargetType` grade.
                /// Accepts a Zig Extensor type directly (e.g. `map.outermorphism(pga.Surface)`).
                /// Survives singular collapse (`det == 0`) with no matrix inversion.
                pub fn outermorphism(self: Self, comptime TargetType: type) OutermorphismMeta(TargetType.ga).Result {
                    const Target = TargetType.ga;
                    const Meta = OutermorphismMeta(Target);
                    const Res = Meta.Result;
                    const k = Meta.k;
                    const in_s = ga_type.inputs[0].space;
                    const out_s = ga_type.out.space;
                    const tgt_s = Target.out.space;
                    const img_s = Res.ga.out.space;
                    const n_in = in_s.len;
                    const n_out = out_s.len;
                    const n_tgt = tgt_s.len;

                    var res = Res.zero();
                    if (k == 0) {
                        res.set(0, splatScalar(Scalar, 1.0));
                        return res;
                    }

                    const src_combs = comptime genCombinations(n_in, k);
                    const dst_combs = comptime genCombinations(n_out, k);
                    const perms = comptime genPermutations(k);

                    inline for (src_combs) |sc| {
                        const sp = comptime combProduct(Meta.join_in, in_s, &sc);
                        if (sp.coeff == 0) continue;
                        const col = comptime tgt_s.indexOfMask(sp.mask) orelse continue;
                        const bt = tgt_s.blades[col];
                        const col_sign = comptime sp.coeff * bt.sign;

                        inline for (dst_combs) |dc| {
                            const dp = comptime combProduct(Meta.join_out, out_s, &dc);
                            if (dp.coeff == 0) continue;
                            const row = comptime img_s.indexOfMask(dp.mask).?;
                            const bi = img_s.blades[row];
                            const total_sign = comptime col_sign * dp.coeff * bi.sign;

                            // k x k minor det(self[dc, sc])
                            var minor: Scalar = undefined;
                            inline for (perms, 0..) |perm_item, pi| {
                                var term = self.get(dc[0] * n_in + sc[perm_item.perm[0]]);
                                inline for (1..k) |r| {
                                    term *= self.get(dc[r] * n_in + sc[perm_item.perm[r]]);
                                }
                                if (pi == 0) {
                                    minor = if (perm_item.sign > 0) term else -term;
                                } else {
                                    if (perm_item.sign > 0) minor += term else minor -= term;
                                }
                            }

                            const dst = row * n_tgt + col;
                            if (total_sign > 0) {
                                res.set(dst, res.get(dst) + minor);
                            } else {
                                res.set(dst, res.get(dst) - minor);
                            }
                        }
                    }
                    return res;
                }

                /// Determinant of an endomorphism via top exterior power.
                pub inline fn det(self: Self) Scalar {
                    comptime {
                        if (ga_type.arity != 1 or !ga_type.out.eql(ga_type.inputs[0])) {
                            @compileError("det() requires a unary endomorphism");
                        }
                    }
                    const g = comptime ga_type.out.space.uniqueGrade() orelse
                        @compileError("det() requires a grade-1 or grade-(n-1) endomorphism");
                    if (g == dim - 1) {
                        const top_target = comptime GAType.nullary(Subspace.fromGrade(0), .intrinsic);
                        return self.outermorphism(Extensor(Scalar, top_target)).get(0);
                    } else {
                        const top_target = comptime GAType.nullary(Subspace.fromGrade(dim), .extrinsic);
                        return self.outermorphism(Extensor(Scalar, top_target)).get(0);
                    }
                }
            };
        }
    };
}
