const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Public `zga` package module (library only: `extensor`, `pga3d`, and top-level re-exports).
    const zga_mod = b.addModule("zga", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Shared example logic module (`examples/`), importing `zga` like an external user.
    const examples_mod = b.createModule(.{
        .root_source_file = b.path("examples/examples.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "zga", .module = zga_mod },
        },
    });

    // --- 1. Unit tests (`zig build test`) ------------------------------------------------
    const test_mod = b.createModule(.{
        .root_source_file = b.path("tests/tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "zga", .module = zga_mod },
            .{ .name = "examples", .module = examples_mod },
        },
    });
    const unit_tests = b.addTest(.{ .root_module = test_mod });
    const run_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run comptime extensor, interop, SIMD, and example tests");
    test_step.dependOn(&run_tests.step);

    // --- 2. ReleaseFast assembly inspection (`zig build asm`) ----------------------------
    const zga_fast_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = .ReleaseFast,
    });
    const asm_obj = b.addObject(.{
        .name = "asm_check",
        .root_module = b.createModule(.{
            .root_source_file = b.path("bench/asm_check.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .strip = true,
            .imports = &.{
                .{ .name = "zga", .module = zga_fast_mod },
            },
        }),
    });
    const install_asm = b.addInstallFile(asm_obj.getEmittedAsm(), "asm/asm_check.s");
    const asm_step = b.step("asm", "Emit ReleaseFast assembly comparing extensor and hand-written kernels");
    asm_step.dependOn(&install_asm.step);

    // --- 3. ReleaseFast shadow projection & vertex benchmark (`zig build bench`) ---------
    const bench_exe = b.addExecutable(.{
        .name = "shadow_bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("bench/shadow_bench.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "zga", .module = zga_fast_mod },
            },
        }),
    });
    const run_bench = b.addRunArtifact(bench_exe);
    const bench_step = b.step("bench", "Run ReleaseFast shadow construction and vertex projection benchmark");
    bench_step.dependOn(&run_bench.step);

    // --- 4. Native Zig SPIR-V compute shaders (`zig build spirv` and `zig build spirv-naga`)
    const spirv_target = b.resolveTargetQuery(.{
        .cpu_arch = .spirv32,
        .os_tag = .vulkan,
        .abi = .none,
        .cpu_model = .{ .explicit = &std.Target.spirv.cpu.vulkan_v1_2 },
    });
    const zga_spirv_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = spirv_target,
        .optimize = .ReleaseFast,
    });
    const examples_spirv_mod = b.createModule(.{
        .root_source_file = b.path("examples/examples.zig"),
        .target = spirv_target,
        .optimize = .ReleaseFast,
        .imports = &.{
            .{ .name = "zga", .module = zga_spirv_mod },
        },
    });

    const spirv_step = b.step("spirv", "Compile all native Zig PGA3D shaders to Vulkan SPIR-V");
    const spirv_naga_step = b.step("spirv-naga", "Optimize, validate, and prepare SPIR-V shaders for WebGPU/Naga (requires spirv-tools)");

    const strip_tool = b.addExecutable(.{
        .name = "strip_spirv_align",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/strip_spirv_align.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseFast,
        }),
    });

    const ShaderSpec = struct {
        name: []const u8,
        src: []const u8,
        targeted_opt: bool = false,
    };
    const shaders = [_]ShaderSpec{
        .{ .name = "splats_shader", .src = "examples/shaders/splats.zig" },
        .{ .name = "portals_shader", .src = "examples/shaders/portals.zig" },
        .{ .name = "physics_shader", .src = "examples/shaders/physics.zig" },
        .{ .name = "scene_shader", .src = "examples/shaders/scene.zig" },
        .{ .name = "unified_sim_shader", .src = "examples/shaders/unified_sim.zig", .targeted_opt = true },
        .{ .name = "unified_render_shader", .src = "examples/shaders/unified_render.zig", .targeted_opt = true },
    };

    for (shaders) |sh| {
        const exe = b.addExecutable(.{
            .name = sh.name,
            .root_module = b.createModule(.{
                .root_source_file = b.path(sh.src),
                .target = spirv_target,
                .optimize = .ReleaseFast,
                .imports = &.{
                    .{ .name = "zga", .module = zga_spirv_mod },
                    .{ .name = "examples", .module = examples_spirv_mod },
                },
            }),
            .use_llvm = false,
        });
        const inst_raw = b.addInstallArtifact(exe, .{});
        spirv_step.dependOn(&inst_raw.step);

        // Optimize with `spirv-opt`, validate with `spirv-val`, strip `Aligned` for Naga, and re-validate.
        const opt_cmd = b.addSystemCommand(&.{"spirv-opt"});
        if (sh.targeted_opt) {
            opt_cmd.addArgs(&.{
                "--strip-debug",
                "--eliminate-dead-code-aggressive",
                "--convert-local-access-chains",
                "--eliminate-local-single-block",
                "--eliminate-local-single-store",
                "--simplify-instructions",
                "--compact-ids",
            });
        } else {
            opt_cmd.addArg("-O");
        }
        opt_cmd.addArtifactArg(exe);
        opt_cmd.addArg("-o");
        const opt_spv = opt_cmd.addOutputFileArg(b.fmt("{s}.opt.spv", .{sh.name}));

        const val_opt = b.addSystemCommand(&.{ "spirv-val", "--target-env", "vulkan1.2" });
        val_opt.addFileArg(opt_spv);

        const strip_run = b.addRunArtifact(strip_tool);
        strip_run.addFileArg(opt_spv);
        const naga_spv = strip_run.addOutputFileArg(b.fmt("{s}.naga.spv", .{sh.name}));
        strip_run.step.dependOn(&val_opt.step);

        const val_naga = b.addSystemCommand(&.{ "spirv-val", "--target-env", "vulkan1.2" });
        val_naga.addFileArg(naga_spv);

        const inst_opt = b.addInstallBinFile(opt_spv, b.fmt("{s}.opt.spv", .{sh.name}));
        const inst_naga = b.addInstallBinFile(naga_spv, b.fmt("{s}.naga.spv", .{sh.name}));
        inst_opt.step.dependOn(&val_opt.step);
        inst_naga.step.dependOn(&val_naga.step);

        spirv_naga_step.dependOn(&inst_opt.step);
        spirv_naga_step.dependOn(&inst_naga.step);
    }

    // --- 5. Host demo data generator (`zig build` / `zig build gen-data`) ----------------
    const examples_fast_mod = b.createModule(.{
        .root_source_file = b.path("examples/examples.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .imports = &.{
            .{ .name = "zga", .module = zga_fast_mod },
        },
    });
    const host_exe = b.addExecutable(.{
        .name = "zga_demos",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/host.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "zga", .module = zga_fast_mod },
                .{ .name = "examples", .module = examples_fast_mod },
            },
        }),
    });
    b.installArtifact(host_exe);

    const run_host = b.addRunArtifact(host_exe);
    const gen_step = b.step("gen-data", "Generate binary uniform buffers and CPU reference frames for all demos");
    gen_step.dependOn(&run_host.step);
}
