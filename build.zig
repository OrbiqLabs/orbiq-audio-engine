const std = @import("std");

const include_dirs = [_][]const u8{
    "include",
    "src",
};

const cpp_flags = [_][]const u8{
    "-std=c++20",
    "-O3",
    "-Wall",
    "-Wextra",
    "-Werror",
};

const c11_flags = [_][]const u8{
    "-std=c11",
    "-O3",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wpedantic",
};

const core_srcs = [_][]const u8{
    "src/core/sha256.cpp",
    "src/core/crc32.cpp",
    "src/core/json_reader.cpp",
    "src/core/wav_io.cpp",
    "src/core/mmap_file.cpp",
};

fn addIncludeDirs(b: *std.Build, mod: *std.Build.Module) void {
    for (include_dirs) |dir| {
        mod.addIncludePath(b.path(dir));
    }
}

fn makeCppModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    const mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .link_libcpp = true,
    });
    addIncludeDirs(b, mod);
    return mod;
}

fn makeC11Module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    const mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    mod.addIncludePath(b.path("include"));
    return mod;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.option(
        std.builtin.OptimizeMode,
        "optimize",
        "Optimization mode (default: fast)",
    ) orelse .fast;

    // Layer 1A: Core zero-dependency utilities (SHA-256, CRC32, JSON, WAV, mmap)
    const core_mod = makeCppModule(b, target, optimize);
    core_mod.addCSourceFiles(.{ .files = &core_srcs, .flags = &cpp_flags });
    const lib_core = b.addLibrary(.{
        .name = "orbiq_core",
        .linkage = .static,
        .root_module = core_mod,
    });
    b.installArtifact(lib_core);

    // Install public C11 headers
    b.installDirectory(.{
        .source_dir = b.path("include/orbiq"),
        .install_dir = .header,
        .install_subdir = "orbiq",
    });

    // Task 1 tests: `zig build test-core`
    const test_core_step = b.step("test-core", "Build and run Layer 1 core utilities and strict C11 ABI checks");

    const core_test_mod = makeCppModule(b, target, optimize);
    core_test_mod.addCSourceFile(.{ .file = b.path("tests/test_core_utils.cpp"), .flags = &cpp_flags });
    core_test_mod.linkLibrary(lib_core);
    const exe_test_core = b.addExecutable(.{
        .name = "test_core_utils",
        .root_module = core_test_mod,
    });
    const run_test_core = b.addRunArtifact(exe_test_core);
    test_core_step.dependOn(&run_test_core.step);

    const c11_test_mod = makeC11Module(b, target, optimize);
    c11_test_mod.addCSourceFile(.{ .file = b.path("tests/test_c11_abi.c"), .flags = &c11_flags });
    const exe_test_c11 = b.addExecutable(.{
        .name = "test_c11_abi",
        .root_module = c11_test_mod,
    });
    const run_test_c11 = b.addRunArtifact(exe_test_c11);
    test_core_step.dependOn(&run_test_c11.step);
}
