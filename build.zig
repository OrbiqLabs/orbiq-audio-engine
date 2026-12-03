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

const format_srcs = [_][]const u8{
    "src/format/omoe_reader.cpp",
    "src/format/torch_zip_reader.cpp",
};

const tokenizer_srcs = [_][]const u8{
    "src/tokenizer/bpe_tokenizer.cpp",
    "src/tokenizer/drama3_prompt.cpp",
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

    // Layer 1B: Weight container readers (`.omoe` v1 + `codec.pth` ZIP_STORED)
    const format_mod = makeCppModule(b, target, optimize);
    format_mod.addCSourceFiles(.{ .files = &format_srcs, .flags = &cpp_flags });
    format_mod.linkLibrary(lib_core);
    const lib_format = b.addLibrary(.{
        .name = "orbiq_format",
        .linkage = .static,
        .root_module = format_mod,
    });
    b.installArtifact(lib_format);

    // Layer 1C: Byte-Level BPE Tokenizer & Drama-3 Prompt Builder
    const tok_mod = makeCppModule(b, target, optimize);
    tok_mod.addCSourceFiles(.{ .files = &tokenizer_srcs, .flags = &cpp_flags });
    tok_mod.linkLibrary(lib_core);
    const lib_tokenizer = b.addLibrary(.{
        .name = "orbiq_tokenizer",
        .linkage = .static,
        .root_module = tok_mod,
    });
    b.installArtifact(lib_tokenizer);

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

    // Task 2 tests: `zig build test-format` (Gate G1-FORMAT)
    const test_format_step = b.step("test-format", "Build and run G1-FORMAT OmoeReader, TorchZipReader, and BPE tokenizer tests");
    const fmt_test_mod = makeCppModule(b, target, optimize);
    fmt_test_mod.addCSourceFile(.{ .file = b.path("tests/test_format_and_tok.cpp"), .flags = &cpp_flags });
    fmt_test_mod.linkLibrary(lib_tokenizer);
    fmt_test_mod.linkLibrary(lib_format);
    fmt_test_mod.linkLibrary(lib_core);
    const exe_test_fmt = b.addExecutable(.{
        .name = "test_format_and_tok",
        .root_module = fmt_test_mod,
    });
    const run_test_fmt = b.addRunArtifact(exe_test_fmt);
    test_format_step.dependOn(&run_test_fmt.step);
}
