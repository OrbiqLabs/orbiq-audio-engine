const std = @import("std");

const SanitizeMode = enum {
    none,
    ubsan,
    asan,
};

const include_dirs = [_][]const u8{
    "include",
    "src",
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
    "src/tokenizer/text_chunker.cpp",
};

const cuda_base_srcs = [_][]const u8{
    "src/backend/cuda/cuda_driver.cpp",
    "src/backend/cuda/ptx_registry.cpp",
};

const cuda_codecs_srcs = [_][]const u8{
    "src/backend/cuda/cuda_codec_backend.cpp",
};

const cuda_ops_srcs = [_][]const u8{
    "src/backend/cuda/ops_dispatcher.cpp",
};

const audio_dac_srcs = [_][]const u8{
    "src/audio/dac_decoder.cpp",
    "src/audio/dac_encoder.cpp",
};

const runtime_srcs = [_][]const u8{
    "src/runtime/memory_planner.cpp",
    "src/runtime/expert_lru_cache.cpp",
    "src/runtime/pinned_dma.cpp",
    "src/runtime/kv_gdn_pool.cpp",
    "src/runtime/ref_prefix_cache.cpp",
    "src/runtime/cuda_graph_cache.cpp",
    "src/runtime/scheduler.cpp",
};

const drama3_srcs = [_][]const u8{
    "src/models/drama3/drama3_config.cpp",
    "src/models/drama3/drama3_loader.cpp",
    "src/models/drama3/drama3_prefill.cpp",
    "src/models/drama3/drama3_mtp.cpp",
    "src/models/drama3/drama3_decode_guard.cpp",
    "src/models/drama3/drama3_longform.cpp",
    "src/models/drama3/drama3_runner.cpp",
};

const models_base_srcs = [_][]const u8{
    "src/models/model_bundle_resolver.cpp",
    "src/models/model_registry.cpp",
};

const api_srcs = [_][]const u8{
    "src/api/engine_impl.cpp",
    "src/api/c_api.cpp",
};

const server_srcs = [_][]const u8{
    "src/apps/orbiq_server.cpp",
    "src/apps/http_server.cpp",
};

const api_test_srcs = [_][]const u8{
    "tests/test_c_api_and_server.cpp",
    "src/apps/http_server.cpp",
};

const http_unit_test_srcs = [_][]const u8{
    "tests/test_http_server_unit.cpp",
    "src/apps/http_server.cpp",
};

const fixtures_srcs = [_][]const u8{
    "tests/common/synthetic_fixtures.cpp",
};

const aot_arches_default = "compute_75,compute_80,compute_86,compute_89,compute_90";

const PtxModuleSpec = struct {
    name: []const u8,
    path: []const u8,
};

// Committed/ready header-free `.cu` modules compiled AOT by `ptxgen` (`fast_math = false`).
const committed_ptx_modules = [_]PtxModuleSpec{
    .{ .name = "rht", .path = "cuda/rht.cu" },
    .{ .name = "repack", .path = "cuda/repack.cu" },
    .{ .name = "codec_alu_f12", .path = "cuda/codec_alu_f12.cu" },
    .{ .name = "codec_q4_l16", .path = "cuda/codec_q4_l16.cu" },
    .{ .name = "ops_norm_rope_sample", .path = "cuda/ops_norm_rope_sample.cu" },
    .{ .name = "ops_deltanet", .path = "cuda/ops_deltanet.cu" },
    .{ .name = "ops_attention", .path = "cuda/ops_attention.cu" },
    .{ .name = "ops_dac", .path = "cuda/ops_dac.cu" },
};

fn buildFlags(
    b: *std.Build,
    is_c11: bool,
    optimize: std.builtin.OptimizeMode,
    sanitize: SanitizeMode,
    coverage: bool,
    extra: []const []const u8,
) []const []const u8 {
    var buf: [24][]const u8 = undefined;
    var n: usize = 0;

    if (is_c11) {
        buf[n] = "-std=c11";
        n += 1;
    } else {
        buf[n] = "-std=c++20";
        n += 1;
    }

    if (sanitize != .none) {
        buf[n] = "-O1";
        n += 1;
        buf[n] = "-g";
        n += 1;
        buf[n] = "-fno-omit-frame-pointer";
        n += 1;
    } else {
        switch (optimize) {
            .debug => {
                buf[n] = "-O0";
                n += 1;
                buf[n] = "-g";
                n += 1;
            },
            .safe => {
                buf[n] = "-O2";
                n += 1;
            },
            .fast => {
                buf[n] = "-O3";
                n += 1;
            },
            .small => {
                buf[n] = "-Os";
                n += 1;
            },
        }
    }

    buf[n] = "-Wall";
    n += 1;
    buf[n] = "-Wextra";
    n += 1;
    buf[n] = "-Werror";
    n += 1;
    if (is_c11) {
        buf[n] = "-Wpedantic";
        n += 1;
    }

    // Note: `-Dsanitize=ubsan` is wired via Zig Module `.sanitize_c = .full` so Zig
    // automatically compiles and links its bundled `ubsan_rt` runtime without undefined symbols.
    _ = coverage;

    for (extra) |f| {
        buf[n] = f;
        n += 1;
    }

    return b.allocator.dupe([]const u8, buf[0..n]) catch @panic("OOM");
}

fn addIncludeDirs(b: *std.Build, mod: *std.Build.Module) void {
    for (include_dirs) |dir| {
        mod.addIncludePath(b.path(dir));
    }
}

fn makeCppModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sanitize: SanitizeMode,
) *std.Build.Module {
    const mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .link_libcpp = true,
        .pic = if (target.result.os.tag == .windows) null else true,
        .sanitize_c = if (sanitize == .ubsan) .full else null,
    });
    addIncludeDirs(b, mod);
    return mod;
}

fn makeTestCppModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sanitize: SanitizeMode,
) *std.Build.Module {
    const mod = makeCppModule(b, target, optimize, sanitize);
    mod.addIncludePath(b.path("."));
    return mod;
}

// Let installed Linux executables find `liborbiq_engine.so` in `<prefix>/lib` from any working directory.
fn addOriginRPath(mod: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    if (target.result.os.tag == .linux) {
        mod.addRPathSpecial("$ORIGIN/../lib");
    }
}

fn makeC11Module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sanitize: SanitizeMode,
) *std.Build.Module {
    const mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_c = if (sanitize == .ubsan) .full else null,
    });
    mod.addIncludePath(b.path("include"));
    return mod;
}

fn chainSequentialTests(
    b: *std.Build,
    step: *std.Build.Step,
    exes: []const *std.Build.Step.Compile,
    strict_no_skip: bool,
    test_filter: ?[]const u8,
) void {
    var prev_step: ?*std.Build.Step = null;
    for (exes) |exe| {
        const run_step = b.addRunArtifact(exe);
        const is_c11 = std.mem.eql(u8, exe.name, "test_c11_abi");
        if (!is_c11) {
            if (strict_no_skip) {
                run_step.addArg("--strict-no-skip");
            }
            if (test_filter) |flt| {
                run_step.addArgs(&.{ "--filter", flt });
            }
        }
        if (prev_step) |prev| {
            run_step.step.dependOn(prev);
        }
        prev_step = &run_step.step;
    }
    if (prev_step) |last| {
        step.dependOn(last);
    }
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.option(
        std.builtin.OptimizeMode,
        "optimize",
        "Optimization mode (default: fast)",
    ) orelse .fast;
    const sanitize = b.option(
        SanitizeMode,
        "sanitize",
        "Sanitizer mode: none, ubsan (default: none; use CMake+Clang -DORBIQ_SANITIZE=ASAN for ASan)",
    ) orelse .none;
    const coverage = b.option(
        bool,
        "coverage",
        "LLVM coverage instrumentation (unsupported by bundled Zig toolchain; use CMake+Clang -DORBIQ_COVERAGE=ON)",
    ) orelse false;
    if (sanitize == .asan) {
        std.debug.panic(
            "-Dsanitize=asan requires libclang_rt.asan which Zig does not bundle; use CMake+Clang (-DORBIQ_SANITIZE=ASAN) or -Dsanitize=ubsan",
            .{},
        );
    }
    if (coverage) {
        std.debug.panic(
            "-Dcoverage=true requires libclang_rt.profile which Zig does not bundle; use CMake+Clang (-DORBIQ_COVERAGE=ON)",
            .{},
        );
    }
    const nvrtc_dir_opt = b.option(
        []const u8,
        "nvrtc-dir",
        "Directory containing build-time NVRTC shared library (overrides ORBIQ_NVRTC_DIR)",
    );
    const ptx_arches = b.option(
        []const u8,
        "ptx-arches",
        "Comma-separated CUDA virtual architectures for AOT PTX generation",
    ) orelse aot_arches_default;
    const strict_no_skip = b.option(
        bool,
        "strict-no-skip",
        "Fail test runs if any test calls TEST_SKIP (default: false)",
    ) orelse false;
    const test_filter = b.option(
        []const u8,
        "test-filter",
        "Substring filter forwarded as --filter <substr> to C++ test binaries",
    );

    const cpp_flags = buildFlags(b, false, optimize, sanitize, coverage, &.{});
    const cpp_shared_build_flags = buildFlags(b, false, optimize, sanitize, coverage, &.{"-DORBIQ_BUILD_SHARED"});
    const cpp_shared_use_flags = buildFlags(b, false, optimize, sanitize, coverage, &.{"-DORBIQ_USE_SHARED"});
    const c11_shared_use_flags = buildFlags(b, true, optimize, sanitize, coverage, &.{"-DORBIQ_USE_SHARED"});
    const host_tool_flags = buildFlags(b, false, .fast, .none, false, &.{});

    // Layer 1A: Core zero-dependency utilities (SHA-256, CRC32, JSON, WAV, mmap)
    const core_mod = makeCppModule(b, target, optimize, sanitize);
    core_mod.addCSourceFiles(.{ .files = &core_srcs, .flags = cpp_flags });
    const lib_core = b.addLibrary(.{
        .name = "orbiq_core",
        .linkage = .static,
        .root_module = core_mod,
    });
    b.installArtifact(lib_core);

    // Layer 1B: Weight container readers (`.omoe` v1 + `codec.pth` ZIP_STORED)
    const format_mod = makeCppModule(b, target, optimize, sanitize);
    format_mod.addCSourceFiles(.{ .files = &format_srcs, .flags = cpp_flags });
    format_mod.linkLibrary(lib_core);
    const lib_format = b.addLibrary(.{
        .name = "orbiq_format",
        .linkage = .static,
        .root_module = format_mod,
    });
    b.installArtifact(lib_format);

    // Layer 1C: Byte-Level BPE Tokenizer & Drama-3 Prompt Builder
    const tok_mod = makeCppModule(b, target, optimize, sanitize);
    tok_mod.addCSourceFiles(.{ .files = &tokenizer_srcs, .flags = cpp_flags });
    tok_mod.linkLibrary(lib_core);
    const lib_tokenizer = b.addLibrary(.{
        .name = "orbiq_tokenizer",
        .linkage = .static,
        .root_module = tok_mod,
    });
    b.installArtifact(lib_tokenizer);

    // Build-time host tool: `ptxgen` (header-free AOT PTX generator, fast_math=false)
    const ptxgen_mod = makeCppModule(b, b.graph.host, .fast, .none);
    ptxgen_mod.addCSourceFile(.{ .file = b.path("src/apps/ptxgen.cpp"), .flags = host_tool_flags });
    if (b.graph.host.result.os.tag == .linux) {
        ptxgen_mod.linkSystemLibrary("dl", .{});
    }
    const exe_ptxgen = b.addExecutable(.{
        .name = "ptxgen",
        .root_module = ptxgen_mod,
    });

    const run_ptxgen = b.addRunArtifact(exe_ptxgen);
    run_ptxgen.addArg("--out");
    const aot_ptx_inc = run_ptxgen.addOutputFileArg("orbiq_aot_ptx.inc");
    run_ptxgen.addArgs(&.{ "--arches", ptx_arches });
    run_ptxgen.addArg("--include-dir");
    run_ptxgen.addDirectoryArg(b.path("cuda"));
    run_ptxgen.addFileInput(b.path("cuda/common.cuh"));
    run_ptxgen.addFileInput(b.path("cuda/mma.cuh"));

    if (nvrtc_dir_opt) |dir| {
        run_ptxgen.addArgs(&.{ "--nvrtc-dir", dir });
    }

    for (committed_ptx_modules) |spec| {
        run_ptxgen.addArg("--kernel");
        run_ptxgen.addPrefixedFileArg(
            b.fmt("{s}=", .{spec.name}),
            b.path(spec.path),
        );
    }

    // Layer 2A: Dynamic CUDA Driver wrapper + embedded AOT PTX registry (`loc = 0 B` audit)
    const cuda_base_mod = makeCppModule(b, target, optimize, sanitize);
    cuda_base_mod.addCSourceFiles(.{ .files = &cuda_base_srcs, .flags = cpp_flags });
    cuda_base_mod.addIncludePath(aot_ptx_inc.dirname());
    cuda_base_mod.linkLibrary(lib_core);
    if (target.result.os.tag == .linux) {
        cuda_base_mod.linkSystemLibrary("dl", .{});
    }
    const lib_cuda_base = b.addLibrary(.{
        .name = "orbiq_cuda_base",
        .linkage = .static,
        .root_module = cuda_base_mod,
    });
    b.installArtifact(lib_cuda_base);

    // Layer 2B: `.omoe` v1 Codec Backend (ALU_F12, Q4_L16, RAW FP16)
    const cuda_codecs_mod = makeCppModule(b, target, optimize, sanitize);
    cuda_codecs_mod.addCSourceFiles(.{ .files = &cuda_codecs_srcs, .flags = cpp_flags });
    cuda_codecs_mod.linkLibrary(lib_cuda_base);
    cuda_codecs_mod.linkLibrary(lib_core);
    const lib_cuda_codecs = b.addLibrary(.{
        .name = "orbiq_cuda_codecs",
        .linkage = .static,
        .root_module = cuda_codecs_mod,
    });
    b.installArtifact(lib_cuda_codecs);

    // Layer 2C: Backbone CUDA operators (Norm, RoPE, Router, GPU RAS, DeltaNet, Attention)
    const cuda_ops_mod = makeCppModule(b, target, optimize, sanitize);
    cuda_ops_mod.addCSourceFiles(.{ .files = &cuda_ops_srcs, .flags = cpp_flags });
    cuda_ops_mod.linkLibrary(lib_cuda_base);
    cuda_ops_mod.linkLibrary(lib_core);
    const lib_cuda_ops = b.addLibrary(.{
        .name = "orbiq_cuda_ops",
        .linkage = .static,
        .root_module = cuda_ops_mod,
    });
    b.installArtifact(lib_cuda_ops);

    // Layer 4A: Causal 44.1 kHz Modded-DAC decoder & transient voice-clone encoder
    const audio_dac_mod = makeCppModule(b, target, optimize, sanitize);
    audio_dac_mod.addCSourceFiles(.{ .files = &audio_dac_srcs, .flags = cpp_flags });
    audio_dac_mod.linkLibrary(lib_cuda_base);
    audio_dac_mod.linkLibrary(lib_format);
    audio_dac_mod.linkLibrary(lib_core);
    const lib_audio_dac = b.addLibrary(.{
        .name = "orbiq_audio_dac",
        .linkage = .static,
        .root_module = audio_dac_mod,
    });
    b.installArtifact(lib_audio_dac);

    // Layer 2D: Model Bundle Resolver & Pluggable Architecture Registry
    const models_base_mod = makeCppModule(b, target, optimize, sanitize);
    models_base_mod.addCSourceFiles(.{ .files = &models_base_srcs, .flags = cpp_flags });
    models_base_mod.linkLibrary(lib_format);
    models_base_mod.linkLibrary(lib_core);
    const lib_models_base = b.addLibrary(.{
        .name = "orbiq_models_base",
        .linkage = .static,
        .root_module = models_base_mod,
    });
    b.installArtifact(lib_models_base);

    // Layer 3: MemoryPlanner, ExpertLruCache, AsyncExpertDma, KvGdnPool, CudaGraphCache, Scheduler
    const runtime_mod = makeCppModule(b, target, optimize, sanitize);
    runtime_mod.addCSourceFiles(.{ .files = &runtime_srcs, .flags = cpp_flags });
    runtime_mod.linkLibrary(lib_models_base);
    runtime_mod.linkLibrary(lib_cuda_base);
    runtime_mod.linkLibrary(lib_format);
    runtime_mod.linkLibrary(lib_core);
    if (target.result.os.tag == .windows) {
        runtime_mod.linkSystemLibrary("psapi", .{});
    }
    const lib_runtime = b.addLibrary(.{
        .name = "orbiq_runtime",
        .linkage = .static,
        .root_module = runtime_mod,
    });
    b.installArtifact(lib_runtime);

    // Layer 4B: Fish Audio Drama-3-35B Model Runner (`IModelRunner` -> `Drama3Runner`)
    const drama3_mod = makeCppModule(b, target, optimize, sanitize);
    drama3_mod.addCSourceFiles(.{ .files = &drama3_srcs, .flags = cpp_flags });
    drama3_mod.linkLibrary(lib_runtime);
    drama3_mod.linkLibrary(lib_models_base);
    drama3_mod.linkLibrary(lib_audio_dac);
    drama3_mod.linkLibrary(lib_cuda_codecs);
    drama3_mod.linkLibrary(lib_cuda_ops);
    drama3_mod.linkLibrary(lib_cuda_base);
    drama3_mod.linkLibrary(lib_tokenizer);
    drama3_mod.linkLibrary(lib_format);
    drama3_mod.linkLibrary(lib_core);
    if (target.result.os.tag == .windows) {
        drama3_mod.linkSystemLibrary("psapi", .{});
    }
    const lib_drama3 = b.addLibrary(.{
        .name = "orbiq_drama3",
        .linkage = .static,
        .root_module = drama3_mod,
    });
    b.installArtifact(lib_drama3);

    // Layer 5: Public C11 ABI Shared Library (`orbiq_engine.dll` / `liborbiq_engine.so`)
    const engine_mod = makeCppModule(b, target, optimize, sanitize);
    engine_mod.addCSourceFiles(.{ .files = &api_srcs, .flags = cpp_shared_build_flags });
    engine_mod.linkLibrary(lib_drama3);
    engine_mod.linkLibrary(lib_runtime);
    engine_mod.linkLibrary(lib_models_base);
    engine_mod.linkLibrary(lib_audio_dac);
    engine_mod.linkLibrary(lib_cuda_codecs);
    engine_mod.linkLibrary(lib_cuda_ops);
    engine_mod.linkLibrary(lib_cuda_base);
    engine_mod.linkLibrary(lib_tokenizer);
    engine_mod.linkLibrary(lib_format);
    engine_mod.linkLibrary(lib_core);
    if (target.result.os.tag == .windows) {
        engine_mod.linkSystemLibrary("psapi", .{});
    } else if (target.result.os.tag == .linux) {
        engine_mod.linkSystemLibrary("dl", .{});
    }
    const lib_engine = b.addLibrary(.{
        .name = "orbiq_engine",
        .linkage = .dynamic,
        .root_module = engine_mod,
    });
    b.installArtifact(lib_engine);

    // Internal static API library for CPU-only unit tests injecting mock `IModelRunner`
    const api_static_mod = makeCppModule(b, target, optimize, sanitize);
    api_static_mod.addCSourceFiles(.{ .files = &api_srcs, .flags = cpp_flags });
    api_static_mod.linkLibrary(lib_drama3);
    api_static_mod.linkLibrary(lib_runtime);
    api_static_mod.linkLibrary(lib_models_base);
    api_static_mod.linkLibrary(lib_audio_dac);
    api_static_mod.linkLibrary(lib_cuda_codecs);
    api_static_mod.linkLibrary(lib_cuda_ops);
    api_static_mod.linkLibrary(lib_cuda_base);
    api_static_mod.linkLibrary(lib_tokenizer);
    api_static_mod.linkLibrary(lib_format);
    api_static_mod.linkLibrary(lib_core);
    if (target.result.os.tag == .windows) {
        api_static_mod.linkSystemLibrary("psapi", .{});
    } else if (target.result.os.tag == .linux) {
        api_static_mod.linkSystemLibrary("dl", .{});
    }
    const lib_api_static = b.addLibrary(.{
        .name = "orbiq_api_static",
        .linkage = .static,
        .root_module = api_static_mod,
    });

    // Shared synthetic test fixtures library
    const fixtures_mod = makeTestCppModule(b, target, optimize, sanitize);
    fixtures_mod.addCSourceFiles(.{ .files = &fixtures_srcs, .flags = cpp_flags });
    fixtures_mod.linkLibrary(lib_core);
    const lib_test_fixtures = b.addLibrary(.{
        .name = "orbiq_test_fixtures",
        .linkage = .static,
        .root_module = fixtures_mod,
    });

    // Layer 6A: Standalone CLI (`orbiq-cli`)
    const cli_mod = makeCppModule(b, target, optimize, sanitize);
    cli_mod.addCSourceFile(.{ .file = b.path("src/apps/orbiq_cli.cpp"), .flags = cpp_shared_use_flags });
    cli_mod.linkLibrary(lib_engine);
    cli_mod.linkLibrary(lib_core);
    addOriginRPath(cli_mod, target);
    if (target.result.os.tag == .windows) {
        cli_mod.linkSystemLibrary("shell32", .{});
    }
    const exe_cli = b.addExecutable(.{
        .name = "orbiq-cli",
        .root_module = cli_mod,
    });
    b.installArtifact(exe_cli);

    // Layer 6B: OpenAI-Compatible HTTP/1.1 + SSE Server (`orbiq-server`)
    const server_mod = makeCppModule(b, target, optimize, sanitize);
    server_mod.addCSourceFiles(.{ .files = &server_srcs, .flags = cpp_shared_use_flags });
    server_mod.linkLibrary(lib_engine);
    server_mod.linkLibrary(lib_core);
    addOriginRPath(server_mod, target);
    if (target.result.os.tag == .windows) {
        server_mod.linkSystemLibrary("ws2_32", .{});
        server_mod.linkSystemLibrary("shell32", .{});
    } else if (target.result.os.tag == .linux) {
        server_mod.linkSystemLibrary("pthread", .{});
    }
    const exe_server = b.addExecutable(.{
        .name = "orbiq-server",
        .root_module = server_mod,
    });
    b.installArtifact(exe_server);

    // Layer 6C: L2-Cold Micro-Bench & Live Bundle Telemetry Harness (`orbiq-bench`)
    const bench_mod = makeCppModule(b, target, optimize, sanitize);
    bench_mod.addCSourceFile(.{ .file = b.path("src/apps/orbiq_bench.cpp"), .flags = cpp_shared_use_flags });
    bench_mod.linkLibrary(lib_engine);
    addOriginRPath(bench_mod, target);
    bench_mod.linkLibrary(lib_models_base);
    bench_mod.linkLibrary(lib_cuda_codecs);
    bench_mod.linkLibrary(lib_cuda_base);
    bench_mod.linkLibrary(lib_format);
    bench_mod.linkLibrary(lib_core);
    if (target.result.os.tag == .windows) {
        bench_mod.linkSystemLibrary("shell32", .{});
    } else if (target.result.os.tag == .linux) {
        bench_mod.linkSystemLibrary("dl", .{});
    }
    const exe_bench = b.addExecutable(.{
        .name = "orbiq-bench",
        .root_module = bench_mod,
    });
    b.installArtifact(exe_bench);

    // Install public C11 headers
    b.installDirectory(.{
        .source_dir = b.path("include/orbiq"),
        .install_dir = .header,
        .install_subdir = "orbiq",
    });

    // =========================================================================
    // Tier 1: CPU Unit Tests (`zig build test-cpu`, zero GPU, zero external model)
    // =========================================================================

    const c11_test_mod = makeC11Module(b, target, optimize, sanitize);
    c11_test_mod.addCSourceFile(.{ .file = b.path("tests/test_c11_abi.c"), .flags = c11_shared_use_flags });
    c11_test_mod.linkLibrary(lib_engine);
    addOriginRPath(c11_test_mod, target);
    const exe_test_c11 = b.addExecutable(.{
        .name = "test_c11_abi",
        .root_module = c11_test_mod,
    });

    const core_test_mod = makeTestCppModule(b, target, optimize, sanitize);
    core_test_mod.addCSourceFile(.{ .file = b.path("tests/test_core_utils.cpp"), .flags = cpp_flags });
    core_test_mod.linkLibrary(lib_test_fixtures);
    core_test_mod.linkLibrary(lib_core);
    const exe_test_core = b.addExecutable(.{
        .name = "test_core_utils",
        .root_module = core_test_mod,
    });

    const fmt_unit_mod = makeTestCppModule(b, target, optimize, sanitize);
    fmt_unit_mod.addCSourceFile(.{ .file = b.path("tests/test_format_and_tok_unit.cpp"), .flags = cpp_flags });
    fmt_unit_mod.linkLibrary(lib_test_fixtures);
    fmt_unit_mod.linkLibrary(lib_tokenizer);
    fmt_unit_mod.linkLibrary(lib_format);
    fmt_unit_mod.linkLibrary(lib_core);
    const exe_test_fmt_unit = b.addExecutable(.{
        .name = "test_format_and_tok_unit",
        .root_module = fmt_unit_mod,
    });

    const rt_cpu_mod = makeTestCppModule(b, target, optimize, sanitize);
    rt_cpu_mod.addCSourceFile(.{ .file = b.path("tests/test_runtime_cpu.cpp"), .flags = cpp_flags });
    rt_cpu_mod.linkLibrary(lib_test_fixtures);
    rt_cpu_mod.linkLibrary(lib_api_static);
    rt_cpu_mod.linkLibrary(lib_runtime);
    rt_cpu_mod.linkLibrary(lib_models_base);
    rt_cpu_mod.linkLibrary(lib_format);
    rt_cpu_mod.linkLibrary(lib_core);
    if (target.result.os.tag == .windows) {
        rt_cpu_mod.linkSystemLibrary("psapi", .{});
    } else if (target.result.os.tag == .linux) {
        rt_cpu_mod.linkSystemLibrary("dl", .{});
        rt_cpu_mod.linkSystemLibrary("pthread", .{});
    }
    const exe_test_rt_cpu = b.addExecutable(.{
        .name = "test_runtime_cpu",
        .root_module = rt_cpu_mod,
    });

    const model_reg_mod = makeTestCppModule(b, target, optimize, sanitize);
    model_reg_mod.addCSourceFile(.{ .file = b.path("tests/test_model_registry.cpp"), .flags = cpp_flags });
    model_reg_mod.linkLibrary(lib_test_fixtures);
    model_reg_mod.linkLibrary(lib_api_static);
    model_reg_mod.linkLibrary(lib_runtime);
    model_reg_mod.linkLibrary(lib_models_base);
    model_reg_mod.linkLibrary(lib_format);
    model_reg_mod.linkLibrary(lib_core);
    if (target.result.os.tag == .windows) {
        model_reg_mod.linkSystemLibrary("psapi", .{});
    } else if (target.result.os.tag == .linux) {
        model_reg_mod.linkSystemLibrary("dl", .{});
        model_reg_mod.linkSystemLibrary("pthread", .{});
    }
    const exe_test_model_reg = b.addExecutable(.{
        .name = "test_model_registry",
        .root_module = model_reg_mod,
    });

    const http_unit_mod = makeTestCppModule(b, target, optimize, sanitize);
    http_unit_mod.addCSourceFiles(.{ .files = &http_unit_test_srcs, .flags = cpp_flags });
    http_unit_mod.linkLibrary(lib_test_fixtures);
    http_unit_mod.linkLibrary(lib_api_static);
    http_unit_mod.linkLibrary(lib_core);
    if (target.result.os.tag == .windows) {
        http_unit_mod.linkSystemLibrary("ws2_32", .{});
        http_unit_mod.linkSystemLibrary("psapi", .{});
    } else if (target.result.os.tag == .linux) {
        http_unit_mod.linkSystemLibrary("dl", .{});
        http_unit_mod.linkSystemLibrary("pthread", .{});
    }
    const exe_test_http_unit = b.addExecutable(.{
        .name = "test_http_server_unit",
        .root_module = http_unit_mod,
    });

    const longform_unit_mod = makeTestCppModule(b, target, optimize, sanitize);
    longform_unit_mod.addCSourceFile(.{ .file = b.path("tests/test_longform_and_guards.cpp"), .flags = cpp_flags });
    longform_unit_mod.linkLibrary(lib_test_fixtures);
    longform_unit_mod.linkLibrary(lib_drama3);
    longform_unit_mod.linkLibrary(lib_runtime);
    longform_unit_mod.linkLibrary(lib_audio_dac);
    longform_unit_mod.linkLibrary(lib_cuda_codecs);
    longform_unit_mod.linkLibrary(lib_cuda_ops);
    longform_unit_mod.linkLibrary(lib_cuda_base);
    longform_unit_mod.linkLibrary(lib_tokenizer);
    longform_unit_mod.linkLibrary(lib_format);
    longform_unit_mod.linkLibrary(lib_core);
    if (target.result.os.tag == .windows) {
        longform_unit_mod.linkSystemLibrary("psapi", .{});
    } else if (target.result.os.tag == .linux) {
        longform_unit_mod.linkSystemLibrary("dl", .{});
        longform_unit_mod.linkSystemLibrary("pthread", .{});
    }
    const exe_test_longform_unit = b.addExecutable(.{
        .name = "test_longform_and_guards",
        .root_module = longform_unit_mod,
    });

    const test_cpu_step = b.step("test-cpu", "Build and run Tier-1 hermetic CPU unit test suite (zero GPU/model)");
    const cpu_tests = [_]*std.Build.Step.Compile{
        exe_test_c11,
        exe_test_core,
        exe_test_fmt_unit,
        exe_test_rt_cpu,
        exe_test_model_reg,
        exe_test_http_unit,
        exe_test_longform_unit,
    };
    chainSequentialTests(b, test_cpu_step, &cpu_tests, strict_no_skip, test_filter);

    // Legacy `test-core` alias
    const test_core_step = b.step("test-core", "Build and run Layer 1 core utilities and strict C11 ABI checks");
    const core_alias_tests = [_]*std.Build.Step.Compile{ exe_test_core, exe_test_c11 };
    chainSequentialTests(b, test_core_step, &core_alias_tests, strict_no_skip, test_filter);

    // =========================================================================
    // Tier 2: GPU Synthetic Tests (`zig build test-gpu`, any sm_75+ GPU, zero 10 GB bundle)
    // =========================================================================

    const rht_test_mod = makeTestCppModule(b, target, optimize, sanitize);
    rht_test_mod.addCSourceFile(.{ .file = b.path("tests/test_cuda_rht.cpp"), .flags = cpp_flags });
    rht_test_mod.linkLibrary(lib_cuda_base);
    rht_test_mod.linkLibrary(lib_core);
    const exe_test_rht = b.addExecutable(.{
        .name = "test_cuda_rht",
        .root_module = rht_test_mod,
    });
    const test_cuda_rht_step = b.step("test-cuda-rht", "Build and run live GPU RHT, Repack, and zero-spill AOT PTX tests");
    const rht_alias = [_]*std.Build.Step.Compile{exe_test_rht};
    chainSequentialTests(b, test_cuda_rht_step, &rht_alias, strict_no_skip, test_filter);

    const codecs_test_mod = makeTestCppModule(b, target, optimize, sanitize);
    codecs_test_mod.addCSourceFile(.{ .file = b.path("tests/test_cuda_codecs.cpp"), .flags = cpp_flags });
    codecs_test_mod.linkLibrary(lib_test_fixtures);
    codecs_test_mod.linkLibrary(lib_cuda_codecs);
    codecs_test_mod.linkLibrary(lib_cuda_base);
    codecs_test_mod.linkLibrary(lib_format);
    codecs_test_mod.linkLibrary(lib_core);
    const exe_test_codecs = b.addExecutable(.{
        .name = "test_cuda_codecs",
        .root_module = codecs_test_mod,
    });
    const test_cuda_codecs_step = b.step("test-cuda-codecs", "Build and run live GPU Q2/Q4 codec GEMV, prefill GEMM, embed gather, and MoE tests");
    const codecs_alias = [_]*std.Build.Step.Compile{exe_test_codecs};
    chainSequentialTests(b, test_cuda_codecs_step, &codecs_alias, strict_no_skip, test_filter);

    const ops_test_mod = makeTestCppModule(b, target, optimize, sanitize);
    ops_test_mod.addCSourceFile(.{ .file = b.path("tests/test_cuda_ops.cpp"), .flags = cpp_flags });
    ops_test_mod.linkLibrary(lib_cuda_ops);
    ops_test_mod.linkLibrary(lib_cuda_base);
    ops_test_mod.linkLibrary(lib_core);
    const exe_test_ops = b.addExecutable(.{
        .name = "test_cuda_ops",
        .root_module = ops_test_mod,
    });
    const test_cuda_ops_step = b.step("test-cuda-ops", "Build and run live GPU DeltaNet, Attention, Norm/RoPE, and GPU RAS tests");
    const ops_alias = [_]*std.Build.Step.Compile{exe_test_ops};
    chainSequentialTests(b, test_cuda_ops_step, &ops_alias, strict_no_skip, test_filter);

    const rt_test_mod = makeTestCppModule(b, target, optimize, sanitize);
    rt_test_mod.addCSourceFile(.{ .file = b.path("tests/test_tierh_and_graph.cpp"), .flags = cpp_flags });
    rt_test_mod.linkLibrary(lib_test_fixtures);
    rt_test_mod.linkLibrary(lib_runtime);
    rt_test_mod.linkLibrary(lib_models_base);
    rt_test_mod.linkLibrary(lib_cuda_ops);
    rt_test_mod.linkLibrary(lib_cuda_codecs);
    rt_test_mod.linkLibrary(lib_cuda_base);
    rt_test_mod.linkLibrary(lib_format);
    rt_test_mod.linkLibrary(lib_core);
    if (target.result.os.tag == .windows) {
        rt_test_mod.linkSystemLibrary("psapi", .{});
    }
    const exe_test_rt = b.addExecutable(.{
        .name = "test_tierh_and_graph",
        .root_module = rt_test_mod,
    });
    const test_runtime_step = b.step("test-runtime", "Build and run G2-GPU MemoryPlanner, CUDA Graph, Tier S/M/H LRU/DMA/Borrow tests");
    const rt_alias = [_]*std.Build.Step.Compile{exe_test_rt};
    chainSequentialTests(b, test_runtime_step, &rt_alias, strict_no_skip, test_filter);

    const test_gpu_step = b.step("test-gpu", "Build and run Tier-2 synthetic GPU test suite sequentially (no external model)");
    const gpu_tests = [_]*std.Build.Step.Compile{
        exe_test_rht,
        exe_test_codecs,
        exe_test_ops,
        exe_test_rt,
    };
    chainSequentialTests(b, test_gpu_step, &gpu_tests, strict_no_skip, test_filter);

    // =========================================================================
    // Tier 3: Real-Model E2E Tests (`zig build test-e2e`, requires ORBIQ_TEST_MODEL_DIR)
    // =========================================================================

    const fmt_test_mod = makeTestCppModule(b, target, optimize, sanitize);
    fmt_test_mod.addCSourceFile(.{ .file = b.path("tests/test_format_and_tok.cpp"), .flags = cpp_flags });
    fmt_test_mod.linkLibrary(lib_test_fixtures);
    fmt_test_mod.linkLibrary(lib_tokenizer);
    fmt_test_mod.linkLibrary(lib_format);
    fmt_test_mod.linkLibrary(lib_core);
    const exe_test_fmt = b.addExecutable(.{
        .name = "test_format_and_tok",
        .root_module = fmt_test_mod,
    });
    const test_format_step = b.step("test-format", "Build and run real-model OmoeReader, TorchZipReader, and BPE tokenizer tests");
    const fmt_alias = [_]*std.Build.Step.Compile{exe_test_fmt};
    chainSequentialTests(b, test_format_step, &fmt_alias, strict_no_skip, test_filter);

    const dac_test_mod = makeTestCppModule(b, target, optimize, sanitize);
    dac_test_mod.addCSourceFile(.{ .file = b.path("tests/test_dac_gpu.cpp"), .flags = cpp_flags });
    dac_test_mod.linkLibrary(lib_test_fixtures);
    dac_test_mod.linkLibrary(lib_audio_dac);
    dac_test_mod.linkLibrary(lib_cuda_base);
    dac_test_mod.linkLibrary(lib_format);
    dac_test_mod.linkLibrary(lib_core);
    const exe_test_dac = b.addExecutable(.{
        .name = "test_dac_gpu",
        .root_module = dac_test_mod,
    });
    const test_dac_step = b.step("test-dac", "Build and run live GPU causal Modded-DAC decoder and transient encoder tests");
    const dac_alias = [_]*std.Build.Step.Compile{exe_test_dac};
    chainSequentialTests(b, test_dac_step, &dac_alias, strict_no_skip, test_filter);

    const drama3_test_mod = makeTestCppModule(b, target, optimize, sanitize);
    drama3_test_mod.addCSourceFile(.{ .file = b.path("tests/test_drama3_runner.cpp"), .flags = cpp_flags });
    drama3_test_mod.linkLibrary(lib_test_fixtures);
    drama3_test_mod.linkLibrary(lib_drama3);
    drama3_test_mod.linkLibrary(lib_runtime);
    drama3_test_mod.linkLibrary(lib_models_base);
    drama3_test_mod.linkLibrary(lib_audio_dac);
    drama3_test_mod.linkLibrary(lib_cuda_codecs);
    drama3_test_mod.linkLibrary(lib_cuda_ops);
    drama3_test_mod.linkLibrary(lib_cuda_base);
    drama3_test_mod.linkLibrary(lib_tokenizer);
    drama3_test_mod.linkLibrary(lib_format);
    drama3_test_mod.linkLibrary(lib_core);
    if (target.result.os.tag == .windows) {
        drama3_test_mod.linkSystemLibrary("psapi", .{});
    }
    const exe_test_drama3 = b.addExecutable(.{
        .name = "test_drama3_runner",
        .root_module = drama3_test_mod,
    });
    const test_drama3_step = b.step("test-drama3", "Build and run live GPU Drama3Runner batched prefill, MTP, RefPrefixCache, and async DAC tests");
    const drama3_alias = [_]*std.Build.Step.Compile{exe_test_drama3};
    chainSequentialTests(b, test_drama3_step, &drama3_alias, strict_no_skip, test_filter);

    const api_test_mod = makeTestCppModule(b, target, optimize, sanitize);
    api_test_mod.addCSourceFiles(.{ .files = &api_test_srcs, .flags = cpp_shared_use_flags });
    api_test_mod.linkLibrary(lib_test_fixtures);
    api_test_mod.linkLibrary(lib_engine);
    api_test_mod.linkLibrary(lib_cuda_base);
    api_test_mod.linkLibrary(lib_core);
    addOriginRPath(api_test_mod, target);
    if (target.result.os.tag == .windows) {
        api_test_mod.linkSystemLibrary("ws2_32", .{});
    } else if (target.result.os.tag == .linux) {
        api_test_mod.linkSystemLibrary("dl", .{});
        api_test_mod.linkSystemLibrary("pthread", .{});
    }
    const exe_test_api = b.addExecutable(.{
        .name = "test_c_api_and_server",
        .root_module = api_test_mod,
    });
    const test_api_step = b.step("test-api", "Build and run C11 ABI DLL, cancellation, UTF-8, and live HTTP server tests");
    const api_alias = [_]*std.Build.Step.Compile{exe_test_api};
    chainSequentialTests(b, test_api_step, &api_alias, strict_no_skip, test_filter);

    const e2e_test_mod = makeTestCppModule(b, target, optimize, sanitize);
    e2e_test_mod.addCSourceFile(.{ .file = b.path("tests/test_e2e_drama3.cpp"), .flags = cpp_shared_use_flags });
    e2e_test_mod.linkLibrary(lib_test_fixtures);
    e2e_test_mod.linkLibrary(lib_engine);
    e2e_test_mod.linkLibrary(lib_core);
    addOriginRPath(e2e_test_mod, target);
    const exe_test_e2e = b.addExecutable(.{
        .name = "test_e2e_drama3",
        .root_module = e2e_test_mod,
    });

    const test_e2e_step = b.step("test-e2e", "Build and run Tier-3 real-model E2E suite sequentially (requires ORBIQ_TEST_MODEL_DIR)");
    const e2e_tests = [_]*std.Build.Step.Compile{
        exe_test_fmt,
        exe_test_dac,
        exe_test_drama3,
        exe_test_api,
        exe_test_e2e,
    };
    chainSequentialTests(b, test_e2e_step, &e2e_tests, strict_no_skip, test_filter);

    // Unified sequential full-suite runner: `zig build test-all`
    const test_all_step = b.step("test-all", "Build and sequentially run all Tier-1/2/3 test suites");
    const all_tests = [_]*std.Build.Step.Compile{
        exe_test_c11,
        exe_test_core,
        exe_test_fmt_unit,
        exe_test_rt_cpu,
        exe_test_model_reg,
        exe_test_http_unit,
        exe_test_longform_unit,
        exe_test_rht,
        exe_test_codecs,
        exe_test_ops,
        exe_test_rt,
        exe_test_fmt,
        exe_test_dac,
        exe_test_drama3,
        exe_test_api,
        exe_test_e2e,
    };
    chainSequentialTests(b, test_all_step, &all_tests, strict_no_skip, test_filter);
}
