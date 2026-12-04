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

const cpp_shared_build_flags = [_][]const u8{
    "-std=c++20",
    "-O3",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-DORBIQ_BUILD_SHARED",
};

const cpp_shared_use_flags = [_][]const u8{
    "-std=c++20",
    "-O3",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-DORBIQ_USE_SHARED",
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
    "src/runtime/cuda_graph_cache.cpp",
    "src/runtime/scheduler.cpp",
};

const drama3_srcs = [_][]const u8{
    "src/models/drama3/drama3_config.cpp",
    "src/models/drama3/drama3_loader.cpp",
    "src/models/drama3/drama3_prefill.cpp",
    "src/models/drama3/drama3_mtp.cpp",
    "src/models/drama3/drama3_runner.cpp",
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

const aot_arches_default = "compute_75,compute_80,compute_86,compute_89,compute_90";
const default_win_nvrtc_dir = "C:\\Work\\Tools\\VieNeu-TTS\\.venv\\Lib\\site-packages\\torch\\lib";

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
        .pic = if (target.result.os.tag == .windows) null else true,
    });
    addIncludeDirs(b, mod);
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

    // Build-time host tool: `ptxgen` (header-free AOT PTX generator, fast_math=false)
    const ptxgen_mod = makeCppModule(b, b.graph.host, .fast);
    ptxgen_mod.addCSourceFile(.{ .file = b.path("src/apps/ptxgen.cpp"), .flags = &cpp_flags });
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

    if (nvrtc_dir_opt) |dir| {
        run_ptxgen.addArgs(&.{ "--nvrtc-dir", dir });
    } else if (b.graph.host.result.os.tag == .windows) {
        if (!b.graph.environ_map.contains("ORBIQ_NVRTC_DIR")) {
            run_ptxgen.addArgs(&.{ "--nvrtc-dir", default_win_nvrtc_dir });
        }
    }

    for (committed_ptx_modules) |spec| {
        run_ptxgen.addArg("--kernel");
        run_ptxgen.addPrefixedFileArg(
            b.fmt("{s}=", .{spec.name}),
            b.path(spec.path),
        );
    }

    // Layer 2A: Dynamic CUDA Driver wrapper + embedded AOT PTX registry (`loc = 0 B` audit)
    const cuda_base_mod = makeCppModule(b, target, optimize);
    cuda_base_mod.addCSourceFiles(.{ .files = &cuda_base_srcs, .flags = &cpp_flags });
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
    const cuda_codecs_mod = makeCppModule(b, target, optimize);
    cuda_codecs_mod.addCSourceFiles(.{ .files = &cuda_codecs_srcs, .flags = &cpp_flags });
    cuda_codecs_mod.linkLibrary(lib_cuda_base);
    cuda_codecs_mod.linkLibrary(lib_core);
    const lib_cuda_codecs = b.addLibrary(.{
        .name = "orbiq_cuda_codecs",
        .linkage = .static,
        .root_module = cuda_codecs_mod,
    });
    b.installArtifact(lib_cuda_codecs);

    // Layer 2C: Backbone CUDA operators (Norm, RoPE, Router, GPU RAS, DeltaNet, Attention)
    const cuda_ops_mod = makeCppModule(b, target, optimize);
    cuda_ops_mod.addCSourceFiles(.{ .files = &cuda_ops_srcs, .flags = &cpp_flags });
    cuda_ops_mod.linkLibrary(lib_cuda_base);
    cuda_ops_mod.linkLibrary(lib_core);
    const lib_cuda_ops = b.addLibrary(.{
        .name = "orbiq_cuda_ops",
        .linkage = .static,
        .root_module = cuda_ops_mod,
    });
    b.installArtifact(lib_cuda_ops);

    // Layer 4A: Causal 44.1 kHz Modded-DAC decoder & transient voice-clone encoder
    const audio_dac_mod = makeCppModule(b, target, optimize);
    audio_dac_mod.addCSourceFiles(.{ .files = &audio_dac_srcs, .flags = &cpp_flags });
    audio_dac_mod.linkLibrary(lib_cuda_base);
    audio_dac_mod.linkLibrary(lib_format);
    audio_dac_mod.linkLibrary(lib_core);
    const lib_audio_dac = b.addLibrary(.{
        .name = "orbiq_audio_dac",
        .linkage = .static,
        .root_module = audio_dac_mod,
    });
    b.installArtifact(lib_audio_dac);

    // Layer 3: MemoryPlanner, ExpertLruCache, AsyncExpertDma, KvGdnPool, CudaGraphCache, Scheduler
    const runtime_mod = makeCppModule(b, target, optimize);
    runtime_mod.addCSourceFiles(.{ .files = &runtime_srcs, .flags = &cpp_flags });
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
    const drama3_mod = makeCppModule(b, target, optimize);
    drama3_mod.addCSourceFiles(.{ .files = &drama3_srcs, .flags = &cpp_flags });
    drama3_mod.linkLibrary(lib_runtime);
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
    const engine_mod = makeCppModule(b, target, optimize);
    engine_mod.addCSourceFiles(.{ .files = &api_srcs, .flags = &cpp_shared_build_flags });
    engine_mod.linkLibrary(lib_drama3);
    engine_mod.linkLibrary(lib_runtime);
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

    // Layer 6A: Standalone CLI (`orbiq-cli`)
    const cli_mod = makeCppModule(b, target, optimize);
    cli_mod.addCSourceFile(.{ .file = b.path("src/apps/orbiq_cli.cpp"), .flags = &cpp_shared_use_flags });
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
    const server_mod = makeCppModule(b, target, optimize);
    server_mod.addCSourceFiles(.{ .files = &server_srcs, .flags = &cpp_shared_use_flags });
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
    const bench_mod = makeCppModule(b, target, optimize);
    bench_mod.addCSourceFile(.{ .file = b.path("src/apps/orbiq_bench.cpp"), .flags = &cpp_shared_use_flags });
    bench_mod.linkLibrary(lib_engine);
    addOriginRPath(bench_mod, target);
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

    // Task 3 tests: `zig build test-cuda-rht` (Gate G2-RHT)
    const test_cuda_rht_step = b.step("test-cuda-rht", "Build and run live GPU RHT, Repack, and zero-spill AOT PTX tests");
    const rht_test_mod = makeCppModule(b, target, optimize);
    rht_test_mod.addCSourceFile(.{ .file = b.path("tests/test_cuda_rht.cpp"), .flags = &cpp_flags });
    rht_test_mod.linkLibrary(lib_cuda_base);
    rht_test_mod.linkLibrary(lib_core);
    const exe_test_rht = b.addExecutable(.{
        .name = "test_cuda_rht",
        .root_module = rht_test_mod,
    });
    const run_test_rht = b.addRunArtifact(exe_test_rht);
    test_cuda_rht_step.dependOn(&run_test_rht.step);

    // Task 4 tests: `zig build test-cuda-codecs` (Gate G2-CODECS)
    const test_cuda_codecs_step = b.step("test-cuda-codecs", "Build and run live GPU Q2/Q4 codec GEMV, prefill GEMM, embed gather, and MoE tests");
    const codecs_test_mod = makeCppModule(b, target, optimize);
    codecs_test_mod.addCSourceFile(.{ .file = b.path("tests/test_cuda_codecs.cpp"), .flags = &cpp_flags });
    codecs_test_mod.linkLibrary(lib_cuda_codecs);
    codecs_test_mod.linkLibrary(lib_cuda_base);
    codecs_test_mod.linkLibrary(lib_format);
    codecs_test_mod.linkLibrary(lib_core);
    const exe_test_codecs = b.addExecutable(.{
        .name = "test_cuda_codecs",
        .root_module = codecs_test_mod,
    });
    const run_test_codecs = b.addRunArtifact(exe_test_codecs);
    test_cuda_codecs_step.dependOn(&run_test_codecs.step);

    // Task 5 tests: `zig build test-cuda-ops` (Gate G2-OPS)
    const test_cuda_ops_step = b.step("test-cuda-ops", "Build and run live GPU DeltaNet, Attention, Norm/RoPE, and GPU RAS tests");
    const ops_test_mod = makeCppModule(b, target, optimize);
    ops_test_mod.addCSourceFile(.{ .file = b.path("tests/test_cuda_ops.cpp"), .flags = &cpp_flags });
    ops_test_mod.linkLibrary(lib_cuda_ops);
    ops_test_mod.linkLibrary(lib_cuda_base);
    ops_test_mod.linkLibrary(lib_core);
    const exe_test_ops = b.addExecutable(.{
        .name = "test_cuda_ops",
        .root_module = ops_test_mod,
    });
    const run_test_ops = b.addRunArtifact(exe_test_ops);
    test_cuda_ops_step.dependOn(&run_test_ops.step);

    // Task 6 tests: `zig build test-dac` (Gate G2-DAC)
    const test_dac_step = b.step("test-dac", "Build and run live GPU causal Modded-DAC decoder and transient encoder tests");
    const dac_test_mod = makeCppModule(b, target, optimize);
    dac_test_mod.addCSourceFile(.{ .file = b.path("tests/test_dac_gpu.cpp"), .flags = &cpp_flags });
    dac_test_mod.linkLibrary(lib_audio_dac);
    dac_test_mod.linkLibrary(lib_cuda_base);
    dac_test_mod.linkLibrary(lib_format);
    dac_test_mod.linkLibrary(lib_core);
    const exe_test_dac = b.addExecutable(.{
        .name = "test_dac_gpu",
        .root_module = dac_test_mod,
    });
    const run_test_dac = b.addRunArtifact(exe_test_dac);
    test_dac_step.dependOn(&run_test_dac.step);

    // Task 7 tests: `zig build test-runtime` (Gate G3-GRAPH-AND-TIERH)
    const test_runtime_step = b.step("test-runtime", "Build and run G3-GRAPH-AND-TIERH MemoryPlanner, CUDA Graph, Tier H LRU/DMA/Borrow, and Scheduler tests");
    const rt_test_mod = makeCppModule(b, target, optimize);
    rt_test_mod.addCSourceFile(.{ .file = b.path("tests/test_tierh_and_graph.cpp"), .flags = &cpp_flags });
    rt_test_mod.linkLibrary(lib_runtime);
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
    const run_test_rt = b.addRunArtifact(exe_test_rt);
    test_runtime_step.dependOn(&run_test_rt.step);

    // Task 8 tests: `zig build test-drama3`
    const test_drama3_step = b.step("test-drama3", "Build and run live GPU Drama3Runner batched prefill, MTP, RefPrefixCache, and async DAC tests");
    const drama3_test_mod = makeCppModule(b, target, optimize);
    drama3_test_mod.addCSourceFile(.{ .file = b.path("tests/test_drama3_runner.cpp"), .flags = &cpp_flags });
    drama3_test_mod.linkLibrary(lib_drama3);
    drama3_test_mod.linkLibrary(lib_runtime);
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
    const run_test_drama3 = b.addRunArtifact(exe_test_drama3);
    test_drama3_step.dependOn(&run_test_drama3.step);

    // Task 9 tests: `zig build test-api`
    const test_api_step = b.step("test-api", "Build and run C11 ABI DLL, cancellation, UTF-8, and live HTTP server tests");
    const api_test_mod = makeCppModule(b, target, optimize);
    api_test_mod.addCSourceFiles(.{ .files = &api_test_srcs, .flags = &cpp_shared_use_flags });
    api_test_mod.linkLibrary(lib_engine);
    api_test_mod.linkLibrary(lib_cuda_base);
    api_test_mod.linkLibrary(lib_core);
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
    const run_test_api = b.addRunArtifact(exe_test_api);
    test_api_step.dependOn(&run_test_api.step);

    // Task 10 tests: `zig build test-e2e` (Gate G4-E2E-DRAMA3 dual-bundle regression)
    const test_e2e_step = b.step("test-e2e", "Build and run G4-E2E-DRAMA3 (OQ2_M) C11 ABI E2E tests");
    const e2e_test_mod = makeCppModule(b, target, optimize);
    e2e_test_mod.addCSourceFile(.{ .file = b.path("tests/test_e2e_drama3.cpp"), .flags = &cpp_shared_use_flags });
    e2e_test_mod.linkLibrary(lib_engine);
    e2e_test_mod.linkLibrary(lib_core);
    const exe_test_e2e = b.addExecutable(.{
        .name = "test_e2e_drama3",
        .root_module = e2e_test_mod,
    });
    const run_test_e2e = b.addRunArtifact(exe_test_e2e);
    test_e2e_step.dependOn(&run_test_e2e.step);

    // Unified sequential full-suite runner: `zig build test-all`
    // Chains GPU test runs strictly one-at-a-time so 6 GB Tier H GPUs never OOM from concurrent tests.
    const test_all_step = b.step("test-all", "Build and sequentially run all C/C++/CUDA/Drama-3/API/E2E test suites");
    const seq_tests = [_]*std.Build.Step.Compile{
        exe_test_core,
        exe_test_c11,
        exe_test_fmt,
        exe_test_rht,
        exe_test_codecs,
        exe_test_ops,
        exe_test_dac,
        exe_test_rt,
        exe_test_drama3,
        exe_test_api,
        exe_test_e2e,
    };
    var prev_step: ?*std.Build.Step = null;
    for (seq_tests) |exe| {
        const run_step = b.addRunArtifact(exe);
        if (prev_step) |prev| {
            run_step.step.dependOn(prev);
        }
        prev_step = &run_step.step;
    }
    if (prev_step) |last| {
        test_all_step.dependOn(last);
    }
}
