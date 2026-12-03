/*
 * Orbiq Engine — Stable Public C11 Runtime ABI (`orbiq_engine.dll` / `liborbiq_engine.so`)
 *
 * Compatibility: Strict C11 (`-std=c11 -Wall -Wextra -Werror -Wpedantic`)
 *                and C++20 (`-std=c++20 -Wall -Wextra -Werror`).
 */

#ifndef ORBIQ_ENGINE_H
#define ORBIQ_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#include "orbiq/omoe_format.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(ORBIQ_BUILD_SHARED)
#    define ORBIQ_API __declspec(dllexport)
#  elif defined(ORBIQ_USE_SHARED)
#    define ORBIQ_API __declspec(dllimport)
#  else
#    define ORBIQ_API
#  endif
#else
#  if defined(ORBIQ_BUILD_SHARED) && (defined(__GNUC__) || defined(__clang__))
#    define ORBIQ_API __attribute__((visibility("default")))
#  else
#    define ORBIQ_API
#  endif
#endif

#define ORBIQ_ABI_VERSION 1u

typedef enum orbiq_status {
    ORBIQ_OK                 =  0,
    ORBIQ_ERR_INVALID_ARG    = -1,
    ORBIQ_ERR_IO             = -2,
    ORBIQ_ERR_CORRUPT_FORMAT = -3,
    ORBIQ_ERR_UNSUPPORTED    = -4,
    ORBIQ_ERR_OOM            = -5,
    ORBIQ_ERR_CUDA           = -6,
    ORBIQ_ERR_NOT_FOUND      = -7,
    ORBIQ_ERR_CANCELLED      = -8,
    ORBIQ_ERR_INTERNAL       = -9
} orbiq_status_t;

typedef enum orbiq_tier {
    ORBIQ_TIER_AUTO = 0, /* Auto-select S / M / H from free CUDA VRAM          */
    ORBIQ_TIER_S    = 1, /* >= 24 GB GPU: 100% resident + full CUDA Graphs     */
    ORBIQ_TIER_M    = 2, /* 12-16 GB GPU: 100% resident + capped batch Graphs  */
    ORBIQ_TIER_H    = 3  /* 6-10 GB GPU:  Pinned core + GPU Expert LRU + DMA   */
} orbiq_tier_t;

typedef struct orbiq_engine  orbiq_engine_t;
typedef struct orbiq_session orbiq_session_t;

typedef struct orbiq_open_options {
    uint32_t struct_size;          /* Must equal sizeof(orbiq_open_options_t) */
    uint32_t tier;                 /* orbiq_tier_t (0 = ORBIQ_TIER_AUTO)      */
    uint32_t vram_budget_mb;       /* 0 = auto (<= 4900 MB on 6 GB WDDM)      */
    uint32_t max_seq_len;          /* 0 = model default                       */
    uint32_t max_batch_size;       /* 0 = auto per tier                       */
    int32_t  cuda_device_id;       /* 0 = default GPU                         */
    uint32_t verify_sha256;        /* 0 = header CRC32 + bounds, 1 = full     */
    uint32_t enable_uva_zero_copy; /* 0 = staged async DMA, 1 = UVA misses    */
    uint32_t disable_prefix_cache; /* 0 = enabled, 1 = disabled               */
    uint32_t disable_cuda_graph;   /* 0 = enabled on Tier S/M, 1 = eager      */
    uint32_t dac_chunk_frames;     /* 0 = auto (16 frames), else 8/16/...     */
    uint32_t reserved;
} orbiq_open_options_t;

typedef struct orbiq_model_info {
    uint32_t struct_size;          /* Must equal sizeof(orbiq_model_info_t)   */
    uint32_t format_version;       /* .omoe format_version (1)                */
    uint32_t flags;                /* .omoe preamble flags                    */
    uint32_t active_tier;          /* orbiq_tier_t                            */
    uint64_t tensor_count;
    uint32_t codec_table_count;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t moe_intermediate_size;
    uint32_t vocab_size;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t has_audio_codec;
    uint32_t max_batch_size;
    uint32_t lru_slot_count;
    uint32_t reserved;
    uint64_t model_file_bytes;
    uint64_t vram_used_bytes;
    uint64_t vram_budget_bytes;
    char     architecture[64];
    char     release_profile[64];
    char     default_moe_codec[64];
    char     shared_expert_codec[64];
} orbiq_model_info_t;

typedef struct orbiq_tts_params {
    uint32_t       struct_size;         /* Must equal sizeof(orbiq_tts_params_t)  */
    uint32_t       sample_rate;         /* 0 = model native (44100 Hz)            */
    float          temperature;
    float          top_p;
    uint32_t       top_k;
    float          repetition_penalty;
    uint32_t       max_audio_frames;
    uint32_t       reserved;
    uint64_t       seed;
    const char*    reference_wav_path;  /* Optional voice-clone reference WAV     */
    const char*    reference_text;      /* Optional transcript for reference WAV  */
    const uint8_t* reference_wav_bytes; /* Optional in-memory WAV bytes (HTTP)    */
    size_t         reference_wav_len;   /* Byte length of reference_wav_bytes     */
} orbiq_tts_params_t;

typedef struct orbiq_gen_params {
    uint32_t struct_size;        /* Must equal sizeof(orbiq_gen_params_t) */
    uint32_t max_new_tokens;
    float    temperature;
    float    top_p;
    uint32_t top_k;
    float    repetition_penalty;
    uint64_t seed;
    int32_t  stop_token_id;      /* < 0 uses model EOS                    */
    uint32_t reserved;
} orbiq_gen_params_t;

typedef struct orbiq_telemetry {
    uint32_t struct_size;        /* Must equal sizeof(orbiq_telemetry_t)  */
    uint32_t active_tier;        /* orbiq_tier_t                          */
    uint64_t prompt_tokens;
    uint64_t generated_tokens;
    uint64_t audio_samples;
    double   ttfa_ms;
    double   prefill_ms;
    double   decode_ms;
    double   tok_per_sec;
    double   audio_rtf;
    uint64_t peak_vram_bytes;
    uint64_t peak_ram_bytes;
    uint64_t expert_cache_hits;
    uint64_t expert_cache_misses;
    uint32_t gpu_clock_mhz;
    uint32_t gpu_temp_c;
} orbiq_telemetry_t;

/* Streaming PCM audio callback (mono float32 in [-1, 1]); return 0 to continue. */
typedef int (*orbiq_pcm_callback_t)(
    const float* pcm_samples,
    size_t       num_samples,
    uint32_t     sample_rate,
    void*        user_data
);

/* Streaming token callback; return 0 to continue or non-zero to cancel. */
typedef int (*orbiq_token_callback_t)(
    int32_t     token_id,
    const char* text_utf8,
    size_t      text_len,
    void*       user_data
);

ORBIQ_API uint32_t    orbiq_abi_version(void);
ORBIQ_API const char* orbiq_status_string(orbiq_status_t status);
ORBIQ_API const char* orbiq_last_error(void);

ORBIQ_API void orbiq_open_options_default(orbiq_open_options_t* out);
ORBIQ_API void orbiq_tts_params_default(orbiq_tts_params_t* out);
ORBIQ_API void orbiq_gen_params_default(orbiq_gen_params_t* out);

/* Offline inspection/verification without GPU allocation. */
ORBIQ_API orbiq_status_t orbiq_inspect_path(
    const char*         bundle_or_omoe_path,
    orbiq_model_info_t* out_info
);

ORBIQ_API orbiq_status_t orbiq_verify_path(
    const char* bundle_or_omoe_path,
    int         verify_all_sha256
);

/* Engine lifecycle & inference. */
ORBIQ_API orbiq_status_t orbiq_engine_open(
    const char*                 bundle_or_omoe_path,
    const orbiq_open_options_t* opts,
    orbiq_engine_t**            out_engine
);

ORBIQ_API void orbiq_engine_close(orbiq_engine_t* engine);

ORBIQ_API orbiq_status_t orbiq_engine_inspect(
    const orbiq_engine_t* engine,
    orbiq_model_info_t*   out_info
);

ORBIQ_API orbiq_status_t orbiq_engine_verify(
    const orbiq_engine_t* engine,
    int                   verify_all_sha256
);

ORBIQ_API orbiq_status_t orbiq_engine_synthesize_tts(
    orbiq_engine_t*           engine,
    const char*               text_utf8,
    size_t                    text_len,
    const orbiq_tts_params_t* params,
    orbiq_pcm_callback_t      pcm_cb,
    void*                     user_data,
    orbiq_telemetry_t*        out_telemetry
);

ORBIQ_API orbiq_status_t orbiq_engine_generate(
    orbiq_engine_t*           engine,
    const char*               prompt_utf8,
    size_t                    prompt_len,
    const orbiq_gen_params_t* params,
    orbiq_token_callback_t    tok_cb,
    void*                     user_data,
    orbiq_telemetry_t*        out_telemetry
);

ORBIQ_API orbiq_status_t orbiq_engine_last_telemetry(
    const orbiq_engine_t* engine,
    orbiq_telemetry_t*    out_telemetry
);

ORBIQ_API const char* orbiq_engine_last_error(const orbiq_engine_t* engine);

/* Per-request session handles (for concurrent server/batch callers). */
ORBIQ_API orbiq_status_t orbiq_session_create(
    orbiq_engine_t*   engine,
    orbiq_session_t** out_session
);

ORBIQ_API void orbiq_session_close(orbiq_session_t* session);

ORBIQ_API orbiq_status_t orbiq_session_synthesize_tts(
    orbiq_session_t*          session,
    const char*               text_utf8,
    size_t                    text_len,
    const orbiq_tts_params_t* params,
    orbiq_pcm_callback_t      pcm_cb,
    void*                     user_data,
    orbiq_telemetry_t*        out_telemetry
);

#ifdef __cplusplus
}
#endif

#endif /* ORBIQ_ENGINE_H */
