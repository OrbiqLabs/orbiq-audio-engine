/*
 * Strict C11 ABI & Wire-Format Header + Shared-Library Symbol Verification
 * Compiled with `-std=c11 -Wall -Wextra -Werror -Wpedantic` and linked against `orbiq_engine`.
 */

#include "orbiq/engine.h"
#include "orbiq/omoe_format.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

/* Wire-format preamble ABI locks */
_Static_assert(sizeof(omoe_preamble_t) == 32u, "omoe_preamble_t size mismatch");
_Static_assert(offsetof(omoe_preamble_t, magic) == 0u, "magic offset");
_Static_assert(offsetof(omoe_preamble_t, version) == 8u, "version offset");
_Static_assert(offsetof(omoe_preamble_t, flags) == 12u, "flags offset");
_Static_assert(offsetof(omoe_preamble_t, header_len) == 16u, "header_len offset");
_Static_assert(offsetof(omoe_preamble_t, header_crc32) == 20u, "header_crc32 offset");
_Static_assert(offsetof(omoe_preamble_t, payload_offset) == 24u, "payload_offset offset");

/* Stable C11 Engine ABI v1 struct size & critical field offset locks (64-bit) */
_Static_assert(sizeof(orbiq_open_options_t) == 48u, "orbiq_open_options_t size mismatch");
_Static_assert(offsetof(orbiq_open_options_t, struct_size) == 0u, "opts.struct_size offset");
_Static_assert(offsetof(orbiq_open_options_t, tier) == 4u, "opts.tier offset");
_Static_assert(offsetof(orbiq_open_options_t, vram_budget_mb) == 8u, "opts.vram_budget_mb offset");
_Static_assert(offsetof(orbiq_open_options_t, dac_chunk_frames) == 40u, "opts.dac_chunk_frames offset");

_Static_assert(sizeof(orbiq_model_info_t) == 352u, "orbiq_model_info_t size mismatch");
_Static_assert(offsetof(orbiq_model_info_t, tensor_count) == 16u, "info.tensor_count offset");
_Static_assert(offsetof(orbiq_model_info_t, model_file_bytes) == 72u, "info.model_file_bytes offset");
_Static_assert(offsetof(orbiq_model_info_t, vram_used_bytes) == 80u, "info.vram_used_bytes offset");
_Static_assert(offsetof(orbiq_model_info_t, vram_budget_bytes) == 88u, "info.vram_budget_bytes offset");
_Static_assert(offsetof(orbiq_model_info_t, architecture) == 96u, "info.architecture offset");

_Static_assert(sizeof(orbiq_gen_params_t) == 40u, "orbiq_gen_params_t size mismatch");
_Static_assert(offsetof(orbiq_gen_params_t, seed) == 24u, "gen.seed offset");
_Static_assert(offsetof(orbiq_gen_params_t, stop_token_id) == 32u, "gen.stop_token_id offset");

_Static_assert(sizeof(orbiq_telemetry_t) == 112u, "orbiq_telemetry_t size mismatch");
_Static_assert(offsetof(orbiq_telemetry_t, ttfa_ms) == 32u, "tel.ttfa_ms offset");
_Static_assert(offsetof(orbiq_telemetry_t, peak_vram_bytes) == 72u, "tel.peak_vram_bytes offset");
_Static_assert(offsetof(orbiq_telemetry_t, gpu_temp_c) == 108u, "tel.gpu_temp_c offset");

#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || defined(_M_ARM64)
_Static_assert(sizeof(orbiq_tts_params_t) == 72u, "orbiq_tts_params_t 64-bit size mismatch");
_Static_assert(offsetof(orbiq_tts_params_t, seed) == 32u, "tts.seed offset");
_Static_assert(offsetof(orbiq_tts_params_t, reference_wav_path) == 40u, "tts.reference_wav_path offset");
_Static_assert(offsetof(orbiq_tts_params_t, reference_wav_len) == 64u, "tts.reference_wav_len offset");
#endif

int main(void) {
    omoe_preamble_t pre;
    memset(&pre, 0, sizeof(pre));
    memcpy(pre.magic, OMOE_MAGIC, OMOE_MAGIC_LEN);
    pre.version = OMOE_VERSION;
    pre.flags = OMOE_FLAG_HAS_ZERO_MASK;
    pre.payload_offset = omoe_align_up(OMOE_PREAMBLE_SIZE + 17u, OMOE_ALIGNMENT);

    if (pre.payload_offset != 64u) {
        fprintf(stderr, "FAIL: omoe_align_up returned %llu\n",
                (unsigned long long)pre.payload_offset);
        return 1;
    }

    /* Live shared-library symbol & default-initializer checks */
    if (orbiq_abi_version() != ORBIQ_ABI_VERSION) {
        fprintf(stderr, "FAIL: orbiq_abi_version() returned %u (expected %u)\n",
                orbiq_abi_version(), ORBIQ_ABI_VERSION);
        return 1;
    }

    if (ORBIQ_ABI_VERSION != 1u || ORBIQ_OK != 0 || ORBIQ_ERR_CORRUPT_FORMAT >= 0) {
        fprintf(stderr, "FAIL: ABI constants mismatch\n");
        return 1;
    }

    const char* ok_str = orbiq_status_string(ORBIQ_OK);
    const char* unsup_str = orbiq_status_string(ORBIQ_ERR_UNSUPPORTED);
    if (!ok_str || ok_str[0] == '\0' || !unsup_str || unsup_str[0] == '\0') {
        fprintf(stderr, "FAIL: orbiq_status_string returned empty\n");
        return 1;
    }

    orbiq_open_options_t opts;
    memset(&opts, 0xA5, sizeof(opts));
    orbiq_open_options_default(&opts);
    if (opts.struct_size != (uint32_t)sizeof(opts) || opts.tier != (uint32_t)ORBIQ_TIER_AUTO) {
        fprintf(stderr, "FAIL: orbiq_open_options_default bad struct_size/tier\n");
        return 1;
    }

    orbiq_tts_params_t tts;
    memset(&tts, 0xA5, sizeof(tts));
    orbiq_tts_params_default(&tts);
    if (tts.struct_size != (uint32_t)sizeof(tts) || tts.max_audio_frames != 512u ||
        tts.reference_wav_path != NULL || tts.reference_wav_bytes != NULL) {
        fprintf(stderr, "FAIL: orbiq_tts_params_default mismatch\n");
        return 1;
    }

    orbiq_gen_params_t gen;
    memset(&gen, 0xA5, sizeof(gen));
    orbiq_gen_params_default(&gen);
    if (gen.struct_size != (uint32_t)sizeof(gen) || gen.stop_token_id != -1) {
        fprintf(stderr, "FAIL: orbiq_gen_params_default mismatch\n");
        return 1;
    }

    /* Null-argument ABI safety checks against linked shared library */
    orbiq_model_info_t info;
    memset(&info, 0, sizeof(info));
    info.struct_size = (uint32_t)sizeof(info);
    if (orbiq_inspect_path(NULL, &info) != ORBIQ_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: orbiq_inspect_path(NULL, &info) expected ORBIQ_ERR_INVALID_ARG\n");
        return 1;
    }
    if (orbiq_verify_path(NULL, 0) != ORBIQ_ERR_INVALID_ARG) {
        fprintf(stderr, "FAIL: orbiq_verify_path(NULL, 0) expected ORBIQ_ERR_INVALID_ARG\n");
        return 1;
    }
    orbiq_engine_t* eng = NULL;
    if (orbiq_engine_open(NULL, &opts, &eng) != ORBIQ_ERR_INVALID_ARG || eng != NULL) {
        fprintf(stderr, "FAIL: orbiq_engine_open(NULL) expected ORBIQ_ERR_INVALID_ARG\n");
        return 1;
    }
    const char* last_err = orbiq_last_error();
    if (!last_err || last_err[0] == '\0') {
        fprintf(stderr, "FAIL: orbiq_last_error() empty after invalid open\n");
        return 1;
    }
    orbiq_engine_close(NULL);
    orbiq_session_close(NULL);

    printf("PASS: test_c11_abi (linked orbiq_engine, ABI v%u, sizeof(model_info)=%zu, sizeof(tts)=%zu)\n",
           orbiq_abi_version(), sizeof(orbiq_model_info_t), sizeof(orbiq_tts_params_t));
    return 0;
}
