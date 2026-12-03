/*
 * Strict C11 ABI & Wire-Format Header Verification
 * Compiled with `-std=c11 -Wall -Wextra -Werror -Wpedantic`.
 */

#include "orbiq/engine.h"
#include "orbiq/omoe_format.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(omoe_preamble_t) == 32u, "omoe_preamble_t size mismatch");
_Static_assert(offsetof(omoe_preamble_t, magic) == 0u, "magic offset");
_Static_assert(offsetof(omoe_preamble_t, version) == 8u, "version offset");
_Static_assert(offsetof(omoe_preamble_t, flags) == 12u, "flags offset");
_Static_assert(offsetof(omoe_preamble_t, header_len) == 16u, "header_len offset");
_Static_assert(offsetof(omoe_preamble_t, header_crc32) == 20u, "header_crc32 offset");
_Static_assert(offsetof(omoe_preamble_t, payload_offset) == 24u, "payload_offset offset");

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

    orbiq_open_options_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.struct_size = (uint32_t)sizeof(opts);
    opts.tier = (uint32_t)ORBIQ_TIER_AUTO;

    orbiq_tts_params_t tts;
    memset(&tts, 0, sizeof(tts));
    tts.struct_size = (uint32_t)sizeof(tts);

    orbiq_telemetry_t tel;
    memset(&tel, 0, sizeof(tel));
    tel.struct_size = (uint32_t)sizeof(tel);

    orbiq_model_info_t info;
    memset(&info, 0, sizeof(info));
    info.struct_size = (uint32_t)sizeof(info);

    if (ORBIQ_ABI_VERSION != 1u || ORBIQ_OK != 0 || ORBIQ_ERR_CORRUPT_FORMAT >= 0) {
        fprintf(stderr, "FAIL: ABI constants mismatch\n");
        return 1;
    }

    printf("PASS: test_c11_abi (sizeof(omoe_preamble_t)=%zu, ABI v%u)\n",
           sizeof(omoe_preamble_t), ORBIQ_ABI_VERSION);
    return 0;
}
