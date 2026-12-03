#ifndef ORBIQ_MODELS_DRAMA3_DRAMA3_CONFIG_H
#define ORBIQ_MODELS_DRAMA3_DRAMA3_CONFIG_H

#include "format/omoe_reader.h"
#include "orbiq/engine.h"
#include "orbiq/omoe_format.h"

#include <cstdint>
#include <string>
#include <vector>

namespace orbiq::models::drama3 {

struct Drama3MtpConfig {
    bool     enabled                  = false;
    uint32_t shared_enrichment_layers = 4u;
    uint32_t residual_layers          = 9u;
    uint32_t num_codebooks            = 10u;
    uint32_t vq_backbone_codebooks    = 1u;
    uint32_t codebook_size            = 4096u;
    uint32_t residual_vocab_size      = 1024u;
    uint32_t n_head                   = 16u;
    uint32_t n_kv_head                = 2u;
    uint32_t head_dim                 = 256u;
    uint32_t intermediate_size        = 6144u;
    float    rope_theta               = 1e7f;
    float    partial_rotary_factor    = 0.25f;
    bool     rotary_interleaved       = true;
    bool     attn_output_gate         = true;
    bool     zero_centered_gamma      = true;
    float    norm_eps                 = 1e-6f;
};

struct Drama3Config {
    // Resolved local bundle file paths
    std::string bundle_dir;
    std::string omoe_path;
    std::string config_path;
    std::string tokenizer_path;
    std::string codec_path;
    bool        has_audio_codec = false;

    // Model identity & quantization profile
    std::string     architecture        = "FishOmniModel";
    std::string     release_profile     = "q2-pro";
    std::string     default_moe_codec   = "Q2_KWT_ALU_F12";
    std::string     shared_expert_codec = "Q4_KWT_L16";
    omoe_codec_id_t moe_codec_id        = OMOE_CODEC_Q2_KWT_ALU_F12;
    omoe_codec_id_t shared_codec_id     = OMOE_CODEC_Q4_KWT_L16;

    // Backbone dimensions (defaults match Fish Drama-3-35B)
    uint32_t num_layers                     = 40u;
    uint32_t hidden_size                    = 2048u;
    uint32_t vocab_size                     = 252288u;
    uint32_t num_attention_heads            = 16u;
    uint32_t num_key_value_heads            = 2u;
    uint32_t head_dim                       = 256u;
    bool     attn_output_gate               = true;
    bool     use_qk_norm                    = true;
    float    partial_rotary_factor          = 0.25f;
    float    rope_theta                     = 1e7f;
    bool     rotary_interleaved             = false;
    uint32_t linear_num_k_heads             = 16u;
    uint32_t linear_num_v_heads             = 32u;
    uint32_t linear_key_head_dim            = 128u;
    uint32_t linear_val_head_dim            = 128u;
    uint32_t linear_conv_kernel_dim         = 4u;
    uint32_t num_experts                    = 256u;
    uint32_t top_k                          = 8u;
    uint32_t moe_intermediate_size          = 512u;
    uint32_t shared_expert_intermediate     = 512u;
    bool     norm_topk_prob                 = true;
    bool     has_shared_expert_gate         = true;
    bool     zero_centered_rmsnorm          = true;
    bool     tie_word_embeddings            = false;
    float    rms_norm_eps                   = 1e-6f;
    uint32_t max_position_embeddings        = 262144u;

    // Special token IDs (Fish Drama-3 `reference-bracket-v1`)
    int32_t eos_token_id       = 248046;
    int32_t pad_token_id       = 248044;
    int32_t semantic_start_id  = 248099;
    int32_t semantic_end_id    = 252194;

    // Layer routing maps (`3:1` Gated DeltaNet : Full Attention)
    std::vector<uint8_t>  layer_is_full_attn;
    std::vector<uint32_t> kv_layer_index;
    std::vector<uint32_t> gdn_layer_index;
    uint32_t              num_full_attn_layers = 10u;
    uint32_t              num_deltanet_layers  = 30u;

    Drama3MtpConfig mtp{};

    uint32_t deltanet_conv_dim() const noexcept {
        return 2u * linear_num_k_heads * linear_key_head_dim +
               linear_num_v_heads * linear_val_head_dim;
    }
    uint32_t deltanet_v_dim() const noexcept {
        return linear_num_v_heads * linear_val_head_dim;
    }
    uint32_t semantic_vocab_count() const noexcept {
        return (semantic_end_id >= semantic_start_id)
            ? static_cast<uint32_t>(semantic_end_id - semantic_start_id + 1)
            : 4096u;
    }
    uint32_t semantic_head_rows() const noexcept {
        return 1u + semantic_vocab_count(); // row 0 = EOS, rows 1..4096 = semantic_start..end
    }
    uint32_t total_kv_layers() const noexcept {
        return num_full_attn_layers +
               (mtp.enabled ? (mtp.shared_enrichment_layers + mtp.residual_layers) : 0u);
    }

    static orbiq_status_t resolve_paths(
        const std::string& bundle_or_omoe_path,
        Drama3Config&      out,
        std::string*       err_out = nullptr
    );

    static orbiq_status_t load_from_bundle(
        const std::string&        bundle_or_omoe_path,
        const format::OmoeReader& reader,
        Drama3Config&             out,
        std::string*              err_out = nullptr
    );
};

} // namespace orbiq::models::drama3

#endif // ORBIQ_MODELS_DRAMA3_DRAMA3_CONFIG_H
