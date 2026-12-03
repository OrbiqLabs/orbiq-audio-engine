#include "core/wav_io.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace orbiq::core {
namespace {

constexpr double kPi = 3.14159265358979323846;

uint16_t rd_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

uint32_t rd_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

void wr_u16_le(std::vector<uint8_t>& dst, uint16_t v) {
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void wr_u32_le(std::vector<uint8_t>& dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

std::filesystem::path utf8_to_path(const std::string& path_utf8) {
    const std::u8string u8(reinterpret_cast<const char8_t*>(path_utf8.data()), path_utf8.size());
    return std::filesystem::path(u8);
}

} // namespace

std::vector<float> WavIo::resample_sinc(
    std::span<const float> src_mono,
    uint32_t               src_rate,
    uint32_t               dst_rate
) {
    if (src_mono.empty() || src_rate == 0u || dst_rate == 0u) return {};
    if (src_rate == dst_rate) {
        return std::vector<float>(src_mono.begin(), src_mono.end());
    }

    const size_t src_n = src_mono.size();
    const double ratio = static_cast<double>(dst_rate) / static_cast<double>(src_rate);
    const size_t dst_n = std::max<size_t>(
        1u, static_cast<size_t>(std::llround(static_cast<double>(src_n) * ratio)));

    // Anti-aliasing low-pass cutoff when downsampling; unity when upsampling.
    const double cutoff = std::min(1.0, ratio);
    constexpr int kHalfLobes = 16;
    const double support = static_cast<double>(kHalfLobes) / cutoff;
    const int radius = static_cast<int>(std::ceil(support));

    std::vector<float> out(dst_n, 0.0f);
    for (size_t i = 0u; i < dst_n; ++i) {
        const double center = static_cast<double>(i) / ratio;
        const int c_idx = static_cast<int>(std::floor(center));
        const int j0 = std::max(0, c_idx - radius);
        const int j1 = std::min(static_cast<int>(src_n) - 1, c_idx + radius);

        double acc = 0.0;
        double wsum = 0.0;
        for (int j = j0; j <= j1; ++j) {
            const double dx = center - static_cast<double>(j);
            const double norm = dx / support;
            if (std::abs(norm) >= 1.0) continue;
            const double win = 0.5 * (1.0 + std::cos(kPi * norm));
            const double x = kPi * cutoff * dx;
            const double sinc = (std::abs(x) < 1e-12) ? 1.0 : (std::sin(x) / x);
            const double w = win * sinc;
            acc += static_cast<double>(src_mono[static_cast<size_t>(j)]) * w;
            wsum += w;
        }
        const double sample = (wsum > 1e-12) ? (acc / wsum) : 0.0;
        out[i] = static_cast<float>(std::clamp(sample, -1.0, 1.0));
    }
    return out;
}

orbiq_status_t WavIo::read_mono_44k1(
    std::span<const uint8_t> wav_bytes,
    std::vector<float>&      out_f32,
    WavInfo*                 out_src_info,
    std::string*             err_out
) {
    out_f32.clear();
    if (wav_bytes.size() < 44u ||
        std::memcmp(wav_bytes.data(), "RIFF", 4u) != 0 ||
        std::memcmp(wav_bytes.data() + 8u, "WAVE", 4u) != 0) {
        if (err_out) *err_out = "WavIo: invalid RIFF/WAVE header";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    uint16_t audio_fmt = 0u;
    uint16_t channels = 0u;
    uint32_t sample_rate = 0u;
    uint16_t bits_per_sample = 0u;
    const uint8_t* data_ptr = nullptr;
    uint32_t data_len = 0u;

    size_t off = 12u;
    while (off + 8u <= wav_bytes.size()) {
        const uint32_t chunk_sz = rd_u32_le(wav_bytes.data() + off + 4u);
        const size_t body = off + 8u;
        if (chunk_sz > wav_bytes.size() - body) break;
        if (std::memcmp(wav_bytes.data() + off, "fmt ", 4u) == 0 && chunk_sz >= 16u) {
            audio_fmt       = rd_u16_le(wav_bytes.data() + body);
            channels        = rd_u16_le(wav_bytes.data() + body + 2u);
            sample_rate     = rd_u32_le(wav_bytes.data() + body + 4u);
            bits_per_sample = rd_u16_le(wav_bytes.data() + body + 14u);
            if (audio_fmt == 0xFFFEu && chunk_sz >= 40u) {
                // WAVE_FORMAT_EXTENSIBLE: SubFormat tag is first 2 bytes at offset 24.
                audio_fmt = rd_u16_le(wav_bytes.data() + body + 24u);
            }
        } else if (std::memcmp(wav_bytes.data() + off, "data", 4u) == 0) {
            data_ptr = wav_bytes.data() + body;
            data_len = chunk_sz;
        }
        const size_t padded = static_cast<size_t>(chunk_sz) + (chunk_sz & 1u);
        if (padded > wav_bytes.size() - body) break;
        off = body + padded;
    }

    if (!data_ptr || data_len == 0u || channels == 0u || sample_rate == 0u ||
        (audio_fmt != 1u && audio_fmt != 3u) ||
        (bits_per_sample != 16u && bits_per_sample != 24u && bits_per_sample != 32u)) {
        if (err_out) *err_out = "WavIo: unsupported or malformed fmt/data chunks";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }
    if (audio_fmt == 3u && bits_per_sample != 32u) {
        if (err_out) *err_out = "WavIo: only 32-bit IEEE float WAV is supported";
        return ORBIQ_ERR_UNSUPPORTED;
    }

    const uint32_t bps_bytes = bits_per_sample / 8u;
    const uint32_t frame_bytes = static_cast<uint32_t>(channels) * bps_bytes;
    const size_t n_frames = static_cast<size_t>(data_len) / frame_bytes;
    if (n_frames == 0u) {
        if (err_out) *err_out = "WavIo: WAV contains zero audio frames";
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }

    if (out_src_info) {
        out_src_info->sample_rate     = sample_rate;
        out_src_info->channels        = channels;
        out_src_info->bits_per_sample = bits_per_sample;
        out_src_info->audio_format    = audio_fmt;
        out_src_info->num_frames      = n_frames;
    }

    std::vector<float> mono(n_frames, 0.0f);
    for (size_t i = 0u; i < n_frames; ++i) {
        double sum = 0.0;
        for (uint16_t ch = 0u; ch < channels; ++ch) {
            const uint8_t* sp = data_ptr + i * frame_bytes + static_cast<size_t>(ch) * bps_bytes;
            double v = 0.0;
            if (audio_fmt == 3u) {
                float f = 0.0f;
                std::memcpy(&f, sp, sizeof(float));
                v = std::isfinite(f) ? static_cast<double>(f) : 0.0;
            } else if (bits_per_sample == 16u) {
                const int16_t s = static_cast<int16_t>(rd_u16_le(sp));
                v = static_cast<double>(s) / 32768.0;
            } else if (bits_per_sample == 24u) {
                int32_t s = static_cast<int32_t>(sp[0]) |
                            (static_cast<int32_t>(sp[1]) << 8) |
                            (static_cast<int32_t>(sp[2]) << 16);
                if (s & 0x800000) s |= ~0xFFFFFF;
                v = static_cast<double>(s) / 8388608.0;
            } else {
                const int32_t s = static_cast<int32_t>(rd_u32_le(sp));
                v = static_cast<double>(s) / 2147483648.0;
            }
            sum += v;
        }
        mono[i] = static_cast<float>(std::clamp(sum / static_cast<double>(channels), -1.0, 1.0));
    }

    if (sample_rate == kTargetSampleRate) {
        out_f32 = std::move(mono);
    } else {
        out_f32 = resample_sinc(mono, sample_rate, kTargetSampleRate);
    }
    return ORBIQ_OK;
}

orbiq_status_t WavIo::read_mono_44k1(
    const std::string&  path_utf8,
    std::vector<float>& out_f32,
    WavInfo*            out_src_info,
    std::string*        err_out
) {
    out_f32.clear();
    std::ifstream ifs(utf8_to_path(path_utf8), std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err_out) *err_out = "WavIo: failed opening file: " + path_utf8;
        return ORBIQ_ERR_IO;
    }
    const std::streamoff fsz = ifs.tellg();
    if (fsz <= 0) {
        if (err_out) *err_out = "WavIo: empty WAV file: " + path_utf8;
        return ORBIQ_ERR_CORRUPT_FORMAT;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(fsz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), fsz)) {
        if (err_out) *err_out = "WavIo: failed reading file: " + path_utf8;
        return ORBIQ_ERR_IO;
    }
    return read_mono_44k1(buf, out_f32, out_src_info, err_out);
}

orbiq_status_t WavIo::encode_pcm16_bytes(
    std::span<const float> pcm_f32,
    uint32_t               sample_rate,
    std::vector<uint8_t>&  out_wav_bytes,
    std::string*           err_out
) {
    out_wav_bytes.clear();
    if (sample_rate == 0u) {
        if (err_out) *err_out = "WavIo: sample_rate must be > 0";
        return ORBIQ_ERR_INVALID_ARG;
    }
    const uint64_t data_bytes64 = static_cast<uint64_t>(pcm_f32.size()) * 2ULL;
    if (data_bytes64 > 0xFFFFFFFFULL - 36ULL) {
        if (err_out) *err_out = "WavIo: PCM buffer exceeds RIFF 4 GiB limit";
        return ORBIQ_ERR_INVALID_ARG;
    }
    const uint32_t data_bytes = static_cast<uint32_t>(data_bytes64);
    out_wav_bytes.reserve(44u + static_cast<size_t>(data_bytes));

    out_wav_bytes.insert(out_wav_bytes.end(), {'R', 'I', 'F', 'F'});
    wr_u32_le(out_wav_bytes, 36u + data_bytes);
    out_wav_bytes.insert(out_wav_bytes.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
    wr_u32_le(out_wav_bytes, 16u);
    wr_u16_le(out_wav_bytes, 1u);               // PCM
    wr_u16_le(out_wav_bytes, 1u);               // Mono
    wr_u32_le(out_wav_bytes, sample_rate);
    wr_u32_le(out_wav_bytes, sample_rate * 2u); // ByteRate
    wr_u16_le(out_wav_bytes, 2u);               // BlockAlign
    wr_u16_le(out_wav_bytes, 16u);              // BitsPerSample
    out_wav_bytes.insert(out_wav_bytes.end(), {'d', 'a', 't', 'a'});
    wr_u32_le(out_wav_bytes, data_bytes);

    for (float x : pcm_f32) {
        const float clamped = std::isfinite(x) ? std::clamp(x, -1.0f, 1.0f) : 0.0f;
        const long q = std::lround(static_cast<double>(clamped) * 32767.0);
        const int16_t s = static_cast<int16_t>(std::clamp(q, -32768L, 32767L));
        wr_u16_le(out_wav_bytes, static_cast<uint16_t>(s));
    }
    return ORBIQ_OK;
}

orbiq_status_t WavIo::write_pcm16(
    const std::string&     path_utf8,
    std::span<const float> pcm_f32,
    uint32_t               sample_rate,
    std::string*           err_out
) {
    std::vector<uint8_t> wav;
    const orbiq_status_t st = encode_pcm16_bytes(pcm_f32, sample_rate, wav, err_out);
    if (st != ORBIQ_OK) return st;

    std::ofstream ofs(utf8_to_path(path_utf8), std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err_out) *err_out = "WavIo: failed creating output file: " + path_utf8;
        return ORBIQ_ERR_IO;
    }
    ofs.write(reinterpret_cast<const char*>(wav.data()), static_cast<std::streamsize>(wav.size()));
    if (!ofs) {
        if (err_out) *err_out = "WavIo: failed writing WAV file: " + path_utf8;
        return ORBIQ_ERR_IO;
    }
    return ORBIQ_OK;
}

orbiq_status_t WavIo::write_float32(
    const std::string&     path_utf8,
    std::span<const float> pcm_f32,
    uint32_t               sample_rate,
    std::string*           err_out
) {
    if (sample_rate == 0u) {
        if (err_out) *err_out = "WavIo: sample_rate must be > 0";
        return ORBIQ_ERR_INVALID_ARG;
    }
    const uint64_t data_bytes64 = static_cast<uint64_t>(pcm_f32.size()) * 4ULL;
    if (data_bytes64 > 0xFFFFFFFFULL - 36ULL) {
        if (err_out) *err_out = "WavIo: PCM buffer exceeds RIFF 4 GiB limit";
        return ORBIQ_ERR_INVALID_ARG;
    }
    const uint32_t data_bytes = static_cast<uint32_t>(data_bytes64);
    std::vector<uint8_t> wav;
    wav.reserve(44u + static_cast<size_t>(data_bytes));

    wav.insert(wav.end(), {'R', 'I', 'F', 'F'});
    wr_u32_le(wav, 36u + data_bytes);
    wav.insert(wav.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
    wr_u32_le(wav, 16u);
    wr_u16_le(wav, 3u);               // IEEE Float
    wr_u16_le(wav, 1u);               // Mono
    wr_u32_le(wav, sample_rate);
    wr_u32_le(wav, sample_rate * 4u); // ByteRate
    wr_u16_le(wav, 4u);               // BlockAlign
    wr_u16_le(wav, 32u);              // BitsPerSample
    wav.insert(wav.end(), {'d', 'a', 't', 'a'});
    wr_u32_le(wav, data_bytes);

    const size_t base = wav.size();
    wav.resize(base + static_cast<size_t>(data_bytes));
    if (!pcm_f32.empty()) {
        std::memcpy(wav.data() + base, pcm_f32.data(), static_cast<size_t>(data_bytes));
    }

    std::ofstream ofs(utf8_to_path(path_utf8), std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err_out) *err_out = "WavIo: failed creating output file: " + path_utf8;
        return ORBIQ_ERR_IO;
    }
    ofs.write(reinterpret_cast<const char*>(wav.data()), static_cast<std::streamsize>(wav.size()));
    if (!ofs) {
        if (err_out) *err_out = "WavIo: failed writing WAV file: " + path_utf8;
        return ORBIQ_ERR_IO;
    }
    return ORBIQ_OK;
}

} // namespace orbiq::core
