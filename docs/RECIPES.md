# Orbiq Quantization Standard — Codecs, Recipes (`OQ<bits>_<tier>`) & `-OMOE` Repos

Orbiq separates **tensor-level compression codecs** from **model-level mixed-precision recipes** and distributes multiple quantized variants inside one shared model repository (matching the GGUF multi-quant convention).

---

## 1. Tensor-Level Codec IDs (Stored in `.omoe` Headers)

Every tensor stored in a `.omoe` v1 container declares its exact mathematical codec ID so readers and runtimes know the exact decode kernel without heuristics:

| Codec ID | Mathematical Meaning | Bits/Weight (`bpw_linear`) | SMEM LUT | Drama-3 `W`-SQNR | Role |
|---|---|---:|---:|---:|---|
| **`Q2_IHT_F12`** | 2-bit **I**rwin-**H**all **T**rellis (order-4 Gaussian SWAR ALU), Coprime **F**old-**12** (`L=16, F_SH=5`) | `2.015625` | **`0 B`** | `11.542 dB` | Primary 2-bit MoE routed experts |
| **`Q2_IHT2`** | 2-bit **I**rwin-**H**all **T**rellis (order-2 Triangular 3-op SWAR ALU, `L=16`) | `2.015625` | **`0 B`** | `11.442 dB` | Max-speed 2-bit MoE routed experts |
| **`Q4_KWT_L16`** | 4-bit **K**ronecker-**W**eyl (`* 0x9E3779B1u`) **T**rellis (`L=16`, 2048-entry Weyl-EM Gaussian LUT) | `4.0625` | `4,096 B` | `23.674 dB` | Shared experts, dense linear layers, text embeddings, & 4-bit MoE |
| **`RAW`** | Untouched IEEE-754 `FP16` or `FP32` | `16` / `32` | `0 B` | Lossless | Routers, norms, audio codebooks, acoustic MTP heads, `conv1d` |

> **Why `IHT` vs. `KWT`?**
> `Q4_KWT_L16` uses a golden-ratio Kronecker-Weyl multiplier (`0x9E3779B1u = floor(2^32 / phi)`) to hash 16-bit trellis states into a 2048-entry Weyl-EM table (`KWT`). The 2-bit lookup-free ALU codecs (`Q2_IHT_F12`, `Q2_IHT2`) do not use Kronecker-Weyl tables — they synthesize Gaussian/Triangular weights directly in registers via Irwin-Hall sums (`IHT`) with zero shared-memory LUT.
>
> **Backward Compatibility:** `OmoeReader` and `orbiq-moe` continue to recognize legacy v1 aliases (`Q2_KWT_ALU_F12` → `Q2_IHT_F12`, `Q2_KWT_ALU_IH2` → `Q2_IHT2`) when reading older `.omoe` files.

---

## 2. Model-Level Declarative Recipes (`OQ<bits>_<tier>`)

Recipes combine tensor-level codecs into reproducible mixed-precision policies for both **MoE** and **Dense** transformer models (defined as declarative JSON files in `orbiq-moe/recipes/*.json`):

| Recipe | Routed MoE | Shared Expert | Dense Linear (Attn / SSM / MTP) | Text `embed_tokens` & `lm_head` | Audio Codebooks, MTP Heads, Routers & Norms | Target Models | Target GPU VRAM (Drama-3-35B) |
|---|---|---|---|---|---|---|---|
| **`OQ2_S`** | `Q2_IHT2` (`L16_FULL65K`) | `Q4_KWT_L16` | `Q4_KWT_L16` | `Q4_KWT_L16` | Lossless `FP16` / `FP32` | MoE | 6–12 GB (`~9.68 GiB`) |
| **`OQ2_M`** *(Primary)* | `Q2_IHT_F12` (`L16_FSH5`) | `Q4_KWT_L16` | `Q4_KWT_L16` | `Q4_KWT_L16` | Lossless `FP16` / `FP32` | MoE | 6–12 GB (`9.68 GiB`) |
| **`OQ2_L`** | `Q2_IHT_F12` (`L16_FSH5`) | `Q4_KWT_L16` | `Q4_KWT_L16` | **Lossless `FP16`** | Lossless `FP16` / `FP32` | MoE | 12–16 GB (`~10.6 GiB`) |
| **`OQ2_XL`** | `Q2_IHT_F12` (`L16_FSH5`) | `Q4_KWT_L16` | **Lossless `FP16`** | **Lossless `FP16`** | Lossless `FP16` / `FP32` | MoE | 16–24 GB (`~13.8 GiB`) |
| **`OQ4_M`** | `Q4_KWT_L16` (`V1_L16_WEYL_EM`) | `Q4_KWT_L16` | `Q4_KWT_L16` | `Q4_KWT_L16` | Lossless `FP16` / `FP32` | MoE & Dense | 20–24 GB (`~17.8 GiB`) |
| **`OQ4_L`** | `Q4_KWT_L16` (`V1_L16_WEYL_EM`) | `Q4_KWT_L16` | `Q4_KWT_L16` | **Lossless `FP16`** | Lossless `FP16` / `FP32` | MoE & Dense | 24 GB+ (`~18.7 GiB`) |

Legacy CLI/recipe aliases (`q2-pro` → `OQ2_M`, `q4-studio` → `OQ4_L`) are resolved automatically.

---

## 3. Single-Repo Multi-Quant Distribution (`<org>/<model>-OMOE`)

Instead of scattering separate repositories per quantization level and duplicating multi-gigabyte companions (`codec.pth`, `tokenizer.json`, `config.json`), Orbiq follows the single-repo multi-quant layout:

```text
OrbiqProject/drama-3-OMOE/
├── drama-3-OQ2_M.omoe      # Primary 2-bit MoE + 4-bit dense binary (9.68 GiB)
├── drama-3-OQ4_L.omoe      # Future 4-bit near-lossless binary (planned)
├── codec.pth               # Shared FP16 44.1 kHz DAC vocoder (1.74 GiB)
├── config.json             # Shared model architecture config
├── tokenizer.json          # Shared BPE tokenizer + templates
├── manifest.sha256.json    # Multi-quant schema 1.1.0 SHA-256 index
├── LICENSE
└── README.md
```

### Loading Specific Quants

- **Python SDK (downloads only the selected `.omoe` + shared companions):**
  ```python
  from orbiq_engine import OrbiqEngine

  # Explicit quant argument
  engine = OrbiqEngine.from_pretrained("OrbiqProject/drama-3-OMOE", quant="OQ2_M")

  # Or shorthand "<repo>:<QUANT>"
  engine = OrbiqEngine.from_pretrained("OrbiqProject/drama-3-OMOE:OQ2_M")
  ```
- **CLI / Server / Benchmark:**
  ```bash
  # Explicit --quant flag
  orbiq-cli --tts --model /path/to/drama-3-OMOE --quant OQ2_M --prompt "Hello!" --out out.wav

  # Shorthand "<dir>:<QUANT>" or direct .omoe path
  orbiq-cli --inspect /path/to/drama-3-OMOE:OQ2_M --json
  orbiq-cli --inspect /path/to/drama-3-OMOE/drama-3-OQ2_M.omoe --json

  # Auto-discovery when a bundle directory contains a single *.omoe (or manifest default_quant)
  orbiq-cli --inspect /path/to/drama-3-OMOE --json
  ```
