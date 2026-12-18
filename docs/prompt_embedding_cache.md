# Two-Tier Prompt Embedding Cache (RAM + Disk)

In `Staged (TE -> DiT -> VAE)` mode (auto-enabled for BF16 and FP8 checkpoints on 16 GB GPUs), every generation cold-loads **Qwen3-VL-4B FP8** (`4.88 GiB`), runs the 36-layer prefill to tap 12 hidden states `[L_out, 12, 2560]` BF16, and immediately unloads the encoder to free VRAM for the DiT. That single stage costs **~9–13 seconds** per prompt—even when iterating on seeds, resolutions, step counts, CFG, or LoRA strengths with the exact same prompt.

---

## Design ([main.cpp](../src/main.cpp))

`PromptEmbeddingCache` caches the compact post-drop tapped hidden states (`[L_out, 12, 2560]` BF16, typically **1–15 MiB** per prompt) across two tiers:

1. **Tier 1 — In-Memory Map (up to 16 entries)**: Sub-millisecond hit for repeated prompts in `--serve` and `--interactive` sessions.
2. **Tier 2 — Temp-Directory Binary Cache (`%TEMP%/fast_krea_prompt_cache/<fnv1a64>.fkpc`)**: Persists across separate CLI invocations without polluting the repository or `models/` directory.

### Cache Key & Validation
- Key = 64-bit FNV-1a hash of `<te_filename>|<te_file_size>|<prompt>`.
- Every `.fkpc` file stores a `PromptCacheHeader` (`magic = "FKPC"`, `version = 1`, `key_hash`, `tokens_in`, `tokens_out`, `payload_bytes`) verified before upload to GPU.
- Supports both positive and negative prompts (CFG).
- Enabled by default; pass `--no-prompt-cache` to bypass.

---

## Verification (`--staged`, 512×512, Seed 42)

| Run | Qwen3-VL Load + Encode | Latent Parity | Total E2E |
| :--- | :---: | :---: | :---: |
| **Run 1 (Cold Miss)** | `12,960.3 ms` | `mean=-0.020 std=0.768 nan=0` | `27.01 s` |
| **Run 2 (Disk Cache Hit)** | **`1.1 ms`** (skipped load & encode) | **`mean=-0.020 std=0.768 nan=0`** (Bit-exact) | **`16.60 s`** |
