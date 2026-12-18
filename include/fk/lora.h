#pragma once

#include "fk/safetensors.h"

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace fk {

struct LoraSpec {
    std::string path;
    float strength = 1.0f;
};

// How LoRA deltas reach the model.
enum class LoraMode : uint8_t {
    // Fuse deltas into the weights at load time. Exact for BF16, but NVFP4/FP8 weights must be
    // re-quantized afterwards, which on NVFP4 keeps only ~13% of the delta.
    Merge = 0,
    // Keep quantized weights bit-exact and add `scale * B (A x)` as a BF16 side branch at runtime
    // (~1% extra FLOPs, zero quantization loss, strength can be changed per request).
    Side = 1,
};

struct LoraLayerDelta {
    const SafetensorsFile* sf = nullptr;
    const TensorInfo* lora_a = nullptr; // [rank, in_features]
    const TensorInfo* lora_b = nullptr; // [out_features, rank]
    int rank = 0;
    int out_features = 0;
    int in_features = 0;
    float scale = 1.0f; // strength * (alpha / rank)
};

// Target model architecture for LoRA key normalization.
enum class LoraArch : uint8_t {
    Krea2 = 0,
    Qwen21 = 1,
};

// Parse `<path>` or `<path>:<strength>` cleanly on Windows & POSIX.
// Only treats the substring after the last `:` as `:strength` if it is a valid
// finite float and NOT a Windows drive letter (e.g. `C:\...`).
bool parse_lora_spec(const std::string& arg, LoraSpec& out, std::string* err_out = nullptr);

// Normalize a raw LoRA module stem (without `.lora_A.weight` / `.lora_B.weight` / `.alpha`)
// into Krea-2's canonical native key (e.g. `blocks.0.attn.wq`, `first`, `txtfusion.projector`).
// Returns empty string if the stem is not a recognized Krea-2 linear layer.
std::string normalize_krea2_lora_key(const std::string& raw_stem);

// Normalize a raw LoRA module stem into Qwen-Image-2.1-Turbo's canonical native key
// (e.g. `transformer_blocks.0.attn.to_q`, `transformer_blocks.0.img_mlp.gate_layer`, `img_in`).
// Returns empty string if the stem is not a recognized Qwen-Image-2.1 linear layer.
std::string normalize_qwen21_lora_key(const std::string& raw_stem);

// Owns memory-mapped LoRA Safetensors files and groups matched layer deltas by canonical native key.
class LoraBundle {
public:
    LoraBundle() = default;
    ~LoraBundle() = default;

    LoraBundle(const LoraBundle&) = delete;
    LoraBundle& operator=(const LoraBundle&) = delete;

    bool load(
        const std::vector<LoraSpec>& specs,
        std::string* err_out = nullptr,
        LoraArch arch = LoraArch::Krea2);
    void clear() noexcept;

    const std::vector<LoraLayerDelta>* find_deltas(const std::string& canonical_key) const noexcept;

    size_t num_loras() const noexcept { return files_.size(); }
    size_t total_pairs_matched() const noexcept { return total_pairs_matched_; }
    size_t total_pairs_unmatched() const noexcept { return total_pairs_unmatched_; }
    const std::unordered_map<std::string, std::vector<LoraLayerDelta>>& layers() const noexcept { return layers_; }
    const std::vector<LoraSpec>& specs() const noexcept { return specs_; }

private:
    std::vector<LoraSpec> specs_;
    std::vector<std::unique_ptr<SafetensorsFile>> files_;
    std::unordered_map<std::string, std::vector<LoraLayerDelta>> layers_;
    size_t total_pairs_matched_ = 0;
    size_t total_pairs_unmatched_ = 0;
};

} // namespace fk
