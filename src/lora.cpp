#include "fk/lora.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace fk {

namespace {

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

float read_lora_scalar(const SafetensorsFile& sf, const TensorInfo* ti, float fallback) noexcept {
    if (!ti) return fallback;
    const uint8_t* p = sf.data_ptr(*ti);
    if (!p) return fallback;
    if (ti->dtype == DType::F32 && ti->nbytes() >= 4) {
        float v = fallback;
        std::memcpy(&v, p, sizeof(float));
        return v;
    }
    if (ti->dtype == DType::BF16 && ti->nbytes() >= 2) {
        __nv_bfloat16 b{};
        std::memcpy(&b, p, sizeof(__nv_bfloat16));
        return __bfloat162float(b);
    }
    if (ti->dtype == DType::F16 && ti->nbytes() >= 2) {
        __half h{};
        std::memcpy(&h, p, sizeof(__half));
        return __half2float(h);
    }
    if (ti->dtype == DType::F64 && ti->nbytes() >= 8) {
        double v = fallback;
        std::memcpy(&v, p, sizeof(double));
        return static_cast<float>(v);
    }
    return fallback;
}

std::string map_block_sublayer(std::string_view sub) {
    // Support both dot-separated (Diffusers/native) and underscore-separated (Kohya) sublayer names
    if (sub == "attn.to_q" || sub == "attn.wq" || sub == "attn_to_q" || sub == "attn_wq") {
        return "attn.wq";
    }
    if (sub == "attn.to_k" || sub == "attn.wk" || sub == "attn_to_k" || sub == "attn_wk") {
        return "attn.wk";
    }
    if (sub == "attn.to_v" || sub == "attn.wv" || sub == "attn_to_v" || sub == "attn_wv") {
        return "attn.wv";
    }
    if (sub == "attn.to_gate" || sub == "attn.gate" || sub == "attn_to_gate" || sub == "attn_gate") {
        return "attn.gate";
    }
    if (sub == "attn.to_out.0" || sub == "attn.wo" || sub == "attn_to_out_0" || sub == "attn_wo") {
        return "attn.wo";
    }
    if (sub == "ff.gate" || sub == "mlp.gate" || sub == "ff_gate" || sub == "mlp_gate") {
        return "mlp.gate";
    }
    if (sub == "ff.up" || sub == "mlp.up" || sub == "ff_up" || sub == "mlp_up") {
        return "mlp.up";
    }
    if (sub == "ff.down" || sub == "mlp.down" || sub == "ff_down" || sub == "mlp_down") {
        return "mlp.down";
    }
    return {};
}

// Parse "<prefix><sep><digits><sep><sublayer>" and return canonical "<canon_prefix>.<idx>.<mapped_sub>".
bool try_map_indexed_block(
    std::string_view stem,
    std::string_view match_prefix,
    char sep,
    std::string_view canon_prefix,
    std::string& out) {
    if (!starts_with(stem, match_prefix)) return false;
    std::string_view rest = stem.substr(match_prefix.size());
    size_t sep_pos = rest.find(sep);
    if (sep_pos == std::string_view::npos || sep_pos == 0) return false;
    std::string_view idx_sv = rest.substr(0, sep_pos);
    for (char c : idx_sv) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    }
    std::string_view sub_sv = rest.substr(sep_pos + 1);
    std::string mapped_sub = map_block_sublayer(sub_sv);
    if (mapped_sub.empty()) return false;
    out.assign(canon_prefix);
    out.push_back('.');
    out.append(idx_sv);
    out.push_back('.');
    out.append(mapped_sub);
    return true;
}

std::string map_qwen21_block_sublayer(std::string_view sub) {
    if (sub == "attn.to_q" || sub == "attn_to_q" || sub == "attn.wq" || sub == "attn_wq") {
        return "attn.to_q";
    }
    if (sub == "attn.to_k" || sub == "attn_to_k" || sub == "attn.wk" || sub == "attn_wk") {
        return "attn.to_k";
    }
    if (sub == "attn.to_v" || sub == "attn_to_v" || sub == "attn.wv" || sub == "attn_wv") {
        return "attn.to_v";
    }
    if (sub == "attn.to_out.0" || sub == "attn_to_out_0" ||
        sub == "attn.to_out" || sub == "attn_to_out" ||
        sub == "attn.wo" || sub == "attn_wo") {
        return "attn.to_out.0";
    }
    if (sub == "img_mlp.gate_layer" || sub == "img_mlp_gate_layer" ||
        sub == "mlp.gate_layer" || sub == "mlp_gate_layer" ||
        sub == "ff.gate_layer" || sub == "ff_gate_layer" ||
        sub == "img_mlp.gate" || sub == "img_mlp_gate") {
        return "img_mlp.gate_layer";
    }
    if (sub == "img_mlp.proj" || sub == "img_mlp_proj" ||
        sub == "mlp.proj" || sub == "mlp_proj" ||
        sub == "ff.proj" || sub == "ff_proj" ||
        sub == "img_mlp.up" || sub == "img_mlp_up") {
        return "img_mlp.proj";
    }
    if (sub == "img_mlp.out" || sub == "img_mlp_out" ||
        sub == "mlp.out" || sub == "mlp_out" ||
        sub == "ff.out" || sub == "ff_out" ||
        sub == "img_mlp.down" || sub == "img_mlp_down") {
        return "img_mlp.out";
    }
    return {};
}

// Parse "<prefix><sep><digits><sep><sublayer>" using a custom sublayer mapper.
bool try_map_indexed_block_fn(
    std::string_view stem,
    std::string_view match_prefix,
    char sep,
    std::string_view canon_prefix,
    std::string (*mapper)(std::string_view),
    std::string& out) {
    if (!starts_with(stem, match_prefix)) return false;
    std::string_view rest = stem.substr(match_prefix.size());
    size_t sep_pos = rest.find(sep);
    if (sep_pos == std::string_view::npos || sep_pos == 0) return false;
    std::string_view idx_sv = rest.substr(0, sep_pos);
    for (char c : idx_sv) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    }
    std::string_view sub_sv = rest.substr(sep_pos + 1);
    std::string mapped_sub = mapper(sub_sv);
    if (mapped_sub.empty()) return false;
    out.assign(canon_prefix);
    out.push_back('.');
    out.append(idx_sv);
    out.push_back('.');
    out.append(mapped_sub);
    return true;
}

std::string_view strip_lora_outer_prefixes(std::string_view s) noexcept {
    bool stripped = true;
    while (stripped) {
        stripped = false;
        constexpr std::string_view kPrefixes[] = {
            "base_model.model.",
            "diffusion_model.",
            "model.",
            "transformer.",
            "lora_unet_",
            "lora_transformer_"
        };
        for (std::string_view p : kPrefixes) {
            if (starts_with(s, p)) {
                s.remove_prefix(p.size());
                stripped = true;
                break;
            }
        }
    }
    return s;
}

} // namespace

bool parse_lora_spec(const std::string& arg, LoraSpec& out, std::string* err_out) {
    if (arg.empty()) {
        if (err_out) *err_out = "Empty LoRA specification";
        return false;
    }

    out.path = arg;
    out.strength = 1.0f;

    const size_t colon = arg.rfind(':');
    if (colon != std::string::npos) {
        // Do not split Windows drive letter like "C:\path\to\lora.safetensors"
        const bool is_drive_colon =
            (colon == 1) && std::isalpha(static_cast<unsigned char>(arg[0]));
        if (!is_drive_colon && colon > 0 && colon + 1 < arg.size()) {
            const std::string suffix = arg.substr(colon + 1);
            // Reject suffixes containing path separators
            if (suffix.find('\\') == std::string::npos && suffix.find('/') == std::string::npos) {
                char* endptr = nullptr;
                const float val = std::strtof(suffix.c_str(), &endptr);
                if (endptr && endptr != suffix.c_str() && *endptr == '\0' && std::isfinite(val)) {
                    out.path = arg.substr(0, colon);
                    out.strength = val;
                }
            }
        }
    }

    if (out.path.empty()) {
        if (err_out) *err_out = "Empty LoRA path in specification: " + arg;
        return false;
    }
    return true;
}

std::string normalize_krea2_lora_key(const std::string& raw_stem) {
    std::string_view s(raw_stem);

    // Strip common outer wrapper prefixes (PEFT / ComfyUI / Diffusers / Kohya)
    bool stripped = true;
    while (stripped) {
        stripped = false;
        constexpr std::string_view kPrefixes[] = {
            "base_model.model.",
            "diffusion_model.",
            "model.",
            "transformer.",
            "lora_unet_",
            "lora_transformer_"
        };
        for (std::string_view p : kPrefixes) {
            if (starts_with(s, p)) {
                s.remove_prefix(p.size());
                stripped = true;
                break;
            }
        }
    }

    // 1. Resident / non-block linears (Diffusers, native, and Kohya underscore variants)
    if (s == "img_in" || s == "first") return "first";
    if (s == "final_layer.linear" || s == "final_layer_linear" || s == "last.linear" || s == "last_linear") {
        return "last.linear";
    }
    if (s == "time_embed.linear_1" || s == "time_embed_linear_1" || s == "tmlp.0" || s == "tmlp_0") {
        return "tmlp.0";
    }
    if (s == "time_embed.linear_2" || s == "time_embed_linear_2" || s == "tmlp.2" || s == "tmlp_2") {
        return "tmlp.2";
    }
    if (s == "time_mod_proj" || s == "tproj.1" || s == "tproj_1") {
        return "tproj.1";
    }
    if (s == "txt_in.linear_1" || s == "txt_in_linear_1" || s == "txtmlp.1" || s == "txtmlp_1") {
        return "txtmlp.1";
    }
    if (s == "txt_in.linear_2" || s == "txt_in_linear_2" || s == "txtmlp.3" || s == "txtmlp_3") {
        return "txtmlp.3";
    }
    if (s == "text_fusion.projector" || s == "text_fusion_projector" ||
        s == "txtfusion.projector" || s == "txtfusion_projector") {
        return "txtfusion.projector";
    }

    // 2. Indexed blocks (dot-separated and Kohya underscore-separated)
    std::string mapped;
    if (try_map_indexed_block(s, "transformer_blocks.", '.', "blocks", mapped)) return mapped;
    if (try_map_indexed_block(s, "blocks.", '.', "blocks", mapped)) return mapped;
    if (try_map_indexed_block(s, "transformer_blocks_", '_', "blocks", mapped)) return mapped;
    if (try_map_indexed_block(s, "blocks_", '_', "blocks", mapped)) return mapped;

    if (try_map_indexed_block(s, "text_fusion.layerwise_blocks.", '.', "txtfusion.layerwise_blocks", mapped)) return mapped;
    if (try_map_indexed_block(s, "txtfusion.layerwise_blocks.", '.', "txtfusion.layerwise_blocks", mapped)) return mapped;
    if (try_map_indexed_block(s, "text_fusion_layerwise_blocks_", '_', "txtfusion.layerwise_blocks", mapped)) return mapped;
    if (try_map_indexed_block(s, "txtfusion_layerwise_blocks_", '_', "txtfusion.layerwise_blocks", mapped)) return mapped;

    if (try_map_indexed_block(s, "text_fusion.refiner_blocks.", '.', "txtfusion.refiner_blocks", mapped)) return mapped;
    if (try_map_indexed_block(s, "txtfusion.refiner_blocks.", '.', "txtfusion.refiner_blocks", mapped)) return mapped;
    if (try_map_indexed_block(s, "text_fusion_refiner_blocks_", '_', "txtfusion.refiner_blocks", mapped)) return mapped;
    if (try_map_indexed_block(s, "txtfusion_refiner_blocks_", '_', "txtfusion.refiner_blocks", mapped)) return mapped;

    return {};
}

std::string normalize_qwen21_lora_key(const std::string& raw_stem) {
    std::string_view s = strip_lora_outer_prefixes(raw_stem);

    // 1. Resident / non-block linears
    if (s == "img_in") return "img_in";
    if (s == "txt_in.in_layer" || s == "txt_in_in_layer") return "txt_in.in_layer";
    if (s == "txt_in.out_layer" || s == "txt_in_out_layer") return "txt_in.out_layer";
    if (s == "time_text_embed.timestep_embedder.linear_1" ||
        s == "time_text_embed_timestep_embedder_linear_1" ||
        s == "timestep_embedder.linear_1" ||
        s == "timestep_embedder_linear_1") {
        return "time_text_embed.timestep_embedder.linear_1";
    }
    if (s == "time_text_embed.timestep_embedder.linear_2" ||
        s == "time_text_embed_timestep_embedder_linear_2" ||
        s == "timestep_embedder.linear_2" ||
        s == "timestep_embedder_linear_2") {
        return "time_text_embed.timestep_embedder.linear_2";
    }
    if (s == "modulation.1" || s == "modulation_1") return "modulation.1";
    if (s == "norm_out.linear" || s == "norm_out_linear") return "norm_out.linear";
    if (s == "proj_out") return "proj_out";

    // 2. Indexed transformer blocks (0..31)
    std::string mapped;
    if (try_map_indexed_block_fn(s, "transformer_blocks.", '.', "transformer_blocks", map_qwen21_block_sublayer, mapped)) {
        return mapped;
    }
    if (try_map_indexed_block_fn(s, "blocks.", '.', "transformer_blocks", map_qwen21_block_sublayer, mapped)) {
        return mapped;
    }
    if (try_map_indexed_block_fn(s, "transformer_blocks_", '_', "transformer_blocks", map_qwen21_block_sublayer, mapped)) {
        return mapped;
    }
    if (try_map_indexed_block_fn(s, "blocks_", '_', "transformer_blocks", map_qwen21_block_sublayer, mapped)) {
        return mapped;
    }
    return {};
}

void LoraBundle::clear() noexcept {
    layers_.clear();
    files_.clear();
    specs_.clear();
    total_pairs_matched_ = 0;
    total_pairs_unmatched_ = 0;
}

bool LoraBundle::load(const std::vector<LoraSpec>& specs, std::string* err_out, LoraArch arch) {
    clear();
    specs_ = specs;
    files_.reserve(specs.size());

    struct RawPair {
        const TensorInfo* a = nullptr;
        const TensorInfo* b = nullptr;
        const TensorInfo* alpha = nullptr;
    };

    for (const LoraSpec& spec : specs) {
        auto sf = std::make_unique<SafetensorsFile>();
        if (!sf->open(spec.path, err_out)) {
            clear();
            return false;
        }
        const SafetensorsFile* sf_ptr = sf.get();
        files_.push_back(std::move(sf));

        std::unordered_map<std::string, RawPair> raw_pairs;
        raw_pairs.reserve(sf_ptr->tensors().size() / 2 + 16);

        for (const TensorInfo& ti : sf_ptr->tensors()) {
            const std::string& name = ti.name;
            auto match_suffix = [&](std::string_view suffix, std::string& stem_out) -> bool {
                if (ends_with(name, suffix)) {
                    stem_out = name.substr(0, name.size() - suffix.size());
                    return true;
                }
                return false;
            };

            std::string stem;
            if (match_suffix(".lora_A.weight", stem) ||
                match_suffix(".lora_A.default.weight", stem) ||
                match_suffix(".lora_down.weight", stem)) {
                raw_pairs[stem].a = &ti;
            } else if (match_suffix(".lora_B.weight", stem) ||
                       match_suffix(".lora_B.default.weight", stem) ||
                       match_suffix(".lora_up.weight", stem)) {
                raw_pairs[stem].b = &ti;
            } else if (match_suffix(".alpha", stem)) {
                raw_pairs[stem].alpha = &ti;
            }
        }

        for (const auto& [raw_stem, pair] : raw_pairs) {
            if (!pair.a || !pair.b) {
                ++total_pairs_unmatched_;
                continue;
            }
            if (pair.a->shape.size() != 2 || pair.b->shape.size() != 2) {
                if (err_out) {
                    *err_out = "Unsupported non-2D LoRA tensor for '" + raw_stem + "' in " + spec.path;
                }
                clear();
                return false;
            }

            const int rank_a = static_cast<int>(pair.a->shape[0]);
            const int in_f   = static_cast<int>(pair.a->shape[1]);
            const int out_f  = static_cast<int>(pair.b->shape[0]);
            const int rank_b = static_cast<int>(pair.b->shape[1]);
            if (rank_a <= 0 || rank_a != rank_b) {
                if (err_out) {
                    *err_out = "LoRA rank mismatch for '" + raw_stem + "' in " + spec.path +
                               " (A rank=" + std::to_string(rank_a) +
                               ", B rank=" + std::to_string(rank_b) + ")";
                }
                clear();
                return false;
            }

            const std::string canon = (arch == LoraArch::Qwen21)
                ? normalize_qwen21_lora_key(raw_stem)
                : normalize_krea2_lora_key(raw_stem);
            if (canon.empty()) {
                ++total_pairs_unmatched_;
                continue;
            }

            const float alpha = read_lora_scalar(*sf_ptr, pair.alpha, static_cast<float>(rank_a));
            LoraLayerDelta delta;
            delta.sf = sf_ptr;
            delta.lora_a = pair.a;
            delta.lora_b = pair.b;
            delta.rank = rank_a;
            delta.out_features = out_f;
            delta.in_features = in_f;
            delta.scale = spec.strength * (alpha / static_cast<float>(rank_a));

            layers_[canon].push_back(delta);
            ++total_pairs_matched_;
        }
    }

    return true;
}

const std::vector<LoraLayerDelta>* LoraBundle::find_deltas(const std::string& canonical_key) const noexcept {
    auto it = layers_.find(canonical_key);
    if (it == layers_.end() || it->second.empty()) return nullptr;
    return &it->second;
}

} // namespace fk
