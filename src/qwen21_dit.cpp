#include "fk/qwen21_dit.h"

#include <iomanip>
#include <sstream>

namespace fk {

namespace {

bool bind_bf16_linear(
    const ShardedSafetensors& st,
    const std::string& name,
    int expected_out,
    int expected_in,
    LinearWeightDesc& out_desc,
    size_t& bound_count,
    std::string* err_out) {
    const TensorInfo* info = st.find(name);
    if (!info) {
        if (err_out) *err_out = "Missing tensor in Qwen-Image-2.1 DiT: " + name;
        return false;
    }
    if (info->dtype != DType::BF16) {
        if (err_out) {
            *err_out = "Unexpected dtype for " + name + ": expected BF16, got " + dtype_name(info->dtype);
        }
        return false;
    }
    if (info->shape.size() != 2 || info->shape[0] != expected_out || info->shape[1] != expected_in) {
        if (err_out) {
            std::ostringstream oss;
            oss << "Shape mismatch for " << name << ": expected [" << expected_out << ", " << expected_in
                << "], got [";
            for (size_t i = 0; i < info->shape.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << info->shape[i];
            }
            oss << "]";
            *err_out = oss.str();
        }
        return false;
    }

    out_desc = LinearWeightDesc{};
    out_desc.weight_name = name;
    out_desc.format = QuantFormat::BF16;
    out_desc.out_features = expected_out;
    out_desc.in_features = expected_in;
    out_desc.weight_bytes = static_cast<size_t>(info->nbytes());
    ++bound_count;
    return true;
}

bool bind_bf16_or_fp8_linear(
    const ShardedSafetensors& st,
    const std::string& stem,
    int expected_out,
    int expected_in,
    LinearWeightDesc& out_desc,
    size_t& bound_count,
    bool& seen_fp8,
    std::string* err_out) {
    const std::string w_bf16 = stem + ".weight";
    if (st.find(w_bf16)) {
        return bind_bf16_linear(st, w_bf16, expected_out, expected_in, out_desc, bound_count, err_out);
    }

    const std::string w_fp8 = stem + "._weight_qdata";
    const std::string s_fp8 = stem + "._weight_scale";
    const TensorInfo* iw = st.find(w_fp8);
    const TensorInfo* is = st.find(s_fp8);
    if (!iw || !is) {
        if (err_out) {
            *err_out = "Missing tensor in Qwen-Image-2.1 DiT: expected " + w_bf16 +
                       " or (" + w_fp8 + " + " + s_fp8 + ")";
        }
        return false;
    }
    if (iw->dtype != DType::F8_E4M3) {
        if (err_out) *err_out = "Unexpected dtype for " + w_fp8 + ": expected F8_E4M3, got " + dtype_name(iw->dtype);
        return false;
    }
    if (is->dtype != DType::F32) {
        if (err_out) *err_out = "Unexpected dtype for " + s_fp8 + ": expected F32, got " + dtype_name(is->dtype);
        return false;
    }
    if (iw->shape.size() != 2 || iw->shape[0] != expected_out || iw->shape[1] != expected_in) {
        if (err_out) *err_out = "Shape mismatch for " + w_fp8;
        return false;
    }
    if (is->numel() != static_cast<size_t>(expected_out)) {
        if (err_out) *err_out = "Scale shape mismatch for " + s_fp8 + ": expected " + std::to_string(expected_out) + " rows";
        return false;
    }

    out_desc = LinearWeightDesc{};
    out_desc.weight_name = w_fp8;
    out_desc.scale_name = s_fp8;
    out_desc.format = QuantFormat::FP8_E4M3;
    out_desc.out_features = expected_out;
    out_desc.in_features = expected_in;
    out_desc.weight_bytes = static_cast<size_t>(iw->nbytes());
    out_desc.scale_bytes = static_cast<size_t>(is->nbytes());
    bound_count += 2;
    seen_fp8 = true;
    return true;
}

bool bind_bf16_vec1d(
    const ShardedSafetensors& st,
    const std::string& name,
    int expected_dim,
    std::string& out_name,
    size_t& bytes_acc,
    size_t& bound_count,
    std::string* err_out) {
    const TensorInfo* info = st.find(name);
    if (!info) {
        if (err_out) *err_out = "Missing 1D tensor in Qwen-Image-2.1 DiT: " + name;
        return false;
    }
    if (info->dtype != DType::BF16) {
        if (err_out) {
            *err_out = "Unexpected dtype for " + name + ": expected BF16, got " + dtype_name(info->dtype);
        }
        return false;
    }
    if (info->shape.size() != 1 || info->shape[0] != expected_dim) {
        if (err_out) {
            std::ostringstream oss;
            oss << "Shape mismatch for " << name << ": expected [" << expected_dim << "], got [";
            for (size_t i = 0; i < info->shape.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << info->shape[i];
            }
            oss << "]";
            *err_out = oss.str();
        }
        return false;
    }

    out_name = name;
    bytes_acc += static_cast<size_t>(info->nbytes());
    ++bound_count;
    return true;
}

} // namespace

size_t QwenImage21BlockDesc::estimated_bytes() const noexcept {
    return attn_to_q.total_bytes() + attn_to_k.total_bytes() + attn_to_v.total_bytes() +
           attn_to_out.total_bytes() + mlp_gate.total_bytes() + mlp_proj.total_bytes() +
           mlp_out.total_bytes() + norm_bytes;
}

size_t QwenImage21ResidentDesc::total_bytes() const noexcept {
    return img_in.total_bytes() + txt_in_layer.total_bytes() + txt_out_layer.total_bytes() +
           time_linear_1.total_bytes() + time_linear_2.total_bytes() + modulation_1.total_bytes() +
           norm_out_linear.total_bytes() + proj_out.total_bytes() + extra_bytes;
}

std::vector<float> QwenImage21Scheduler::build_sigmas(const std::vector<float>& custom_sigmas) const {
    std::vector<float> sigmas;
    if (!custom_sigmas.empty()) {
        sigmas = custom_sigmas;
    } else {
        sigmas.assign(
            QwenImage21Config::kDefaultSampleSigmas.begin(),
            QwenImage21Config::kDefaultSampleSigmas.end());
    }
    if (sigmas.empty() || sigmas.back() != 0.0f) {
        sigmas.push_back(0.0f);
    }
    return sigmas;
}

void QwenImage21Scheduler::euler_step_host(
    float* sample,
    const float* model_output,
    size_t numel,
    float sigma_curr,
    float sigma_next) noexcept {
    const float dt = sigma_next - sigma_curr;
    for (size_t i = 0; i < numel; ++i) {
        sample[i] += dt * model_output[i];
    }
}

QwenImage21RopeIds build_qwen21_t2i_rope_ids(int text_len, int h_lat, int w_lat) {
    const int img_len = h_lat * w_lat;
    const int total = text_len + img_len;
    QwenImage21RopeIds ids;
    ids.frame.resize(static_cast<size_t>(total));
    ids.height.resize(static_cast<size_t>(total));
    ids.width.resize(static_cast<size_t>(total));

    for (int i = 0; i < text_len; ++i) {
        ids.frame[static_cast<size_t>(i)] = i;
        ids.height[static_cast<size_t>(i)] = i;
        ids.width[static_cast<size_t>(i)] = i;
    }

    const int h_start = -(h_lat - h_lat / 2);
    const int w_start = -(w_lat - w_lat / 2);
    int idx = text_len;
    for (int y = 0; y < h_lat; ++y) {
        for (int x = 0; x < w_lat; ++x) {
            ids.frame[static_cast<size_t>(idx)] = text_len;
            ids.height[static_cast<size_t>(idx)] = h_start + y;
            ids.width[static_cast<size_t>(idx)] = w_start + x;
            ++idx;
        }
    }
    return ids;
}

QwenImage21RopeIds build_qwen21_i2i_rope_ids(
    const std::vector<QwenImage21PrefixSegment>& prefix_segments,
    int target_h_lat,
    int target_w_lat) {
    QwenImage21RopeIds ids;
    int position = 0;
    for (const auto& seg : prefix_segments) {
        if (seg.is_text) {
            const int len = seg.end - seg.start;
            for (int i = 0; i < len; ++i) {
                ids.frame.push_back(position);
                ids.height.push_back(position);
                ids.width.push_back(position);
                ++position;
            }
        } else {
            const int h_start = -(seg.img_h - seg.img_h / 2);
            const int w_start = -(seg.img_w - seg.img_w / 2);
            for (int y = 0; y < seg.img_h; ++y) {
                for (int x = 0; x < seg.img_w; ++x) {
                    ids.frame.push_back(position);
                    ids.height.push_back(h_start + y);
                    ids.width.push_back(w_start + x);
                }
            }
            position += std::max(seg.img_h, seg.img_w);
        }
    }
    const int th_start = -(target_h_lat - target_h_lat / 2);
    const int tw_start = -(target_w_lat - target_w_lat / 2);
    for (int y = 0; y < target_h_lat; ++y) {
        for (int x = 0; x < target_w_lat; ++x) {
            ids.frame.push_back(position);
            ids.height.push_back(th_start + y);
            ids.width.push_back(tw_start + x);
        }
    }
    return ids;
}

bool QwenImage21DitModel::bind(const ShardedSafetensors& st, std::string* err_out) {
    bound_ = false;
    is_fp8_ = false;
    bound_tensor_count_ = 0;
    resident_ = QwenImage21ResidentDesc{};
    blocks_.clear();

    if (!st.is_open()) {
        if (err_out) *err_out = "ShardedSafetensors is not open";
        return false;
    }

    const int D = cfg_.hidden_size;
    const int F = cfg_.ffn_hidden_size();

    if (!bind_bf16_or_fp8_linear(st, "img_in", D, cfg_.in_channels, resident_.img_in, bound_tensor_count_, is_fp8_, err_out) ||
        !bind_bf16_vec1d(st, "txt_in.text_norm.weight", cfg_.context_in_dim, resident_.txt_in_norm, resident_.extra_bytes, bound_tensor_count_, err_out) ||
        !bind_bf16_or_fp8_linear(st, "txt_in.in_layer", D, cfg_.context_in_dim, resident_.txt_in_layer, bound_tensor_count_, is_fp8_, err_out) ||
        !bind_bf16_or_fp8_linear(st, "txt_in.out_layer", D, D, resident_.txt_out_layer, bound_tensor_count_, is_fp8_, err_out) ||
        !bind_bf16_or_fp8_linear(st, "time_text_embed.timestep_embedder.linear_1", D, cfg_.time_freq_dim, resident_.time_linear_1, bound_tensor_count_, is_fp8_, err_out) ||
        !bind_bf16_or_fp8_linear(st, "time_text_embed.timestep_embedder.linear_2", D, D, resident_.time_linear_2, bound_tensor_count_, is_fp8_, err_out) ||
        !bind_bf16_or_fp8_linear(st, "modulation.1", cfg_.mod_chunks * D, D, resident_.modulation_1, bound_tensor_count_, is_fp8_, err_out) ||
        !bind_bf16_or_fp8_linear(st, "norm_out.linear", D, D, resident_.norm_out_linear, bound_tensor_count_, is_fp8_, err_out) ||
        !bind_bf16_or_fp8_linear(st, "proj_out", cfg_.out_channels, D, resident_.proj_out, bound_tensor_count_, is_fp8_, err_out)) {
        return false;
    }

    blocks_.resize(static_cast<size_t>(cfg_.num_layers));
    for (int i = 0; i < cfg_.num_layers; ++i) {
        auto& blk = blocks_[static_cast<size_t>(i)];
        blk.layer_idx = i;
        blk.prefix = "transformer_blocks." + std::to_string(i);

        if (!bind_bf16_vec1d(st, blk.prefix + ".attn.norm_q.weight", cfg_.head_dim, blk.norm_q, blk.norm_bytes, bound_tensor_count_, err_out) ||
            !bind_bf16_vec1d(st, blk.prefix + ".attn.norm_k.weight", cfg_.head_dim, blk.norm_k, blk.norm_bytes, bound_tensor_count_, err_out) ||
            !bind_bf16_or_fp8_linear(st, blk.prefix + ".attn.to_q", D, D, blk.attn_to_q, bound_tensor_count_, is_fp8_, err_out) ||
            !bind_bf16_or_fp8_linear(st, blk.prefix + ".attn.to_k", D, D, blk.attn_to_k, bound_tensor_count_, is_fp8_, err_out) ||
            !bind_bf16_or_fp8_linear(st, blk.prefix + ".attn.to_v", D, D, blk.attn_to_v, bound_tensor_count_, is_fp8_, err_out) ||
            !bind_bf16_or_fp8_linear(st, blk.prefix + ".attn.to_out.0", D, D, blk.attn_to_out, bound_tensor_count_, is_fp8_, err_out) ||
            !bind_bf16_or_fp8_linear(st, blk.prefix + ".img_mlp.gate_layer", F, D, blk.mlp_gate, bound_tensor_count_, is_fp8_, err_out) ||
            !bind_bf16_or_fp8_linear(st, blk.prefix + ".img_mlp.proj", F, D, blk.mlp_proj, bound_tensor_count_, is_fp8_, err_out) ||
            !bind_bf16_or_fp8_linear(st, blk.prefix + ".img_mlp.out", D, F, blk.mlp_out, bound_tensor_count_, is_fp8_, err_out)) {
            return false;
        }
    }

    bound_ = true;
    return true;
}

size_t QwenImage21DitModel::single_block_bytes() const noexcept {
    return blocks_.empty() ? 0 : blocks_[0].estimated_bytes();
}

size_t QwenImage21DitModel::total_model_bytes() const noexcept {
    size_t total = resident_.total_bytes();
    for (const auto& b : blocks_) {
        total += b.estimated_bytes();
    }
    return total;
}

size_t QwenImage21DitModel::estimate_activation_bytes(int h_lat, int w_lat, int text_len) const noexcept {
    const size_t seq_total = static_cast<size_t>(h_lat) * static_cast<size_t>(w_lat) + static_cast<size_t>(text_len);
    const size_t D = static_cast<size_t>(cfg_.hidden_size);
    const size_t F = static_cast<size_t>(cfg_.ffn_hidden_size());
    const size_t bf16 = 2ULL;

    // Hidden + Q + K + V + attn_out + norm scratch (6 * seq * D) + MLP gate + up (2 * seq * F)
    const size_t act_scratch = (6ULL * seq_total * D + 2ULL * seq_total * F) * bf16;
    // Prefix KV cache across 32 layers: 32 * 2 * text_len * D * bf16
    const size_t kv_cache = static_cast<size_t>(cfg_.num_layers) * 2ULL * static_cast<size_t>(text_len) * D * bf16;
    // RoPE cos/sin + modulation + misc headroom (32 MiB)
    return act_scratch + kv_cache + 32ULL * 1024ULL * 1024ULL;
}

ResidencyPlan QwenImage21DitModel::plan_residency(
    const WddmVramBudget& budget,
    int h_lat,
    int w_lat,
    int text_len,
    size_t cublas_workspace_bytes) const noexcept {
    return budget.plan_residency(
        total_model_bytes(),
        single_block_bytes(),
        resident_bytes(),
        estimate_activation_bytes(h_lat, w_lat, text_len),
        cublas_workspace_bytes,
        cfg_.num_layers);
}

std::string QwenImage21DitModel::summary() const {
    auto mib = [](size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    auto gib = [](size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "QwenImage21DitModel: layers=" << cfg_.num_layers
        << ", dim=" << cfg_.hidden_size
        << ", heads=" << cfg_.num_attention_heads
        << "x" << cfg_.head_dim
        << ", ffn=" << cfg_.ffn_hidden_size()
        << ", bound_tensors=" << bound_tensor_count_
        << ", block=" << mib(single_block_bytes()) << " MiB"
        << ", resident=" << mib(resident_bytes()) << " MiB"
        << ", total=" << gib(total_model_bytes()) << " GiB";
    return oss.str();
}

} // namespace fk
