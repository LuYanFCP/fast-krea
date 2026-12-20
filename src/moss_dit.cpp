#include "fk/moss_dit.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace fk {

MossSchedule build_moss_schedule(
    int num_inference_steps,
    float shift,
    float training_shift,
    int num_train_timesteps)
{
    MossSchedule out;
    if (num_inference_steps < 1 || shift <= 0.0f || training_shift <= 0.0f || num_train_timesteps < 1) {
        return out;
    }

    auto make_grid = [&](int count, double s) -> std::vector<double> {
        std::vector<double> g(count);
        const double lower = s / (static_cast<double>(num_train_timesteps) + s - 1.0);
        if (count == 1) {
            g[0] = 1.0;
        } else {
            for (int i = 0; i < count; ++i) {
                const double t = static_cast<double>(i) / static_cast<double>(count - 1);
                const double v = 1.0 + (lower - 1.0) * t;
                g[i] = (s * v) / (1.0 + (s - 1.0) * v);
            }
        }
        return g;
    };

    const std::vector<double> sigmas_raw = make_grid(num_inference_steps, static_cast<double>(shift));
    std::vector<double> training = make_grid(num_train_timesteps, static_cast<double>(training_shift));
    std::reverse(training.begin(), training.end()); // ascending order

    std::vector<float> snapped;
    snapped.reserve(num_inference_steps);
    for (double s : sigmas_raw) {
        auto it = std::lower_bound(training.begin(), training.end(), s);
        int upper = static_cast<int>(it - training.begin());
        if (upper >= num_train_timesteps) upper = num_train_timesteps - 1;
        int lower = std::max(0, upper - 1);
        double du = std::abs(training[upper] - s);
        double dl = std::abs(s - training[lower]);
        int nearest = (dl <= du) ? lower : upper;
        float val = static_cast<float>(training[nearest]);
        if (snapped.empty() || snapped.back() != val) {
            snapped.push_back(val);
        }
    }

    out.timesteps.reserve(snapped.size());
    out.sigmas.reserve(snapped.size() + 1);
    for (float s : snapped) {
        out.sigmas.push_back(s);
        out.timesteps.push_back(s * static_cast<float>(num_train_timesteps));
    }
    out.sigmas.push_back(0.0f);
    return out;
}

void build_moss_rope_sin_cos(
    int height,
    int width,
    int text_len,
    int head_dim,
    float rope_base,
    std::vector<float>& sin_cos_out)
{
    const int num_bands = head_dim / 8; // 16 for head_dim=128
    const int num_img = height * width;
    const int seq_len = num_img + text_len;
    const int half_dim = head_dim / 2;  // 4 axes * num_bands = 64

    std::vector<float> bands(num_bands);
    for (int i = 0; i < num_bands; ++i) {
        const float exp_val = static_cast<float>(i) / static_cast<float>(num_bands);
        bands[i] = 1.0f / std::pow(rope_base, exp_val);
    }

    sin_cos_out.resize(static_cast<size_t>(seq_len) * static_cast<size_t>(head_dim));
    const float h_center = 0.5f * static_cast<float>(height - 1);
    const float w_center = 0.5f * static_cast<float>(width - 1);

    // Layout matches pipeline_moss_image.py line 186:
    // phase: [seq, 4, num_bands] -> cat(phase.sin(), phase.cos(), dim=-2) -> [seq, 2, 4, num_bands] -> flatten(-2)
    // i.e. row = [sin(r), sin(f), sin(h), sin(w), cos(r), cos(f), cos(h), cos(w)]
    auto fill_row = [&](int s, float r, float f, float h, float w) {
        float* row = sin_cos_out.data() + static_cast<size_t>(s) * head_dim;
        float coords[4] = {r, f, h, w};
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < num_bands; ++b) {
                const float ph = coords[a] * bands[b];
                row[a * num_bands + b] = std::sin(ph);
                row[half_dim + a * num_bands + b] = std::cos(ph);
            }
        }
    };

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int s = y * width + x;
            fill_row(s, 0.0f, static_cast<float>(text_len),
                     static_cast<float>(y) - h_center,
                     static_cast<float>(x) - w_center);
        }
    }
    for (int t = 0; t < text_len; ++t) {
        fill_row(num_img + t, 0.0f, static_cast<float>(t), 0.0f, 0.0f);
    }
}

void build_moss_timestep_embedding(
    float timestep,
    int freq_dim,
    std::vector<float>& emb_out)
{
    const int half = freq_dim / 2;
    emb_out.resize(static_cast<size_t>(freq_dim));
    const double t = static_cast<double>(timestep);
    for (int i = 0; i < half; ++i) {
        const double freq = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(half));
        const double phase = t * freq;
        emb_out[i] = static_cast<float>(std::cos(phase));
        emb_out[half + i] = static_cast<float>(std::sin(phase));
    }
}

} // namespace fk
