#include "fk/moss_dit.h"
#include "fk/qwen35_encoder.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__);    \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

int main() {
    // 1. MossConfig invariants
    fk::MossConfig mcfg;
    CHECK(mcfg.head_dim() == 128, "head_dim must be 128");
    CHECK(mcfg.rope_num_bands() == 16, "rope_num_bands must be 16");
    CHECK(mcfg.num_layers == 42, "MOSS DiT must have 42 layers");

    // 2. Qwen35Config 3:1 hybrid layout invariants
    fk::Qwen35Config qcfg;
    int full_cnt = 0, lin_cnt = 0;
    for (int i = 0; i < qcfg.num_hidden_layers; ++i) {
        if (qcfg.is_full_attention_layer(i)) ++full_cnt;
        else ++lin_cnt;
    }
    CHECK(full_cnt == 8 && lin_cnt == 24, "Qwen3.5-9B must be 24 linear + 8 full attention");
    CHECK(qcfg.rotary_dim() == 64, "rotary_dim must be 64");
    CHECK(qcfg.qk_dim() == 2048 && qcfg.v_dim() == 4096, "GDN qk/v dims mismatch");

    // 3. MOSSImageScheduler nearest-grid snapping
    auto sched = fk::build_moss_schedule(30, 5.0f, 1.0f, 1000);
    CHECK(sched.sigmas.size() == sched.timesteps.size() + 1, "sigmas len must be timesteps+1");
    CHECK(!sched.timesteps.empty() && sched.timesteps.size() <= 30, "unexpected step count");
    CHECK(std::fabs(sched.sigmas.back()) < 1e-6f, "terminal sigma must be 0");
    CHECK(sched.sigmas.front() > 0.99f && sched.sigmas.front() <= 1.0f, "first sigma must be near 1.0");
    for (size_t i = 1; i < sched.sigmas.size(); ++i) {
        CHECK(sched.sigmas[i] < sched.sigmas[i - 1], "sigmas must be strictly decreasing");
    }

    // 4. 4D axial RoPE table shape and sin^2 + cos^2 == 1
    std::vector<float> rope;
    fk::build_moss_rope_sin_cos(4, 4, 8, 128, 10000.0f, rope);
    CHECK(rope.size() == (16 + 8) * 128, "rope size mismatch");
    for (int s = 0; s < 24; ++s) {
        const float* row = rope.data() + s * 128;
        for (int b = 0; b < 64; ++b) {
            float r2 = row[b] * row[b] + row[64 + b] * row[64 + b];
            CHECK(std::fabs(r2 - 1.0f) < 1e-4f, "sin^2+cos^2 must equal 1");
        }
    }

    // 5. Sinusoidal timestep embedding (FP64-computed)
    std::vector<float> temb;
    fk::build_moss_timestep_embedding(500.0f, 256, temb);
    CHECK(temb.size() == 256, "temb size must be 256");
    for (int i = 0; i < 128; ++i) {
        float r2 = temb[i] * temb[i] + temb[128 + i] * temb[128 + i];
        CHECK(std::fabs(r2 - 1.0f) < 1e-5f, "temb cos^2+sin^2 must equal 1");
    }

    std::printf("test_moss: ALL PASSED (%zu schedule steps)\n", sched.timesteps.size());
    return 0;
}
