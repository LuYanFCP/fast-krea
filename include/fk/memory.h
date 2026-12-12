#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace fk {

enum class ResidencyMode : uint8_t {
    ResidentAll = 0,          // Entire DiT fits cleanly within WDDM-safe VRAM budget
    StreamDoubleBuffered = 1  // Stream blocks asynchronously from Pinned Host RAM (2x block VRAM)
};

const char* residency_mode_name(ResidencyMode mode) noexcept;

struct ResidencyPlan {
    ResidencyMode mode = ResidencyMode::StreamDoubleBuffered;
    size_t total_vram_bytes = 0;
    size_t free_vram_bytes = 0;
    size_t wddm_safety_margin_bytes = 0;
    size_t usable_vram_bytes = 0;
    size_t projected_vram_bytes = 0;
    size_t pinned_host_bytes = 0;
    int num_resident_blocks = 0;
    int num_streamed_blocks = 0;
};

// Windows WDDM-aware VRAM Budget Planner.
// Prevents silent spill into PCIe Shared GPU Memory by reserving safety headroom.
class WddmVramBudget {
public:
    static constexpr size_t kDefaultSafetyMarginBytes = 1536ULL * 1024ULL * 1024ULL; // 1.5 GiB

    explicit WddmVramBudget(size_t safety_margin_bytes = kDefaultSafetyMarginBytes);

    bool refresh(std::string* err_out = nullptr);

    size_t total_bytes() const noexcept { return total_bytes_; }
    size_t free_bytes() const noexcept { return free_bytes_; }
    size_t safety_margin_bytes() const noexcept { return safety_margin_bytes_; }
    size_t usable_bytes() const noexcept { return usable_bytes_; }
    size_t tracked_allocated_bytes() const noexcept { return tracked_allocated_bytes_; }
    size_t remaining_budget_bytes() const noexcept {
        return (usable_bytes_ > tracked_allocated_bytes_) ? (usable_bytes_ - tracked_allocated_bytes_) : 0;
    }

    bool try_reserve(size_t bytes) noexcept;
    void release(size_t bytes) noexcept;

    ResidencyPlan plan_residency(
        size_t total_model_bytes,
        size_t single_block_bytes,
        size_t fixed_resident_bytes,
        size_t activation_arena_bytes,
        size_t cublas_workspace_bytes,
        int total_blocks = 28) const noexcept;

    std::string summary() const;

private:
    size_t safety_margin_bytes_ = kDefaultSafetyMarginBytes;
    size_t total_bytes_ = 0;
    size_t free_bytes_ = 0;
    size_t usable_bytes_ = 0;
    size_t tracked_allocated_bytes_ = 0;
};

// Static VRAM bump-pointer arena with RAII scoped scratchpads (zero fragmentation).
class VramArena {
public:
    VramArena() = default;
    ~VramArena();

    VramArena(const VramArena&) = delete;
    VramArena& operator=(const VramArena&) = delete;
    VramArena(VramArena&& other) noexcept;
    VramArena& operator=(VramArena&& other) noexcept;

    bool init(size_t capacity_bytes, WddmVramBudget* budget = nullptr, std::string* err_out = nullptr);
    void destroy() noexcept;

    void* allocate(size_t nbytes, size_t alignment = 256);

    template <typename T>
    T* allocate_typed(size_t count, size_t alignment = 256) {
        return static_cast<T*>(allocate(count * sizeof(T), alignment));
    }

    size_t capacity() const noexcept { return capacity_; }
    size_t used() const noexcept { return offset_; }
    size_t peak_used() const noexcept { return peak_offset_; }
    size_t remaining() const noexcept { return capacity_ - offset_; }

    void reset() noexcept { offset_ = 0; }
    void restore(size_t saved_offset) noexcept {
        if (saved_offset <= offset_) offset_ = saved_offset;
    }

    class Scope {
    public:
        explicit Scope(VramArena& arena) noexcept : arena_(arena), mark_(arena.used()) {}
        ~Scope() { arena_.restore(mark_); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    private:
        VramArena& arena_;
        size_t mark_;
    };

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    size_t peak_offset_ = 0;
    WddmVramBudget* budget_ = nullptr;
};

// RAII Page-Locked (Pinned) Host Memory Buffer for async DMA transfers.
class PinnedHostBuffer {
public:
    PinnedHostBuffer() = default;
    ~PinnedHostBuffer();

    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept;
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept;

    bool allocate(size_t nbytes, std::string* err_out = nullptr);
    void free() noexcept;

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0;
};

// CUDA Async Double-Buffered Weight Streamer.
// Overlaps H2D DMA of block i+1 (on dedicated copy_stream) with compute of block i (on compute_stream)
// using GPU-side cudaEvent_t synchronization with zero host blocking between blocks.
class AsyncWeightStreamer {
public:
    static constexpr int kNumSlots = 2;

    AsyncWeightStreamer() = default;
    ~AsyncWeightStreamer();

    AsyncWeightStreamer(const AsyncWeightStreamer&) = delete;
    AsyncWeightStreamer& operator=(const AsyncWeightStreamer&) = delete;

    bool init(size_t slot_capacity_bytes, WddmVramBudget* budget = nullptr, std::string* err_out = nullptr);
    void destroy() noexcept;

    size_t slot_capacity() const noexcept { return slot_capacity_; }
    cudaStream_t copy_stream() const noexcept { return copy_stream_; }

    // Queue async H2D copy into `slot` (0 or 1). Waits on GPU for prior compute to finish using `slot`.
    // Optional `dma_start_ev` / `dma_end_ev` record exact DMA transfer window on `copy_stream_`.
    bool prefetch_async(
        int slot,
        const void* pinned_host_src,
        size_t nbytes,
        std::string* err_out = nullptr,
        cudaEvent_t dma_start_ev = nullptr,
        cudaEvent_t dma_end_ev = nullptr);

    // Make `compute_stream` wait on GPU until `slot` transfer completes, then return device pointer.
    void* acquire_for_compute(int slot, cudaStream_t compute_stream);

    // Signal on `compute_stream` that `slot` is safe to overwrite by a subsequent prefetch.
    void release_after_compute(int slot, cudaStream_t compute_stream);

    // Wait on host until all copy stream transfers have completed.
    void sync_copy_stream();

private:
    std::array<uint8_t*, kNumSlots> slots_{nullptr, nullptr};
    std::array<cudaEvent_t, kNumSlots> ready_events_{nullptr, nullptr};
    std::array<cudaEvent_t, kNumSlots> consumed_events_{nullptr, nullptr};
    cudaStream_t copy_stream_ = nullptr;
    size_t slot_capacity_ = 0;
    WddmVramBudget* budget_ = nullptr;
};

} // namespace fk
