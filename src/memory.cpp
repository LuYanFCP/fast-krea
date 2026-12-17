#include "fk/memory.h"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace fk {

const char* residency_mode_name(ResidencyMode mode) noexcept {
    switch (mode) {
        case ResidencyMode::ResidentAll:          return "ResidentAll";
        case ResidencyMode::StreamDoubleBuffered: return "StreamDoubleBuffered";
        default:                                   return "Unknown";
    }
}

WddmVramBudget::WddmVramBudget(size_t safety_margin_bytes)
    : safety_margin_bytes_(safety_margin_bytes) {
    refresh(nullptr);
}

bool WddmVramBudget::refresh(std::string* err_out) {
    size_t free_b = 0;
    size_t total_b = 0;
    cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) {
        if (err_out) *err_out = std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(err);
        return false;
    }
    total_bytes_ = total_b;
    free_bytes_ = free_b;

    // On Windows WDDM, cap usable budget to min(total - safety_margin, free + tracked - safety_margin/2)
    // so we never trigger silent PCIe Shared GPU Memory spilling.
    const size_t total_cap = (total_bytes_ > safety_margin_bytes_) ? (total_bytes_ - safety_margin_bytes_) : 0;
    const size_t avail_with_tracked = free_bytes_ + tracked_allocated_bytes_;
    const size_t free_guard = safety_margin_bytes_ / 2;
    const size_t free_cap = (avail_with_tracked > free_guard) ? (avail_with_tracked - free_guard) : 0;
    usable_bytes_ = std::min(total_cap, free_cap);
    return true;
}

bool WddmVramBudget::try_reserve(size_t bytes) noexcept {
    if (tracked_allocated_bytes_ + bytes > usable_bytes_) {
        return false;
    }
    tracked_allocated_bytes_ += bytes;
    return true;
}

void WddmVramBudget::release(size_t bytes) noexcept {
    if (bytes >= tracked_allocated_bytes_) {
        tracked_allocated_bytes_ = 0;
    } else {
        tracked_allocated_bytes_ -= bytes;
    }
}

ResidencyPlan WddmVramBudget::plan_residency(
    size_t total_model_bytes,
    size_t single_block_bytes,
    size_t fixed_resident_bytes,
    size_t activation_arena_bytes,
    size_t cublas_workspace_bytes,
    int total_blocks) const noexcept {
    ResidencyPlan plan;
    plan.total_vram_bytes = total_bytes_;
    plan.free_vram_bytes = free_bytes_;
    plan.wddm_safety_margin_bytes = safety_margin_bytes_;
    plan.usable_vram_bytes = usable_bytes_;

    const size_t runtime_overhead = activation_arena_bytes + cublas_workspace_bytes;
    const size_t resident_total = total_model_bytes + runtime_overhead;

    if (resident_total <= usable_bytes_) {
        plan.mode = ResidencyMode::ResidentAll;
        plan.num_resident_blocks = total_blocks;
        plan.num_streamed_blocks = 0;
        plan.projected_vram_bytes = resident_total;
        plan.pinned_host_bytes = 0;
    } else {
        plan.mode = ResidencyMode::StreamDoubleBuffered;
        const size_t double_buf_bytes = single_block_bytes * AsyncWeightStreamer::kNumSlots;
        const size_t base_vram = fixed_resident_bytes + double_buf_bytes + runtime_overhead;
        int resident_blocks = 0;
        if (usable_bytes_ > base_vram && single_block_bytes > 0 && total_blocks > 1) {
            const size_t fit = (usable_bytes_ - base_vram) / single_block_bytes;
            resident_blocks = static_cast<int>(std::min<size_t>(fit, static_cast<size_t>(total_blocks - 1)));
        }
        plan.num_resident_blocks = resident_blocks;
        plan.num_streamed_blocks = total_blocks - resident_blocks;
        plan.projected_vram_bytes = base_vram + static_cast<size_t>(resident_blocks) * single_block_bytes;
        plan.pinned_host_bytes = static_cast<size_t>(plan.num_streamed_blocks) * single_block_bytes;
    }
    return plan;
}

std::string WddmVramBudget::summary() const {
    auto to_gib = [](size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "WddmVramBudget(total=" << to_gib(total_bytes_) << " GiB, "
        << "free=" << to_gib(free_bytes_) << " GiB, "
        << "margin=" << to_gib(safety_margin_bytes_) << " GiB, "
        << "usable=" << to_gib(usable_bytes_) << " GiB, "
        << "allocated=" << to_gib(tracked_allocated_bytes_) << " GiB)";
    return oss.str();
}

// ---------- VramArena ----------

VramArena::~VramArena() {
    destroy();
}

VramArena::VramArena(VramArena&& other) noexcept {
    *this = std::move(other);
}

VramArena& VramArena::operator=(VramArena&& other) noexcept {
    if (this == &other) return *this;
    destroy();
    base_ = other.base_;
    capacity_ = other.capacity_;
    offset_ = other.offset_;
    peak_offset_ = other.peak_offset_;
    budget_ = other.budget_;
    other.base_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
    other.peak_offset_ = 0;
    other.budget_ = nullptr;
    return *this;
}

bool VramArena::init(size_t capacity_bytes, WddmVramBudget* budget, std::string* err_out) {
    destroy();
    if (capacity_bytes == 0) return true;

    if (budget && !budget->try_reserve(capacity_bytes)) {
        if (err_out) *err_out = "VramArena exceeds WDDM VRAM safety budget";
        return false;
    }

    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, capacity_bytes);
    if (err != cudaSuccess) {
        if (budget) budget->release(capacity_bytes);
        if (err_out) *err_out = std::string("VramArena cudaMalloc failed: ") + cudaGetErrorString(err);
        return false;
    }

    base_ = static_cast<uint8_t*>(ptr);
    capacity_ = capacity_bytes;
    offset_ = 0;
    peak_offset_ = 0;
    budget_ = budget;
    return true;
}

void VramArena::destroy() noexcept {
    if (base_) {
        cudaFree(base_);
        base_ = nullptr;
    }
    if (budget_ && capacity_ > 0) {
        budget_->release(capacity_);
    }
    capacity_ = 0;
    offset_ = 0;
    peak_offset_ = 0;
    budget_ = nullptr;
}

void* VramArena::allocate(size_t nbytes, size_t alignment) {
    if (alignment == 0) alignment = 1;
    const size_t mask = alignment - 1;
    const size_t aligned = (offset_ + mask) & ~mask;
    if (aligned + nbytes > capacity_) {
        throw std::runtime_error("VramArena out of memory");
    }
    void* result = base_ + aligned;
    offset_ = aligned + nbytes;
    if (offset_ > peak_offset_) peak_offset_ = offset_;
    return result;
}

// ---------- PinnedHostBuffer ----------

PinnedHostBuffer::~PinnedHostBuffer() {
    free();
}

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept {
    *this = std::move(other);
}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
    if (this == &other) return *this;
    free();
    ptr_ = other.ptr_;
    size_ = other.size_;
    other.ptr_ = nullptr;
    other.size_ = 0;
    return *this;
}

bool PinnedHostBuffer::allocate(size_t nbytes, std::string* err_out) {
    free();
    if (nbytes == 0) return true;
    void* p = nullptr;
    cudaError_t err = cudaHostAlloc(&p, nbytes, cudaHostAllocDefault);
    if (err != cudaSuccess) {
        if (err_out) *err_out = std::string("cudaHostAlloc failed: ") + cudaGetErrorString(err);
        return false;
    }
    ptr_ = static_cast<uint8_t*>(p);
    size_ = nbytes;
    return true;
}

void PinnedHostBuffer::free() noexcept {
    if (ptr_) {
        cudaFreeHost(ptr_);
        ptr_ = nullptr;
    }
    size_ = 0;
}

// ---------- AsyncWeightStreamer ----------

AsyncWeightStreamer::~AsyncWeightStreamer() {
    destroy();
}

bool AsyncWeightStreamer::init(size_t slot_capacity_bytes, WddmVramBudget* budget, std::string* err_out) {
    destroy();
    const size_t total_bytes = slot_capacity_bytes * kNumSlots;
    if (budget && !budget->try_reserve(total_bytes)) {
        if (err_out) *err_out = "AsyncWeightStreamer exceeds WDDM VRAM safety budget";
        return false;
    }

    cudaError_t err = cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        if (budget) budget->release(total_bytes);
        if (err_out) *err_out = std::string("cudaStreamCreateWithFlags failed: ") + cudaGetErrorString(err);
        return false;
    }

    for (int i = 0; i < kNumSlots; ++i) {
        void* p = nullptr;
        err = cudaMalloc(&p, slot_capacity_bytes);
        if (err != cudaSuccess) {
            if (err_out) *err_out = std::string("AsyncWeightStreamer cudaMalloc failed: ") + cudaGetErrorString(err);
            if (budget) budget->release(total_bytes);
            destroy();
            return false;
        }
        slots_[i] = static_cast<uint8_t*>(p);

        err = cudaEventCreateWithFlags(&ready_events_[i], cudaEventDisableTiming);
        if (err != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaEventCreateWithFlags failed: ") + cudaGetErrorString(err);
            if (budget) budget->release(total_bytes);
            destroy();
            return false;
        }
        err = cudaEventCreateWithFlags(&consumed_events_[i], cudaEventDisableTiming);
        if (err != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaEventCreateWithFlags failed: ") + cudaGetErrorString(err);
            if (budget) budget->release(total_bytes);
            destroy();
            return false;
        }
    }

    slot_capacity_ = slot_capacity_bytes;
    budget_ = budget;
    return true;
}

void AsyncWeightStreamer::destroy() noexcept {
    if (copy_stream_) {
        cudaStreamSynchronize(copy_stream_);
    }
    for (int i = 0; i < kNumSlots; ++i) {
        if (ready_events_[i]) {
            cudaEventDestroy(ready_events_[i]);
            ready_events_[i] = nullptr;
        }
        if (consumed_events_[i]) {
            cudaEventDestroy(consumed_events_[i]);
            consumed_events_[i] = nullptr;
        }
        if (slots_[i]) {
            cudaFree(slots_[i]);
            slots_[i] = nullptr;
        }
    }
    if (copy_stream_) {
        cudaStreamDestroy(copy_stream_);
        copy_stream_ = nullptr;
    }
    if (budget_ && slot_capacity_ > 0) {
        budget_->release(slot_capacity_ * kNumSlots);
    }
    slot_capacity_ = 0;
    budget_ = nullptr;
}

bool AsyncWeightStreamer::prefetch_async(
    int slot,
    const void* pinned_host_src,
    size_t nbytes,
    std::string* err_out,
    cudaEvent_t dma_start_ev,
    cudaEvent_t dma_end_ev) {
    if (slot < 0 || slot >= kNumSlots || !slots_[slot]) {
        if (err_out) *err_out = "Invalid AsyncWeightStreamer slot";
        return false;
    }
    if (nbytes > slot_capacity_) {
        if (err_out) *err_out = "Prefetch size exceeds AsyncWeightStreamer slot capacity";
        return false;
    }

    // Wait on GPU until prior compute on this slot finishes before overwriting it.
    cudaError_t err = cudaStreamWaitEvent(copy_stream_, consumed_events_[slot], 0);
    if (err != cudaSuccess) {
        if (err_out) *err_out = std::string("cudaStreamWaitEvent(consumed) failed: ") + cudaGetErrorString(err);
        return false;
    }
    if (dma_start_ev) {
        cudaEventRecord(dma_start_ev, copy_stream_);
    }
    err = cudaMemcpyAsync(slots_[slot], pinned_host_src, nbytes, cudaMemcpyHostToDevice, copy_stream_);
    if (err != cudaSuccess) {
        if (err_out) *err_out = std::string("cudaMemcpyAsync H2D failed: ") + cudaGetErrorString(err);
        return false;
    }
    if (dma_end_ev) {
        cudaEventRecord(dma_end_ev, copy_stream_);
    }
    err = cudaEventRecord(ready_events_[slot], copy_stream_);
    if (err != cudaSuccess) {
        if (err_out) *err_out = std::string("cudaEventRecord(ready) failed: ") + cudaGetErrorString(err);
        return false;
    }
    return true;
}

void* AsyncWeightStreamer::acquire_for_compute(int slot, cudaStream_t compute_stream) {
    cudaStreamWaitEvent(compute_stream, ready_events_[slot], 0);
    return slots_[slot];
}

void AsyncWeightStreamer::release_after_compute(int slot, cudaStream_t compute_stream) {
    cudaEventRecord(consumed_events_[slot], compute_stream);
}

void AsyncWeightStreamer::sync_copy_stream() {
    if (copy_stream_) {
        cudaStreamSynchronize(copy_stream_);
    }
}

// ---------- PinnedRingStreamer ----------

PinnedRingStreamer::~PinnedRingStreamer() {
    destroy();
}

bool PinnedRingStreamer::init(size_t slot_capacity_bytes, PackCallback pack_cb, std::string* err_out) {
    destroy();
    if (slot_capacity_bytes == 0 || !pack_cb) {
        if (err_out) *err_out = "PinnedRingStreamer::init invalid arguments";
        return false;
    }

    // Try kMaxSlots (2) pinned slots first; gracefully degrade to 1 slot under tight Windows commit charge.
    int allocated = 0;
    cudaError_t last_err = cudaSuccess;
    for (int i = 0; i < kMaxSlots; ++i) {
        void* p = nullptr;
        cudaError_t err = cudaHostAlloc(&p, slot_capacity_bytes, cudaHostAllocDefault);
        if (err != cudaSuccess) {
            last_err = err;
            break;
        }
        slots_[i] = static_cast<uint8_t*>(p);

        err = cudaEventCreateWithFlags(&dma_done_events_[i], cudaEventDisableTiming);
        if (err != cudaSuccess) {
            if (err_out) *err_out = std::string("PinnedRingStreamer cudaEventCreateWithFlags failed: ") + cudaGetErrorString(err);
            destroy();
            return false;
        }
        slot_has_dma_[i] = false;
        slot_ready_[i] = false;
        slot_blk_[i] = -1;
        ++allocated;
    }

    if (allocated == 0) {
        if (err_out) {
            *err_out = "PinnedRingStreamer cudaHostAlloc(" +
                       std::to_string(slot_capacity_bytes / (1024ULL * 1024ULL)) +
                       " MiB) failed: " + cudaGetErrorString(last_err);
        }
        destroy();
        return false;
    }

    num_slots_ = allocated;
    slot_capacity_ = slot_capacity_bytes;
    next_alloc_slot_ = 0;
    pack_cb_ = std::move(pack_cb);
    stop_ = false;
    worker_busy_ = false;
    queue_.clear();
    worker_ = std::thread(&PinnedRingStreamer::worker_loop, this);
    return true;
}

void PinnedRingStreamer::destroy() noexcept {
    if (worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_work_.notify_all();
        worker_.join();
    }
    for (int i = 0; i < kMaxSlots; ++i) {
        if (dma_done_events_[i]) {
            cudaEventSynchronize(dma_done_events_[i]);
            cudaEventDestroy(dma_done_events_[i]);
            dma_done_events_[i] = nullptr;
        }
        if (slots_[i]) {
            cudaFreeHost(slots_[i]);
            slots_[i] = nullptr;
        }
        slot_has_dma_[i] = false;
        slot_ready_[i] = false;
        slot_blk_[i] = -1;
    }
    num_slots_ = 0;
    slot_capacity_ = 0;
    next_alloc_slot_ = 0;
    pack_cb_ = nullptr;
}

int PinnedRingStreamer::enqueue_fill(int blk_idx) {
    const int ring_slot = next_alloc_slot_;
    next_alloc_slot_ = (next_alloc_slot_ + 1) % num_slots_;
    {
        std::lock_guard<std::mutex> lk(mu_);
        slot_ready_[ring_slot] = false;
        slot_blk_[ring_slot] = blk_idx;
        queue_.push_back(FillJob{ring_slot, blk_idx});
    }
    cv_work_.notify_one();
    return ring_slot;
}

const uint8_t* PinnedRingStreamer::wait_ready(int ring_slot, int expected_blk_idx) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_ready_.wait(lk, [&]() {
        return stop_ || (slot_ready_[ring_slot] && slot_blk_[ring_slot] == expected_blk_idx);
    });
    return slots_[ring_slot];
}

void PinnedRingStreamer::mark_dma_submitted(int ring_slot, cudaStream_t copy_stream) {
    cudaEventRecord(dma_done_events_[ring_slot], copy_stream);
    std::lock_guard<std::mutex> lk(mu_);
    slot_has_dma_[ring_slot] = true;
}

void PinnedRingStreamer::reset_sequence() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_ready_.wait(lk, [&]() { return queue_.empty() && !worker_busy_; });
    for (int i = 0; i < num_slots_; ++i) {
        if (slot_has_dma_[i] && dma_done_events_[i]) {
            lk.unlock();
            cudaEventSynchronize(dma_done_events_[i]);
            lk.lock();
            slot_has_dma_[i] = false;
        }
        slot_ready_[i] = false;
        slot_blk_[i] = -1;
    }
    next_alloc_slot_ = 0;
}

void PinnedRingStreamer::worker_loop() {
    while (true) {
        FillJob job{};
        bool wait_dma = false;
        cudaEvent_t ev = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
            if (stop_) return;
            job = queue_.front();
            queue_.pop_front();
            worker_busy_ = true;
            wait_dma = slot_has_dma_[job.ring_slot];
            ev = dma_done_events_[job.ring_slot];
        }

        if (wait_dma && ev) {
            cudaEventSynchronize(ev);
        }

        pack_cb_(job.blk_idx, slots_[job.ring_slot]);

        {
            std::lock_guard<std::mutex> lk(mu_);
            slot_has_dma_[job.ring_slot] = false;
            slot_ready_[job.ring_slot] = true;
            worker_busy_ = false;
        }
        cv_ready_.notify_all();
    }
}

} // namespace fk
