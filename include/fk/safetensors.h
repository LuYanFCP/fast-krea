#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fk {

enum class DType : uint8_t {
    F32 = 0,
    F16,
    BF16,
    F8_E4M3,
    F8_E5M2,
    U8,      // Packed NVFP4 (2x E2M1 per byte) or raw unsigned 8-bit / UE4M3 scales
    I8,
    I16,
    I32,
    I64,
    U16,
    U32,
    U64,
    F64,
    BOOL,
    UNKNOWN
};

const char* dtype_name(DType dt) noexcept;
DType parse_dtype(std::string_view s) noexcept;
size_t dtype_element_size(DType dt) noexcept;

struct TensorInfo {
    std::string name;
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    uint64_t data_offset_start = 0; // Relative to start of tensor data section
    uint64_t data_offset_end = 0;   // Relative to start of tensor data section

    uint64_t nbytes() const noexcept {
        return (data_offset_end >= data_offset_start) ? (data_offset_end - data_offset_start) : 0;
    }

    int64_t numel() const noexcept {
        if (shape.empty()) return 1;
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

// Zero-dependency memory-mapped Safetensors reader (supports >4GB files on Windows & POSIX).
class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;
    SafetensorsFile(SafetensorsFile&& other) noexcept;
    SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;

    // Memory-map the file and parse only the JSON header (does not fault tensor pages into RAM).
    bool open(const std::string& path, std::string* err_out = nullptr);
    void close() noexcept;

    bool is_open() const noexcept { return mapped_base_ != nullptr; }
    const std::string& path() const noexcept { return path_; }
    uint64_t file_size() const noexcept { return file_size_; }
    uint64_t header_size() const noexcept { return header_size_; }
    uint64_t data_section_offset() const noexcept { return 8ULL + header_size_; }

    const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept { return metadata_; }

    const TensorInfo* find(std::string_view name) const noexcept;
    const uint8_t* data_ptr(const TensorInfo& info) const noexcept;
    const uint8_t* data_ptr(std::string_view name) const noexcept;

    // Human-readable summary without touching tensor data pages.
    std::string inspect_summary(size_t max_tensors = 16) const;

private:
    bool parse_header(std::string_view header_json, std::string* err_out);

    std::string path_;
    uint64_t file_size_ = 0;
    uint64_t header_size_ = 0;
    const uint8_t* mapped_base_ = nullptr;

#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
#else
    int fd_ = -1;
#endif

    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> name_to_index_;
    std::unordered_map<std::string, std::string> metadata_;
};

// Multi-shard (or single-file) Safetensors view.
// Opens either a single `.safetensors` file or a directory of `*.safetensors` shards
// and exposes unified tensor lookup + per-tensor shard resolution.
class ShardedSafetensors {
public:
    ShardedSafetensors() = default;
    ~ShardedSafetensors() = default;

    ShardedSafetensors(const ShardedSafetensors&) = delete;
    ShardedSafetensors& operator=(const ShardedSafetensors&) = delete;
    ShardedSafetensors(ShardedSafetensors&&) noexcept = default;
    ShardedSafetensors& operator=(ShardedSafetensors&&) noexcept = default;

    // Open a single `.safetensors` file, or a directory containing `*.safetensors` shards.
    bool open(const std::string& file_or_dir, std::string* err_out = nullptr);
    bool open_shards(const std::vector<std::string>& shard_paths, std::string* err_out = nullptr);
    void close() noexcept;

    bool is_open() const noexcept { return !shards_.empty(); }
    size_t num_shards() const noexcept { return shards_.size(); }
    size_t tensor_count() const noexcept { return name_to_loc_.size(); }
    uint64_t total_file_size() const noexcept;

    const SafetensorsFile& shard(size_t idx) const { return shards_.at(idx); }
    const TensorInfo* find(std::string_view name) const noexcept;
    const uint8_t* data_ptr(std::string_view name) const noexcept;
    const SafetensorsFile* file_for(std::string_view name) const noexcept;

private:
    struct TensorLoc {
        size_t shard_idx = 0;
        size_t tensor_idx = 0;
    };

    std::vector<SafetensorsFile> shards_;
    std::unordered_map<std::string, TensorLoc> name_to_loc_;
};

// Lightweight writer helper (for unit tests and offline weight repacking/swizzling tools).
struct TensorWriteSpec {
    std::string name;
    DType dtype = DType::F32;
    std::vector<int64_t> shape;
    const void* data = nullptr;
    uint64_t nbytes = 0;
};

bool write_safetensors(
    const std::string& path,
    const std::vector<TensorWriteSpec>& tensors,
    const std::unordered_map<std::string, std::string>& metadata = {},
    std::string* err_out = nullptr);

} // namespace fk
