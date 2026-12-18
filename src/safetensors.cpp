#include "fk/safetensors.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fk {

const char* dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::F32:     return "F32";
        case DType::F16:     return "F16";
        case DType::BF16:    return "BF16";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::F8_E5M2: return "F8_E5M2";
        case DType::U8:      return "U8";
        case DType::I8:      return "I8";
        case DType::I16:     return "I16";
        case DType::I32:     return "I32";
        case DType::I64:     return "I64";
        case DType::U16:     return "U16";
        case DType::U32:     return "U32";
        case DType::U64:     return "U64";
        case DType::F64:     return "F64";
        case DType::BOOL:    return "BOOL";
        default:             return "UNKNOWN";
    }
}

DType parse_dtype(std::string_view s) noexcept {
    if (s == "F32")     return DType::F32;
    if (s == "F16")     return DType::F16;
    if (s == "BF16")    return DType::BF16;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "F8_E5M2") return DType::F8_E5M2;
    if (s == "U8")      return DType::U8;
    if (s == "I8")      return DType::I8;
    if (s == "I16")     return DType::I16;
    if (s == "I32")     return DType::I32;
    if (s == "I64")     return DType::I64;
    if (s == "U16")     return DType::U16;
    if (s == "U32")     return DType::U32;
    if (s == "U64")     return DType::U64;
    if (s == "F64")     return DType::F64;
    if (s == "BOOL")    return DType::BOOL;
    return DType::UNKNOWN;
}

size_t dtype_element_size(DType dt) noexcept {
    switch (dt) {
        case DType::F32:
        case DType::I32:
        case DType::U32:     return 4;
        case DType::F16:
        case DType::BF16:
        case DType::I16:
        case DType::U16:     return 2;
        case DType::F8_E4M3:
        case DType::F8_E5M2:
        case DType::U8:
        case DType::I8:
        case DType::BOOL:    return 1;
        case DType::I64:
        case DType::U64:
        case DType::F64:     return 8;
        default:             return 0;
    }
}

namespace {

// Minimal zero-dependency recursive-descent JSON parser tailored for Safetensors headers.
class JsonCursor {
public:
    explicit JsonCursor(std::string_view src) : src_(src) {}

    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' || src_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool eof() const { return pos_ >= src_.size(); }
    char peek() const { return pos_ < src_.size() ? src_[pos_] : '\0'; }

    bool consume(char expected) {
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= src_.size()) return false;
                char esc = src_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > src_.size()) return false;
                        unsigned code = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = src_[pos_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(10 + h - 'A');
                            else return false;
                        }
                        if (code < 0x80) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_uint64(uint64_t& out) {
        skip_ws();
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) return false;
        uint64_t val = 0;
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            val = val * 10ULL + static_cast<uint64_t>(src_[pos_] - '0');
            ++pos_;
        }
        out = val;
        return true;
    }

    bool parse_int64(int64_t& out) {
        skip_ws();
        bool neg = false;
        if (pos_ < src_.size() && src_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        uint64_t uval = 0;
        if (!parse_uint64(uval)) return false;
        out = neg ? -static_cast<int64_t>(uval) : static_cast<int64_t>(uval);
        return true;
    }

    bool skip_value() {
        skip_ws();
        if (eof()) return false;
        char c = peek();
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (peek() == '}') { ++pos_; return true; }
            while (true) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value()) return false;
                skip_ws();
                if (peek() == ',') { ++pos_; continue; }
                if (peek() == '}') { ++pos_; return true; }
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (peek() == ']') { ++pos_; return true; }
            while (true) {
                if (!skip_value()) return false;
                skip_ws();
                if (peek() == ',') { ++pos_; continue; }
                if (peek() == ']') { ++pos_; return true; }
                return false;
            }
        }
        if (c == 't' && src_.substr(pos_, 4) == "true")  { pos_ += 4; return true; }
        if (c == 'f' && src_.substr(pos_, 5) == "false") { pos_ += 5; return true; }
        if (c == 'n' && src_.substr(pos_, 4) == "null")  { pos_ += 4; return true; }
        // Number
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            if (c == '-') ++pos_;
            while (pos_ < src_.size() && (std::isdigit(static_cast<unsigned char>(src_[pos_])) ||
                                          src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E' ||
                                          src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            return true;
        }
        return false;
    }

    size_t pos() const { return pos_; }

private:
    std::string_view src_;
    size_t pos_ = 0;
};

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

} // namespace

SafetensorsFile::~SafetensorsFile() {
    close();
}

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept {
    *this = std::move(other);
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
    if (this == &other) return *this;
    close();
    path_ = std::move(other.path_);
    file_size_ = other.file_size_;
    header_size_ = other.header_size_;
    mapped_base_ = other.mapped_base_;
#ifdef _WIN32
    file_handle_ = other.file_handle_;
    mapping_handle_ = other.mapping_handle_;
    other.file_handle_ = nullptr;
    other.mapping_handle_ = nullptr;
#else
    fd_ = other.fd_;
    other.fd_ = -1;
#endif
    other.file_size_ = 0;
    other.header_size_ = 0;
    other.mapped_base_ = nullptr;
    tensors_ = std::move(other.tensors_);
    name_to_index_ = std::move(other.name_to_index_);
    metadata_ = std::move(other.metadata_);
    return *this;
}

void SafetensorsFile::close() noexcept {
#ifdef _WIN32
    if (mapped_base_) {
        UnmapViewOfFile(mapped_base_);
        mapped_base_ = nullptr;
    }
    if (mapping_handle_) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (mapped_base_) {
        munmap(const_cast<uint8_t*>(mapped_base_), static_cast<size_t>(file_size_));
        mapped_base_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    file_size_ = 0;
    header_size_ = 0;
    tensors_.clear();
    name_to_index_.clear();
    metadata_.clear();
    path_.clear();
}

bool SafetensorsFile::open(const std::string& path, std::string* err_out) {
    close();
    path_ = path;

#ifdef _WIN32
    HANDLE hFile = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        if (err_out) *err_out = "CreateFileA failed for: " + path;
        return false;
    }

    LARGE_INTEGER li_size{};
    if (!GetFileSizeEx(hFile, &li_size) || li_size.QuadPart < 8) {
        CloseHandle(hFile);
        if (err_out) *err_out = "File too small or GetFileSizeEx failed: " + path;
        return false;
    }
    file_size_ = static_cast<uint64_t>(li_size.QuadPart);

    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        CloseHandle(hFile);
        if (err_out) *err_out = "CreateFileMappingA failed for: " + path;
        return false;
    }

    void* view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        if (err_out) *err_out = "MapViewOfFile failed for: " + path;
        return false;
    }

    file_handle_ = hFile;
    mapping_handle_ = hMap;
    mapped_base_ = static_cast<const uint8_t*>(view);
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err_out) *err_out = "open() failed for: " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        if (err_out) *err_out = "fstat() failed or file too small: " + path;
        return false;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    void* view = mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
        ::close(fd);
        if (err_out) *err_out = "mmap() failed for: " + path;
        return false;
    }
    fd_ = fd;
    mapped_base_ = static_cast<const uint8_t*>(view);
#endif

    // First 8 bytes: little-endian uint64 JSON header length.
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, mapped_base_, sizeof(uint64_t));
    if (hdr_len == 0 || 8ULL + hdr_len > file_size_) {
        if (err_out) *err_out = "Invalid safetensors header length";
        close();
        return false;
    }
    header_size_ = hdr_len;

    std::string_view header_json(
        reinterpret_cast<const char*>(mapped_base_ + 8),
        static_cast<size_t>(header_size_));

    if (!parse_header(header_json, err_out)) {
        close();
        return false;
    }
    return true;
}

bool SafetensorsFile::parse_header(std::string_view header_json, std::string* err_out) {
    JsonCursor cur(header_json);
    if (!cur.consume('{')) {
        if (err_out) *err_out = "Safetensors header does not start with '{'";
        return false;
    }

    cur.skip_ws();
    if (cur.peek() == '}') return true;

    const uint64_t data_bytes_total = file_size_ - data_section_offset();

    while (true) {
        std::string key;
        if (!cur.parse_string(key)) {
            if (err_out) *err_out = "Failed to parse top-level key in safetensors header";
            return false;
        }
        if (!cur.consume(':')) {
            if (err_out) *err_out = "Expected ':' after key: " + key;
            return false;
        }

        if (key == "__metadata__") {
            if (!cur.consume('{')) {
                if (err_out) *err_out = "__metadata__ is not a JSON object";
                return false;
            }
            cur.skip_ws();
            if (cur.peek() != '}') {
                while (true) {
                    std::string mk;
                    if (!cur.parse_string(mk)) {
                        if (err_out) *err_out = "Failed to parse __metadata__ key";
                        return false;
                    }
                    if (!cur.consume(':')) return false;
                    cur.skip_ws();
                    if (cur.peek() == '"') {
                        std::string mv;
                        if (!cur.parse_string(mv)) return false;
                        metadata_.emplace(std::move(mk), std::move(mv));
                    } else {
                        if (!cur.skip_value()) return false;
                    }
                    cur.skip_ws();
                    if (cur.peek() == ',') { cur.consume(','); continue; }
                    if (cur.peek() == '}') break;
                    return false;
                }
            }
            if (!cur.consume('}')) return false;
        } else {
            TensorInfo info;
            info.name = std::move(key);
            if (!cur.consume('{')) {
                if (err_out) *err_out = "Tensor entry is not a JSON object: " + info.name;
                return false;
            }
            bool has_offsets = false;
            cur.skip_ws();
            if (cur.peek() != '}') {
                while (true) {
                    std::string field;
                    if (!cur.parse_string(field)) {
                        if (err_out) *err_out = "Failed to parse field name in tensor: " + info.name;
                        return false;
                    }
                    if (!cur.consume(':')) return false;

                    if (field == "dtype") {
                        std::string dt_str;
                        if (!cur.parse_string(dt_str)) return false;
                        info.dtype = parse_dtype(dt_str);
                    } else if (field == "shape") {
                        if (!cur.consume('[')) return false;
                        cur.skip_ws();
                        if (cur.peek() != ']') {
                            while (true) {
                                int64_t dim = 0;
                                if (!cur.parse_int64(dim)) return false;
                                info.shape.push_back(dim);
                                cur.skip_ws();
                                if (cur.peek() == ',') { cur.consume(','); continue; }
                                if (cur.peek() == ']') break;
                                return false;
                            }
                        }
                        if (!cur.consume(']')) return false;
                    } else if (field == "data_offsets") {
                        if (!cur.consume('[')) return false;
                        uint64_t start = 0, end = 0;
                        if (!cur.parse_uint64(start)) return false;
                        if (!cur.consume(',')) return false;
                        if (!cur.parse_uint64(end)) return false;
                        if (!cur.consume(']')) return false;
                        info.data_offset_start = start;
                        info.data_offset_end = end;
                        has_offsets = true;
                    } else {
                        if (!cur.skip_value()) return false;
                    }

                    cur.skip_ws();
                    if (cur.peek() == ',') { cur.consume(','); continue; }
                    if (cur.peek() == '}') break;
                    return false;
                }
            }
            if (!cur.consume('}')) return false;

            if (!has_offsets || info.data_offset_end < info.data_offset_start ||
                info.data_offset_end > data_bytes_total) {
                if (err_out) *err_out = "Invalid data_offsets for tensor: " + info.name;
                return false;
            }

            size_t idx = tensors_.size();
            name_to_index_.emplace(info.name, idx);
            tensors_.push_back(std::move(info));
        }

        cur.skip_ws();
        if (cur.peek() == ',') { cur.consume(','); continue; }
        if (cur.peek() == '}') { cur.consume('}'); break; }
        if (err_out) *err_out = "Unexpected character in safetensors header";
        return false;
    }

    return true;
}

const TensorInfo* SafetensorsFile::find(std::string_view name) const noexcept {
    auto it = name_to_index_.find(std::string(name));
    if (it == name_to_index_.end()) return nullptr;
    return &tensors_[it->second];
}

const uint8_t* SafetensorsFile::data_ptr(const TensorInfo& info) const noexcept {
    if (!mapped_base_) return nullptr;
    return mapped_base_ + data_section_offset() + info.data_offset_start;
}

const uint8_t* SafetensorsFile::data_ptr(std::string_view name) const noexcept {
    const TensorInfo* info = find(name);
    if (!info) return nullptr;
    return data_ptr(*info);
}

std::string SafetensorsFile::inspect_summary(size_t max_tensors) const {
    std::ostringstream oss;
    oss << "SafetensorsFile(" << path_ << "): "
        << tensors_.size() << " tensors, file="
        << (static_cast<double>(file_size_) / (1024.0 * 1024.0)) << " MiB, header="
        << header_size_ << " B, metadata=" << metadata_.size() << " keys\n";
    size_t count = std::min(max_tensors, tensors_.size());
    for (size_t i = 0; i < count; ++i) {
        const auto& t = tensors_[i];
        oss << "  [" << i << "] " << t.name << " : " << dtype_name(t.dtype) << " [";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) oss << ", ";
            oss << t.shape[d];
        }
        oss << "] (" << t.nbytes() << " B)\n";
    }
    if (tensors_.size() > count) {
        oss << "  ... (" << (tensors_.size() - count) << " more tensors)\n";
    }
    return oss.str();
}

bool write_safetensors(
    const std::string& path,
    const std::vector<TensorWriteSpec>& tensors,
    const std::unordered_map<std::string, std::string>& metadata,
    std::string* err_out) {
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;

    if (!metadata.empty()) {
        hdr << "\"__metadata__\":{";
        bool mfirst = true;
        for (const auto& [k, v] : metadata) {
            if (!mfirst) hdr << ",";
            mfirst = false;
            hdr << "\"" << json_escape(k) << "\":\"" << json_escape(v) << "\"";
        }
        hdr << "}";
        first = false;
    }

    uint64_t cursor = 0;
    for (const auto& t : tensors) {
        if (!first) hdr << ",";
        first = false;
        uint64_t end = cursor + t.nbytes;
        hdr << "\"" << json_escape(t.name) << "\":{"
            << "\"dtype\":\"" << dtype_name(t.dtype) << "\","
            << "\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) hdr << ",";
            hdr << t.shape[i];
        }
        hdr << "],\"data_offsets\":[" << cursor << "," << end << "]}";
        cursor = end;
    }
    hdr << "}";

    std::string hdr_str = hdr.str();
    // Pad header with spaces to 8-byte alignment for clean tensor alignment.
    while ((hdr_str.size() % 8) != 0) hdr_str.push_back(' ');

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err_out) *err_out = "Failed to open output file: " + path;
        return false;
    }

    uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
        if (t.nbytes > 0) {
            if (!t.data) {
                if (err_out) *err_out = "Null data pointer for non-empty tensor: " + t.name;
                return false;
            }
            ofs.write(reinterpret_cast<const char*>(t.data), static_cast<std::streamsize>(t.nbytes));
        }
    }
    if (!ofs.good()) {
        if (err_out) *err_out = "Write failed for: " + path;
        return false;
    }
    return true;
}

bool ShardedSafetensors::open(const std::string& file_or_dir, std::string* err_out) {
    close();
    std::error_code ec;
    const std::filesystem::path p(file_or_dir);
    if (!std::filesystem::exists(p, ec)) {
        if (err_out) *err_out = "Safetensors path does not exist: " + file_or_dir;
        return false;
    }

    if (std::filesystem::is_regular_file(p, ec)) {
        return open_shards({file_or_dir}, err_out);
    }

    if (std::filesystem::is_directory(p, ec)) {
        std::vector<std::string> shard_paths;
        for (const auto& entry : std::filesystem::directory_iterator(p, ec)) {
            if (ec) break;
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() == ".safetensors") {
                shard_paths.push_back(entry.path().string());
            }
        }
        std::sort(shard_paths.begin(), shard_paths.end());
        if (shard_paths.empty()) {
            if (err_out) *err_out = "No .safetensors files found in directory: " + file_or_dir;
            return false;
        }
        return open_shards(shard_paths, err_out);
    }

    if (err_out) *err_out = "Unsupported path type for safetensors: " + file_or_dir;
    return false;
}

bool ShardedSafetensors::open_shards(const std::vector<std::string>& shard_paths, std::string* err_out) {
    close();
    if (shard_paths.empty()) {
        if (err_out) *err_out = "ShardedSafetensors::open_shards called with empty shard list";
        return false;
    }

    shards_.reserve(shard_paths.size());
    for (size_t s = 0; s < shard_paths.size(); ++s) {
        SafetensorsFile sf;
        if (!sf.open(shard_paths[s], err_out)) {
            close();
            return false;
        }
        const auto& tensors = sf.tensors();
        for (size_t ti = 0; ti < tensors.size(); ++ti) {
            name_to_loc_[tensors[ti].name] = TensorLoc{s, ti};
        }
        shards_.push_back(std::move(sf));
    }
    return true;
}

void ShardedSafetensors::close() noexcept {
    name_to_loc_.clear();
    shards_.clear();
}

uint64_t ShardedSafetensors::total_file_size() const noexcept {
    uint64_t total = 0;
    for (const auto& sf : shards_) {
        total += sf.file_size();
    }
    return total;
}

const TensorInfo* ShardedSafetensors::find(std::string_view name) const noexcept {
    auto it = name_to_loc_.find(std::string(name));
    if (it == name_to_loc_.end()) return nullptr;
    const auto& loc = it->second;
    return &shards_[loc.shard_idx].tensors()[loc.tensor_idx];
}

const uint8_t* ShardedSafetensors::data_ptr(std::string_view name) const noexcept {
    auto it = name_to_loc_.find(std::string(name));
    if (it == name_to_loc_.end()) return nullptr;
    const auto& loc = it->second;
    const auto& sf = shards_[loc.shard_idx];
    return sf.data_ptr(sf.tensors()[loc.tensor_idx]);
}

const SafetensorsFile* ShardedSafetensors::file_for(std::string_view name) const noexcept {
    auto it = name_to_loc_.find(std::string(name));
    if (it == name_to_loc_.end()) return nullptr;
    return &shards_[it->second.shard_idx];
}

} // namespace fk
