#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fk {

// Zero-dependency C++20 Qwen2 / Qwen3-VL Byte-Level BPE Tokenizer.
// Loads vocab.json, merges.txt, and tokenizer_config.json (added_tokens_decoder).
class Qwen3Tokenizer {
public:
    // Exact Krea-2 prompt template (verified against official krea-ai/krea-2/encoder.py).
    static constexpr const char* kKrea2PromptPrefix =
        "<|im_start|>system\n"
        "Describe the image by detailing the color, shape, size, texture, quantity, text, "
        "spatial relationships of the objects and background:<|im_end|>\n"
        "<|im_start|>user\n";

    static constexpr const char* kKrea2PromptSuffix =
        "<|im_end|>\n<|im_start|>assistant\n";

    // Exact Qwen-Image-2.1 T2I prompt template (verified against diffusers QwenImage21Pipeline).
    static constexpr const char* kQwen21SystemBlock =
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

    static constexpr const char* kQwen21PromptPrefix =
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
        "<|im_start|>user\n";

    static constexpr const char* kQwen21PromptSuffix =
        "<|im_end|>\n<|im_start|>assistant\n";

    static constexpr int kPrefixDropTokens = 34;
    static constexpr int kSuffixTokens = 5;
    static constexpr int kDefaultMaxOutputTokens = 1024;

    static constexpr int32_t kEndOfTextId = 151643;
    static constexpr int32_t kImStartId = 151644;
    static constexpr int32_t kImEndId = 151645;
    static constexpr int32_t kVisionStartId = 151652;
    static constexpr int32_t kVisionEndId = 151653;
    static constexpr int32_t kImagePadId = 151655;

    Qwen3Tokenizer() = default;

    // Load tokenizer files from a directory containing vocab.json, merges.txt,
    // and tokenizer_config.json (or tokenizer.json fallback for added_tokens).
    bool load(const std::string& tokenizer_dir, std::string* err_out = nullptr);

    bool is_loaded() const noexcept { return loaded_; }
    size_t vocab_size() const noexcept { return id_to_token_.size(); }
    size_t num_merges() const noexcept { return merge_table_.size(); }
    size_t num_added_tokens() const noexcept { return added_tokens_.size(); }

    // Encode arbitrary UTF-8 text (matching special/added tokens verbatim before BPE).
    std::vector<int32_t> encode(std::string_view text) const;

    // Encode a user prompt wrapped with Krea-2's exact system/user/assistant template.
    // Truncates user_prompt tokens if total exceeds (max_output_tokens + kPrefixDropTokens),
    // preserving the 34-token prefix and 5-token suffix.
    std::vector<int32_t> encode_krea2_prompt(
        std::string_view user_prompt,
        int max_output_tokens = kDefaultMaxOutputTokens) const;

    // Encode a user prompt wrapped with Qwen-Image-2.1's exact T2I template.
    // Sets *drop_prefix_out (if non-null) to the exact tokenized length of kQwen21SystemBlock.
    std::vector<int32_t> encode_qwen21_t2i_prompt(
        std::string_view user_prompt,
        int* drop_prefix_out = nullptr,
        int max_output_tokens = 1024) const;

    // Encode a prompt with N reference images for Qwen-Image-2.1 I2I editing.
    // `image_token_counts[k]` is the number of merged vision tokens (merged_h * merged_w) for image k.
    // Sets *drop_prefix_out and *post_drop_img_mask_out (bool mask over [drop_prefix..L), true at <|image_pad|>).
    std::vector<int32_t> encode_qwen21_i2i_prompt(
        std::string_view user_prompt,
        const std::vector<int>& image_token_counts,
        int* drop_prefix_out = nullptr,
        std::vector<uint8_t>* post_drop_img_mask_out = nullptr) const;

    // Decode token IDs back to UTF-8 text.
    std::string decode(const std::vector<int32_t>& token_ids, bool skip_special_tokens = false) const;

    // Return raw vocabulary string for a token ID (empty string if out of range).
    std::string id_to_token(int32_t id) const;

private:
    struct MergeEntry {
        uint32_t rank = 0;
        int32_t merged_id = -1;
    };

    struct AddedToken {
        std::string content;
        int32_t id = -1;
        bool special = false;
    };

    bool parse_vocab_json(const std::string& path, std::string* err_out);
    bool parse_merges_txt(const std::string& path, std::string* err_out);
    bool parse_added_tokens(const std::string& tokenizer_dir, std::string* err_out);
    bool parse_tokenizer_json(const std::string& path, std::string* err_out);
    void init_byte_tables();

    void encode_ordinary_segment(std::string_view segment, std::vector<int32_t>& out) const;
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const;

    bool loaded_ = false;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<uint64_t, MergeEntry> merge_table_;
    std::vector<AddedToken> added_tokens_; // Sorted by descending content length
    std::unordered_map<int32_t, bool> is_special_id_;

    // GPT-2 byte <-> unicode mapping tables
    std::array<int32_t, 256> byte_to_token_id_{};
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;
};

} // namespace fk
