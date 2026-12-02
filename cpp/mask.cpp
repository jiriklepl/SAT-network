#include "mask.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <bit>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr std::uint64_t kAllOnesWord = ~std::uint64_t{0};

std::size_t word_count(std::size_t width) {
    return (width + kMaskWordBits - 1) / kMaskWordBits;
}

std::uint64_t bit_in_word(std::size_t idx) {
    return std::uint64_t{1} << (idx % kMaskWordBits);
}

// The bits of the last word that a mask of `width` bits uses.
std::uint64_t high_word_mask(std::size_t width) {
    const std::size_t used = width % kMaskWordBits;
    return used == 0 ? kAllOnesWord : bit_in_word(used) - 1;
}

void require_same_width(const PackedMask &left, const PackedMask &right) {
    if (left.width() != right.width()) {
        throw std::runtime_error("PackedMask width mismatch");
    }
}

}  // namespace

PackedMask::PackedMask(unsigned width) : width_(width), words_(word_count(width), 0) {}

PackedMask::PackedMask(unsigned width, std::vector<std::uint64_t> words) : width_(width), words_(std::move(words)) {
    if (words_.size() != word_count(width_)) {
        throw std::runtime_error("PackedMask word count does not match width");
    }
    trim_unused_bits();
}

unsigned PackedMask::width() const {
    return width_;
}

std::span<const std::uint64_t> PackedMask::words() const {
    return words_;
}

std::uint64_t PackedMask::word(std::size_t word_idx) const noexcept {
    return word_idx < words_.size() ? words_[word_idx] : 0;
}

bool PackedMask::is_zero() const {
    return std::ranges::all_of(words_, [](std::uint64_t word) { return word == 0; });
}

std::size_t PackedMask::count() const {
    std::size_t total = 0;
    for (const std::uint64_t w : words_) {
        total += static_cast<std::size_t>(std::popcount(w));
    }
    return total;
}

bool PackedMask::test(std::size_t idx) const {
    if (idx >= width_) {
        throw std::out_of_range("PackedMask bit index out of range");
    }
    return (words_[idx / kMaskWordBits] & bit_in_word(idx)) != 0;
}

void PackedMask::set(std::size_t idx) {
    if (idx >= width_) {
        throw std::out_of_range("PackedMask bit index out of range");
    }
    words_[idx / kMaskWordBits] |= bit_in_word(idx);
}

void PackedMask::push_back(bool bit) {
    const std::size_t idx = width_++;
    if (idx % kMaskWordBits == 0) {
        words_.push_back(0);
    }
    if (bit) {
        words_[idx / kMaskWordBits] |= bit_in_word(idx);
    }
}

std::vector<std::size_t> PackedMask::set_bit_indices() const {
    std::vector<std::size_t> indices;
    for (std::size_t word_idx = 0; word_idx < words_.size(); ++word_idx) {
        std::uint64_t word = words_[word_idx];
        while (word != 0) {
            // Bits beyond the width are always clear, see `trim_unused_bits`.
            indices.push_back(word_idx * kMaskWordBits + static_cast<std::size_t>(std::countr_zero(word)));
            word &= word - 1;
        }
    }
    return indices;
}

PackedMask PackedMask::slice(std::size_t start, std::size_t count) const {
    if (start > width_) {
        throw std::out_of_range("PackedMask slice start out of range");
    }
    const std::size_t actual_count = std::min<std::size_t>(count, width_ - start);
    const std::size_t first_word = start / kMaskWordBits;
    const std::size_t shift = start % kMaskWordBits;
    std::vector<std::uint64_t> words(word_count(actual_count));
    for (std::size_t w = 0; w < words.size(); ++w) {
        words[w] = word(first_word + w) >> shift;
        // The rest of the word comes from the low bits of the next one; `word` is zero past the end.
        if (shift != 0) words[w] |= word(first_word + w + 1) << (kMaskWordBits - shift);
    }
    return {static_cast<unsigned>(actual_count), std::move(words)};
}

PackedMask PackedMask::operator~() const {
    PackedMask result = *this;
    for (std::uint64_t &w : result.words_) {
        w = ~w;
    }
    result.trim_unused_bits();
    return result;
}

PackedMask &PackedMask::operator&=(const PackedMask &other) {
    require_same_width(*this, other);
    for (std::size_t idx = 0; idx < words_.size(); ++idx) {
        words_[idx] &= other.words_[idx];
    }
    return *this;
}

PackedMask &PackedMask::operator|=(const PackedMask &other) {
    require_same_width(*this, other);
    for (std::size_t idx = 0; idx < words_.size(); ++idx) {
        words_[idx] |= other.words_[idx];
    }
    return *this;
}

PackedMask &PackedMask::operator^=(const PackedMask &other) {
    require_same_width(*this, other);
    for (std::size_t idx = 0; idx < words_.size(); ++idx) {
        words_[idx] ^= other.words_[idx];
    }
    return *this;
}

// Every mask keeps the bits beyond its width clear. Only the constructor from words and the complement can set
// them; the other operations preserve the invariant.
void PackedMask::trim_unused_bits() {
    if (!words_.empty()) {
        words_.back() &= high_word_mask(width_);
    }
}

bool operator==(const PackedMask &left, const PackedMask &right) {
    return left.width_ == right.width_ && left.words_ == right.words_;
}

bool operator!=(const PackedMask &left, const PackedMask &right) {
    return !(left == right);
}

PackedMask operator&(PackedMask left, const PackedMask &right) {
    left &= right;
    return left;
}

PackedMask operator|(PackedMask left, const PackedMask &right) {
    left |= right;
    return left;
}

PackedMask operator^(PackedMask left, const PackedMask &right) {
    left ^= right;
    return left;
}

PackedMask all_ones(unsigned width) {
    std::vector<std::uint64_t> words(word_count(width), kAllOnesWord);
    return {width, std::move(words)};
}

bool agree_on(const PackedMask &left, const PackedMask &right, const PackedMask &care) {
    require_same_width(left, right);
    require_same_width(left, care);
    const auto left_words = left.words();
    const auto right_words = right.words();
    const auto care_words = care.words();
    for (std::size_t idx = 0; idx < left_words.size(); ++idx) {
        if (((left_words[idx] ^ right_words[idx]) & care_words[idx]) != 0) return false;
    }
    return true;
}

PackedMask single_bit(std::size_t idx, unsigned width) {
    PackedMask result(width);
    result.set(idx);
    return result;
}
