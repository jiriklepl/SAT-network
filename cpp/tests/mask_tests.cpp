#include "mask.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

TEST_CASE("PackedMask constructs zero and all-ones masks across word boundaries") {
    const PackedMask zero_0(0);
    REQUIRE(zero_0.width() == 0);
    REQUIRE(zero_0.words().empty());
    REQUIRE(zero_0.is_zero());

    const PackedMask ones_5 = all_ones(5);
    REQUIRE(ones_5.width() == 5);
    REQUIRE(ones_5.words().size() == 1);
    REQUIRE(ones_5.words()[0] == 0x1f);

    const PackedMask ones_64 = all_ones(64);
    REQUIRE(ones_64.words().size() == 1);
    REQUIRE(ones_64.words()[0] == ~std::uint64_t{0});

    const PackedMask ones_65 = all_ones(65);
    REQUIRE(ones_65.words().size() == 2);
    REQUIRE(ones_65.words()[0] == ~std::uint64_t{0});
    REQUIRE(ones_65.words()[1] == 1);
}

TEST_CASE("PackedMask sets and tests bits across words") {
    PackedMask mask(130);
    mask.set(0);
    mask.set(63);
    mask.set(64);
    mask.set(129);

    REQUIRE(mask.test(0));
    REQUIRE(mask.test(63));
    REQUIRE(mask.test(64));
    REQUIRE(mask.test(129));
    REQUIRE_FALSE(mask.test(65));
    REQUIRE_THROWS_AS(mask.set(130), std::out_of_range);
    REQUIRE_THROWS_AS(mask.test(130), std::out_of_range);
    REQUIRE(mask.set_bit_indices() == std::vector<std::size_t>{0, 63, 64, 129});
}

TEST_CASE("PackedMask bitwise operations preserve width and trim high bits") {
    const PackedMask left = single_bit(0, 65) | single_bit(64, 65);
    const PackedMask right = single_bit(1, 65) | single_bit(64, 65);

    const PackedMask both = left & right;
    REQUIRE(both.set_bit_indices() == std::vector<std::size_t>{64});

    const PackedMask either = left | right;
    REQUIRE(either.set_bit_indices() == std::vector<std::size_t>{0, 1, 64});

    const PackedMask xor_mask = left ^ right;
    REQUIRE(xor_mask.set_bit_indices() == std::vector<std::size_t>{0, 1});
    REQUIRE(xor_mask.words()[1] == 0);

    PackedMask inplace = left;
    inplace &= right;
    REQUIRE(inplace == both);
    inplace = left;
    inplace |= right;
    REQUIRE(inplace == either);
    inplace = left;
    inplace ^= right;
    REQUIRE(inplace == xor_mask);

    REQUIRE(left.count() == 2);
    REQUIRE(both.count() == 1);
    REQUIRE(either.count() == 3);

    const PackedMask inv = ~left;
    REQUIRE(inv.width() == 65);
    REQUIRE_FALSE(inv.test(0));
    REQUIRE(inv.test(1));
    REQUIRE_FALSE(inv.test(64));
    REQUIRE(inv.count() == 63);

    const PackedMask sliced = left.slice(0, 64);
    REQUIRE(sliced.width() == 64);
    REQUIRE(sliced.count() == 1);
    REQUIRE(sliced.test(0));
    REQUIRE_FALSE(sliced.test(1));

    const PackedMask sliced_cross = left.slice(1, 64);
    REQUIRE(sliced_cross.width() == 64);
    REQUIRE(sliced_cross.count() == 1);
    REQUIRE(sliced_cross.test(63));
}

TEST_CASE("PackedMask rejects bitwise operations with mismatched widths") {
    REQUIRE_THROWS(operator&(PackedMask(5), PackedMask(6)));
    REQUIRE_THROWS(operator|(PackedMask(5), PackedMask(6)));
    REQUIRE_THROWS(operator^(PackedMask(5), PackedMask(6)));
}

TEST_CASE("PackedMask slices agree with bit-by-bit copies at every offset") {
    const unsigned width = 200;
    PackedMask mask(width);
    // A fixed pattern without a period that divides the word size.
    for (std::size_t idx = 0; idx < width; ++idx) {
        if (idx % 3 == 0 || idx % 7 == 2) mask.set(idx);
    }
    for (const std::size_t start : {0U, 1U, 13U, 63U, 64U, 65U, 127U, 128U, 150U, 199U, 200U}) {
        for (const std::size_t count : {0U, 1U, 63U, 64U, 65U, 100U, 200U, 1000U}) {
            const PackedMask sliced = mask.slice(start, count);
            const std::size_t expected_width = std::min<std::size_t>(count, width - start);
            REQUIRE(sliced.width() == expected_width);
            PackedMask expected(static_cast<unsigned>(expected_width));
            for (std::size_t idx = 0; idx < expected_width; ++idx) {
                if (mask.test(start + idx)) expected.set(idx);
            }
            REQUIRE(sliced == expected);
        }
    }
    REQUIRE_THROWS(mask.slice(width + 1, 1));
}
