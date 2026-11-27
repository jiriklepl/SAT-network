#include "analysis.hpp"

#include "datasets.hpp"
#include "mask.hpp"
#include "program.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>

#include <optional>
#include <random>
#include <vector>

namespace {

// T0 = AND(I0, I1), T1 = OR(T0, I2), T2 = XOR(I0, I2), T3 = AND(T1, T2); outputs T3 and T0.
Program sample_program() {
    return {
        {Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 4, 3}, Instruction{kOpXor, 1, 3}, Instruction{kOpAnd, 5, 6}},
        {7, 4},
    };
}

std::vector<bool> evaluate_bits(const Program &program, const std::vector<bool> &inputs,
                                std::optional<int> flipped_source = std::nullopt) {
    std::vector<bool> values{true};
    values.insert(values.end(), inputs.begin(), inputs.end());
    const auto flip = [&](int source) {
        if (flipped_source == source) values[static_cast<std::size_t>(source)] = !values[static_cast<std::size_t>(source)];
    };
    for (int source = 0; source <= static_cast<int>(inputs.size()); ++source) flip(source);
    for (const Instruction &instr : program.instrs) {
        const bool left = values[static_cast<std::size_t>(instr.s1)];
        const bool right = values[static_cast<std::size_t>(instr.s2)];
        values.push_back(instr.op == kOpAnd ? (left && right) : instr.op == kOpXor ? (left != right) : (left || right));
        flip(static_cast<int>(values.size()) - 1);
    }
    return values;
}

// Truth table of `program` in which every `dont_care_period`-th row of every output is a don't-care.
std::vector<Example> truth_table(const Program &program, int num_inputs, std::size_t dont_care_period = 0) {
    std::vector<Example> examples;
    for (std::size_t row = 0; row < (std::size_t{1} << static_cast<unsigned>(num_inputs)); ++row) {
        std::vector<bool> inputs;
        Example example;
        for (int bit = 0; bit < num_inputs; ++bit) {
            inputs.push_back(((row >> static_cast<unsigned>(bit)) & 1U) != 0);
            example.push_input(inputs.back());
        }
        const std::vector<bool> values = evaluate_bits(program, inputs);
        for (const int output : program.outputs) {
            if (dont_care_period != 0 && row % dont_care_period == 0) {
                example.push_output(std::nullopt);
            } else {
                example.push_output(values[static_cast<std::size_t>(output)]);
            }
        }
        examples.push_back(std::move(example));
    }
    return examples;
}

Program random_program(std::mt19937 &rng, int num_inputs, int length, int num_outputs) {
    Program program;
    for (int idx = 0; idx < length; ++idx) {
        std::uniform_int_distribution<int> source(0, num_inputs + idx);
        program.instrs.push_back({std::uniform_int_distribution<int>(0, 2)(rng), source(rng), source(rng)});
    }
    std::uniform_int_distribution<int> source(0, num_inputs + length);
    for (int idx = 0; idx < num_outputs; ++idx) program.outputs.push_back(source(rng));
    return program;
}

}  // namespace

TEST_CASE("structural analyses report depths, tree sizes, cones, fanouts and users") {
    const Program program = sample_program();
    REQUIRE(source_depths(program, 3) == std::vector<int>{0, 0, 0, 0, 1, 2, 1, 3});
    REQUIRE(source_tree_sizes(program, 3) == std::vector<double>{0, 0, 0, 0, 1, 2, 1, 4});
    REQUIRE(output_cone_sizes(program, 3) == std::vector<int>{4, 1});
    REQUIRE(instruction_fanouts(program, 3) == std::vector<int>{2, 1, 1, 1});
    REQUIRE(source_users(program, 3) ==
            std::vector<std::vector<int>>{{}, {4, 6}, {4}, {5, 6}, {5}, {7}, {7}, {}});
    // Only (T0, T2) and (T1, T2) are mutually independent.
    REQUIRE(independent_instruction_pairs(program, 3) == 2);
}

TEST_CASE("structural analyses handle outputs that are not instructions and duplicated operands") {
    const Program program{{Instruction{kOpXor, 1, 1}}, {0, 1, 2}};
    REQUIRE(output_cone_sizes(program, 1) == std::vector<int>{0, 0, 1});
    REQUIRE(instruction_fanouts(program, 1) == std::vector<int>{1});
    REQUIRE(source_users(program, 1) == std::vector<std::vector<int>>{{}, {2}, {}});
    REQUIRE(independent_instruction_pairs(Program{{}, {1}}, 1) == 0);
}

TEST_CASE("tree sizes of deep programs do not overflow") {
    Program program;
    for (int idx = 0; idx < 200; ++idx) {
        program.instrs.push_back({kOpAnd, idx + 1, idx + 1});
    }
    program.outputs = {201};
    const std::vector<double> sizes = source_tree_sizes(program, 1);
    REQUIRE(sizes[10] == 511.0);
    REQUIRE(std::isfinite(sizes.back()));
    REQUIRE(sizes.back() > sizes[200]);
}

TEST_CASE("transitive fanout marks exactly the dependent sources") {
    const Program program = sample_program();
    REQUIRE(transitive_fanout(program, 3, 4) == std::vector<bool>{false, false, false, false, true, true, false, true});
    REQUIRE(transitive_fanout(program, 3, 2) == std::vector<bool>{false, false, true, false, true, true, false, true});
    REQUIRE(transitive_fanout(program, 3, 7) == std::vector<bool>{false, false, false, false, false, false, false, true});
}

TEST_CASE("node value entropy pools all instruction values") {
    const Program program{{Instruction{kOpAnd, 1, 2}, Instruction{kOpXor, 3, 1}}, {4}};
    const std::vector<Example> examples = truth_table(program, 2);
    // AND is true on one row and XOR(AND, I0) on one row: 2 of 8 pooled values are true.
    const double expected = -(0.25 * std::log2(0.25) + 0.75 * std::log2(0.75));
    REQUIRE(std::abs(node_value_entropy(program, pack_examples(examples, 2, 1)) - expected) < 1e-12);
    REQUIRE(node_value_entropy(Program{{}, {1}}, pack_examples(examples, 2, 1)) == 0.0);
}

TEST_CASE("observability mask of a masked operand excludes the masking rows") {
    // OUT = OR(AND(I0, I1), I2): the AND is only observable while I2 is false.
    const Program program{{Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 4, 3}}, {5}};
    const std::vector<Example> examples = truth_table(program, 3);
    const PackedExamples packed = pack_examples(examples, 3, 1);
    const std::vector<PackedMask> values = evaluate_all_sources(program, packed.input_masks, all_ones(packed.width));
    REQUIRE(observability_mask(program, packed, values, 4) == ~packed.input_masks[2]);
    REQUIRE(observability_mask(program, packed, values, 3) == ~values[4]);
    REQUIRE(observability_mask(program, packed, values, 5) == all_ones(packed.width));
}

TEST_CASE("observability mask matches brute-force output sensitivity") {
    std::mt19937 rng(7);
    for (int trial = 0; trial < 40; ++trial) {
        const int num_inputs = 2 + trial % 4;
        const int num_outputs = 1 + trial % 2;
        const Program program = random_program(rng, num_inputs, 3 + trial % 9, num_outputs);
        const std::vector<Example> examples = truth_table(program, num_inputs, trial % 3 == 0 ? 3 : 0);
        const PackedExamples packed = pack_examples(examples, num_inputs, num_outputs);
        const std::vector<PackedMask> values =
            evaluate_all_sources(program, packed.input_masks, all_ones(packed.width));

        for (int source = 1; source < static_cast<int>(values.size()); ++source) {
            const PackedMask observable = observability_mask(program, packed, values, source);
            for (std::size_t row = 0; row < examples.size(); ++row) {
                std::vector<bool> inputs;
                for (int bit = 0; bit < num_inputs; ++bit) inputs.push_back(examples[row].input(static_cast<std::size_t>(bit)));
                const std::vector<bool> original = evaluate_bits(program, inputs);
                const std::vector<bool> flipped = evaluate_bits(program, inputs, source);
                bool sensitive = false;
                for (std::size_t out_idx = 0; out_idx < program.outputs.size(); ++out_idx) {
                    const auto output = static_cast<std::size_t>(program.outputs[out_idx]);
                    sensitive = sensitive || (examples[row].output(out_idx).has_value() && original[output] != flipped[output]);
                }
                REQUIRE(observable.test(row) == sensitive);
            }
        }
    }
}
