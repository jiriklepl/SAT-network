#include "datasets.hpp"
#include "program.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstddef>

#include <exception>
#include <sstream>
#include <string>
#include <vector>

TEST_CASE("program source formatting and text emission") {
    REQUIRE(format_source(0, 2) == "1");
    REQUIRE(format_source(1, 2) == "I0");
    REQUIRE(format_source(2, 2) == "I1");
    REQUIRE(format_source(3, 2) == "T0");

    REQUIRE(parse_source("1", 2) == 0);
    REQUIRE(parse_source("I0", 2) == 1);
    REQUIRE(parse_source("I1", 2) == 2);
    REQUIRE(parse_source("T0", 2) == 3);
    REQUIRE_THROWS(parse_source("I2", 2));
    REQUIRE_THROWS(parse_source("T5", 2, 5));
    REQUIRE_THROWS(parse_source("X", 2));

    REQUIRE(is_commutative_op(kOpAnd));
    REQUIRE(is_commutative_op(kOpXor));
    REQUIRE(is_commutative_op(kOpOr));
    REQUIRE_FALSE(is_commutative_op(-1));

    REQUIRE(output_selector_name(0) == "OUT_0_idx");
    REQUIRE(output_selector_name(4) == "OUT_4_idx");

    const Program xor_program{{Instruction{kOpXor, 1, 2}}, {3}};
    std::ostringstream emitted;
    emit_program(emitted, xor_program, 2);
    REQUIRE(emitted.str() == "T0: XOR(I0, I1)\nOUT0: T0\n");

    const Program parsed = parse_program(emitted.str(), 2, 1);
    REQUIRE(parsed.instrs.size() == 1);
    REQUIRE(parsed.instrs[0].op == kOpXor);
    REQUIRE(parsed.instrs[0].s1 == 1);
    REQUIRE(parsed.instrs[0].s2 == 2);
    REQUIRE(parsed.outputs == std::vector<int>{3});
}

TEST_CASE("program parsing rejects invalid straight-line programs") {
    REQUIRE_THROWS(parse_program("T1: XOR(I0, I0)\nOUT0: T0\n", 1, 1));
    REQUIRE_THROWS(parse_program("T0: XOR(I0, T0)\nOUT0: T0\n", 1, 1));
    REQUIRE_THROWS(parse_program("T0: XOR(I0, T1)\nOUT0: T0\n", 1, 1));
    REQUIRE_THROWS(parse_program("T0: XOR(I0, I0) trailing\nOUT0: T0\n", 1, 1));
    REQUIRE_THROWS(parse_program("OUT0: T0\n", 1, 1));
    REQUIRE_THROWS(parse_program("OUT0: I0\nOUT0: 1\n", 1, 1));
    REQUIRE_THROWS(parse_program("T0: XOR(I0, I0)\n", 1, 1));
    REQUIRE_THROWS(parse_program("OUT0: I0\n", -1, 1));

    const Program direct_outputs = parse_program("# comment\n\nOUT0: I0\nOUT1: 1\n", 1, 2);
    REQUIRE(direct_outputs.outputs == std::vector<int>{1, 0});
}

TEST_CASE("C++ emission preserves word-parallel gates and output sources") {
    const Program program = parse_program("T0: XOR(1, I0)\nT1: AND(T0, I1)\nOUT0: T1\nOUT1: I0\nOUT2: 1\n", 2, 3);
    std::ostringstream emitted;
    emit_program_cpp(emitted, program, 2, "example_1");
    const std::string code = emitted.str();
    REQUIRE(code.find("struct Rule_example_1") != std::string::npos);
    REQUIRE(code.find("static_cast<Word>(~Word{0}) ^ inputs[0]") != std::string::npos);
    REQUIRE(code.find("T1 = T0 & inputs[1]") != std::string::npos);
    REQUIRE(code.find("outputs[0] = T1") != std::string::npos);
    REQUIRE(code.find("outputs[1] = inputs[0]") != std::string::npos);
    REQUIRE(code.find("outputs[2] = static_cast<Word>(~Word{0})") != std::string::npos);
    REQUIRE_THROWS(emit_program_cpp(emitted, program, 2, "invalid-name"));
    REQUIRE_THROWS(emit_program_cpp(emitted, Program{{Instruction{kOpAnd, 1, 2}}, {2}}, 1, "invalid"));
}

TEST_CASE("program BLIF emission matches supported logic gates") {
    const Program program{{Instruction{kOpAnd, 1, 2}, Instruction{kOpXor, 1, 2}, Instruction{kOpOr, 3, 4}}, {5}};
    std::ostringstream emitted;
    emit_program_blif(emitted, program, 2);
    REQUIRE(emitted.str().find(".model spec\n") == 0);
    REQUIRE(emitted.str().contains(".names I0 I1 T0\n11 1\n"));
    REQUIRE(emitted.str().contains(".names I0 I1 T1\n10 1\n01 1\n"));
    REQUIRE(emitted.str().contains(".names T0 T1 T2\n10 1\n01 1\n11 1\n"));
    REQUIRE(emitted.str().contains(".names T2 OUT0\n1 1\n.end\n"));

    const Program duplicate_and{{Instruction{kOpAnd, 1, 1}}, {2}};
    REQUIRE_THROWS(emit_program_blif(emitted, duplicate_and, 1));
}

TEST_CASE("spec BLIF export emits truth table and rejects don't-cares") {
    std::vector<Example> examples = {
        make_example("00", "0"),
        make_example("01", "1"),
        make_example("10", "1"),
        make_example("11", "0"),
    };
    std::ostringstream emitted;
    export_spec_blif(emitted, examples, 2, 1);
    REQUIRE(emitted.str() ==
            ".model synth_program\n.inputs I0 I1\n.outputs OUT0\n.names I0 I1 OUT0\n01 1\n10 1\n.end\n");

    std::vector<Example> dont_care = {make_example({false}, {std::nullopt})};
    REQUIRE_THROWS(export_spec_blif(emitted, dont_care, 1, 1));
}

TEST_CASE("packed verification accepts valid XOR and reports mismatches") {
    std::vector<Example> examples = {
        make_example("00", "0"),
        make_example("01", "1"),
        make_example("10", "1"),
        make_example("11", "0"),
    };

    const Program xor_program{{Instruction{kOpXor, 1, 2}}, {3}};
    REQUIRE(verify_program(xor_program, examples, 2, 1).empty());

    const Program or_program{{Instruction{kOpOr, 1, 2}}, {3}};
    std::vector<std::size_t> mismatches = verify_program(or_program, examples, 2, 1);
    REQUIRE(mismatches == std::vector<std::size_t>{3});
}

TEST_CASE("packed verification respects don't-care output masks") {
    std::vector<Example> examples = {
        make_example({false}, {std::nullopt}),
        make_example("1", "1"),
    };
    const Program constant_one{{}, {0}};
    REQUIRE(verify_program(constant_one, examples, 1, 1).empty());

    PackedExamples packed = pack_examples(examples, 1, 1);
    REQUIRE(packed.width == 2);
    REQUIRE(packed.input_masks[0].set_bit_indices() == std::vector<std::size_t>{1});
    REQUIRE(packed.output_values[0].set_bit_indices() == std::vector<std::size_t>{1});
    REQUIRE(packed.output_dont_care_masks[0].set_bit_indices() == std::vector<std::size_t>{0});
}

TEST_CASE("packed verification handles more than one mask word") {
    std::vector<Example> examples;
    for (std::size_t idx = 0; idx < 130; ++idx) {
        const bool bit = (idx % 2) != 0;
        examples.push_back(make_example({bit}, {bit}));
    }

    const Program identity{{}, {1}};
    REQUIRE(verify_program(identity, examples, 1, 1).empty());

    const Program constant_one{{}, {0}};
    std::vector<std::size_t> mismatches = verify_program(constant_one, examples, 1, 1);
    std::vector<std::size_t> expected;
    for (std::size_t idx = 0; idx < 130; idx += 2) {
        expected.push_back(idx);
    }
    REQUIRE(mismatches == expected);
}

TEST_CASE("program spec computes source counts and bit widths") {
    REQUIRE(ProgramSpec{2, 1, 0}.total_sources() == 3);
    REQUIRE(ProgramSpec{2, 1, 0}.idx_bits() == 2);
    REQUIRE(ProgramSpec{3, 2, 5}.total_sources() == 9);
    REQUIRE(ProgramSpec{3, 2, 5}.idx_bits() == 4);
}

TEST_CASE("source parsing tells malformed indices from indices out of range") {
    const auto message = [](const char *text) -> std::string {
        try {
            (void)parse_source(text, 2, 5);
        } catch (const std::exception &error) {
            return error.what();
        }
        return "";
    };
    REQUIRE(message("I3x") == "Invalid input index in source: I3x");
    REQUIRE(message("I") == "Invalid input index in source: I");
    REQUIRE(message("I2") == "Input index out of range: I2");
    REQUIRE(message("T") == "Invalid temporary index in source: T");
    REQUIRE(message("T5") == "Temporary index out of range: T5");
    REQUIRE(message("T-1") == "Temporary index out of range: T-1");
}

TEST_CASE("a gate is evaluated without its unused third operand") {
    const std::vector<Example> examples = {
        make_example("00", "0"), make_example("01", "0"), make_example("10", "0"), make_example("11", "1")};
    const PackedExamples packed = pack_examples(examples, 2, 1);
    // Only a lookup table reads `s3`; a gate may carry anything there.
    const Program program{{Instruction{.op = kOpAnd, .s1 = 1, .s2 = 2, .s3 = 1000}}, {3}};
    const std::vector<PackedMask> values = evaluate_all_sources(program, packed.input_masks, all_ones(packed.width));
    REQUIRE(values.size() == 4);
    REQUIRE(values[3] == (packed.input_masks[0] & packed.input_masks[1]));
    REQUIRE(verify_program_packed_ok(program, packed, 1));
    REQUIRE(verify_program(program, examples, 2, 1).empty());
}

TEST_CASE("lookup tables reject operands of different widths") {
    const Instruction majority{.op = kOpLut, .s1 = 1, .s2 = 2, .s3 = 3, .table = 0xE8};
    REQUIRE_THROWS(apply_instruction_mask(majority, PackedMask(5), PackedMask(5), PackedMask(6)));
    REQUIRE_THROWS(apply_instruction_mask(majority, PackedMask(70), PackedMask(5), PackedMask(70)));
    REQUIRE(apply_instruction_mask(majority, all_ones(70), PackedMask(70), all_ones(70)) == all_ones(70));
}

TEST_CASE("program BLIF emission drives the constant net when the program reads it") {
    const auto blif = [](const char *text, int num_outputs) {
        std::ostringstream emitted;
        emit_program_blif(emitted, parse_program(text, 2, num_outputs), 2);
        return emitted.str();
    };
    // BLIF has no constants, so the net named `1` is defined before its first reader.
    const std::string inverter = blif("T0: XOR(1, I0)\nOUT0: T0\n", 1);
    REQUIRE(inverter.contains(".outputs OUT0\n.names 1\n1\n.names 1 I0 T0\n10 1\n01 1\n"));
    REQUIRE(blif("T0: AND(I0, I1)\nOUT0: T0\nOUT1: 1\n", 2).contains(".names 1\n1\n"));
    // Constant false and lookup tables do not name the constant, and neither does a program without it.
    REQUIRE_FALSE(blif("T0: XOR(1, 1)\nOUT0: T0\n", 1).contains(".names 1\n"));
    REQUIRE_FALSE(blif("T0: LUT3(0x55, 1, 1, I0)\nOUT0: T0\n", 1).contains(".names 1\n"));
    REQUIRE_FALSE(blif("T0: AND(I0, I1)\nOUT0: T0\n", 1).contains(".names 1\n"));
}
