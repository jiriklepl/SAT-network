// Three-input lookup tables (`kOpLut`, `--lut3`): the instruction itself, its canonical form, the solver encoding
// and the post-processing generators.

#include "analysis.hpp"
#include "assumptions.hpp"
#include "cli.hpp"
#include "datasets.hpp"
#include "lut_expression.hpp"
#include "mask.hpp"
#include "postprocess.hpp"
#include "postprocess_internal.hpp"
#include "profile.hpp"
#include "program.hpp"
#include "solver.hpp"
#include "symbolic_verifier.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>

#include <algorithm>
#include <array>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

Instruction lut(int table, int s1, int s2, int s3) {
    return {.op = kOpLut, .s1 = s1, .s2 = s2, .s3 = s3, .table = table};
}

// A reference evaluation that shares no code with the library: one example at a time, straight from the table.
bool reference_gate(const Instruction &instr, bool first, bool second, bool third) {
    if (instr.op == kOpAnd) return first && second;
    if (instr.op == kOpXor) return first != second;
    if (instr.op == kOpOr) return first || second;
    const int row = (first ? 4 : 0) | (second ? 2 : 0) | (third ? 1 : 0);
    return ((instr.table >> row) & 1) != 0;
}

std::vector<bool> reference_outputs(const Program &program, int num_inputs, unsigned pattern) {
    std::vector<bool> values{true};
    for (int input = 0; input < num_inputs; ++input) values.push_back(((pattern >> input) & 1U) != 0);
    for (const Instruction &instr : program.instrs) {
        values.push_back(reference_gate(instr, values[static_cast<std::size_t>(instr.s1)],
                                        values[static_cast<std::size_t>(instr.s2)],
                                        values[static_cast<std::size_t>(instr.s3)]));
    }
    std::vector<bool> outputs;
    for (const int output : program.outputs) outputs.push_back(values[static_cast<std::size_t>(output)]);
    return outputs;
}

// The complete truth table of `program`.
std::vector<Example> truth_table(const Program &program, int num_inputs) {
    std::vector<Example> examples;
    for (unsigned pattern = 0; pattern < (1U << num_inputs); ++pattern) {
        Example example;
        for (int input = 0; input < num_inputs; ++input) example.push_input(((pattern >> input) & 1U) != 0);
        for (const bool output : reference_outputs(program, num_inputs, pattern)) example.push_output(output);
        examples.push_back(std::move(example));
    }
    return examples;
}

bool computes(const Program &program, const std::vector<Example> &examples, int num_inputs) {
    return verify_program(program, examples, num_inputs, static_cast<int>(program.outputs.size())).empty();
}

// The usual full adder: sum and carry of three inputs in five two-input gates.
Program full_adder() {
    return {.instrs = {{kOpXor, 1, 2}, {kOpXor, 3, 4}, {kOpAnd, 1, 2}, {kOpAnd, 3, 4}, {kOpOr, 6, 7}},
            .outputs = {5, 8}};
}

Config adder_config(int instructions) {
    Config cfg = build_dataset_from_config(default_dataset_config("adder"));
    cfg.instructions = instructions;
    return cfg;
}

Program random_program(std::mt19937 &rng, int num_inputs, int num_outputs, int length) {
    Program program;
    for (int idx = 0; idx < length; ++idx) {
        const auto source = [&] { return static_cast<int>(rng() % static_cast<unsigned>(num_inputs + 1 + idx)); };
        if (rng() % 3 == 0) {
            program.instrs.push_back({.op = static_cast<int>(rng() % 3), .s1 = source(), .s2 = source()});
        } else {
            program.instrs.push_back(lut(static_cast<int>(rng() % 256), source(), source(), source()));
        }
    }
    for (int idx = 0; idx < num_outputs; ++idx) {
        program.outputs.push_back(static_cast<int>(rng() % static_cast<unsigned>(num_inputs + 1 + length)));
    }
    return program;
}

struct CliRun {
    int returncode = 0;
    std::string out;
    std::string err;
};

CliRun run(std::vector<std::string> args, const std::string &stdin_text = {}) {
    args.insert(args.begin(), "sat_synth_cpp");
    std::vector<char *> argv;
    for (std::string &arg : args) argv.push_back(arg.data());
    std::istringstream in(stdin_text);
    std::ostringstream out;
    std::ostringstream err;
    const int returncode = run_cli(static_cast<int>(argv.size()), argv.data(), in, out, err);
    return {.returncode = returncode, .out = out.str(), .err = err.str()};
}

// Runs one generator on a base program, the way the beam search does for each of its states.
struct LutGenerators {
    int num_inputs;
    std::vector<Example> examples;
    PostProcessOptions options{.enabled = true, .lut3 = true};
    ProfileData profile;
    ResynthesisCache resynthesis_cache;

    LutGenerators(int inputs, std::vector<Example> basis) : num_inputs(inputs), examples(std::move(basis)) {}

    std::vector<Program> run(PostProcessGenerator id, void (*generate)(GeneratorContext &, GeneratorRun &),
                             const Program &program) {
        const int num_outputs = static_cast<int>(program.outputs.size());
        const PackedExamples packed = pack_examples(examples, num_inputs, num_outputs);
        const Program base = canonicalize_program(to_lut_program(program), num_inputs);
        REQUIRE(computes(base, examples, num_inputs));
        const std::string base_key = program_key(base);
        BaseSimulation simulation(base, packed);
        std::set<std::string> seen;
        GeneratorContext context{
            .base = base,
            .base_key = base_key,
            .num_inputs = num_inputs,
            .num_outputs = num_outputs,
            .options = options,
            .profile = &profile,
            .simulation = simulation,
            .seen = seen,
            .resynthesis_cache = resynthesis_cache,
        };
        GeneratorRun generator_run(context, id);
        generate(context, generator_run);
        std::vector<Program> candidates = generator_run.take_candidates();
        for (const Program &candidate : candidates) {
            REQUIRE(computes(candidate, examples, num_inputs));
            REQUIRE(program_key(canonicalize_program(candidate, num_inputs)) == program_key(candidate));
        }
        return candidates;
    }
};

std::size_t shortest(const std::vector<Program> &candidates) {
    REQUIRE_FALSE(candidates.empty());
    return std::ranges::min_element(candidates, {}, [](const Program &program) { return program.instrs.size(); })
        ->instrs.size();
}

}  // namespace

TEST_CASE("lookup table helpers follow the rows of the table") {
    for (int table = 0; table <= kLutTableMask; ++table) {
        for (int row = 0; row < kLutRows; ++row) {
            const bool first = (row & 4) != 0;
            const bool second = (row & 2) != 0;
            const bool third = (row & 1) != 0;
            const bool expected = ((table >> row) & 1) != 0;
            const auto word = [](bool bit) { return bit ? ~std::uint64_t{0} : std::uint64_t{0}; };
            REQUIRE(apply_lut_word(table, word(first), word(second), word(third)) == word(expected));

            for (int slot = 0; slot < kLutOperands; ++slot) {
                const int bit = lut_slot_bit(slot);
                REQUIRE(((lut_complement_operand(table, slot) >> row) & 1) == ((table >> (row ^ bit)) & 1));
                REQUIRE(((lut_cofactor(table, slot, true) >> row) & 1) == ((table >> (row | bit)) & 1));
                REQUIRE(((lut_cofactor(table, slot, false) >> row) & 1) == ((table >> (row & ~bit)) & 1));
            }
            // Slots 0 and 2 trade places: the first operand of the new table is the third of the old one.
            const int swapped_row = (third ? 4 : 0) | (second ? 2 : 0) | (first ? 1 : 0);
            REQUIRE(((lut_swap_operands(table, 0, 2) >> row) & 1) == ((table >> swapped_row) & 1));
        }
        REQUIRE(lut_swap_operands(lut_swap_operands(table, 0, 1), 0, 1) == table);
    }
    REQUIRE(lut_depends_on(0x96, 0));
    REQUIRE(lut_depends_on(0x96, 1));
    REQUIRE(lut_depends_on(0x96, 2));
    REQUIRE_FALSE(lut_depends_on(kLutTableAnd, 0));
    REQUIRE(lut_depends_on(kLutTableAnd, 1));
}

TEST_CASE("two-input gates and lookup tables convert into each other") {
    REQUIRE(to_lut({kOpAnd, 2, 1}) == lut(kLutTableAnd, 0, 1, 2));
    REQUIRE(to_lut({kOpXor, 1, 2}) == lut(kLutTableXor, 0, 1, 2));
    REQUIRE(to_lut({kOpOr, 1, 2}) == lut(kLutTableOr, 0, 1, 2));
    REQUIRE(to_lut({kOpXor, 0, 2}) == lut(kLutTableNot, 0, 0, 2));
    REQUIRE(to_lut({kOpXor, 0, 0}) == lut(kLutTableFalse, 0, 0, 0));
    REQUIRE(to_lut({kOpAnd, 2, 2}) == lut(kLutTableCopy, 0, 0, 2));
    REQUIRE(to_lut({kOpOr, 0, 2}) == lut(kLutTableTrue, 0, 0, 0));

    for (const Instruction &gate : {Instruction{kOpAnd, 1, 2}, Instruction{kOpXor, 1, 2}, Instruction{kOpOr, 1, 2},
                                    Instruction{kOpXor, 0, 2}, Instruction{kOpXor, 0, 0}}) {
        REQUIRE(two_input_gate(to_lut(gate)) == gate);
    }
    REQUIRE_FALSE(two_input_gate(lut(0x96, 1, 2, 3)).has_value());
    REQUIRE_FALSE(two_input_gate(lut(0x44, 0, 1, 2)).has_value());  // I0 and not I1

    const Program mixed{.instrs = {lut(kLutTableXor, 0, 1, 2), lut(0x96, 1, 2, 3)}, .outputs = {4, 5}};
    const Program preferred = prefer_two_input_gates(mixed);
    REQUIRE(preferred.instrs[0] == Instruction{kOpXor, 1, 2});
    REQUIRE(preferred.instrs[1] == mixed.instrs[1]);
    REQUIRE(has_lut(preferred));
    REQUIRE_FALSE(has_lut(prefer_two_input_gates(to_lut_program(full_adder()))));
    REQUIRE(to_lut_program(preferred).instrs == mixed.instrs);
}

TEST_CASE("lookup table normalization keeps the function and is canonical") {
    // Every table over every choice of the constant and three sources.
    for (int table = 0; table <= kLutTableMask; ++table) {
        for (int choice = 0; choice < 64; ++choice) {
            const Instruction original = lut(table, choice & 3, (choice >> 2) & 3, (choice >> 4) & 3);
            const Instruction normal = normalize_lut(original);
            REQUIRE(normalize_lut(normal) == normal);
            REQUIRE(normal.s1 <= normal.s2);
            REQUIRE(normal.s2 <= normal.s3);
            REQUIRE((normal.s1 != normal.s2 || normal.s1 == kSourceConstantOne));
            REQUIRE((normal.s2 != normal.s3 || normal.s2 == kSourceConstantOne));
            const std::array<int, kLutOperands> sources{normal.s1, normal.s2, normal.s3};
            for (int slot = 0; slot < kLutOperands; ++slot) {
                REQUIRE(lut_depends_on(normal.table, slot) ==
                        (sources[static_cast<std::size_t>(slot)] != kSourceConstantOne));
            }
            for (unsigned pattern = 0; pattern < 8; ++pattern) {
                const std::array<bool, 4> value{true, (pattern & 1U) != 0, (pattern & 2U) != 0, (pattern & 4U) != 0};
                const auto at = [&](int source) { return value[static_cast<std::size_t>(source)]; };
                REQUIRE(reference_gate(original, at(original.s1), at(original.s2), at(original.s3)) ==
                        reference_gate(normal, at(normal.s1), at(normal.s2), at(normal.s3)));
            }
        }
    }
}

TEST_CASE("programs with lookup tables are parsed, printed, validated and evaluated") {
    const std::string text = "T0: LUT3(0x96, I0, I1, I2)\nT1: LUT3(0xe8, I0, I1, I2)\nOUT0: T0\nOUT1: T1\n";
    const Program program = parse_program(text, 3, 2);
    REQUIRE(program.instrs == std::vector<Instruction>{lut(0x96, 1, 2, 3), lut(0xe8, 1, 2, 3)});
    std::ostringstream emitted;
    emit_program(emitted, program, 3);
    REQUIRE(emitted.str() == text);
    REQUIRE(format_instruction(lut(0x0a, 0, 1, 4), 2) == "LUT3(0x0a, 1, I0, T1)");
    REQUIRE(parse_instruction(" LUT3( 150 , I0,I1 , T0 ) ", 2, 1) == lut(150, 1, 2, 3));

    // Sum and carry of the built-in adder, and of the five-gate adder.
    const Config adder = adder_config(2);
    REQUIRE(verify_program(program, adder.examples, 3, 2).empty());
    REQUIRE(computes(program, truth_table(full_adder(), 3), 3));
    REQUIRE_FALSE(computes({.instrs = {lut(0x96, 1, 2, 3), lut(0xe9, 1, 2, 3)}, .outputs = {4, 5}},
                           truth_table(full_adder(), 3), 3));

    REQUIRE_THROWS(parse_program("T0: LUT3(0x100, I0, I1, I2)\nOUT0: T0\nOUT1: T0\n", 3, 2));
    REQUIRE_THROWS(parse_program("T0: LUT3(-1, I0, I1, I2)\nOUT0: T0\nOUT1: T0\n", 3, 2));
    REQUIRE_THROWS(parse_program("T0: LUT3(0x9g, I0, I1, I2)\nOUT0: T0\nOUT1: T0\n", 3, 2));
    REQUIRE_THROWS(parse_program("T0: LUT3(I0, I1, I2)\nOUT0: T0\nOUT1: T0\n", 3, 2));
    REQUIRE_THROWS(parse_program("T0: LUT3(0x96, I0, I1)\nOUT0: T0\nOUT1: T0\n", 3, 2));
    REQUIRE_THROWS(parse_program("T0: LUT3(0x96, I0, I1, T0)\nOUT0: T0\nOUT1: T0\n", 3, 2));
    REQUIRE_THROWS(parse_program("T0: XOR(I0, I1, I2)\nOUT0: T0\nOUT1: T0\n", 3, 2));

    REQUIRE_FALSE(validate_program_invariants(program, 3, 2).has_value());
    REQUIRE(validate_program_invariants({.instrs = {lut(0x100, 1, 2, 3)}, .outputs = {4}}, 3, 1).has_value());
    REQUIRE(validate_program_invariants({.instrs = {lut(0x96, 1, 2, 4)}, .outputs = {4}}, 3, 1).has_value());
    REQUIRE(validate_program_invariants({.instrs = {lut(0x96, 1, 2, -1)}, .outputs = {4}}, 3, 1).has_value());
}

TEST_CASE("a lookup table is read from a logic expression of its operands") {
    // The examples of the PTX documentation of lop3, as operations and as the constants that it computes with.
    REQUIRE(parse_lut_table("a & b & c") == 0x80);
    REQUIRE(parse_lut_table("a | b | c") == 0xFE);
    REQUIRE(parse_lut_table("a & b & ~c") == 0x40);
    REQUIRE(parse_lut_table("((a & b | c) ^ a)") == 0x1A);
    REQUIRE(parse_lut_table("0xF0 & 0xCC & (~0xAA)") == 0x40);
    REQUIRE(parse_lut_table("(0xF0 & 0xCC | 0xAA) ^ 0xF0") == 0x1A);

    // A number is its own table, and the operators bind as they do in C.
    REQUIRE(parse_lut_table("0x96") == 0x96);
    REQUIRE(parse_lut_table(" 150\t") == 150);
    REQUIRE(parse_lut_table("a|b&c") == (0xF0 | (0xCC & 0xAA)));
    REQUIRE(parse_lut_table("a&b|c") == ((0xF0 & 0xCC) | 0xAA));
    REQUIRE(parse_lut_table("a ^ b & c") == (0xF0 ^ (0xCC & 0xAA)));
    REQUIRE(parse_lut_table("a | b ^ c") == (0xF0 | (0xCC ^ 0xAA)));
    REQUIRE(parse_lut_table("~a & b") == 0x0C);
    REQUIRE(parse_lut_table("~(a & b)") == 0x3F);
    REQUIRE(parse_lut_table("~ ~ a") == 0xF0);
    REQUIRE(parse_lut_table("~0") == 0xFF);
    REQUIRE(parse_lut_table("((((c))))") == 0xAA);

    for (const char *text : {"", " ", "a &", "& a", "a b", "a ~ b", "~", "(a", "a)", "()", "d", "A", "ab", "a1", "a + b",
                             "a && b", "-1", "256", "0x100", "0x9g", "0x", "I0"}) {
        INFO(text);
        REQUIRE_THROWS(parse_lut_table(text));
    }
    REQUIRE_THROWS(parse_lut_table(std::string(1000, '(') + "a" + std::string(1000, ')')));
    REQUIRE_THROWS(parse_lut_table(std::string(1000, '~') + "a"));

    REQUIRE(parse_instruction("LUT3(a ^ b ^ c, I0, I1, T0)", 2, 1) == lut(0x96, 1, 2, 3));
    REQUIRE(parse_instruction("LUT3((a & b) | (a & c) | (b & c), I0, I1, T0)", 2, 1) == lut(0xe8, 1, 2, 3));
    REQUIRE_THROWS(parse_instruction("LUT3(a ^ d, I0, I1, T0)", 2, 1));
}

TEST_CASE("a lookup table is written as a shortest expression of its operands") {
    REQUIRE(lut_table_expression(0x80) == "a & b & c");
    REQUIRE(lut_table_expression(0xFE) == "a | b | c");
    REQUIRE(lut_table_expression(0x40) == "a & b & ~c");
    REQUIRE(lut_table_expression(0x1A) == "((a & b) | c) ^ a");
    REQUIRE(lut_table_expression(0x96) == "a ^ b ^ c");
    REQUIRE(lut_table_expression(0xe8) == "((a & b) | c) & (a | b)");
    REQUIRE(lut_table_expression(0x44) == "b & ~c");
    REQUIRE(lut_table_expression(0x7F) == "~(a & b & c)");
    REQUIRE(lut_table_expression(0xF0) == "a");
    REQUIRE(lut_table_expression(0x55) == "~c");
    REQUIRE(lut_table_expression(kLutTableFalse) == "0x00");
    REQUIRE(lut_table_expression(kLutTableTrue) == "0xff");
    REQUIRE_THROWS(lut_table_expression(-1));
    REQUIRE_THROWS(lut_table_expression(0x100));

    // The fewest two-input operators that a formula for each table needs, with complements for free: the tables
    // of k operators combine two tables whose operators sum to k - 1.
    constexpr int unknown = -1;
    std::array<int, 256> fewest;
    fewest.fill(unknown);
    for (const int table : {0xF0, 0xCC, 0xAA, 0x0F, 0x33, 0x55, 0x00, 0xFF}) fewest[static_cast<std::size_t>(table)] = 0;
    for (int count = 1; std::ranges::count(fewest, unknown) != 0; ++count) {
        REQUIRE(count < 8);
        std::vector<int> found;
        for (int first = 0; first < 256; ++first) {
            for (int second = 0; second < 256; ++second) {
                const int first_count = fewest[static_cast<std::size_t>(first)];
                const int second_count = fewest[static_cast<std::size_t>(second)];
                if (first_count == unknown || second_count == unknown || first_count + second_count + 1 != count) continue;
                for (const int table : {first & second, first ^ second, first | second}) {
                    if (fewest[static_cast<std::size_t>(table)] != unknown) continue;
                    found.push_back(table);
                    found.push_back(~table & 0xFF);
                }
            }
        }
        for (const int table : found) fewest[static_cast<std::size_t>(table)] = count;
    }

    for (int table = 0; table < 256; ++table) {
        const std::string &text = lut_table_expression(table);
        INFO(table << ": " << text);
        REQUIRE(parse_lut_table(text) == table);
        REQUIRE(std::ranges::count_if(text, [](char character) {
                    return character == '&' || character == '^' || character == '|';
                }) == fewest[static_cast<std::size_t>(table)]);
        // No precedence is needed to read it: the operators at one level of parentheses are all the same.
        std::vector<char> open{0};
        for (const char character : text) {
            if (character == '(') open.push_back(0);
            if (character == ')') open.pop_back();
            if (character != '&' && character != '^' && character != '|') continue;
            REQUIRE((open.back() == 0 || open.back() == character));
            open.back() = character;
        }
    }
}

TEST_CASE("programs are printed with lookup tables as expressions on request") {
    const Program program{.instrs = {lut(0x96, 1, 2, 3), lut(0x44, 0, 1, 4), Instruction{kOpAnd, 4, 5}},
                          .outputs = {4, 6}};
    REQUIRE(format_instruction(program.instrs[0], 3) == "LUT3(0x96, I0, I1, I2)");
    REQUIRE(format_instruction(program.instrs[0], 3, LutTableStyle::Expression) == "LUT3(a ^ b ^ c, I0, I1, I2)");
    REQUIRE(format_instruction(program.instrs[1], 3, LutTableStyle::Expression) == "LUT3(b & ~c, 1, I0, T0)");
    REQUIRE(format_instruction(program.instrs[2], 3, LutTableStyle::Expression) == "AND(T0, T1)");

    std::ostringstream emitted;
    emit_program(emitted, program, 3, LutTableStyle::Expression);
    REQUIRE(emitted.str() ==
            "T0: LUT3(a ^ b ^ c, I0, I1, I2)\nT1: LUT3(b & ~c, 1, I0, T0)\nT2: AND(T0, T1)\nOUT0: T0\nOUT1: T2\n");
    REQUIRE(parse_program(emitted.str(), 3, 2).instrs == program.instrs);

    // Every table survives the round trip through its expression.
    for (int table = 0; table < 256; ++table) {
        const Instruction instr = lut(table, 1, 2, 3);
        REQUIRE(parse_instruction(format_instruction(instr, 3, LutTableStyle::Expression), 3, 0) == instr);
    }
}

TEST_CASE("packed evaluation of random lookup-table programs matches the reference") {
    std::mt19937 rng(2024);
    for (int round = 0; round < 200; ++round) {
        const Program program = random_program(rng, 4, 2, 6);
        REQUIRE(computes(program, truth_table(program, 4), 4));
    }
}

TEST_CASE("analyses read the third operand of a lookup table") {
    // T0 = I0 and I1; T1 = I2 ? T0 : I3 (a multiplexer); T2 = not T1.
    const Program program{.instrs = {{kOpAnd, 1, 2}, lut(0xca, 3, 5, 4), lut(kLutTableNot, 0, 0, 6)}, .outputs = {7}};
    REQUIRE(reference_gate(program.instrs[1], true, true, false));
    REQUIRE_FALSE(reference_gate(program.instrs[1], true, false, true));
    REQUIRE(reference_gate(program.instrs[1], false, false, true));

    REQUIRE(source_depths(program, 4) == std::vector<int>{0, 0, 0, 0, 0, 1, 2, 3});
    REQUIRE(source_tree_sizes(program, 4) == std::vector<double>{0, 0, 0, 0, 0, 1, 2, 3});
    REQUIRE(output_cone_sizes(program, 4) == std::vector<int>{3});
    REQUIRE(instruction_fanouts(program, 4) == std::vector<int>{1, 1, 1});
    REQUIRE(source_users(program, 4)[4] == std::vector<int>{6});
    REQUIRE(source_users(program, 4)[5] == std::vector<int>{6});
    REQUIRE(transitive_fanout(program, 4, 4)[7]);
    REQUIRE_FALSE(transitive_fanout(program, 4, 4)[5]);
    REQUIRE(independent_instruction_pairs(program, 4) == 0);

    // The multiplexer shows T0 only where I2 is set, and I3 only where it is clear.
    const std::vector<Example> examples = truth_table(program, 4);
    const PackedExamples packed = pack_examples(examples, 4, 1);
    const std::vector<PackedMask> values = evaluate_all_sources(program, packed.input_masks, all_ones(packed.width));
    REQUIRE(observability_mask(program, packed, values, 5) == packed.input_masks[2]);
    REQUIRE(observability_mask(program, packed, values, 4) == ~packed.input_masks[2]);
}

TEST_CASE("lookup tables are emitted as BLIF and as C++") {
    const Program program{.instrs = {lut(0x96, 1, 2, 3), lut(0x44, 0, 1, 2), lut(kLutTableFalse, 0, 0, 0)},
                          .outputs = {4, 5, 6}};
    std::ostringstream blif;
    emit_program_blif(blif, program, 3);
    REQUIRE(blif.str().find(".names I0 I1 I2 T0\n001 1\n010 1\n100 1\n111 1\n") != std::string::npos);
    REQUIRE(blif.str().find(".names I0 I1 T1\n10 1\n") != std::string::npos);
    REQUIRE(blif.str().find(".names T2\n.names T0 OUT0\n") != std::string::npos);

    std::ostringstream cpp;
    emit_program_cpp(cpp, program, 3, "sample");
    REQUIRE(cpp.str().find("const Word T0 = lut3<0x96, Word>(inputs[0], inputs[1], inputs[2]);") != std::string::npos);
    REQUIRE(cpp.str().find("lop3.b32") != std::string::npos);

    // The same header with the tables as expressions over the tables of the operands.
    std::ostringstream expressions;
    emit_program_cpp(expressions, program, 3, "sample", LutTableStyle::Expression);
    REQUIRE(expressions.str().find("constexpr unsigned int a = 0xF0, b = 0xCC, c = 0xAA;") != std::string::npos);
    REQUIRE(expressions.str().find("const Word T0 = lut3<a ^ b ^ c, Word>(inputs[0], inputs[1], inputs[2]);") !=
            std::string::npos);
    REQUIRE(expressions.str().find("const Word T1 = lut3<b & ~c, Word>(") != std::string::npos);
    REQUIRE(expressions.str().find("const Word T2 = lut3<0x00, Word>(") != std::string::npos);
    REQUIRE(cpp.str().find("constexpr unsigned int a") == std::string::npos);

    for (const LutTableStyle style : {LutTableStyle::Byte, LutTableStyle::Expression}) {
        std::ostringstream plain;
        emit_program_cpp(plain, full_adder(), 3, "sample", style);
        REQUIRE(plain.str().find("lut3") == std::string::npos);
        REQUIRE(plain.str().find("constexpr unsigned int a") == std::string::npos);
    }
}

TEST_CASE("canonicalization folds complements, copies and constants into the lookup tables that read them") {
    const auto canonical = [](const Program &program, int num_inputs) {
        const Program result = canonicalize_program(program, num_inputs);
        REQUIRE(computes(result, truth_table(program, num_inputs), num_inputs));
        REQUIRE(program_key(canonicalize_program(result, num_inputs)) == program_key(result));
        return result;
    };

    // not I0 is read by a lookup table only.
    const Program complemented{.instrs = {lut(kLutTableNot, 0, 0, 1), lut(0x96, 4, 2, 3)}, .outputs = {5}};
    REQUIRE(canonical(complemented, 3).instrs == std::vector<Instruction>{lut(0x69, 1, 2, 3)});

    // An output needs the complement as an instruction, and both outputs share it.
    const Program shown{.instrs = {lut(kLutTableNot, 0, 0, 1), lut(0x55, 2, 3, 1)}, .outputs = {4, 5}};
    const Program shown_canonical = canonical(shown, 3);
    REQUIRE(shown_canonical.instrs == std::vector<Instruction>{lut(kLutTableNot, 0, 0, 1)});
    REQUIRE(shown_canonical.outputs == std::vector<int>{4, 4});

    // Majority with a false operand is AND; a copy and the constant one are no instructions at all.
    const Program constants{
        .instrs = {lut(kLutTableFalse, 0, 0, 0), lut(0xe8, 3, 1, 2), lut(kLutTableCopy, 0, 0, 4), lut(0xff, 1, 2, 2)},
        .outputs = {5, 6, 2}};
    const Program constants_canonical = canonical(constants, 2);
    REQUIRE(constants_canonical.instrs == std::vector<Instruction>{lut(kLutTableAnd, 0, 1, 2)});
    REQUIRE(constants_canonical.outputs == std::vector<int>{3, 0, 2});

    // Constant false as an output stays an instruction.
    const Program falsity{.instrs = {lut(0x00, 1, 2, 2)}, .outputs = {3}};
    REQUIRE(canonical(falsity, 2).instrs == std::vector<Instruction>{lut(kLutTableFalse, 0, 0, 0)});

    // A two-input gate cannot absorb a complement.
    const Program gate{.instrs = {lut(kLutTableNot, 0, 0, 1), {kOpAnd, 3, 2}}, .outputs = {4}};
    REQUIRE(canonical(gate, 2).instrs.size() == 2);

    // Equal instructions merge, after which their reader depends on fewer sources.
    const Program duplicates{.instrs = {lut(0x96, 1, 2, 3), lut(0x96, 3, 2, 1), lut(kLutTableXor, 0, 4, 5)},
                             .outputs = {6}};
    const Program duplicates_canonical = canonical(duplicates, 3);
    REQUIRE(duplicates_canonical.instrs == std::vector<Instruction>{lut(kLutTableFalse, 0, 0, 0)});

    std::mt19937 rng(7);
    for (int round = 0; round < 300; ++round) {
        const Program program = random_program(rng, 3, 2, 7);
        const Program result = canonical(program, 3);
        REQUIRE_FALSE(validate_program_invariants(result, 3, 2).has_value());
        REQUIRE(result.instrs.size() <= program.instrs.size() + 2);
    }
}

TEST_CASE("the solver synthesizes lookup tables only when asked to") {
    SolveOptions lut_options;
    lut_options.lut3 = true;

    // A full adder is two lookup tables, and not one.
    const SolveResult adder = solve_config(adder_config(2), lut_options);
    REQUIRE(adder.status == SolveStatus::Sat);
    REQUIRE(adder.mismatch_count == 0);
    REQUIRE(adder.program->instrs.size() == 2);
    REQUIRE(has_lut(*adder.program));
    REQUIRE(solve_config(adder_config(1), lut_options).status == SolveStatus::Unsat);
    REQUIRE(solve_config(adder_config(2), SolveOptions{}).status == SolveStatus::Unsat);

    for (int variant = 0; variant < 5; ++variant) {
        SolveOptions options = lut_options;
        options.encoding.force_ordered = variant == 0;
        options.encoding.force_useful = variant == 1;
        options.encoding.encode_boolean = variant == 2;
        options.encoding.balanced_select = variant == 3;
        options.cegis = variant == 4;
        options.cegis_initial_size = 1;
        INFO("variant " << variant);
        const SolveResult result = solve_config(adder_config(3), options);
        REQUIRE(result.status == SolveStatus::Sat);
        REQUIRE(result.mismatch_count == 0);
        REQUIRE(computes(*result.program, truth_table(full_adder(), 3), 3));
    }

    // A function that is a two-input gate is reported as one.
    Config parity;
    parity.num_inputs = 2;
    parity.num_outputs = 1;
    parity.instructions = 1;
    parity.examples = {{{false, false}, {false}}, {{false, true}, {true}}, {{true, false}, {true}}, {{true, true}, {false}}};
    const SolveResult gate = solve_config(parity, lut_options);
    REQUIRE(gate.status == SolveStatus::Sat);
    REQUIRE(gate.program->instrs == std::vector<Instruction>{{kOpXor, 1, 2}});
    parity.instructions = 0;
    REQUIRE(solve_config(parity, lut_options).status == SolveStatus::Unsat);
}

TEST_CASE("assumptions take lookup tables only for a lookup-table program") {
    const auto parse = [](const std::string &text, const ProgramSpec &spec) {
        std::istringstream input(text);
        return parse_assumptions(input, spec);
    };
    const ProgramSpec gates{.num_inputs = 3, .num_outputs = 2, .program_length = 2};
    const ProgramSpec tables{.num_inputs = 3, .num_outputs = 2, .program_length = 2, .lut3 = true};
    const std::string adder = "T0: LUT3(0x96, I0, I1, I2)\nT1: LUT3(0xe8, I2, I1, I0)\nOUT0: T0\nOUT1: T1\n";
    REQUIRE_THROWS(parse(adder, gates));
    REQUIRE(parse(adder, tables).instructions[1].instr == lut(0xe8, 3, 2, 1));
    REQUIRE(complete_program(parse(adder, tables), tables)->instrs[1] == lut(0xe8, 1, 2, 3));
    REQUIRE(complete_program(parse("T0: AND(I1, I0)\nT1: XOR(1, T0)\nOUT0: T0\nOUT1: T1\n", tables), tables)->instrs ==
            std::vector<Instruction>{lut(kLutTableAnd, 0, 1, 2), lut(kLutTableNot, 0, 0, 4)});

    SolveOptions options;
    options.lut3 = true;
    // The whole program: checked without the solver.
    options.assumptions = parse(adder, tables);
    REQUIRE(solve_config(adder_config(2), options).status == SolveStatus::Sat);
    options.assumptions = parse("T0: LUT3(0x96, I0, I1, I2)\nT1: LUT3(0xe9, I0, I1, I2)\nOUT0: T0\nOUT1: T1\n", tables);
    REQUIRE(solve_config(adder_config(2), options).status == SolveStatus::Unsat);
    // A part of the program: the solver finds the rest, whatever order the assumption names the operands in.
    options.assumptions = parse("T1: LUT3(0x96, I2, I0, I1)\n", tables);
    const SolveResult completed = solve_config(adder_config(2), options);
    REQUIRE(completed.status == SolveStatus::Sat);
    REQUIRE(completed.mismatch_count == 0);
    options.assumptions = parse("T1: LUT3(0x97, I2, I0, I1)\nT0: LUT3(0x17, I2, I0, I1)\n", tables);
    REQUIRE(solve_config(adder_config(2), options).status == SolveStatus::Unsat);

    // Equal operands are nothing special to a lookup table.
    const ProgramSpec small{.num_inputs = 3, .num_outputs = 2, .program_length = 3, .lut3 = true};
    options.assumptions =
        parse("T0: LUT3(0x96, I0, I1, I2)\nT1: LUT3(0xe8, I0, I1, I2)\nT2: AND(T0, T0)\nOUT0: T2\nOUT1: T1\n", small);
    REQUIRE(solve_config(adder_config(3), options).status == SolveStatus::Sat);
}

TEST_CASE("post-processing rewrites a program into lookup tables only when asked to") {
    const std::vector<Example> examples = truth_table(full_adder(), 3);
    const Program gates = post_process_program(full_adder(), examples, 3, 2, {.enabled = true});
    REQUIRE(gates.instrs.size() == 5);
    REQUIRE_FALSE(has_lut(gates));

    const Program tables = post_process_program(full_adder(), examples, 3, 2, {.enabled = true, .lut3 = true});
    REQUIRE(computes(tables, examples, 3));
    REQUIRE(tables.instrs.size() == 2);
    REQUIRE(std::ranges::all_of(tables.instrs, [](const Instruction &instr) { return instr.op == kOpLut; }));
    REQUIRE(program_key(canonicalize_program(tables, 3)) == program_key(tables));
}

TEST_CASE("lookup-table replacement merges an instruction into its reader") {
    // (I0 and I1) xor I2 is one table over the three inputs.
    const Program program{.instrs = {{kOpAnd, 1, 2}, {kOpXor, 4, 3}}, .outputs = {5}};
    LutGenerators generators(3, truth_table(program, 3));
    generators.options.replace_patience = 0;
    const std::vector<Program> candidates =
        generators.run(PostProcessGenerator::Replacement, generate_replacement_candidates, program);
    REQUIRE(shortest(candidates) == 1);
    REQUIRE(std::ranges::any_of(candidates, [](const Program &candidate) {
        return candidate.instrs == std::vector<Instruction>{lut(0x6a, 1, 2, 3)};
    }));
}

TEST_CASE("lookup-table replacement uses what cannot be observed") {
    // T0 = I0 xor I1 is only read where I2 is set, and there it equals I0 on these examples.
    const Program program{.instrs = {{kOpXor, 1, 2}, {kOpAnd, 4, 3}}, .outputs = {5}};
    LutGenerators generators(3, {});
    for (const Example &example : truth_table(program, 3)) {
        if (!example.input(2) || !example.input(1)) generators.examples.push_back(example);
    }
    generators.options.replace_patience = 0;
    const std::vector<Program> candidates =
        generators.run(PostProcessGenerator::Replacement, generate_replacement_candidates, program);
    // T0 becomes a copy of I0, which the reader absorbs.
    REQUIRE(std::ranges::any_of(candidates, [](const Program &candidate) {
        return candidate.instrs == std::vector<Instruction>{lut(kLutTableAnd, 0, 1, 3)};
    }));
}

TEST_CASE("lookup-table resynthesis shortens a window and prunes by the halved lower bound") {
    // The conjunction of four inputs as a chain of three gates is two tables.
    const Program chain{.instrs = {{kOpAnd, 1, 2}, {kOpAnd, 5, 3}, {kOpAnd, 6, 4}}, .outputs = {7}};
    LutGenerators shorten(4, truth_table(chain, 4));
    shorten.options.resynthesis_maxnodes = 3;
    REQUIRE(shortest(shorten.run(PostProcessGenerator::Resynthesis, generate_resynthesis_candidates, chain)) == 2);
    REQUIRE(shorten.profile.post_processing_resynthesis_windows_sat == 1);

    // The parity of five inputs needs two tables: a table connects at most three sources.
    const Program parity{.instrs = {lut(0x96, 1, 2, 3), lut(0x96, 6, 4, 5)}, .outputs = {7}};
    LutGenerators prune(5, truth_table(parity, 5));
    REQUIRE(prune.run(PostProcessGenerator::Resynthesis, generate_resynthesis_candidates, parity).empty());
    REQUIRE(prune.profile.post_processing_resynthesis_windows_pruned == 1);
    REQUIRE(prune.profile.post_processing_resynthesis_windows_sat == 0);
    REQUIRE(prune.resynthesis_cache.empty());
}

TEST_CASE("symbolic verifier agrees with native verification on lookup-table programs") {
    std::mt19937 rng(4321);
    for (const char *name : {"adder", "gol", "life-compressed", "fire"}) {
        INFO(name);
        const Config exact = build_dataset_from_config(default_dataset_config(name));
        REQUIRE(exact.fully_materialized);
        SymbolicVerifier verifier(exact.quantified);
        for (int round = 0; round < 12; ++round) {
            const Program program = random_program(rng, exact.num_inputs, exact.num_outputs, 6);
            const bool wrong = !verify_program(program, exact.examples, exact.num_inputs, exact.num_outputs).empty();
            REQUIRE(wrong == !verifier.find_counterexamples(program, 1).empty());
        }
    }
    const Config adder = adder_config(2);
    SymbolicVerifier verifier(adder.quantified);
    REQUIRE(verifier.find_counterexamples({.instrs = {lut(0x96, 1, 2, 3), lut(0xe8, 1, 2, 3)}, .outputs = {4, 5}})
                .empty());
}

TEST_CASE("the command line keeps lookup tables behind --lut3") {
    const auto parse = [](std::vector<std::string> args) {
        args.insert(args.begin(), "sat_synth_cpp");
        std::vector<char *> argv;
        for (std::string &arg : args) argv.push_back(arg.data());
        return parse_args(static_cast<int>(argv.size()), argv.data());
    };
    REQUIRE_FALSE(parse({"--dataset", "adder"}).lut3);
    REQUIRE(parse({"--dataset", "adder"}).post_process_resynthesis_maxnodes == 5);
    REQUIRE(parse({"--dataset", "adder", "--lut3"}).lut3);
    REQUIRE(parse({"--dataset", "adder", "--lut3"}).post_process_resynthesis_maxnodes == 4);
    REQUIRE(parse({"--dataset", "adder", "--lut3", "--post-process-resynthesis-maxnodes", "6"})
                .post_process_resynthesis_maxnodes == 6);

    const CliRun tables = run({"--dataset", "adder", "--instructions", "2", "--lut3", "--quiet"});
    REQUIRE(tables.returncode == 0);
    REQUIRE(tables.out.find("LUT3(") != std::string::npos);
    const Program program = parse_program(tables.out, 3, 2);
    REQUIRE(verify_program(program, adder_config(2).examples, 3, 2).empty());

    // Five two-input gates, and no lookup table unless it is asked for.
    const CliRun gates = run({"--dataset", "adder", "--instructions", "5", "--quiet"});
    REQUIRE(gates.returncode == 0);
    REQUIRE(gates.out.find("LUT3") == std::string::npos);

    // A program with lookup tables is checked with --lut3 and refused without it.
    const std::vector<std::string> check{"--dataset", "adder", "--instructions", "2", "--assume", "-", "--quiet"};
    REQUIRE(run(check, tables.out).returncode == 2);
    REQUIRE(run(check, tables.out).err.find("--lut3") != std::string::npos);
    std::vector<std::string> check_tables = check;
    check_tables.emplace_back("--lut3");
    REQUIRE(run(check_tables, tables.out).returncode == 0);

    // --lut3-expressions spells the tables as expressions, which are read back like the bytes.
    REQUIRE_FALSE(parse({"--dataset", "adder", "--lut3"}).lut3_expressions);
    REQUIRE(parse({"--dataset", "adder", "--lut3", "--lut3-expressions"}).lut3_expressions);
    const CliRun spelled =
        run({"--dataset", "adder", "--instructions", "2", "--lut3", "--lut3-expressions", "--quiet"});
    REQUIRE(spelled.returncode == 0);
    REQUIRE(spelled.out.find("LUT3(a ^ b ^ c, I0, I1, I2)") != std::string::npos);
    REQUIRE(spelled.out.find("0x") == std::string::npos);
    REQUIRE(verify_program(parse_program(spelled.out, 3, 2), adder_config(2).examples, 3, 2).empty());
    REQUIRE(run(check_tables, spelled.out).returncode == 0);
    REQUIRE(run(check, spelled.out).returncode == 2);
    // Without lookup tables there is nothing to spell.
    REQUIRE(run({"--dataset", "adder", "--instructions", "5", "--lut3-expressions", "--quiet"}).out == gates.out);

    // Post-processing the five-gate adder with --lut3 gives the two tables.
    std::ostringstream five_gates;
    emit_program(five_gates, full_adder(), 3);
    const CliRun shortened = run(
        {"--dataset", "adder", "--instructions", "5", "--assume", "-", "--post-process", "--lut3", "--quiet"},
        five_gates.str());
    REQUIRE(shortened.returncode == 0);
    REQUIRE(parse_program(shortened.out, 3, 2).instrs.size() == 2);
}
