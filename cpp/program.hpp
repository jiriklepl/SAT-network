#pragma once

#include "datasets.hpp"
#include "mask.hpp"

#include <cstddef>
#include <cstdint>

#include <algorithm>
#include <array>
#include <bit>
#include <iosfwd>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

struct LogicOperator {
    int code;
    const char *label;
    int canonical_rank;
};

constexpr int kSourceConstantOne = 0;
constexpr int kOpAnd = 0;
constexpr int kOpXor = 1;
constexpr int kOpOr = 2;
// A lookup table over three operands, see `Instruction`. Programs only contain it when the user asks for it
// (`--lut3`): `ProgramSpec::lut3`.
constexpr int kOpLut = 3;
constexpr int kGateOperands = 2;
constexpr int kLutOperands = 3;
constexpr int kLutRows = 1 << kLutOperands;
constexpr int kLutTableMask = (1 << kLutRows) - 1;
constexpr int kDefaultOperatorCost = 1;
constexpr int kXorOperatorCost = 2;

constexpr bool is_commutative_op(int op) noexcept {
    return op == kOpAnd || op == kOpXor || op == kOpOr;
}

// Applies an operator to one 64-example word of two packed masks.
constexpr std::uint64_t apply_operator_word(int op, std::uint64_t left, std::uint64_t right) noexcept {
    return op == kOpAnd ? (left & right) : op == kOpXor ? (left ^ right) : (left | right);
}

constexpr int input_source(int input_idx) {
    return input_idx + 1;
}

constexpr int temp_source(int temp_idx, int num_inputs) {
    return num_inputs + 1 + temp_idx;
}

constexpr int temp_index_from_source(int source, int num_inputs) {
    return source - num_inputs - 1;
}

constexpr bool is_temp_source(int source, int num_inputs, int program_length) {
    const int idx = temp_index_from_source(source, num_inputs);
    return idx >= 0 && idx < program_length;
}

struct ProgramSpec {
    int num_inputs = 0;
    int num_outputs = 0;
    int program_length = 0;
    // Every instruction is a three-operand lookup table (`kOpLut`) instead of a two-input AND, XOR or OR.
    bool lut3 = false;

    constexpr int total_sources() const {
        return temp_source(program_length, num_inputs);
    }

    // The number of operands of every instruction.
    constexpr int operand_slots() const {
        return lut3 ? kLutOperands : kGateOperands;
    }

    constexpr unsigned idx_bits() const {
        const int max_idx = std::max(0, total_sources() - 1);
        const unsigned bits = std::bit_width(static_cast<unsigned>(max_idx));
        return std::max(1U, bits);
    }
};

constexpr ProgramSpec make_program_spec(const Config &cfg, bool lut3 = false) {
    return {.num_inputs = cfg.num_inputs,
            .num_outputs = cfg.num_outputs,
            .program_length = cfg.instructions,
            .lut3 = lut3};
}

// The solvers that `make_solver` (encoding.hpp) knows, by their `--solver` names.
inline constexpr std::string_view kSolverZ3 = "z3";
inline constexpr std::string_view kSolverSimpleTactic = "simple-tactic";
inline constexpr std::string_view kSolverCtxSimplifyTactic = "ctx-simplify-tactic";
inline constexpr std::string_view kDefaultSolver = kSolverSimpleTactic;

struct EncodingOptions {
    bool encode_boolean = false;
    bool force_ordered = false;
    bool force_useful = false;
    bool balanced_select = false;
};

struct Instruction {
    int op = -1;
    int s1 = 0;
    int s2 = 0;
    // `kOpLut` only: a third operand, and the result for the operand values v1, v2, v3 in bit
    // (v1 << 2 | v2 << 1 | v3) of `table`. That is the table of CUDA's lop3 and of x86's vpternlog.
    int s3 = 0;
    int table = 0;

    friend bool operator==(const Instruction &, const Instruction &) = default;
};

struct Program {
    std::vector<Instruction> instrs;
    std::vector<int> outputs;

    friend bool operator==(const Program &, const Program &) = default;
};

// The number of sources of `program`: the constant, the inputs and the instructions.
constexpr int source_count(const Program &program, int num_inputs) noexcept {
    return temp_source(static_cast<int>(program.instrs.size()), num_inputs);
}

// The operands that an instruction reads: two, or three for a lookup table.
struct Operands {
    std::array<int, kLutOperands> sources{};
    int count = 0;

    constexpr const int *begin() const noexcept { return sources.data(); }
    constexpr const int *end() const noexcept { return sources.data() + count; }
};

constexpr Operands operands(const Instruction &instr) noexcept {
    return {.sources = {instr.s1, instr.s2, instr.s3}, .count = instr.op == kOpLut ? kLutOperands : kGateOperands};
}

// Calls `visit` with a reference to every operand that `instr` reads.
template <typename Visit>
constexpr void for_each_operand(Instruction &instr, Visit &&visit) {
    visit(instr.s1);
    visit(instr.s2);
    if (instr.op == kOpLut) visit(instr.s3);
}

// The solver encoding breaks the symmetry of commutative operators by requiring s1 < s2 (s1 == s2 is reserved for
// XOR, as constant false). Returns `instr` with its operands in that order.
constexpr Instruction encoding_operand_order(Instruction instr) noexcept {
    if (is_commutative_op(instr.op) && instr.s2 < instr.s1) std::swap(instr.s1, instr.s2);
    return instr;
}

// Whether the solver encoding can express the two-input gate `instr` (see `encoding_operand_order`).
constexpr bool encodable_operands(const Instruction &instr) noexcept {
    return instr.s1 < instr.s2 || (instr.op == kOpXor && instr.s1 == instr.s2);
}

// --- Lookup tables ---------------------------------------------------------------------------------------------
//
// Operand slots are numbered 0, 1, 2 for s1, s2, s3. A lookup table with fewer than three operands has the
// constant one in its unused slots.

// The bit of a table row index that holds the value of the operand in `slot`.
constexpr int lut_slot_bit(int slot) noexcept {
    return 1 << (kLutOperands - 1 - slot);
}

// The table that ignores the operand in `slot` and behaves as `table` does when that operand is `value`.
constexpr int lut_cofactor(int table, int slot, bool value) noexcept {
    const int bit = lut_slot_bit(slot);
    int result = 0;
    for (int row = 0; row < kLutRows; ++row) {
        const int from = value ? (row | bit) : (row & ~bit);
        result |= ((table >> from) & 1) << row;
    }
    return result;
}

// The table that copies the operand in `slot`: 0xF0, 0xCC and 0xAA.
constexpr int lut_operand_table(int slot) noexcept {
    int table = 0;
    for (int row = 0; row < kLutRows; ++row) {
        if ((row & lut_slot_bit(slot)) != 0) table |= 1 << row;
    }
    return table;
}

constexpr bool lut_depends_on(int table, int slot) noexcept {
    return lut_cofactor(table, slot, false) != lut_cofactor(table, slot, true);
}

// The table of the same function when the operand in `slot` is replaced by its complement.
constexpr int lut_complement_operand(int table, int slot) noexcept {
    int result = 0;
    for (int row = 0; row < kLutRows; ++row) {
        result |= ((table >> (row ^ lut_slot_bit(slot))) & 1) << row;
    }
    return result;
}

// The table of the same function when the operands in the two slots trade places.
constexpr int lut_swap_operands(int table, int first, int second) noexcept {
    const int first_bit = lut_slot_bit(first);
    const int second_bit = lut_slot_bit(second);
    int result = 0;
    for (int row = 0; row < kLutRows; ++row) {
        int from = row & ~(first_bit | second_bit);
        if ((row & first_bit) != 0) from |= second_bit;
        if ((row & second_bit) != 0) from |= first_bit;
        result |= ((table >> from) & 1) << row;
    }
    return result;
}

// The examples of one 64-example word of three packed masks on which the operands select `row` of a lookup table.
constexpr std::uint64_t lut_row_word(int row, std::uint64_t first, std::uint64_t second,
                                     std::uint64_t third) noexcept {
    return ((row & lut_slot_bit(0)) != 0 ? first : ~first) & ((row & lut_slot_bit(1)) != 0 ? second : ~second) &
           ((row & lut_slot_bit(2)) != 0 ? third : ~third);
}

// Applies a lookup table to one 64-example word of three packed masks.
constexpr std::uint64_t apply_lut_word(int table, std::uint64_t first, std::uint64_t second,
                                       std::uint64_t third) noexcept {
    std::uint64_t result = 0;
    for (int row = 0; row < kLutRows; ++row) {
        if (((table >> row) & 1) != 0) result |= lut_row_word(row, first, second, third);
    }
    return result;
}

// The canonical spelling of the function that the lookup table `instr` computes:
//   - the operands ascend, and only the constant one occurs more than once,
//   - the table depends on every operand that is not the constant, and it does not depend on the constant slots.
// A table that depends on fewer than three sources thus has the constant in its first slots.
constexpr Instruction normalize_lut(Instruction instr) noexcept {
    std::array<int, kLutOperands> sources{instr.s1, instr.s2, instr.s3};
    int table = instr.table & kLutTableMask;
    // The constant is always one.
    for (int slot = 0; slot < kLutOperands; ++slot) {
        if (sources[slot] == kSourceConstantOne) table = lut_cofactor(table, slot, true);
    }
    // A source that occurs twice has the same value in both slots, so the later slot can follow the earlier one.
    for (int first = 0; first < kLutOperands; ++first) {
        for (int second = first + 1; second < kLutOperands; ++second) {
            if (sources[first] == kSourceConstantOne || sources[first] != sources[second]) continue;
            const int first_bit = lut_slot_bit(first);
            const int second_bit = lut_slot_bit(second);
            int merged = 0;
            for (int row = 0; row < kLutRows; ++row) {
                const int from = (row & first_bit) != 0 ? (row | second_bit) : (row & ~second_bit);
                merged |= ((table >> from) & 1) << row;
            }
            table = merged;
            sources[second] = kSourceConstantOne;
        }
    }
    for (int slot = 0; slot < kLutOperands; ++slot) {
        if (!lut_depends_on(table, slot)) sources[slot] = kSourceConstantOne;
    }
    for (int pass = 0; pass < kLutOperands; ++pass) {
        for (int slot = 0; slot + 1 < kLutOperands; ++slot) {
            if (sources[slot] <= sources[slot + 1]) continue;
            std::swap(sources[slot], sources[slot + 1]);
            table = lut_swap_operands(table, slot, slot + 1);
        }
    }
    return {.op = kOpLut, .s1 = sources[0], .s2 = sources[1], .s3 = sources[2], .table = table};
}

// Tables of the two-input gates over the last two slots, with the constant in the first one: 0x88, 0x66, 0xEE.
constexpr int kLutTableAnd = lut_operand_table(1) & lut_operand_table(2);
constexpr int kLutTableXor = lut_operand_table(1) ^ lut_operand_table(2);
constexpr int kLutTableOr = lut_operand_table(1) | lut_operand_table(2);
// Tables over the last slot alone: 0xAA and 0x55.
constexpr int kLutTableCopy = lut_operand_table(2);
constexpr int kLutTableNot = ~kLutTableCopy & kLutTableMask;
constexpr int kLutTableFalse = 0;
constexpr int kLutTableTrue = kLutTableMask;

// `instr` as a normalized lookup table.
constexpr Instruction to_lut(const Instruction &instr) noexcept {
    if (instr.op == kOpLut) return normalize_lut(instr);
    const int table = instr.op == kOpAnd ? kLutTableAnd : instr.op == kOpXor ? kLutTableXor : kLutTableOr;
    return normalize_lut({.op = kOpLut, .s1 = kSourceConstantOne, .s2 = instr.s1, .s3 = instr.s2, .table = table});
}

// The number of sources that a normalized lookup table depends on.
constexpr int lut_arity(const Instruction &instr) noexcept {
    return (instr.s1 != kSourceConstantOne ? 1 : 0) + (instr.s2 != kSourceConstantOne ? 1 : 0) +
           (instr.s3 != kSourceConstantOne ? 1 : 0);
}

// The AND, XOR or OR that computes the same function as the normalized lookup table `instr`, if there is one
// that the solver encoding can express: a two-input gate, NOT as XOR(1, x), and false as XOR(1, 1).
constexpr std::optional<Instruction> two_input_gate(const Instruction &instr) noexcept {
    if (instr.op != kOpLut) return instr;
    const int arity = lut_arity(instr);
    if (arity == 2) {
        if (instr.table == kLutTableAnd) return Instruction{.op = kOpAnd, .s1 = instr.s2, .s2 = instr.s3};
        if (instr.table == kLutTableXor) return Instruction{.op = kOpXor, .s1 = instr.s2, .s2 = instr.s3};
        if (instr.table == kLutTableOr) return Instruction{.op = kOpOr, .s1 = instr.s2, .s2 = instr.s3};
    }
    if (arity == 1 && instr.table == kLutTableNot) {
        return Instruction{.op = kOpXor, .s1 = kSourceConstantOne, .s2 = instr.s3};
    }
    if (arity == 1 && instr.table == kLutTableCopy) {
        return Instruction{.op = kOpAnd, .s1 = kSourceConstantOne, .s2 = instr.s3};
    }
    if (arity == 0 && instr.table == kLutTableFalse) {
        return Instruction{.op = kOpXor, .s1 = kSourceConstantOne, .s2 = kSourceConstantOne};
    }
    return std::nullopt;
}

struct PackedExamples {
    unsigned width = 0;
    std::vector<PackedMask> input_masks;
    std::vector<PackedMask> output_values;
    std::vector<PackedMask> output_dont_care_masks;

    void append_example(const Example &ex);
    PackedExamples slice_words(std::size_t start_example, std::size_t count) const;
};

const std::vector<LogicOperator> &logic_operators();
std::string bv_name(const std::string &prefix, int idx);
std::string output_selector_name(int out_idx);
int op_rank(int code);
int op_code_by_label(const std::string &label);
const char *op_label(int code);
bool known_op(int code);
PackedMask apply_operator_mask(int code, const PackedMask &left, const PackedMask &right);
// The value of `instr` given the values of its operands; `third` is only read by a lookup table.
PackedMask apply_instruction_mask(const Instruction &instr, const PackedMask &first, const PackedMask &second,
                                  const PackedMask &third);
// The value of `instr` when `value_of(source)` is the value of a source. Only a lookup table has a third operand;
// a gate leaves `s3` unspecified, so it is not looked up.
template <typename ValueOf>
PackedMask evaluate_instruction(const Instruction &instr, const ValueOf &value_of) {
    return apply_instruction_mask(instr, value_of(instr.s1), value_of(instr.s2),
                                  value_of(instr.op == kOpLut ? instr.s3 : instr.s2));
}
std::string format_source(int idx, int num_inputs);
int parse_source(std::string_view text, int num_inputs, std::optional<int> max_program_length = std::nullopt);

// Describes the first violated structural invariant, if any: known operators, instruction operands that precede the
// instruction (SSA order), lookup tables of eight rows, and in-range outputs.
std::optional<std::string> validate_program_invariants(const Program &program, int num_inputs, int num_outputs);
// Throws std::logic_error naming `context` if `program` violates an invariant.
void require_valid_program(const Program &program, int num_inputs, int num_outputs, const std::string &context);

PackedExamples pack_examples(std::span<const Example> examples, int num_inputs, int num_outputs);
std::vector<PackedMask> evaluate_all_sources(const Program &program, std::span<const PackedMask> input_masks,
                                             const PackedMask &all_examples_mask);
std::vector<PackedMask> evaluate_program_masks(const Program &program, std::span<const PackedMask> input_masks,
                                               const PackedMask &all_examples_mask);
bool verify_program_packed_ok(const Program &program, const PackedExamples &packed, int num_outputs);
std::vector<std::size_t> verify_program_packed(const Program &program, const PackedExamples &packed, int num_outputs);
std::vector<std::size_t> verify_program(const Program &program, std::span<const Example> examples, int num_inputs,
                                        int num_outputs);
// `program` with every instruction as a normalized lookup table, and back: with AND, XOR and OR wherever a lookup
// table computes one of them (see `two_input_gate`).
Program to_lut_program(const Program &program);
Program prefer_two_input_gates(const Program &program);
bool has_lut(const Program &program);

// How the table of a lookup table is written: as its value, `0x96`, or as the expression that it computes of the
// three operands, `a ^ b ^ c` (see lut_expression.hpp). Programs are read with either.
enum class LutTableStyle { Byte, Expression };

// The text of an instruction, `AND(I0, T1)` or `LUT3(0x96, I0, I1, T2)`, and its inverse. `max_program_length`
// bounds the temporaries that the operands may name.
std::string format_instruction(const Instruction &instr, int num_inputs, LutTableStyle style = LutTableStyle::Byte);
Instruction parse_instruction(std::string_view text, int num_inputs, std::optional<int> max_program_length);
void emit_program(std::ostream &out, const Program &program, int num_inputs,
                  LutTableStyle style = LutTableStyle::Byte);
Program parse_program(std::istream &in, int num_inputs, int num_outputs);
Program parse_program(std::string_view text, int num_inputs, int num_outputs);
void emit_program_cpp(std::ostream &out, const Program &program, int num_inputs, std::string_view identifier,
                      LutTableStyle style = LutTableStyle::Byte);
void emit_program_blif(std::ostream &out, const Program &program, int num_inputs);
void export_spec_blif(std::ostream &out, std::span<const Example> examples, int num_inputs, int num_outputs);
