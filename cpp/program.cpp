#include "program.hpp"

#include "datasets.hpp"
#include "lut_expression.hpp"
#include "mask.hpp"
#include "string_utils.hpp"

#include <cstddef>
#include <cstdint>

#include <algorithm>
#include <exception>
#include <istream>
#include <optional>
#include <ostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

const std::vector<LogicOperator> &logic_operators() {
    static const std::vector<LogicOperator> operators{
        {.code = kOpAnd, .label = "AND", .canonical_rank = 1},
        {.code = kOpXor, .label = "XOR", .canonical_rank = 0},
        {.code = kOpOr, .label = "OR", .canonical_rank = 2},
    };
    return operators;
}

std::string bv_name(const std::string &prefix, int idx) {
    return prefix + "_" + std::to_string(idx);
}

std::string output_selector_name(int out_idx) {
    return "OUT_" + std::to_string(out_idx) + "_idx";
}

int op_rank(int code) {
    for (const auto &op : logic_operators()) {
        if (op.code == code) {
            return op.canonical_rank;
        }
    }
    throw std::runtime_error("unknown operator code");
}

int op_code_by_label(const std::string &label) {
    for (const auto &op : logic_operators()) {
        if (label == op.label) {
            return op.code;
        }
    }
    throw std::runtime_error("unknown operator label");
}

const char *op_label(int code) {
    for (const auto &op : logic_operators()) {
        if (op.code == code) {
            return op.label;
        }
    }
    return "?";
}

const std::vector<const char *> &op_blif_rows(int code) {
    static const std::vector<const char *> and_rows = {"11 1"};
    static const std::vector<const char *> xor_rows = {"10 1", "01 1"};
    static const std::vector<const char *> or_rows = {"10 1", "01 1", "11 1"};
    if (code == kOpAnd) return and_rows;
    if (code == kOpXor) return xor_rows;
    if (code == kOpOr) return or_rows;
    throw std::runtime_error("Unsupported operation in BLIF output");
}

bool known_op(int code) {
    const auto &operators = logic_operators();
    return code == kOpLut || std::ranges::any_of(operators, [&](const LogicOperator &op) { return op.code == code; });
}

PackedMask apply_operator_mask(int code, const PackedMask &left, const PackedMask &right) {
    if (code == kOpAnd) return left & right;
    if (code == kOpXor) return left ^ right;
    if (code == kOpOr) return left | right;
    return PackedMask(left.width());
}

PackedMask apply_instruction_mask(const Instruction &instr, const PackedMask &first, const PackedMask &second,
                                  const PackedMask &third) {
    if (instr.op != kOpLut) return apply_operator_mask(instr.op, first, second);
    const auto first_words = first.words();
    const auto second_words = second.words();
    const auto third_words = third.words();
    std::vector<std::uint64_t> words(first_words.size());
    for (std::size_t idx = 0; idx < words.size(); ++idx) {
        words[idx] = apply_lut_word(instr.table, first_words[idx], second_words[idx], third_words[idx]);
    }
    return {first.width(), std::move(words)};
}

std::string format_source(int idx, int num_inputs) {
    if (idx == kSourceConstantOne) return "1";
    if (idx <= num_inputs) return "I" + std::to_string(idx - 1);
    return "T" + std::to_string(temp_index_from_source(idx, num_inputs));
}

int parse_source(std::string_view text, int num_inputs, std::optional<int> max_program_length) {
    const std::string_view tok = trim_view(text);
    if (tok == "1") return kSourceConstantOne;
    if (tok.starts_with("I")) {
        std::size_t parsed = 0;
        const std::string sub(tok.substr(1));
        int idx = 0;
        try {
            idx = std::stoi(sub, &parsed);
        } catch (const std::exception &) {
            throw std::runtime_error("Invalid input index in source: " + std::string(tok));
        }
        if (parsed != sub.size() || idx < 0 || idx >= num_inputs) {
            throw std::runtime_error("Input index out of range: " + std::string(tok));
        }
        return input_source(idx);
    }
    if (tok.starts_with("T")) {
        std::size_t parsed = 0;
        const std::string sub(tok.substr(1));
        int idx = 0;
        try {
            idx = std::stoi(sub, &parsed);
        } catch (const std::exception &) {
            throw std::runtime_error("Invalid temporary index in source: " + std::string(tok));
        }
        if (parsed != sub.size() || idx < 0 || (max_program_length.has_value() && idx >= *max_program_length)) {
            throw std::runtime_error("Temporary index out of range: " + std::string(tok));
        }
        return temp_source(idx, num_inputs);
    }
    throw std::runtime_error("Unknown source argument: " + std::string(tok));
}

std::optional<std::string> validate_program_invariants(const Program &program, int num_inputs, int num_outputs) {
    if (num_inputs < 0) return "negative input count";
    if (num_outputs < 0) return "negative output count";
    if (program.outputs.size() != static_cast<std::size_t>(num_outputs)) return "wrong output count";
    for (std::size_t instr_idx = 0; instr_idx < program.instrs.size(); ++instr_idx) {
        const Instruction &instr = program.instrs[instr_idx];
        const int max_source = temp_source(static_cast<int>(instr_idx), num_inputs) - 1;
        if (!known_op(instr.op)) return "unknown operator";
        for (const int operand : operands(instr)) {
            if (operand < kSourceConstantOne || operand > max_source) return "instruction source out of SSA range";
        }
        if (instr.op == kOpLut && (instr.table & ~kLutTableMask) != 0) return "lookup table out of range";
    }
    const int max_output_source = temp_source(static_cast<int>(program.instrs.size()), num_inputs) - 1;
    for (const int output : program.outputs) {
        if (output < kSourceConstantOne || output > max_output_source) return "output source out of range";
    }
    return std::nullopt;
}

void require_valid_program(const Program &program, int num_inputs, int num_outputs, const std::string &context) {
    if (const std::optional<std::string> error = validate_program_invariants(program, num_inputs, num_outputs)) {
        throw std::logic_error(context + ": " + *error);
    }
}

void PackedExamples::append_example(const Example &ex) {
    if (ex.input_count() != input_masks.size() || ex.output_count() != output_values.size()) {
        throw std::runtime_error("Example length does not match PackedExamples dimensions");
    }
    for (std::size_t i = 0; i < input_masks.size(); ++i) {
        input_masks[i].push_back(ex.input(i));
    }
    for (std::size_t j = 0; j < output_values.size(); ++j) {
        const bool dc = ex.output_dont_care[j];
        output_dont_care_masks[j].push_back(dc);
        output_values[j].push_back(!dc && ex.output_values[j]);
    }
    ++width;
}

PackedExamples PackedExamples::slice_words(std::size_t start_example, std::size_t count) const {
    if (start_example > width) {
        throw std::out_of_range("PackedExamples slice start out of range");
    }
    const std::size_t actual_count = std::min<std::size_t>(count, width - start_example);
    PackedExamples result;
    result.width = static_cast<unsigned>(actual_count);
    result.input_masks.reserve(input_masks.size());
    for (const auto &m : input_masks) result.input_masks.push_back(m.slice(start_example, actual_count));
    result.output_values.reserve(output_values.size());
    for (const auto &m : output_values) result.output_values.push_back(m.slice(start_example, actual_count));
    result.output_dont_care_masks.reserve(output_dont_care_masks.size());
    for (const auto &m : output_dont_care_masks) {
        result.output_dont_care_masks.push_back(m.slice(start_example, actual_count));
    }
    return result;
}

PackedExamples pack_examples(std::span<const Example> examples, int num_inputs, int num_outputs) {
    PackedExamples packed;
    packed.width = static_cast<unsigned>(examples.size());
    packed.input_masks.assign(num_inputs, PackedMask(packed.width));
    packed.output_values.assign(num_outputs, PackedMask(packed.width));
    packed.output_dont_care_masks.assign(num_outputs, PackedMask(packed.width));

    for (std::size_t ex_idx = 0; ex_idx < examples.size(); ++ex_idx) {
        const auto &ex = examples[ex_idx];
        for (int input_idx = 0; input_idx < num_inputs; ++input_idx) {
            if (ex.input(static_cast<std::size_t>(input_idx))) {
                packed.input_masks[input_idx].set(ex_idx);
            }
        }
        for (int output_idx = 0; output_idx < num_outputs; ++output_idx) {
            const auto idx = static_cast<std::size_t>(output_idx);
            if (ex.output_dont_care[idx]) {
                packed.output_dont_care_masks[output_idx].set(ex_idx);
            } else if (ex.output_values[idx]) {
                packed.output_values[output_idx].set(ex_idx);
            }
        }
    }
    return packed;
}

std::vector<PackedMask> evaluate_all_sources(const Program &program, std::span<const PackedMask> input_masks,
                                             const PackedMask &all_examples_mask) {
    std::vector<PackedMask> values;
    values.reserve(1 + input_masks.size() + program.instrs.size());
    values.push_back(all_examples_mask);
    values.insert(values.end(), input_masks.begin(), input_masks.end());
    for (const auto &instr : program.instrs) {
        const PackedMask value =
            instr.op < 0 ? PackedMask(all_examples_mask.width())
                         : (apply_instruction_mask(instr, values[static_cast<std::size_t>(instr.s1)],
                                                   values[static_cast<std::size_t>(instr.s2)],
                                                   values[static_cast<std::size_t>(instr.s3)]) &
                            all_examples_mask);
        values.push_back(value);
    }
    return values;
}

std::vector<PackedMask> evaluate_program_masks(const Program &program, std::span<const PackedMask> input_masks,
                                               const PackedMask &all_examples_mask) {
    const std::vector<PackedMask> values = evaluate_all_sources(program, input_masks, all_examples_mask);
    std::vector<PackedMask> outputs;
    outputs.reserve(program.outputs.size());
    for (const int selector : program.outputs) {
        outputs.push_back(values[static_cast<std::size_t>(selector)]);
    }
    return outputs;
}

bool verify_program_packed_ok(const Program &program, const PackedExamples &packed, int num_outputs) {
    if (packed.width == 0) return true;
    const PackedMask full_mask = all_ones(packed.width);
    const std::vector<PackedMask> actual = evaluate_program_masks(program, packed.input_masks, full_mask);
    for (int out_idx = 0; out_idx < num_outputs; ++out_idx) {
        const PackedMask care_mask = full_mask ^ packed.output_dont_care_masks[out_idx];
        if (!((actual[out_idx] ^ packed.output_values[out_idx]) & care_mask).is_zero()) {
            return false;
        }
    }
    return true;
}

std::vector<std::size_t> verify_program_packed(const Program &program, const PackedExamples &packed, int num_outputs) {
    if (packed.width == 0) return {};
    const PackedMask full_mask = all_ones(packed.width);
    const std::vector<PackedMask> actual = evaluate_program_masks(program, packed.input_masks, full_mask);
    PackedMask mismatch_mask(packed.width);
    for (int out_idx = 0; out_idx < num_outputs; ++out_idx) {
        const PackedMask care_mask = full_mask ^ packed.output_dont_care_masks[out_idx];
        mismatch_mask |= ((actual[out_idx] ^ packed.output_values[out_idx]) & care_mask);
    }
    return mismatch_mask.set_bit_indices();
}

std::vector<std::size_t> verify_program(const Program &program, std::span<const Example> examples, int num_inputs,
                                        int num_outputs) {
    if (examples.empty()) return {};
    const PackedExamples packed = pack_examples(examples, num_inputs, num_outputs);
    return verify_program_packed(program, packed, num_outputs);
}

Program to_lut_program(const Program &program) {
    Program result = program;
    std::ranges::transform(result.instrs, result.instrs.begin(), to_lut);
    return result;
}

Program prefer_two_input_gates(const Program &program) {
    Program result = program;
    for (Instruction &instr : result.instrs) {
        if (instr.op != kOpLut) continue;
        if (const std::optional<Instruction> gate = two_input_gate(normalize_lut(instr))) instr = *gate;
    }
    return result;
}

bool has_lut(const Program &program) {
    return std::ranges::any_of(program.instrs, [](const Instruction &instr) { return instr.op == kOpLut; });
}

namespace {

// A lookup table as two hexadecimal digits, `0x96`, or as an expression of its operands, `a ^ b ^ c`.
std::string format_table(int table, LutTableStyle style) {
    if (style == LutTableStyle::Expression) return lut_table_expression(table);
    constexpr std::string_view digits = "0123456789abcdef";
    return {'0', 'x', digits[(table >> 4) & 0xf], digits[table & 0xf]};
}

}  // namespace

std::string format_instruction(const Instruction &instr, int num_inputs, LutTableStyle style) {
    std::ostringstream out;
    if (instr.op == kOpLut) {
        out << "LUT3(" << format_table(instr.table, style) << ", ";
    } else {
        out << op_label(instr.op) << "(";
    }
    const Operands sources = operands(instr);
    for (int slot = 0; slot < sources.count; ++slot) {
        out << (slot == 0 ? "" : ", ") << format_source(sources.sources[static_cast<std::size_t>(slot)], num_inputs);
    }
    out << ")";
    return out.str();
}

Instruction parse_instruction(std::string_view text, int num_inputs, std::optional<int> max_program_length) {
    const std::string_view expression = trim_view(text);
    const auto open = expression.find('(');
    if (open == std::string_view::npos || expression.empty() || expression.back() != ')') {
        throw std::runtime_error("Invalid instruction syntax: " + std::string(expression));
    }
    const std::string name(trim_view(expression.substr(0, open)));
    const std::vector<std::string_view> arguments =
        split_view_preserving_empty(expression.substr(open + 1, expression.size() - open - 2), ',');
    const auto source = [&](std::size_t idx) { return parse_source(arguments[idx], num_inputs, max_program_length); };

    if (name == "LUT3") {
        if (arguments.size() != kLutOperands + 1) {
            throw std::runtime_error("LUT3 takes a table and three sources: " + std::string(expression));
        }
        return {.op = kOpLut,
                .s1 = source(1),
                .s2 = source(2),
                .s3 = source(3),
                .table = parse_lut_table(arguments[0])};
    }
    if (arguments.size() != 2) {
        throw std::runtime_error("Invalid instruction syntax: " + std::string(expression));
    }
    int op = 0;
    try {
        op = op_code_by_label(name);
    } catch (const std::exception &) {
        throw std::runtime_error("Unknown operation: " + name);
    }
    return {.op = op, .s1 = source(0), .s2 = source(1)};
}

void emit_program(std::ostream &out, const Program &program, int num_inputs, LutTableStyle style) {
    for (std::size_t instr_idx = 0; instr_idx < program.instrs.size(); ++instr_idx) {
        out << "T" << instr_idx << ": " << format_instruction(program.instrs[instr_idx], num_inputs, style) << "\n";
    }
    for (std::size_t out_idx = 0; out_idx < program.outputs.size(); ++out_idx) {
        out << "OUT" << out_idx << ": " << format_source(program.outputs[out_idx], num_inputs) << "\n";
    }
}

Program parse_program(std::istream &in, int num_inputs, int num_outputs) {
    if (num_inputs < 0 || num_outputs < 0) {
        throw std::runtime_error("Program input and output counts must be non-negative");
    }
    Program program;
    program.outputs.assign(static_cast<std::size_t>(num_outputs), -1);
    std::string raw_line;
    while (std::getline(in, raw_line)) {
        const std::string_view line = trim_view(raw_line);
        if (line.empty() || line.front() == '#') continue;
        const auto colon = line.find(':');
        if (colon == std::string_view::npos) {
            throw std::runtime_error("Invalid program line (missing colon): " + std::string(line));
        }
        const std::string_view lhs = trim_view(line.substr(0, colon));
        const std::string_view rhs = trim_view(line.substr(colon + 1));
        if (lhs.starts_with("T")) {
            if (lhs != "T" + std::to_string(program.instrs.size())) {
                throw std::runtime_error("Instructions must be numbered consecutively: " + std::string(lhs));
            }
            program.instrs.push_back(parse_instruction(rhs, num_inputs, static_cast<int>(program.instrs.size())));
        } else if (lhs.starts_with("OUT")) {
            const std::string sub(lhs.substr(3));
            std::size_t parsed = 0;
            int out_idx = 0;
            try {
                out_idx = std::stoi(sub, &parsed);
            } catch (const std::exception &) {
                throw std::runtime_error("Invalid output index: " + std::string(lhs));
            }
            if (parsed != sub.size() || out_idx < 0 || out_idx >= num_outputs) {
                throw std::runtime_error("Output index out of range: " + std::string(lhs));
            }
            auto &output = program.outputs[static_cast<std::size_t>(out_idx)];
            if (output >= 0) {
                throw std::runtime_error("Duplicate output: " + std::string(lhs));
            }
            output = parse_source(rhs, num_inputs, static_cast<int>(program.instrs.size()));
        } else {
            throw std::runtime_error("Unexpected program line prefix: " + std::string(line));
        }
    }
    for (std::size_t idx = 0; idx < program.outputs.size(); ++idx) {
        if (program.outputs[idx] < 0) {
            throw std::runtime_error("Output OUT" + std::to_string(idx) + " was not defined in program");
        }
    }
    return program;
}

Program parse_program(std::string_view text, int num_inputs, int num_outputs) {
    std::istringstream stream{std::string(text)};
    return parse_program(stream, num_inputs, num_outputs);
}

namespace {

// The lookup table of the generated rules. A GPU has it as one instruction, lop3, which the compiler does not
// reliably select for a table that is spelled with two-input operators; everywhere else it is left to the compiler.
constexpr std::string_view kGeneratedLut3 =
    R"(#ifndef SAT_SYNTH_GENERATED_LUT3
#define SAT_SYNTH_GENERATED_LUT3
// Bit (a << 2 | b << 1 | c) of Table is the result for the bits a, b, c of the operands. Bits above these eight are
// ignored, so Table may be an expression with complements over the tables of the operands (0xF0, 0xCC, 0xAA).
template <unsigned int Table, typename Word>
SAT_SYNTH_GENERATED_FN Word lut3(Word a, Word b, Word c) {
#ifdef __CUDA_ARCH__
    if constexpr (sizeof(Word) <= 4) {
        unsigned int result;
        asm("lop3.b32 %0, %1, %2, %3, %4;"
            : "=r"(result)
            : "r"(static_cast<unsigned int>(a)), "r"(static_cast<unsigned int>(b)), "r"(static_cast<unsigned int>(c)),
              "n"(Table & 0xFFU));
        return static_cast<Word>(result);
    } else {
        const Word low = lut3<Table, unsigned int>(static_cast<unsigned int>(a), static_cast<unsigned int>(b),
                                                   static_cast<unsigned int>(c));
        const Word high = lut3<Table, unsigned int>(static_cast<unsigned int>(a >> 32),
                                                    static_cast<unsigned int>(b >> 32),
                                                    static_cast<unsigned int>(c >> 32));
        return static_cast<Word>(low | (high << 32));
    }
#else
    Word result = 0;
    if constexpr ((Table & 0x01U) != 0) result |= static_cast<Word>(~a & ~b & ~c);
    if constexpr ((Table & 0x02U) != 0) result |= static_cast<Word>(~a & ~b & c);
    if constexpr ((Table & 0x04U) != 0) result |= static_cast<Word>(~a & b & ~c);
    if constexpr ((Table & 0x08U) != 0) result |= static_cast<Word>(~a & b & c);
    if constexpr ((Table & 0x10U) != 0) result |= static_cast<Word>(a & ~b & ~c);
    if constexpr ((Table & 0x20U) != 0) result |= static_cast<Word>(a & ~b & c);
    if constexpr ((Table & 0x40U) != 0) result |= static_cast<Word>(a & b & ~c);
    if constexpr ((Table & 0x80U) != 0) result |= static_cast<Word>(a & b & c);
    return result;
#endif
}
#endif

)";

}  // namespace

void emit_program_cpp(std::ostream &out, const Program &program, int num_inputs, std::string_view identifier,
                      LutTableStyle style) {
    if (num_inputs < 0 || identifier.empty()) {
        throw std::runtime_error("Invalid program input count or C++ identifier");
    }
    for (const char character : identifier) {
        if (!((character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
              (character >= '0' && character <= '9') || character == '_')) {
            throw std::runtime_error("Invalid C++ identifier: " + std::string(identifier));
        }
    }

    const auto source_expression = [num_inputs](int source) {
        if (source == kSourceConstantOne) return std::string("static_cast<Word>(~Word{0})");
        if (source <= num_inputs) return "inputs[" + std::to_string(source - 1) + "]";
        return "T" + std::to_string(temp_index_from_source(source, num_inputs));
    };
    if (const std::optional<std::string> error =
            validate_program_invariants(program, num_inputs, static_cast<int>(program.outputs.size()))) {
        throw std::runtime_error("Invalid program: " + *error);
    }

    out << "#pragma once\n\n"
           "#ifdef __CUDACC__\n"
           "#define SAT_SYNTH_GENERATED_FN __host__ __device__ __forceinline__\n"
           "#else\n"
           "#define SAT_SYNTH_GENERATED_FN inline\n"
           "#endif\n\n"
           "namespace stencil_generated {\n";
    if (has_lut(program)) out << kGeneratedLut3;
    out << "struct Rule_" << identifier << " {\n"
        << "    static constexpr int input_count = " << num_inputs << ";\n"
        << "    static constexpr int output_count = " << program.outputs.size() << ";\n"
           "    template <typename Word>\n"
           "    static SAT_SYNTH_GENERATED_FN void evaluate(const Word *inputs, Word *outputs) {\n";
    if (style == LutTableStyle::Expression && has_lut(program)) {
        out << "        // A lookup table is written as the expression that it computes of its operands a, b, c.\n"
               "        [[maybe_unused]] constexpr unsigned int a = 0xF0, b = 0xCC, c = 0xAA;\n";
    }
    for (std::size_t index = 0; index < program.instrs.size(); ++index) {
        const Instruction &instruction = program.instrs[index];
        out << "        [[maybe_unused]] const Word T" << index << " = ";
        if (instruction.op == kOpLut) {
            out << "lut3<" << format_table(instruction.table, style) << ", Word>(" << source_expression(instruction.s1) << ", "
                << source_expression(instruction.s2) << ", " << source_expression(instruction.s3) << ");\n";
            continue;
        }
        const char *operation = instruction.op == kOpAnd ? "&" : instruction.op == kOpXor ? "^" : "|";
        out << source_expression(instruction.s1) << " " << operation << " " << source_expression(instruction.s2)
            << ";\n";
    }
    for (std::size_t index = 0; index < program.outputs.size(); ++index) {
        out << "        outputs[" << index << "] = " << source_expression(program.outputs[index]) << ";\n";
    }
    out << "    }\n};\n}  // namespace stencil_generated\n\n#undef SAT_SYNTH_GENERATED_FN\n";
}

void emit_program_blif(std::ostream &out, const Program &program, int num_inputs) {
    out << ".model spec\n";
    out << ".inputs";
    for (int input_idx = 0; input_idx < num_inputs; ++input_idx) {
        out << " I" << input_idx;
    }
    out << "\n.outputs";
    for (std::size_t out_idx = 0; out_idx < program.outputs.size(); ++out_idx) {
        out << " OUT" << out_idx;
    }
    out << "\n";

    for (std::size_t instr_idx = 0; instr_idx < program.instrs.size(); ++instr_idx) {
        const auto &instr = program.instrs[instr_idx];
        if (!known_op(instr.op)) {
            throw std::runtime_error("Unsupported operation in BLIF output");
        }
        if (instr.op == kOpLut) {
            // One row per input pattern that the table maps to one, over the sources it depends on.
            const Instruction lut = normalize_lut(instr);
            const std::array<int, kLutOperands> sources{lut.s1, lut.s2, lut.s3};
            out << ".names";
            for (const int source : sources) {
                if (source != kSourceConstantOne) out << " " << format_source(source, num_inputs);
            }
            out << " T" << instr_idx << "\n";
            int constant_slots = 0;
            for (int slot = 0; slot < kLutOperands; ++slot) {
                if (sources[static_cast<std::size_t>(slot)] == kSourceConstantOne) constant_slots |= lut_slot_bit(slot);
            }
            for (int row = 0; row < kLutRows; ++row) {
                if ((row & constant_slots) != constant_slots || ((lut.table >> row) & 1) == 0) continue;
                for (int slot = 0; slot < kLutOperands; ++slot) {
                    if (sources[static_cast<std::size_t>(slot)] == kSourceConstantOne) continue;
                    out << ((row & lut_slot_bit(slot)) != 0 ? '1' : '0');
                }
                out << (lut_arity(lut) == 0 ? "1\n" : " 1\n");
            }
            continue;
        }
        if (instr.s1 == instr.s2) {
            if (instr.op != kOpXor) {
                throw std::runtime_error("Only XOR may use duplicate sources in BLIF output");
            }
            out << ".names T" << instr_idx << "\n";
        } else {
            out << ".names " << format_source(instr.s1, num_inputs) << " " << format_source(instr.s2, num_inputs)
                << " T" << instr_idx << "\n";
            for (const char *row : op_blif_rows(instr.op)) {
                out << row << "\n";
            }
        }
    }

    for (std::size_t out_idx = 0; out_idx < program.outputs.size(); ++out_idx) {
        out << ".names " << format_source(program.outputs[out_idx], num_inputs) << " OUT" << out_idx << "\n";
        out << "1 1\n";
    }
    out << ".end\n";
}

void export_spec_blif(std::ostream &out, std::span<const Example> examples, int num_inputs, int num_outputs) {
    out << ".model synth_program\n";
    out << ".inputs";
    for (int input_idx = 0; input_idx < num_inputs; ++input_idx) {
        out << " I" << input_idx;
    }
    out << "\n.outputs";
    for (int out_idx = 0; out_idx < num_outputs; ++out_idx) {
        out << " OUT" << out_idx;
    }
    out << "\n";

    for (int out_idx = 0; out_idx < num_outputs; ++out_idx) {
        out << ".names";
        for (int input_idx = 0; input_idx < num_inputs; ++input_idx) {
            out << " I" << input_idx;
        }
        out << " OUT" << out_idx << "\n";
        for (const auto &example : examples) {
            const auto output = example.output(static_cast<std::size_t>(out_idx));
            if (!output.has_value()) {
                throw std::runtime_error("Cannot export BLIF with don't-care outputs");
            }
            if (*output) {
                for (int input_idx = 0; input_idx < num_inputs; ++input_idx) {
                    out << (example.input(static_cast<std::size_t>(input_idx)) ? '1' : '0');
                }
                out << " 1\n";
            }
        }
    }

    out << ".end\n";
}
