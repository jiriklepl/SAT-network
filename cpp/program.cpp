#include "program.hpp"

#include "datasets.hpp"
#include "lut_expression.hpp"
#include "mask.hpp"
#include "string_utils.hpp"

#include <cctype>
#include <cstddef>
#include <cstdint>

#include <algorithm>
#include <array>
#include <exception>
#include <format>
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
    return std::format("{}_{}", prefix, idx);
}

std::string output_selector_name(int out_idx) {
    return std::format("OUT_{}_idx", out_idx);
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
    if (first.width() != second.width() || first.width() != third.width()) {
        throw std::runtime_error("PackedMask width mismatch");
    }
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
    if (idx <= num_inputs) return std::format("I{}", idx - 1);
    return std::format("T{}", temp_index_from_source(idx, num_inputs));
}

namespace {

// The index that follows the one-letter prefix of a source, `I3` or `T7`. `limit`, if any, is the first index that
// is out of range; `kind` names the source in the error messages.
int parse_source_index(std::string_view token, std::string_view kind, std::optional<int> limit) {
    const std::optional<int> idx = parse_int(token.substr(1));
    if (!idx.has_value()) {
        throw std::runtime_error(std::format("Invalid {} index in source: {}", kind, token));
    }
    if (*idx < 0 || (limit.has_value() && *idx >= *limit)) {
        const auto initial = static_cast<char>(std::toupper(static_cast<unsigned char>(kind.front())));
        throw std::runtime_error(std::format("{}{} index out of range: {}", initial, kind.substr(1), token));
    }
    return *idx;
}

}  // namespace

int parse_source(std::string_view text, int num_inputs, std::optional<int> max_program_length) {
    const std::string_view tok = trim_view(text);
    if (tok == "1") return kSourceConstantOne;
    if (tok.starts_with('I')) return input_source(parse_source_index(tok, "input", num_inputs));
    if (tok.starts_with('T')) {
        return temp_source(parse_source_index(tok, "temporary", max_program_length), num_inputs);
    }
    throw std::runtime_error(std::format("Unknown source argument: {}", tok));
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
    const int max_output_source = source_count(program, num_inputs) - 1;
    for (const int output : program.outputs) {
        if (output < kSourceConstantOne || output > max_output_source) return "output source out of range";
    }
    return std::nullopt;
}

void require_valid_program(const Program &program, int num_inputs, int num_outputs, const std::string &context) {
    if (const std::optional<std::string> error = validate_program_invariants(program, num_inputs, num_outputs)) {
        throw std::logic_error(std::format("{}: {}", context, *error));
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
        if (instr.op < 0) {
            values.emplace_back(all_examples_mask.width());
            continue;
        }
        PackedMask value = evaluate_instruction(
            instr, [&](int source) -> const PackedMask & { return values[static_cast<std::size_t>(source)]; });
        value &= all_examples_mask;
        values.push_back(std::move(value));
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

namespace {

// Calls `visit` for every output with the value that `program` computes for it on `packed`, the expected value and
// the examples on which the two have to agree, until `visit` returns false.
template <typename Visit>
void for_each_output(const Program &program, const PackedExamples &packed, int num_outputs, const Visit &visit) {
    const std::vector<PackedMask> values =
        evaluate_all_sources(program, packed.input_masks, all_ones(packed.width));
    for (std::size_t out_idx = 0; out_idx < static_cast<std::size_t>(num_outputs); ++out_idx) {
        const PackedMask &actual = values[static_cast<std::size_t>(program.outputs[out_idx])];
        if (!visit(actual, packed.output_values[out_idx], ~packed.output_dont_care_masks[out_idx])) return;
    }
}

}  // namespace

bool verify_program_packed_ok(const Program &program, const PackedExamples &packed, int num_outputs) {
    if (packed.width == 0) return true;
    bool ok = true;
    for_each_output(program, packed, num_outputs,
                    [&](const PackedMask &actual, const PackedMask &expected, const PackedMask &care) {
                        ok = agree_on(actual, expected, care);
                        return ok;
                    });
    return ok;
}

std::vector<std::size_t> verify_program_packed(const Program &program, const PackedExamples &packed, int num_outputs) {
    if (packed.width == 0) return {};
    PackedMask mismatch_mask(packed.width);
    for_each_output(program, packed, num_outputs,
                    [&](const PackedMask &actual, const PackedMask &expected, PackedMask care) {
                        care &= actual ^ expected;
                        mismatch_mask |= care;
                        return true;
                    });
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
        throw std::runtime_error(std::format("Invalid instruction syntax: {}", expression));
    }
    const std::string name(trim_view(expression.substr(0, open)));
    const std::vector<std::string_view> arguments =
        split_view_preserving_empty(expression.substr(open + 1, expression.size() - open - 2), ',');
    const auto source = [&](std::size_t idx) { return parse_source(arguments[idx], num_inputs, max_program_length); };

    if (name == "LUT3") {
        if (arguments.size() != kLutOperands + 1) {
            throw std::runtime_error(std::format("LUT3 takes a table and three sources: {}", expression));
        }
        return {.op = kOpLut,
                .s1 = source(1),
                .s2 = source(2),
                .s3 = source(3),
                .table = parse_lut_table(arguments[0])};
    }
    if (arguments.size() != 2) {
        throw std::runtime_error(std::format("Invalid instruction syntax: {}", expression));
    }
    int op = 0;
    try {
        op = op_code_by_label(name);
    } catch (const std::exception &) {
        throw std::runtime_error(std::format("Unknown operation: {}", name));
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

namespace {

constexpr std::string_view kOutputPrefix = "OUT";

}  // namespace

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
            throw std::runtime_error(std::format("Invalid program line (missing colon): {}", line));
        }
        const std::string_view lhs = trim_view(line.substr(0, colon));
        const std::string_view rhs = trim_view(line.substr(colon + 1));
        if (lhs.starts_with('T')) {
            if (lhs != std::format("T{}", program.instrs.size())) {
                throw std::runtime_error(std::format("Instructions must be numbered consecutively: {}", lhs));
            }
            program.instrs.push_back(parse_instruction(rhs, num_inputs, static_cast<int>(program.instrs.size())));
        } else if (lhs.starts_with(kOutputPrefix)) {
            const std::optional<int> out_idx = parse_int(lhs.substr(kOutputPrefix.size()));
            if (!out_idx.has_value()) {
                throw std::runtime_error(std::format("Invalid output index: {}", lhs));
            }
            if (*out_idx < 0 || *out_idx >= num_outputs) {
                throw std::runtime_error(std::format("Output index out of range: {}", lhs));
            }
            auto &output = program.outputs[static_cast<std::size_t>(*out_idx)];
            if (output >= 0) {
                throw std::runtime_error(std::format("Duplicate output: {}", lhs));
            }
            output = parse_source(rhs, num_inputs, static_cast<int>(program.instrs.size()));
        } else {
            throw std::runtime_error(std::format("Unexpected program line prefix: {}", line));
        }
    }
    for (std::size_t idx = 0; idx < program.outputs.size(); ++idx) {
        if (program.outputs[idx] < 0) {
            throw std::runtime_error(std::format("Output OUT{} was not defined in program", idx));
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
    if (!std::ranges::all_of(identifier, is_identifier_character)) {
        throw std::runtime_error(std::format("Invalid C++ identifier: {}", identifier));
    }

    const auto source_expression = [num_inputs](int source) {
        if (source == kSourceConstantOne) return std::string("static_cast<Word>(~Word{0})");
        if (source <= num_inputs) return std::format("inputs[{}]", source - 1);
        return std::format("T{}", temp_index_from_source(source, num_inputs));
    };
    if (const std::optional<std::string> error =
            validate_program_invariants(program, num_inputs, static_cast<int>(program.outputs.size()))) {
        throw std::runtime_error(std::format("Invalid program: {}", *error));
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

namespace {

// The BLIF cover of a gate over two different sources: the operand patterns that give one.
std::span<const char *const> op_blif_rows(int code) {
    static constexpr std::array and_rows{"11 1"};
    static constexpr std::array xor_rows{"10 1", "01 1"};
    static constexpr std::array or_rows{"10 1", "01 1", "11 1"};
    if (code == kOpAnd) return and_rows;
    if (code == kOpXor) return xor_rows;
    if (code == kOpOr) return or_rows;
    throw std::runtime_error("Unsupported operation in BLIF output");
}

void emit_blif_header(std::ostream &out, std::string_view model, int num_inputs, std::size_t num_outputs) {
    out << ".model " << model << "\n.inputs";
    for (int input_idx = 0; input_idx < num_inputs; ++input_idx) {
        out << " I" << input_idx;
    }
    out << "\n.outputs";
    for (std::size_t out_idx = 0; out_idx < num_outputs; ++out_idx) {
        out << " OUT" << out_idx;
    }
    out << "\n";
}

// Whether the BLIF of `program` names the constant one: as the operand of a gate or as an output. Lookup tables
// absorb their constant operands.
bool blif_reads_constant(const Program &program) {
    constexpr auto is_constant = [](int source) { return source == kSourceConstantOne; };
    constexpr auto is_constant_instr = [=](const Instruction &instr) {
        return instr.op != kOpLut && instr.s1 != instr.s2 && std::ranges::any_of(operands(instr), is_constant);
    };

    return std::ranges::any_of(program.outputs, is_constant) ||
           std::ranges::any_of(program.instrs, is_constant_instr);
}

}  // namespace

void emit_program_blif(std::ostream &out, const Program &program, int num_inputs) {
    emit_blif_header(out, "spec", num_inputs, program.outputs.size());
    // BLIF has no built-in constants, so the net that `format_source` names `1` needs a driver.
    if (blif_reads_constant(program)) out << ".names " << format_source(kSourceConstantOne, num_inputs) << "\n1\n";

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
    emit_blif_header(out, "synth_program", num_inputs, static_cast<std::size_t>(num_outputs));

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
