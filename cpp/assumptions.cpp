#include "assumptions.hpp"

#include "program.hpp"
#include "string_utils.hpp"

#include <cstddef>

#include <exception>
#include <format>
#include <istream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

constexpr std::string_view kInstructionPrefix = "T";
constexpr std::string_view kOutputPrefix = "OUT";

// The index that follows `prefix` in the left-hand side `lhs` of an assumption, `T3` or `OUT0`.
int parse_index(std::string_view prefix, std::string_view lhs) {
    if (const std::optional<int> value = parse_int(lhs.substr(prefix.size()))) return *value;
    throw std::runtime_error(std::format("Invalid {} index in assumption: {}", prefix, lhs));
}

std::pair<std::string_view, std::string_view> split_once(std::string_view line, char delimiter,
                                                         std::string_view error) {
    const std::size_t pos = line.find(delimiter);
    if (pos == std::string_view::npos) {
        throw std::runtime_error(std::format("{}{}", error, line));
    }
    return {trim_view(line.substr(0, pos)), trim_view(line.substr(pos + 1))};
}

InstructionAssumption parse_instruction_assumption(std::string_view lhs, std::string_view rhs,
                                                   const ProgramSpec &spec) {
    const int instr_idx = parse_index(kInstructionPrefix, lhs);
    if (instr_idx < 0 || instr_idx >= spec.program_length) {
        throw std::runtime_error(std::format("Temporary index out of range in assumption: {}", lhs));
    }
    Instruction instr;
    try {
        instr = parse_instruction(rhs, spec.num_inputs, spec.program_length);
    } catch (const std::exception &error) {
        throw std::runtime_error(std::format("Invalid instruction assumption {}: {}", lhs, error.what()));
    }
    if (instr.op == kOpLut && !spec.lut3) {
        throw std::runtime_error(std::format("Lookup-table instructions are not enabled (--lut3): {}: {}", lhs, rhs));
    }
    return {.instr_idx = instr_idx, .instr = instr};
}

OutputAssumption parse_output(std::string_view lhs, std::string_view rhs, const ProgramSpec &spec) {
    const int out_idx = parse_index(kOutputPrefix, lhs);
    if (out_idx < 0 || out_idx >= spec.num_outputs) {
        throw std::runtime_error(std::format("Output index out of range in assumption: {}", lhs));
    }
    return {.out_idx = out_idx, .source = parse_source(rhs, spec.num_inputs, spec.program_length)};
}

}  // namespace

Assumptions parse_assumptions(std::istream &input, const ProgramSpec &spec) {
    Assumptions assumptions;
    std::string raw_line;
    while (std::getline(input, raw_line)) {
        const std::string_view line = trim_view(raw_line);
        if (line.empty() || line.front() == '#') {
            continue;
        }

        const auto [lhs, rhs] = split_once(line, ':', "Invalid assumption line: ");
        if (lhs.starts_with(kInstructionPrefix)) {
            assumptions.instructions.push_back(parse_instruction_assumption(lhs, rhs, spec));
        } else if (lhs.starts_with(kOutputPrefix)) {
            assumptions.outputs.push_back(parse_output(lhs, rhs, spec));
        } else {
            throw std::runtime_error(std::format("Unknown LHS in assumption: {}", lhs));
        }
    }
    return assumptions;
}

std::optional<Program> complete_program(const Assumptions &assumptions, const ProgramSpec &spec) {
    const auto length = static_cast<std::size_t>(spec.program_length);
    const auto num_outputs = static_cast<std::size_t>(spec.num_outputs);
    if (assumptions.instructions.size() != length || assumptions.outputs.size() != num_outputs) return std::nullopt;

    Program program;
    program.instrs.resize(length);
    program.outputs.assign(num_outputs, -1);
    for (const InstructionAssumption &assumed : assumptions.instructions) {
        Instruction &instr = program.instrs.at(static_cast<std::size_t>(assumed.instr_idx));
        if (instr.op >= 0) return std::nullopt;  // assumed twice
        instr = spec.lut3 ? to_lut(assumed.instr) : encoding_operand_order(assumed.instr);
    }
    for (const OutputAssumption &assumed : assumptions.outputs) {
        int &output = program.outputs.at(static_cast<std::size_t>(assumed.out_idx));
        if (output >= 0) return std::nullopt;  // assumed twice
        output = assumed.source;
    }
    return program;
}
