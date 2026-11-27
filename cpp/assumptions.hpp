#pragma once

#include "program.hpp"

#include <iosfwd>
#include <optional>
#include <vector>

struct InstructionAssumption {
    int instr_idx = 0;
    int op = 0;
    int s1 = 0;
    int s2 = 0;
};

struct OutputAssumption {
    int out_idx = 0;
    int source = 0;
};

struct Assumptions {
    std::vector<InstructionAssumption> instructions;
    std::vector<OutputAssumption> outputs;
};

Assumptions parse_assumptions(std::istream &input, const ProgramSpec &spec);

// The program spelled out by `assumptions` if they fix every instruction and every output exactly once. Operands
// are put in the order used by the solver encoding (see `encoding_operand_order`).
std::optional<Program> complete_program(const Assumptions &assumptions, const ProgramSpec &spec);
