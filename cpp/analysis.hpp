#pragma once

#include "mask.hpp"
#include "program.hpp"

#include <span>
#include <vector>

// Analyses of a straight-line `Program`, shared by post-process scoring and the candidate generators.
//
// Source indices follow program.hpp: 0 is the constant one, 1..num_inputs are the inputs, the rest are instruction
// results. A vector "by source" has `num_inputs + 1 + instrs.size()` entries, one "by instruction" has
// `instrs.size()` and one "by output" has `outputs.size()`. Every function expects a program that satisfies the
// SSA invariants (see `validate_program_invariants`).

// --- Structural analyses ---------------------------------------------------------------------------------------

// Longest path from the constant or an input, by source (the constant and the inputs have depth 0).
std::vector<int> source_depths(const Program &program, int num_inputs);

// Number of instructions in the fully expanded expression tree, by source. Trees grow exponentially with depth,
// hence the floating-point result.
std::vector<double> source_tree_sizes(const Program &program, int num_inputs);

// Number of instructions in the transitive fan-in of each output, by output.
std::vector<int> output_cone_sizes(const Program &program, int num_inputs);

// Number of operand slots and program outputs that reference each instruction, by instruction.
std::vector<int> instruction_fanouts(const Program &program, int num_inputs);

// Sorted sources of the instructions that read each source, by source. Program outputs are not users.
std::vector<std::vector<int>> source_users(const Program &program, int num_inputs);

// By source: whether it is `source` itself or transitively depends on it.
std::vector<bool> transitive_fanout(const Program &program, int num_inputs, int source);

// Number of instruction pairs of which neither depends on the other: a measure of instruction-level parallelism.
int independent_instruction_pairs(const Program &program, int num_inputs);

// --- Simulation-based analyses ---------------------------------------------------------------------------------

// Shannon entropy (in bits) of the pooled distribution of all instruction values over all examples.
double node_value_entropy(const Program &program, const PackedExamples &packed);

// Examples on which complementing `source` flips at least one cared-for output, i.e. the complement of the source's
// observability don't-care set. `values` must be `evaluate_all_sources(program, ...)` on `packed`. If the program is
// correct on `packed`, it stays correct when `source` is given any value that agrees with the current one on the
// returned mask.
PackedMask observability_mask(const Program &program, const PackedExamples &packed,
                              std::span<const PackedMask> values, int source);
