#include "postprocess_internal.hpp"

#include "postprocess.hpp"
#include "program.hpp"

#include <cstddef>

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

// Instructions are ordered by (second operand, first operand, operator rank), the same order that the
// `--force-ordered` encoding imposes on the solver.
using CanonicalInstructionKey = std::tuple<int, int, int>;

Instruction with_ordered_operands(Instruction instr) {
    if (is_commutative_op(instr.op) && instr.s2 < instr.s1) std::swap(instr.s1, instr.s2);
    return instr;
}

std::set<int> reachable_nodes(const ProgramDag &dag, int num_inputs) {
    std::set<int> reachable;
    std::vector<int> to_visit(dag.outputs.begin(), dag.outputs.end());
    while (!to_visit.empty()) {
        const int source = to_visit.back();
        to_visit.pop_back();
        if (source <= num_inputs) continue;
        const auto node = dag.nodes.find(source);
        if (node == dag.nodes.end()) throw std::runtime_error("program DAG reads an instruction that does not exist");
        if (!reachable.insert(source).second) continue;
        to_visit.push_back(node->second.s1);
        to_visit.push_back(node->second.s2);
    }
    return reachable;
}

// One canonicalization pass: repeatedly emits the smallest ready instruction, merging structural duplicates.
Program canonicalize_dag_once(const ProgramDag &dag, int num_inputs) {
    std::set<int> remaining = reachable_nodes(dag, num_inputs);
    std::map<int, int> remap;
    std::map<CanonicalInstructionKey, int> emitted_by_key;
    Program result;

    const auto is_ready = [&](int operand) { return operand <= num_inputs || remap.contains(operand); };
    const auto remapped = [&](int source) { return source <= num_inputs ? source : remap.at(source); };

    while (!remaining.empty()) {
        std::optional<std::pair<CanonicalInstructionKey, int>> best;
        Instruction best_instr;
        for (const int source : remaining) {
            const Instruction &node = dag.nodes.at(source);
            if (!is_ready(node.s1) || !is_ready(node.s2)) continue;
            const Instruction instr =
                with_ordered_operands({.op = node.op, .s1 = remapped(node.s1), .s2 = remapped(node.s2)});
            const std::pair candidate{CanonicalInstructionKey{instr.s2, instr.s1, op_rank(instr.op)}, source};
            if (!best.has_value() || candidate < *best) {
                best = candidate;
                best_instr = instr;
            }
        }
        if (!best.has_value()) throw std::runtime_error("cycle in program DAG");

        const auto &[key, old_source] = *best;
        if (const auto emitted = emitted_by_key.find(key); emitted != emitted_by_key.end()) {
            remap[old_source] = emitted->second;
        } else {
            const int new_source = temp_source(static_cast<int>(result.instrs.size()), num_inputs);
            remap[old_source] = new_source;
            emitted_by_key[key] = new_source;
            result.instrs.push_back(best_instr);
        }
        remaining.erase(old_source);
    }

    result.outputs.reserve(dag.outputs.size());
    for (const int output : dag.outputs) {
        result.outputs.push_back(remapped(output));
    }
    return result;
}

}  // namespace

ProgramDag to_dag(const Program &program, int num_inputs) {
    ProgramDag dag;
    for (std::size_t idx = 0; idx < program.instrs.size(); ++idx) {
        dag.nodes.emplace_hint(dag.nodes.end(), temp_source(static_cast<int>(idx), num_inputs), program.instrs[idx]);
    }
    dag.outputs = program.outputs;
    return dag;
}

int fresh_source(const ProgramDag &dag, int num_inputs) {
    return dag.nodes.empty() ? temp_source(0, num_inputs) : dag.nodes.rbegin()->first + 1;
}

Program canonicalize_dag(const ProgramDag &dag, int num_inputs) {
    // A pass is expected to be idempotent; iterating to a fixpoint and failing loudly on a cycle of forms keeps
    // `program_key` trustworthy as an identity even if a future change to the order breaks that property.
    Program current = canonicalize_dag_once(dag, num_inputs);
    std::set<std::string> seen;
    for (;;) {
        const std::string before = program_key(current);
        if (!seen.insert(before).second) throw std::logic_error("program canonicalization did not converge");
        Program next = canonicalize_dag_once(to_dag(current, num_inputs), num_inputs);
        if (program_key(next) == before) return next;
        current = std::move(next);
    }
}

Program canonicalize_program(const Program &program, int num_inputs) {
    return canonicalize_dag(to_dag(program, num_inputs), num_inputs);
}

std::string program_key(const Program &program) {
    std::string key;
    for (const auto &instr : program.instrs) {
        key += "T:" + std::to_string(instr.op) + "," + std::to_string(instr.s1) + "," + std::to_string(instr.s2) + ";";
    }
    key += "O:";
    for (const int output : program.outputs) {
        key += std::to_string(output) + ",";
    }
    return key;
}

std::optional<std::string> validate_program_invariants(const Program &program, int num_inputs, int num_outputs) {
    if (num_inputs < 0) return "negative input count";
    if (num_outputs < 0) return "negative output count";
    if (program.outputs.size() != static_cast<std::size_t>(num_outputs)) return "wrong output count";
    for (std::size_t instr_idx = 0; instr_idx < program.instrs.size(); ++instr_idx) {
        const Instruction &instr = program.instrs[instr_idx];
        const int max_source = temp_source(static_cast<int>(instr_idx), num_inputs) - 1;
        if (!known_op(instr.op)) return "unknown operator";
        if (instr.s1 < kSourceConstantOne || instr.s1 > max_source) return "instruction source out of SSA range";
        if (instr.s2 < kSourceConstantOne || instr.s2 > max_source) return "instruction source out of SSA range";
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
