#include "postprocess_internal.hpp"

#include "postprocess.hpp"
#include "program.hpp"

#include <cstddef>

#include <algorithm>
#include <format>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

// Instructions are ordered by (second operand, first operand, operator rank), and lookup tables by (third
// operand, second operand, first operand, table): the same orders that the `--force-ordered` encoding imposes on
// the solver. Programs with both kinds of instructions are ordered by the last operand first.
using CanonicalInstructionKey = std::tuple<int, int, int, int>;

// `instr` with operands in the order of the solver encoding, which makes equal functions equal instructions.
Instruction canonical_instruction(const Instruction &instr) {
    return instr.op == kOpLut ? normalize_lut(instr) : encoding_operand_order(instr);
}

CanonicalInstructionKey canonical_key(const Instruction &instr) {
    if (instr.op == kOpLut) return {instr.s3, instr.s2, instr.s1, kLutOperands + instr.table};
    return {instr.s2, instr.s1, -1, op_rank(instr.op)};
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
        for (const int operand : operands(node->second)) to_visit.push_back(operand);
    }
    return reachable;
}

// A source or its complement. Constant false is the complement of the constant one.
struct Literal {
    int source = kSourceConstantOne;
    bool negated = false;
};

// A lookup table takes a complemented or a constant operand for free, so a table that depends on fewer than two
// sources (a constant, a copy or a complement) is folded into the lookup tables that read it. A complement
// survives as an instruction only where something else reads it: an output or a two-input gate.
ProgramDag fold_trivial_lookup_tables(const ProgramDag &dag, int num_inputs) {
    ProgramDag result;
    std::map<int, Literal> resolved;
    std::set<int> visiting;
    std::map<int, int> complements;  // source -> key of the instruction that complements it
    int next_key = fresh_source(dag, num_inputs);

    const auto as_source = [&](const Literal &literal) {
        if (!literal.negated) return literal.source;
        const auto [entry, inserted] = complements.try_emplace(literal.source, next_key);
        if (inserted) {
            result.nodes[next_key++] = normalize_lut({.op = kOpLut,
                                                      .s1 = kSourceConstantOne,
                                                      .s2 = kSourceConstantOne,
                                                      .s3 = literal.source,
                                                      .table = kLutTableNot});
        }
        return entry->second;
    };
    const auto resolve = [&](this auto &self, int source) -> Literal {
        if (source <= num_inputs) return {.source = source, .negated = false};
        if (const auto known = resolved.find(source); known != resolved.end()) return known->second;
        const auto node = dag.nodes.find(source);
        if (node == dag.nodes.end()) throw std::runtime_error("program DAG reads an instruction that does not exist");
        if (!visiting.insert(source).second) throw std::runtime_error("cycle in program DAG");

        Instruction instr = node->second;
        Literal literal{.source = source, .negated = false};
        if (instr.op != kOpLut) {
            for_each_operand(instr, [&](int &operand) { operand = as_source(self(operand)); });
            result.nodes[source] = instr;
        } else {
            int slot = 0;
            for_each_operand(instr, [&](int &operand) {
                const Literal operand_literal = self(operand);
                operand = operand_literal.source;
                if (operand_literal.negated) instr.table = lut_complement_operand(instr.table, slot);
                ++slot;
            });
            instr = normalize_lut(instr);
            const int arity = lut_arity(instr);
            if (arity == 0) {
                literal = {.source = kSourceConstantOne, .negated = instr.table == kLutTableFalse};
            } else if (arity == 1) {
                literal = {.source = instr.s3, .negated = instr.table == kLutTableNot};
            } else {
                result.nodes[source] = instr;
            }
        }
        visiting.erase(source);
        resolved.emplace(source, literal);
        return literal;
    };

    result.outputs.reserve(dag.outputs.size());
    for (const int output : dag.outputs) result.outputs.push_back(as_source(resolve(output)));
    return result;
}

// Repeatedly emits the smallest ready instruction, merging structural duplicates.
Program order_dag(const ProgramDag &dag, int num_inputs) {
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
            if (!std::ranges::all_of(operands(node), is_ready)) continue;
            Instruction instr = node;
            for_each_operand(instr, [&](int &operand) { operand = remapped(operand); });
            instr = canonical_instruction(instr);
            const std::pair candidate{canonical_key(instr), source};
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

// One canonicalization pass.
Program canonicalize_dag_once(const ProgramDag &dag, int num_inputs) {
    const bool has_lookup_tables =
        std::ranges::any_of(dag.nodes, [](const auto &node) { return node.second.op == kOpLut; });
    return has_lookup_tables ? order_dag(fold_trivial_lookup_tables(dag, num_inputs), num_inputs)
                             : order_dag(dag, num_inputs);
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
    std::vector<Program> seen;  // empty unless a pass turns out not to be idempotent
    for (;;) {
        if (std::ranges::find(seen, current) != seen.end()) {
            throw std::logic_error("program canonicalization did not converge");
        }
        Program next = canonicalize_dag_once(to_dag(current, num_inputs), num_inputs);
        if (next == current) return next;
        seen.push_back(std::move(current));
        current = std::move(next);
    }
}

Program canonicalize_program(const Program &program, int num_inputs) {
    return canonicalize_dag(to_dag(program, num_inputs), num_inputs);
}

std::string program_key(const Program &program) {
    std::string key;
    const auto out = std::back_inserter(key);
    for (const auto &instr : program.instrs) {
        if (instr.op == kOpLut) {
            std::format_to(out, "T:{},{},{},{},{};", instr.op, instr.s1, instr.s2, instr.s3, instr.table);
        } else {
            std::format_to(out, "T:{},{},{};", instr.op, instr.s1, instr.s2);
        }
    }
    key += "O:";
    for (const int output : program.outputs) {
        std::format_to(out, "{},", output);
    }
    return key;
}
